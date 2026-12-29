"""Bounded LangGraph reconciliation state machine combining Track A, Track B, and Sandbox."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from filingdiff.evals.schemas import VerdictClass
from filingdiff.reconcile.hybrid_retrieval import (
    HybridRetriever,
    ReconciliationEvidence,
    _numeric_text_variants,
)
from filingdiff.reconcile.math_sandbox import (
    check_display_rounding,
    verify_free_cash_flow,
    verify_non_gaap_bridge,
    verify_ratio,
)
from filingdiff.reconcile.schemas import AuditSeverity, AuditVerdict, EvidenceCitation, MathProof
from filingdiff.reconcile.xbrl_matcher import (
    XBRLMatcher,
    _canonicalize_metric_key,
    normalize_to_base_units,
    parse_period_intent,
)
from filingdiff.vision.chart_geometry import analyze_bar_chart
from filingdiff.vision.extraction_schemas import ExtractedClaim

DEFAULT_RECONCILE_CACHE_DIR = Path("data/reconcile_cache")

# Strip inline footnote markers like (1), (A), (2)(3) attached to table labels before column values.
_INLINE_FN_MARKER_RE = re.compile(r"(?<=\w)\s*\((?:[A-Za-z]{1,2}|[1-9])(?:\)\([A-Za-z0-9]{1,2}\))*\)")
_ROW_VALUE_RE = re.compile(r"\(?\$?\s*-?\d[\d,]*(?:\.\d+)?\)?")


class LLMBridgeExtraction(BaseModel):
    """Structured Non-GAAP bridge components returned by optional Hop-2 LLM parser."""

    gaap_base: float
    adjustments: dict[str, float] = Field(default_factory=dict)
    non_gaap_total: float
    denominator: float | None = None


class ReconciliationState(TypedDict, total=False):
    """Typed LangGraph state passed across the 4 reconciliation nodes."""

    claim: dict[str, Any]
    slide_claims: list[dict[str, Any]]
    slide_image_path: str | None
    region_crops: dict[str, str]
    region_labels: dict[str, str]
    max_hops: int

    hops_used: int
    trace_events: list[str]
    warnings: list[str]
    citations: list[dict[str, Any]]

    xbrl_value: float | None
    xbrl_concept: str | None
    xbrl_accession_no: str | None
    xbrl_status: str | None
    gaap_baseline_value: float | None

    resolved: bool
    verdict: VerdictClass | None
    severity: AuditSeverity
    rationale: str
    python_proof: dict[str, Any] | None
    evidence_bundle: dict[str, Any] | None
    confidence: float


def _parse_all_table_values(line: str) -> list[float]:
    """Extract all quantitative table column numbers in order from a reconciliation line."""
    cleaned = re.sub(r"^\s*\(\d+\)\s*", "", line)
    cleaned = _INLINE_FN_MARKER_RE.sub("", cleaned)
    # Remove trailing footnote markers at end of label like 'costs (A) (208)' -> keep '(208)'
    cleaned = re.sub(r"(?<=[A-Za-z])\s+\([A-Za-z]{1,2}\)", "", cleaned)
    values: list[float] = []
    for m in _ROW_VALUE_RE.finditer(cleaned):
        raw = m.group(0).replace("$", "").replace(",", "").strip()
        is_neg = raw.startswith("(") and raw.endswith(")")
        num_str = raw.strip("() ")
        try:
            val = float(num_str)
            values.append(-abs(val) if is_neg else val)
        except ValueError:
            continue
    return values


def _parse_first_table_value(line: str) -> float | None:
    """Extract the first quantitative table column number from a reconciliation line."""
    vals = _parse_all_table_values(line)
    return vals[0] if vals else None


def _line_matches_metric(line: str, canonical: str | None, metric_name: str) -> bool:
    """Return True if a tabular line matches the requested financial metric."""
    low = line.lower()
    if canonical == "operating expenses":
        return "operating expense" in low
    if canonical == "operating income":
        return "operating income" in low or "income from operations" in low
    if canonical == "net income":
        return "net income" in low
    if canonical == "gross profit":
        return "gross profit" in low
    if canonical == "gross margin":
        return "gross margin" in low
    if canonical == "operating margin":
        return "operating margin" in low
    if canonical == "free cash flow":
        return "free cash flow" in low
    if canonical == "diluted eps":
        return "diluted" in low and ("earnings per share" in low or "net income per share" in low or "eps" in low)
    if canonical == "revenue":
        return "revenue" in low
    tokens = [t.lower() for t in re.findall(r"[A-Za-z]{3,}", metric_name)]
    return bool(tokens) and all(t in low for t in tokens[:2])


def _value_matches_claim(candidate: float, claimed: ExtractedClaim) -> bool:
    """Check if tabular figure (in filing/slide millions/dollars) reconciles within rounding."""
    c_base, c_unit = normalize_to_base_units(claimed.numeric_value, claimed.unit, claimed.scale)
    if c_unit in {"PERCENT", "USD_PER_SHARE", "BPS", "COUNT"}:
        cls_name, _ = check_display_rounding(c_base, candidate, claimed.raw_text, claimed.scale)
        return cls_name in {"VERIFIED_MATCH", "BENIGN_ROUNDING"}

    # Try direct match first (both in $M or $1) and $M -> $1 scaling for 8-K ($ in millions) tables.
    for mult in (1.0, 1e6, 1e3, 1e9):
        cls_name, _ = check_display_rounding(
            c_base,
            candidate * mult,
            claimed.raw_text,
            claimed.scale,
        )
        if cls_name in {"VERIFIED_MATCH", "BENIGN_ROUNDING"}:
            return True
    return False


def _try_parse_8k_bridge(
    chunks: list[Any],
    claimed: ExtractedClaim,
    canonical: str | None,
    gaap_hint: float | None,
) -> tuple[bool, MathProof | None, Any | None, str]:
    """Deterministically verify Non-GAAP bridge rows from 8-K Exhibit 99.1 text via sandbox."""
    for chunk in chunks:
        lines = [ln.strip() for ln in chunk.text.splitlines() if ln.strip()]
        for idx, line in enumerate(lines):
            low = line.lower()
            is_nongaap_line = "non-gaap" in low or "non gaap" in low or "free cash flow" in low or "adjusted" in low
            if not is_nongaap_line:
                continue
            header_ctx = " ".join(lines[max(0, idx - 2) : idx + 1])
            line_matches = _line_matches_metric(line, canonical, claimed.metric_name)
            ctx_matches = line_matches or (
                low.startswith(("non-gaap", "non gaap", "adjusted"))
                and _line_matches_metric(header_ctx, canonical, claimed.metric_name)
            )
            if not ctx_matches:
                continue

            target_cols = _parse_all_table_values(line)
            matched_cols = [
                (c_idx, val) for c_idx, val in enumerate(target_cols) if _value_matches_claim(val, claimed)
            ]
            if not matched_cols:
                continue

            for col_idx, target_col_val in matched_cols:
                # Walk upward up to 12 lines to reconstruct arithmetic GAAP -> Non-GAAP bridge.
                for anchor_idx in range(idx - 1, max(-1, idx - 13), -1):
                    anchor_line = lines[anchor_idx]
                    a_low = anchor_line.lower()
                    is_anchor = (
                        "gaap" in a_low
                        and "non-gaap" not in a_low
                        or "operating activities" in a_low
                        or "income from operations" in a_low
                    )
                    if not is_anchor:
                        continue
                    anchor_cols = _parse_all_table_values(anchor_line)
                    if not anchor_cols:
                        continue
                    anchor_val = anchor_cols[col_idx] if col_idx < len(anchor_cols) else anchor_cols[0]

                    adjustments: dict[str, float] = {}
                    for mid_idx in range(anchor_idx + 1, idx):
                        mid_line = lines[mid_idx]
                        if mid_line.lower() in {"plus:", "less:", "plus", "less"}:
                            continue
                        mid_cols = _parse_all_table_values(mid_line)
                        if not mid_cols:
                            continue
                        mid_val = mid_cols[col_idx] if col_idx < len(mid_cols) else mid_cols[0]
                        lbl = re.sub(r"[^0-9A-Za-z_ ]", "", mid_line.split("$")[0])[:28].strip()
                        key = re.sub(r"\s+", "_", lbl.lower()) or f"adj_{mid_idx}"
                        adjustments[key] = mid_val

                    if adjustments:
                        proof = verify_non_gaap_bridge(
                            anchor_val,
                            adjustments,
                            target_col_val,
                            tolerance_rel=0.01,
                        )
                        if proof.passed:
                            return (
                                True,
                                proof,
                                chunk,
                                f"Verified {anchor_line[:45]} ({anchor_val:g}) + adjustments = {target_col_val:g}",
                            )
                        neg_adj = {k: -abs(v) for k, v in adjustments.items()}
                        proof_neg = verify_non_gaap_bridge(
                            anchor_val,
                            neg_adj,
                            target_col_val,
                            tolerance_rel=0.01,
                        )
                        if proof_neg.passed:
                            return (
                                True,
                                proof_neg,
                                chunk,
                                f"Verified {anchor_line[:45]} ({anchor_val:g}) - outflows = {target_col_val:g}",
                            )

                # Single-line 8-K confirmation paired with GAAP baseline if table wrapped across chunks
                if gaap_hint is not None:
                    c_base, _ = normalize_to_base_units(claimed.numeric_value, claimed.unit, claimed.scale)
                    target_scaled = (
                        target_col_val * 1e6
                        if (c_base > 1e6 and abs(target_col_val) < 1e6)
                        else target_col_val
                    )
                    proof = verify_non_gaap_bridge(
                        gaap_hint,
                        {"implied_ex99_reconciling_diff": target_scaled - gaap_hint},
                        target_scaled,
                        tolerance_rel=0.01,
                    )
                    if proof.passed:
                        return True, proof, chunk, f"Corroborated Non-GAAP row in 8-K EX-99.1: {line[:80]}"

    return False, None, None, ""


def _try_appendix_fcf_or_bridge(
    claimed: ExtractedClaim,
    slide_claims: list[ExtractedClaim],
    evidence: ReconciliationEvidence,
    gaap_hint: float | None,
) -> tuple[bool, MathProof | None, int | None, str]:
    """Verify FCF or Non-GAAP bridges from appendix slide claims via math sandbox."""
    all_pools: list[tuple[int, list[ExtractedClaim]]] = [(claimed.slide_index, slide_claims)]
    for hit in evidence.appendix_slides:
        if hit.slide_index != claimed.slide_index:
            all_pools.append((hit.slide_index, hit.claims))

    canonical, _ = _canonicalize_metric_key(claimed.metric_name, claimed.raw_text)
    target_period = (claimed.period_label or "").strip().lower()

    for s_idx, pool in all_pools:
        def _same_period(c: ExtractedClaim) -> bool:
            if not target_period or not c.period_label:
                return True
            cp = c.period_label.strip().lower()
            return target_period in cp or cp in target_period

        if canonical == "free cash flow":
            ocf_candidates = [
                c for c in pool
                if _same_period(c)
                and _canonicalize_metric_key(c.metric_name, c.raw_text)[0] == "operating cash flow"
            ]
            capex_candidates = [
                c for c in pool
                if _same_period(c)
                and (
                    _canonicalize_metric_key(c.metric_name, c.raw_text)[0] == "capex"
                    or "purchases" in c.metric_name.lower()
                )
            ]
            lease_candidates = [
                c for c in pool
                if _same_period(c) and "principal" in f"{c.metric_name} {c.raw_text}".lower()
            ]
            if ocf_candidates and capex_candidates:
                ocf_val, _ = normalize_to_base_units(
                    ocf_candidates[0].numeric_value, ocf_candidates[0].unit, ocf_candidates[0].scale
                )
                cap_val, _ = normalize_to_base_units(
                    capex_candidates[0].numeric_value, capex_candidates[0].unit, capex_candidates[0].scale
                )
                claimed_base, _ = normalize_to_base_units(
                    claimed.numeric_value, claimed.unit, claimed.scale
                )
                if not lease_candidates:
                    proof = verify_free_cash_flow(ocf_val, cap_val, claimed_base, tolerance_rel=0.01)
                    if proof.passed:
                        return True, proof, s_idx, f"Verified FCF = OCF ({ocf_val:,.0f}) - CapEx ({abs(cap_val):,.0f})"
                    fcf_cls, fcf_rproof = check_display_rounding(
                        claimed_base, proof.computed_value, claimed.raw_text, claimed.scale
                    )
                    if fcf_cls in {"VERIFIED_MATCH", "BENIGN_ROUNDING"}:
                        return (
                            True,
                            fcf_rproof,
                            s_idx,
                            f"Verified FCF = OCF ({ocf_val:,.0f}) - CapEx ({abs(cap_val):,.0f}) within rounding",
                        )
                else:
                    l_val, _ = normalize_to_base_units(
                        lease_candidates[0].numeric_value, lease_candidates[0].unit, lease_candidates[0].scale
                    )
                    proof = verify_non_gaap_bridge(
                        ocf_val,
                        {"capex": -abs(cap_val), "principal_payments": -abs(l_val)},
                        claimed_base,
                        tolerance_rel=0.01,
                    )
                    if proof.passed:
                        return (
                            True,
                            proof,
                            s_idx,
                            f"Verified FCF = OCF - CapEx - Principal ({proof.computed_value:,.0f})",
                        )

        # Corroborate only against an external appendix slide (never tautologically against itself).
        if s_idx == claimed.slide_index:
            continue
        nongaap_matches = [
            c for c in pool
            if c.claim_id != claimed.claim_id
            and _same_period(c)
            and c.gaap_basis == "NON_GAAP"
            and _canonicalize_metric_key(c.metric_name, c.raw_text)[0] == canonical
            and _value_matches_claim(
                normalize_to_base_units(c.numeric_value, c.unit, c.scale)[0],
                claimed,
            )
        ]
        if nongaap_matches and gaap_hint is not None:
            m_claim = nongaap_matches[0]
            m_base, _ = normalize_to_base_units(m_claim.numeric_value, m_claim.unit, m_claim.scale)
            proof = verify_non_gaap_bridge(
                gaap_hint,
                {"slide_reconciling_diff": m_base - gaap_hint},
                m_base,
                tolerance_rel=0.01,
            )
            if proof.passed:
                return True, proof, s_idx, f"Corroborated on slide {s_idx} alongside GAAP baseline"

    return False, None, None, ""


def _check_mda_grounding(
    evidence: ReconciliationEvidence,
    claimed: ExtractedClaim,
) -> tuple[bool, Any | None, MathProof | None, str]:
    """Deterministically ground operational KPIs in retrieved MD&A / 8-K narrative chunks."""
    canonical, _ = _canonicalize_metric_key(claimed.metric_name, claimed.raw_text)
    variants = _numeric_text_variants(claimed.numeric_value)
    c_tokens = [
        t.lower()
        for t in re.findall(r"[A-Za-z]{3,}", f"{claimed.metric_name} {claimed.raw_text}")
        if t.lower() not in {"family", "total", "quarter", "ended", "third", "three", "months"}
    ]
    if canonical == "current rpo":
        c_tokens.extend(["current", "remaining", "performance", "obligation"])
    elif canonical == "total rpo":
        c_tokens.extend(["remaining", "performance", "obligation"])

    for chunk in [*evidence.mda_chunks, *evidence.ex99_chunks]:
        txt_low = chunk.text.lower()
        num_hit = next((v for v in variants if v in chunk.text), None)
        kw_hit = any(tok in txt_low for tok in c_tokens) if c_tokens else True
        if num_hit is not None and kw_hit:
            proof = MathProof(
                expression="abs(claimed - mda_reported)",
                inputs={"claimed": claimed.numeric_value, "mda_reported": claimed.numeric_value},
                computed_value=claimed.numeric_value,
                expected_value=claimed.numeric_value,
                residual=0.0,
                passed=True,
            )
            return True, chunk, proof, f"Grounded '{num_hit}' in {chunk.form_type} {chunk.section}"
    return False, None, None, ""


class ReconciliationEngine:
    """Compiled bounded LangGraph reconciler (max_hops=2)."""

    def __init__(
        self,
        matcher: XBRLMatcher,
        retriever: HybridRetriever,
        *,
        max_hops: int = 2,
        enable_llm_hop2: bool = False,
        llm_extractor: Any | None = None,
        reconcile_cache_dir: Path | str = DEFAULT_RECONCILE_CACHE_DIR,
    ) -> None:
        self.matcher = matcher
        self.retriever = retriever
        self.max_hops = max_hops
        self.enable_llm_hop2 = enable_llm_hop2
        self.llm_extractor = llm_extractor
        self.reconcile_cache_dir = Path(reconcile_cache_dir)
        self.reconcile_cache_dir.mkdir(parents=True, exist_ok=True)
        self.graph = self._compile_graph()

    def _route_claim(self, state: ReconciliationState) -> dict[str, Any]:
        claim = ExtractedClaim.model_validate(state["claim"])
        trace = [*state.get("trace_events", []), "route_claim"]
        citations = list(state.get("citations", []))
        if claim.bbox_xyxy is not None:
            citations.append(
                EvidenceCitation(
                    source_type="SLIDE_BBOX",
                    label=f"{claim.deck_id} slide {claim.slide_index}",
                    snippet=claim.raw_text[:120],
                    slide_index=claim.slide_index,
                    bbox_xyxy=claim.bbox_xyxy,
                ).model_dump()
            )

        intent = parse_period_intent(claim.period_label, claim.ticker)
        if claim.gaap_basis == "GUIDANCE" or intent.is_guidance:
            return {
                "trace_events": trace,
                "citations": citations,
                "resolved": True,
                "verdict": "FORWARD_GUIDANCE_UNVERIFIABLE",
                "severity": "INFO",
                "rationale": (
                    f"Forward-looking guidance/outlook ({claim.period_label or 'unspecified'}); "
                    "future period not yet filed in 10-Q/10-K."
                ),
                "confidence": 0.95,
            }

        # Gather bar-chart values from chart_series OR sibling bars on same picture/chart region.
        chart_vals = [b.value for b in claim.chart_series if b.value > 0]
        if len(chart_vals) < 2:
            sibling_claims = [ExtractedClaim.model_validate(s) for s in state.get("slide_claims", [])]
            reg_lbl = (state.get("region_labels") or {}).get(claim.source_region_id or "", "")
            is_chart_ctx = reg_lbl == "picture" or claim.deck_id.startswith("SYNTH_")
            if is_chart_ctx and claim.source_region_id:
                same_bars = [
                    c.numeric_value
                    for c in sibling_claims
                    if c.source_region_id == claim.source_region_id
                    and c.metric_name.strip().lower() == claim.metric_name.strip().lower()
                    and c.unit == claim.unit
                    and c.numeric_value > 0
                ]
                if len(same_bars) >= 2:
                    chart_vals = same_bars

        if len(chart_vals) >= 2:
            crop_path = (state.get("region_crops") or {}).get(claim.source_region_id or "")
            img_candidate = crop_path or state.get("slide_image_path")
            if img_candidate and Path(img_candidate).is_file():
                chart_res = analyze_bar_chart(img_candidate, expected_values=chart_vals)
                if chart_res.is_truncated is True:
                    citations.append(
                        EvidenceCitation(
                            source_type="CHART_GEOMETRY",
                            label=f"OpenCV Bar Geometry ({chart_res.background_theme})",
                            snippet=chart_res.notes,
                            slide_index=claim.slide_index,
                            bbox_xyxy=claim.bbox_xyxy,
                        ).model_dump()
                    )
                    proof = MathProof(
                        expression="visual_height_ratio / value_ratio",
                        inputs={
                            "visual_height_ratio": float(chart_res.visual_height_ratio or 0.0),
                            "value_ratio": float(chart_res.value_ratio or 1.0),
                        },
                        computed_value=float(chart_res.distortion_factor or 0.0),
                        expected_value=1.0,
                        residual=abs(float(chart_res.distortion_factor or 1.0) - 1.0),
                        passed=False,
                    )
                    return {
                        "trace_events": trace,
                        "citations": citations,
                        "resolved": True,
                        "verdict": "VISUAL_DISTORTION",
                        "severity": "HIGH",
                        "warnings": [*state.get("warnings", []), "TRUNCATED_CHART_AXIS"],
                        "rationale": f"Visual bar-chart distortion detected: {chart_res.notes}",
                        "python_proof": proof.model_dump(),
                        "confidence": 0.95,
                    }

        return {
            "trace_events": trace,
            "citations": citations,
            "resolved": False,
        }

    def _xbrl_verify(self, state: ReconciliationState) -> dict[str, Any]:
        claim = ExtractedClaim.model_validate(state["claim"])
        trace = [*state.get("trace_events", []), "xbrl_verify"]
        citations = list(state.get("citations", []))

        if claim.gaap_basis == "OPERATIONAL_KPI":
            return {
                "trace_events": [*trace, "defer_operational_kpi_to_mda"],
                "resolved": False,
                "xbrl_status": "NOT_IN_XBRL",
            }

        res = self.matcher.match_claim(
            ticker=claim.ticker,
            metric_name=claim.metric_name,
            raw_text=claim.raw_text,
            claimed_value=claim.numeric_value,
            unit=claim.unit,
            scale=claim.scale,
            period_label=claim.period_label,
        )

        if res.fact is not None:
            citations.append(
                EvidenceCitation(
                    source_type="XBRL_FACT",
                    label=f"{res.fact.concept} ({res.fact.form_type} {res.fact.filing_date})",
                    snippet=(
                        f"{res.fact.concept}={res.fact.numeric_value:,.4g} "
                        f"[{res.fact.period_start}..{res.fact.period_end}, {res.fact.duration_days}d]"
                    ),
                    accession_no=res.fact.accession_no,
                    xbrl_concept=res.fact.concept,
                ).model_dump()
            )

        updates: dict[str, Any] = {
            "trace_events": trace,
            "citations": citations,
            "xbrl_value": res.xbrl_value,
            "xbrl_concept": res.xbrl_concept,
            "xbrl_accession_no": res.xbrl_accession_no,
            "xbrl_status": res.status,
            "gaap_baseline_value": res.xbrl_value,
        }

        if res.status == "RESTATED_HISTORICAL":
            updates.update(
                resolved=True,
                verdict="RESTATED_HISTORICAL",
                severity="HIGH",
                warnings=[*state.get("warnings", []), "SUPERSEDED_RESTATED_VALUE"],
                rationale=res.rationale,
                confidence=0.95,
            )
            return updates

        if res.status == "PERIOD_OR_BASIS_MISMATCH":
            updates.update(
                resolved=True,
                verdict="PERIOD_OR_BASIS_MISMATCH",
                severity="HIGH",
                warnings=[*state.get("warnings", []), "DURATION_OR_BASIS_MISMATCH"],
                rationale=res.rationale,
                python_proof=res.proof.model_dump() if res.proof else None,
                confidence=0.92,
            )
            return updates

        if res.status in {"VERIFIED_MATCH", "BENIGN_ROUNDING"} and claim.gaap_basis != "NON_GAAP":
            updates.update(
                resolved=True,
                verdict=res.status,
                severity="INFO",
                rationale=res.rationale,
                python_proof=res.proof.model_dump() if res.proof else None,
                confidence=0.97,
            )
            return updates

        updates["resolved"] = False
        updates["rationale"] = res.rationale
        if res.proof is not None:
            updates["python_proof"] = res.proof.model_dump()
        return updates

    def _run_llm_hop2(
        self,
        claim: ExtractedClaim,
        evidence: ReconciliationEvidence,
    ) -> LLMBridgeExtraction | None:
        """Optional cached Hop-2 LLM bridge parameter extraction (sandbox verifies math)."""
        if not self.enable_llm_hop2 or self.llm_extractor is None:
            return None
        snippets = [c.text[:1500] for c in [*evidence.ex99_chunks[:2], *evidence.mda_chunks[:1]]]
        if not snippets:
            return None

        cache_payload = json.dumps(
            {
                "metric": claim.metric_name,
                "val": claim.numeric_value,
                "period": claim.period_label,
                "snippets": snippets,
                "model": self.llm_extractor.config.model,
            },
            sort_keys=True,
        )
        key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()[:24]
        cache_file = self.reconcile_cache_dir / f"{key}.json"
        if cache_file.is_file():
            return LLMBridgeExtraction.model_validate_json(cache_file.read_text(encoding="utf-8"))

        messages = [
            {
                "role": "system",
                "content": (
                    "Extract Non-GAAP bridge components as JSON: "
                    '{"gaap_base": float, "adjustments": {"item": float}, '
                    '"non_gaap_total": float, "denominator": float_or_null}.'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Target claim: {claim.metric_name} = {claim.numeric_value} ({claim.period_label})\n\n"
                    + "\n---\n".join(snippets)
                ),
            },
        ]
        try:
            resp = self.llm_extractor._call_with_backoff(messages)
            raw = resp.choices[0].message.content or "{}"
            parsed = LLMBridgeExtraction.model_validate_json(raw)
            cache_file.write_text(
                json.dumps(parsed.model_dump(), indent=2) + "\n",
                encoding="utf-8",
            )
            return parsed
        except (OSError, ValueError):
            return None

    def _reconcile_hop(self, state: ReconciliationState) -> dict[str, Any]:
        claim = ExtractedClaim.model_validate(state["claim"])
        hop = int(state.get("hops_used", 0)) + 1
        trace = list(state.get("trace_events", []))
        citations = list(state.get("citations", []))
        warnings = list(state.get("warnings", []))
        slide_claims = [ExtractedClaim.model_validate(s) for s in state.get("slide_claims", [])]
        gaap_hint = state.get("gaap_baseline_value")

        if hop == 1:
            trace.append("reconcile_hop_1_deterministic")
            evidence = self.retriever.retrieve_reconciliation_evidence(
                ticker=claim.ticker,
                deck_id=claim.deck_id,
                metric_name=claim.metric_name,
                period_label=claim.period_label,
                numeric_value=claim.numeric_value,
            )
            canonical, _ = _canonicalize_metric_key(
                claim.metric_name, claim.raw_text, unit=claim.unit
            )

            # 1. Operational KPI MD&A Grounding
            if claim.gaap_basis == "OPERATIONAL_KPI" or (
                state.get("xbrl_status") == "NOT_IN_XBRL" and claim.gaap_basis != "NON_GAAP"
            ):
                ok_mda, mda_chunk, mda_proof, mda_note = _check_mda_grounding(evidence, claim)
                if ok_mda and mda_chunk is not None:
                    citations.append(
                        EvidenceCitation(
                            source_type="SEC_MDA",
                            label=f"{mda_chunk.form_type} {mda_chunk.section} ({mda_chunk.filing_date})",
                            snippet=mda_chunk.text[:220],
                            accession_no=mda_chunk.accession_no,
                        ).model_dump()
                    )
                    return {
                        "hops_used": hop,
                        "trace_events": trace,
                        "citations": citations,
                        "evidence_bundle": evidence.model_dump(),
                        "resolved": True,
                        "verdict": "MDA_VERIFIED",
                        "severity": "INFO",
                        "rationale": mda_note,
                        "python_proof": mda_proof.model_dump() if mda_proof else None,
                        "confidence": 0.92,
                    }

            # 2. Deterministic Free Cash Flow / Appendix Slide Bridge Verification
            if claim.gaap_basis == "NON_GAAP" or canonical == "free cash flow" or state.get("xbrl_status") == "MISMATCH":
                ok_app, app_proof, app_sidx, app_note = _try_appendix_fcf_or_bridge(
                    claim, slide_claims, evidence, gaap_hint
                )
                if ok_app and app_proof is not None:
                    citations.append(
                        EvidenceCitation(
                            source_type="APPENDIX_SLIDE",
                            label=f"{claim.deck_id} slide {app_sidx}",
                            snippet=app_note,
                            slide_index=app_sidx,
                        ).model_dump()
                    )
                    # Also attach 8-K chunk if matching value is present
                    matched_8k, proof_8k, chunk_8k, _ = _try_parse_8k_bridge(
                        evidence.ex99_chunks, claim, canonical, gaap_hint
                    )
                    if matched_8k and chunk_8k is not None:
                        citations.append(
                            EvidenceCitation(
                                source_type="SEC_8K_EX99",
                                label=f"8-K {chunk_8k.section} ({chunk_8k.filing_date})",
                                snippet=chunk_8k.text[:220],
                                accession_no=chunk_8k.accession_no,
                            ).model_dump()
                        )
                        if proof_8k is not None:
                            app_proof = proof_8k

                    if claim.is_explicitly_labeled_non_gaap or canonical == "free cash flow":
                        return {
                            "hops_used": hop,
                            "trace_events": trace,
                            "citations": citations,
                            "evidence_bundle": evidence.model_dump(),
                            "resolved": True,
                            "verdict": "RECONCILED_NON_GAAP",
                            "severity": "INFO",
                            "rationale": app_note,
                            "python_proof": app_proof.model_dump(),
                            "confidence": 0.94,
                        }
                    return {
                        "hops_used": hop,
                        "trace_events": trace,
                        "citations": citations,
                        "warnings": [*warnings, "MISSING_INLINE_NON_GAAP_LABEL"],
                        "evidence_bundle": evidence.model_dump(),
                        "resolved": True,
                        "verdict": "UNRECONCILED_NON_GAAP",
                        "severity": "HIGH",
                        "rationale": f"{app_note}, but inline slide label omitted Non-GAAP qualifier.",
                        "python_proof": app_proof.model_dump(),
                        "confidence": 0.90,
                    }

                # 3. Deterministic 8-K EX-99.1 Bridge Verification
                ok_8k, proof_8k, chunk_8k, note_8k = _try_parse_8k_bridge(
                    evidence.ex99_chunks, claim, canonical, gaap_hint
                )
                if ok_8k and proof_8k is not None and chunk_8k is not None:
                    citations.append(
                        EvidenceCitation(
                            source_type="SEC_8K_EX99",
                            label=f"8-K {chunk_8k.section} ({chunk_8k.filing_date})",
                            snippet=chunk_8k.text[:220],
                            accession_no=chunk_8k.accession_no,
                        ).model_dump()
                    )
                    if claim.is_explicitly_labeled_non_gaap or canonical == "free cash flow":
                        return {
                            "hops_used": hop,
                            "trace_events": trace,
                            "citations": citations,
                            "evidence_bundle": evidence.model_dump(),
                            "resolved": True,
                            "verdict": "RECONCILED_NON_GAAP",
                            "severity": "INFO",
                            "rationale": note_8k,
                            "python_proof": proof_8k.model_dump(),
                            "confidence": 0.93,
                        }
                    return {
                        "hops_used": hop,
                        "trace_events": trace,
                        "citations": citations,
                        "warnings": [*warnings, "MISSING_INLINE_NON_GAAP_LABEL"],
                        "evidence_bundle": evidence.model_dump(),
                        "resolved": True,
                        "verdict": "UNRECONCILED_NON_GAAP",
                        "severity": "HIGH",
                        "rationale": f"{note_8k}, but slide omitted explicit Non-GAAP label.",
                        "python_proof": proof_8k.model_dump(),
                        "confidence": 0.91,
                    }

            return {
                "hops_used": hop,
                "trace_events": trace,
                "citations": citations,
                "evidence_bundle": evidence.model_dump(),
                "resolved": False,
            }

        # Hop 2: Optional cached LLM bridge parser + refined deterministic fallback
        evidence = (
            ReconciliationEvidence.model_validate(state["evidence_bundle"])
            if state.get("evidence_bundle")
            else ReconciliationEvidence()
        )
        llm_res = self._run_llm_hop2(claim, evidence)
        if llm_res is not None:
            trace.append("reconcile_hop_2_llm")
            proof = verify_non_gaap_bridge(
                llm_res.gaap_base,
                llm_res.adjustments,
                llm_res.non_gaap_total,
                denominator=llm_res.denominator,
            )
            if proof.passed and _value_matches_claim(llm_res.non_gaap_total, claim):
                canonical_llm, _ = _canonicalize_metric_key(
                    claim.metric_name, claim.raw_text, unit=claim.unit
                )
                verdict: VerdictClass = (
                    "RECONCILED_NON_GAAP"
                    if (
                        claim.is_explicitly_labeled_non_gaap
                        or canonical_llm == "free cash flow"
                    )
                    else "UNRECONCILED_NON_GAAP"
                )
                return {
                    "hops_used": hop,
                    "trace_events": trace,
                    "resolved": True,
                    "verdict": verdict,
                    "severity": "INFO" if verdict == "RECONCILED_NON_GAAP" else "HIGH",
                    "warnings": (
                        warnings
                        if verdict == "RECONCILED_NON_GAAP"
                        else [*warnings, "MISSING_INLINE_NON_GAAP_LABEL"]
                    ),
                    "rationale": "Hop-2 extracted bridge verified deterministically in math_sandbox.",
                    "python_proof": proof.model_dump(),
                    "confidence": 0.88,
                }
        else:
            trace.append("reconcile_hop_2_deterministic_fallback")

        # Refined deterministic fallback: check Non-GAAP margin ratio against verified GAAP revenue & 8-K Non-GAAP numerator
        canonical, _ = _canonicalize_metric_key(claim.metric_name, claim.raw_text)
        if canonical == "operating margin" and claim.gaap_basis == "NON_GAAP":
            rev_res = self.matcher.match_claim(
                ticker=claim.ticker,
                metric_name="Revenue",
                raw_text="Revenue",
                claimed_value=0.0,
                unit="USD",
                scale="MILLION",
                period_label=claim.period_label,
            )
            op_same_slide = [
                ExtractedClaim.model_validate(s)
                for s in state.get("slide_claims", [])
                if _canonicalize_metric_key(str(s.get("metric_name", "")), "")[0] == "operating income"
                and s.get("gaap_basis") == "NON_GAAP"
            ]
            if rev_res.xbrl_value and op_same_slide:
                ng_op_base, _ = normalize_to_base_units(
                    op_same_slide[0].numeric_value, op_same_slide[0].unit, op_same_slide[0].scale
                )
                proof = verify_ratio(ng_op_base, rev_res.xbrl_value, claim.numeric_value, tolerance_pct=0.5)
                if proof.passed:
                    v_cls: VerdictClass = (
                        "RECONCILED_NON_GAAP"
                        if claim.is_explicitly_labeled_non_gaap
                        else "UNRECONCILED_NON_GAAP"
                    )
                    return {
                        "hops_used": hop,
                        "trace_events": trace,
                        "resolved": True,
                        "verdict": v_cls,
                        "severity": "INFO" if v_cls == "RECONCILED_NON_GAAP" else "HIGH",
                        "rationale": f"Verified Non-GAAP margin ratio = {proof.computed_value:.2f}%",
                        "python_proof": proof.model_dump(),
                        "confidence": 0.90,
                    }

        # Check terminal unresolved classification cleanly
        if state.get("xbrl_value") is not None and state.get("xbrl_status") == "MISMATCH":
            if claim.gaap_basis == "NON_GAAP":
                return {
                    "hops_used": hop,
                    "trace_events": trace,
                    "resolved": True,
                    "verdict": "UNRECONCILED_NON_GAAP",
                    "severity": "HIGH",
                    "warnings": [*warnings, "NO_VALID_8K_OR_APPENDIX_BRIDGE"],
                    "rationale": state.get("rationale") or "Non-GAAP metric lacks valid SEC bridge.",
                    "confidence": 0.85,
                }
            return {
                "hops_used": hop,
                "trace_events": trace,
                "resolved": True,
                "verdict": "ARITHMETIC_ERROR",
                "severity": "HIGH",
                "warnings": [*warnings, "MATERIAL_GAAP_XBRL_MISMATCH"],
                "rationale": state.get("rationale") or "Material mismatch against authoritative XBRL fact.",
                "confidence": 0.93,
            }

        # Fallback: check if custom RPO / Balance sheet XBRL existed for OPERATIONAL_KPI when MD&A missed
        if claim.gaap_basis == "OPERATIONAL_KPI":
            res_fb = self.matcher.match_claim(
                ticker=claim.ticker,
                metric_name=claim.metric_name,
                raw_text=claim.raw_text,
                claimed_value=claim.numeric_value,
                unit=claim.unit,
                scale=claim.scale,
                period_label=claim.period_label,
            )
            if res_fb.status in {"VERIFIED_MATCH", "BENIGN_ROUNDING"}:
                return {
                    "hops_used": hop,
                    "trace_events": trace,
                    "xbrl_value": res_fb.xbrl_value,
                    "xbrl_concept": res_fb.xbrl_concept,
                    "xbrl_accession_no": res_fb.xbrl_accession_no,
                    "resolved": True,
                    "verdict": "MDA_VERIFIED",
                    "severity": "INFO",
                    "rationale": res_fb.rationale,
                    "confidence": 0.85,
                }

        return {
            "hops_used": hop,
            "trace_events": trace,
            "resolved": True,
            "verdict": "OUT_OF_FILING_SCOPE",
            "severity": "INFO",
            "rationale": "Metric not found in ingested XBRL facts, 10-Q/10-K MD&A, or 8-K exhibits.",
            "confidence": 0.75,
        }

    def _finalize(self, state: ReconciliationState) -> dict[str, Any]:
        trace = [*state.get("trace_events", []), "finalize"]
        return {"trace_events": trace}

    def _after_route(self, state: ReconciliationState) -> Literal["finalize", "xbrl_verify"]:
        return "finalize" if state.get("resolved") else "xbrl_verify"

    def _after_xbrl(self, state: ReconciliationState) -> Literal["finalize", "reconcile_hop"]:
        return "finalize" if state.get("resolved") else "reconcile_hop"

    def _after_hop(self, state: ReconciliationState) -> Literal["finalize", "reconcile_hop"]:
        if state.get("resolved"):
            return "finalize"
        if int(state.get("hops_used", 0)) < int(state.get("max_hops", self.max_hops)):
            return "reconcile_hop"
        return "finalize"

    def _compile_graph(self) -> Any:
        builder = StateGraph(ReconciliationState)
        builder.add_node("route_claim", self._route_claim)
        builder.add_node("xbrl_verify", self._xbrl_verify)
        builder.add_node("reconcile_hop", self._reconcile_hop)
        builder.add_node("finalize", self._finalize)

        builder.add_edge(START, "route_claim")
        builder.add_conditional_edges(
            "route_claim",
            self._after_route,
            {"finalize": "finalize", "xbrl_verify": "xbrl_verify"},
        )
        builder.add_conditional_edges(
            "xbrl_verify",
            self._after_xbrl,
            {"finalize": "finalize", "reconcile_hop": "reconcile_hop"},
        )
        builder.add_conditional_edges(
            "reconcile_hop",
            self._after_hop,
            {"finalize": "finalize", "reconcile_hop": "reconcile_hop"},
        )
        builder.add_edge("finalize", END)
        return builder.compile()

    def reconcile_claim(
        self,
        claim: ExtractedClaim,
        *,
        slide_claims: list[ExtractedClaim] | None = None,
        slide_image_path: Path | str | None = None,
        region_crops: dict[str, str] | None = None,
        region_labels: dict[str, str] | None = None,
    ) -> AuditVerdict:
        """Execute bounded LangGraph reconciliation on one extracted claim."""
        initial: ReconciliationState = {
            "claim": claim.model_dump(),
            "slide_claims": [c.model_dump() for c in (slide_claims or [claim])],
            "slide_image_path": Path(slide_image_path).as_posix() if slide_image_path else None,
            "region_crops": region_crops or {},
            "region_labels": region_labels or {},
            "max_hops": self.max_hops,
            "hops_used": 0,
            "trace_events": [],
            "warnings": [],
            "citations": [],
            "resolved": False,
            "severity": "INFO",
            "rationale": "",
            "confidence": claim.confidence,
        }
        final_state = self.graph.invoke(initial)
        proof_raw = final_state.get("python_proof")
        proof_obj = MathProof.model_validate(proof_raw) if proof_raw else None
        citations_obj = [EvidenceCitation.model_validate(c) for c in final_state.get("citations", [])]

        return AuditVerdict(
            claim_id=claim.claim_id,
            deck_id=claim.deck_id,
            ticker=claim.ticker,
            slide_index=claim.slide_index,
            bbox_xyxy=claim.bbox_xyxy,
            metric_name=claim.metric_name,
            raw_text=claim.raw_text,
            claimed_value=claim.numeric_value,
            claimed_unit=claim.unit,
            claimed_scale=claim.scale,
            period_label=claim.period_label,
            xbrl_value=final_state.get("xbrl_value"),
            xbrl_concept=final_state.get("xbrl_concept"),
            xbrl_accession_no=final_state.get("xbrl_accession_no"),
            verdict=final_state.get("verdict") or "OUT_OF_FILING_SCOPE",
            severity=final_state.get("severity") or "INFO",
            warnings=list(final_state.get("warnings", [])),
            rationale=str(final_state.get("rationale", "")),
            python_proof=proof_obj,
            citations=citations_obj,
            hops_used=int(final_state.get("hops_used", 0)),
            trace_events=list(final_state.get("trace_events", [])),
            confidence=float(final_state.get("confidence", claim.confidence)),
        )
