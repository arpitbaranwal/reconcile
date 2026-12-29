"""Offline unit tests for Track C math sandbox, XBRL matcher, RRF, and LangGraph engine."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from filingdiff.models import FilingRecord, NarrativeChunk, XBRLFactRecord
from filingdiff.reconcile.graph import ReconciliationEngine
from filingdiff.reconcile.hybrid_retrieval import HybridRetriever, rrf_fuse
from filingdiff.reconcile.math_sandbox import (
    UnsafeExpressionError,
    check_display_rounding,
    evaluate_math_expr,
    verify_free_cash_flow,
    verify_non_gaap_bridge,
    verify_ratio,
    verify_yoy_growth,
)
from filingdiff.reconcile.xbrl_matcher import XBRLMatcher
from filingdiff.sec.store import SecTruthStore
from filingdiff.vision.extraction_schemas import ChartBarItem, ExtractedClaim


def _seed_store(tmp_path: Path) -> SecTruthStore:
    """Create an offline DuckDB + SQLite SecTruthStore covering all reconciliation paths."""
    store = SecTruthStore(tmp_path / "test.duckdb", tmp_path / "test.sqlite")
    f_q3 = FilingRecord(
        ticker="ACME",
        cik="0001234567",
        company_name="Acme Corp",
        form_type="10-Q",
        accession_no="0001234567-26-000030",
        filing_date=date(2026, 11, 10),
        period_of_report=date(2026, 9, 30),
    )
    f_q3_old = FilingRecord(
        ticker="ACME",
        cik="0001234567",
        company_name="Acme Corp",
        form_type="10-Q",
        accession_no="0001234567-25-000030",
        filing_date=date(2025, 11, 10),
        period_of_report=date(2025, 9, 30),
    )
    f_8k = FilingRecord(
        ticker="ACME",
        cik="0001234567",
        company_name="Acme Corp",
        form_type="8-K",
        accession_no="0001234567-26-000029",
        filing_date=date(2026, 11, 5),
        period_of_report=date(2026, 9, 30),
    )

    facts_old = [
        XBRLFactRecord(
            accession_no=f_q3_old.accession_no,
            ticker="ACME",
            form_type="10-Q",
            filing_date=f_q3_old.filing_date,
            concept="us-gaap:Revenues",
            standard_concept="Revenue",
            label="Revenue",
            numeric_value=4_850_000_000.0,
            unit="USD",
            period_type="duration",
            period_start=date(2025, 7, 1),
            period_end=date(2025, 9, 30),
            duration_days=91,
            is_dimensional=False,
        )
    ]
    facts_new = [
        XBRLFactRecord(
            accession_no=f_q3.accession_no,
            ticker="ACME",
            form_type="10-Q",
            filing_date=f_q3.filing_date,
            concept="us-gaap:Revenues",
            standard_concept="Revenue",
            label="Revenue",
            numeric_value=115_844_000_000.0,
            unit="USD",
            period_type="duration",
            period_start=date(2026, 7, 1),
            period_end=date(2026, 9, 30),
            duration_days=91,
            is_dimensional=False,
        ),
        XBRLFactRecord(
            accession_no=f_q3.accession_no,
            ticker="ACME",
            form_type="10-Q",
            filing_date=f_q3.filing_date,
            concept="us-gaap:Revenues",
            standard_concept="Revenue",
            label="Revenue 9M YTD",
            numeric_value=293_681_000_000.0,
            unit="USD",
            period_type="duration",
            period_start=date(2026, 1, 1),
            period_end=date(2026, 9, 30),
            duration_days=272,
            is_dimensional=False,
        ),
        # Superseded prior-year comparative revenue restated in latest Q3 filing (4.85B -> 4.61B)
        XBRLFactRecord(
            accession_no=f_q3.accession_no,
            ticker="ACME",
            form_type="10-Q",
            filing_date=f_q3.filing_date,
            concept="us-gaap:Revenues",
            standard_concept="Revenue",
            label="Revenue",
            numeric_value=4_610_000_000.0,
            unit="USD",
            period_type="duration",
            period_start=date(2025, 7, 1),
            period_end=date(2025, 9, 30),
            duration_days=91,
            is_dimensional=False,
        ),
        XBRLFactRecord(
            accession_no=f_q3.accession_no,
            ticker="ACME",
            form_type="10-Q",
            filing_date=f_q3.filing_date,
            concept="us-gaap:OperatingIncomeLoss",
            standard_concept="Operating Income",
            label="Operating income",
            numeric_value=2_657_000_000.0,
            unit="USD",
            period_type="duration",
            period_start=date(2026, 7, 1),
            period_end=date(2026, 9, 30),
            duration_days=91,
            is_dimensional=False,
        ),
    ]
    mda_txt = "Monthly active users (MAU) reached 3.64 billion in September 2026."
    mda_chunks = [
        NarrativeChunk(
            chunk_id=NarrativeChunk.make_chunk_id(f_q3.accession_no, "MDA", 0, mda_txt),
            accession_no=f_q3.accession_no,
            ticker="ACME",
            form_type="10-Q",
            filing_date=f_q3.filing_date,
            section="MDA",
            chunk_index=0,
            text=mda_txt,
        )
    ]
    ex99_txt = (
        "GAAP Results Reconciled to Non-GAAP Results\n"
        "GAAP income from operations $ 2,657\n"
        "Amortization of intangibles (1) 462\n"
        "Stock-based compensation 993\n"
        "Restructuring costs 117\n"
        "Non-GAAP income from operations $ 4,229\n"
    )
    ex99_chunks = [
        NarrativeChunk(
            chunk_id=NarrativeChunk.make_chunk_id(f_8k.accession_no, "8K_EX99_1", 0, ex99_txt),
            accession_no=f_8k.accession_no,
            ticker="ACME",
            form_type="8-K",
            filing_date=f_8k.filing_date,
            section="8K_EX99_1",
            chunk_index=0,
            text=ex99_txt,
        )
    ]

    store.upsert_filing(f_q3_old, facts_old, [])
    store.upsert_filing(f_q3, facts_new, mda_chunks)
    store.upsert_filing(f_8k, [], ex99_chunks)
    return store


def test_math_sandbox_safe_calculations_and_injection_rejection() -> None:
    """Evaluates financial formulas safely and rejects unsafe AST expressions."""
    assert verify_ratio(86_676.0, 115_844.0, 74.8).passed is True
    assert verify_yoy_growth(115.8, 57.0, 103.2).passed is True
    assert verify_free_cash_flow(1634.0, 168.0, 1466.0).passed is True
    assert (
        verify_non_gaap_bridge(
            2657.0,
            {"amortization": 462.0, "sbc": 993.0, "restructuring": 117.0},
            4229.0,
        ).passed
        is True
    )

    for bad_expr in (
        "__import__('os').system('echo hi')",
        "(1).__class__.__mro__",
        "vars['x']",
        "[x for x in [1, 2]]",
        "eval('1+1')",
    ):
        with pytest.raises(UnsafeExpressionError):
            evaluate_math_expr(bad_expr, {"x": 1.0})


def test_display_rounding_match_vs_benign_vs_mismatch() -> None:
    """Distinguishes exact match, half-ULP benign rounding, and material discrepancy."""
    cls_exact, _ = check_display_rounding(64_601e6, 64_601e6, "$64,601", "MILLION")
    assert cls_exact == "VERIFIED_MATCH"

    cls_round, proof_round = check_display_rounding(115.8e9, 115_844e6, "Revenue $115.8B", "BILLION")
    assert cls_round == "BENIGN_ROUNDING"
    assert proof_round.passed is True

    cls_err, proof_err = check_display_rounding(128.8e9, 115_844e6, "Revenue $128.8B", "BILLION")
    assert cls_err == "MISMATCH"
    assert proof_err.passed is False


def test_rrf_fuse_combines_bm25_and_visual_rankings() -> None:
    """Merges multiple slide rankings deterministically via RRF (k=60)."""
    fused = rrf_fuse(
        [
            [(9, 23.0), (5, 10.0), (22, 8.0)],
            [(5, 26.6), (9, 23.8)],
        ],
        k=60,
    )
    top_ids = [item_id for item_id, _ in fused]
    assert set(top_ids[:2]) == {5, 9}
    assert fused[0][1] > fused[2][1]


def _make_claim(
    cid: str,
    *,
    metric: str,
    raw: str,
    val: float,
    unit: str = "USD",
    scale: str = "MILLION",
    period: str | None = "Q3 2026",
    basis: str = "GAAP",
    explicit_ng: bool = False,
    chart_series: list[ChartBarItem] | None = None,
) -> ExtractedClaim:
    return ExtractedClaim(
        claim_id=cid,
        deck_id="ACME_Q3_2026",
        ticker="ACME",
        slide_index=4,
        source_region_id="r1",
        bbox_xyxy=[0.1, 0.2, 0.3, 0.3],
        raw_text=raw,
        metric_name=metric,
        numeric_value=val,
        unit=unit,  # type: ignore[arg-type]
        scale=scale,  # type: ignore[arg-type]
        period_label=period,
        gaap_basis=basis,  # type: ignore[arg-type]
        is_explicitly_labeled_non_gaap=explicit_ng,
        chart_series=chart_series or [],
        confidence=0.95,
    )


def test_langgraph_reconciler_covers_all_eleven_verdicts_within_max_hops(tmp_path: Path) -> None:
    """Verifies every VerdictClass end-to-end offline and enforces hops_used <= 2."""
    with _seed_store(tmp_path) as store:
        matcher = XBRLMatcher(store)
        retriever = HybridRetriever(
            store,
            slides_dir=tmp_path / "slides",
            extractions_dir=tmp_path / "extractions",
            enable_visual=False,
        )
        engine = ReconciliationEngine(
            matcher=matcher,
            retriever=retriever,
            max_hops=2,
            enable_llm_hop2=False,
            reconcile_cache_dir=tmp_path / "reconcile_cache",
        )

        # Truncated dark-mode bar chart PNG fixture for VISUAL_DISTORTION path
        chart_png = tmp_path / "trunc_chart.png"
        im = Image.new("RGB", (600, 400), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        dr.line([(60, 350), (540, 350)], fill=(0, 0, 0), width=2)
        dr.rectangle([140, 350 - 80, 220, 350], fill=(30, 80, 200))
        dr.rectangle([340, 350 - 260, 420, 350], fill=(30, 80, 200))
        im.save(chart_png)

        cases = [
            ("VERIFIED_MATCH", _make_claim("c1", metric="Operating Income", raw="$2,657M", val=2657.0)),
            ("BENIGN_ROUNDING", _make_claim("c2", metric="Revenue", raw="$115.8B", val=115.8, scale="BILLION")),
            (
                "FORWARD_GUIDANCE_UNVERIFIABLE",
                _make_claim("c3", metric="Revenue", raw="Q4 2026 Outlook $130B", val=130.0, scale="BILLION", period="Q4 2026 Outlook", basis="GUIDANCE"),
            ),
            (
                "RECONCILED_NON_GAAP",
                _make_claim("c4", metric="Non-GAAP Operating Income", raw="Non-GAAP OpInc $4,229M", val=4229.0, basis="NON_GAAP", explicit_ng=True),
            ),
            (
                "UNRECONCILED_NON_GAAP",
                _make_claim("c5", metric="Operating Income", raw="Operating Income $4,229M", val=4229.0, basis="GAAP", explicit_ng=False),
            ),
            (
                "PERIOD_OR_BASIS_MISMATCH",
                _make_claim("c6", metric="Revenue", raw="Q3 2026 Revenue $293.681B", val=293.681, scale="BILLION", period="Q3 2026"),
            ),
            (
                "RESTATED_HISTORICAL",
                _make_claim("c7", metric="Revenue", raw="Q3 2025 Revenue $4.85B", val=4.85, scale="BILLION", period="Q3 2025"),
            ),
            (
                "MDA_VERIFIED",
                _make_claim("c8", metric="Monthly Active Users (MAU)", raw="MAU 3.64B", val=3.64, unit="COUNT", scale="BILLION", basis="OPERATIONAL_KPI"),
            ),
            (
                "ARITHMETIC_ERROR",
                _make_claim("c9", metric="Revenue", raw="Revenue $128.8B", val=128.8, scale="BILLION"),
            ),
            (
                "VISUAL_DISTORTION",
                _make_claim(
                    "c10",
                    metric="Operating Margin",
                    raw="Operating Margin 22.4%",
                    val=22.4,
                    unit="PERCENT",
                    scale="PERCENT",
                    chart_series=[
                        ChartBarItem(label="Q3 2025", value=20.1, unit="PERCENT"),
                        ChartBarItem(label="Q3 2026", value=22.4, unit="PERCENT"),
                    ],
                ),
            ),
            (
                "OUT_OF_FILING_SCOPE",
                _make_claim("c11", metric="Employee Headcount", raw="92,400 employees", val=92400.0, unit="COUNT", scale="ONE", basis="UNSPECIFIED"),
            ),
        ]

        for expected_verdict, claim in cases:
            verdict = engine.reconcile_claim(
                claim,
                slide_image_path=chart_png if expected_verdict == "VISUAL_DISTORTION" else None,
            )
            assert verdict.verdict == expected_verdict, f"{claim.claim_id}: got {verdict.verdict} ({verdict.rationale})"
            assert verdict.hops_used <= 2
            assert len(verdict.trace_events) >= 2


def test_disaggregated_revenue_does_not_match_consolidated_total(tmp_path: Path) -> None:
    """Disaggregated segment/product revenues must never match undimensioned total revenue."""
    with _seed_store(tmp_path) as store:
        matcher = XBRLMatcher(store)
        retriever = HybridRetriever(
            store,
            slides_dir=tmp_path / "slides",
            extractions_dir=tmp_path / "extractions",
            enable_visual=False,
        )
        engine = ReconciliationEngine(
            matcher=matcher,
            retriever=retriever,
            max_hops=2,
            enable_llm_hop2=False,
            reconcile_cache_dir=tmp_path / "reconcile_cache",
        )

        # ACME consolidated Q3 revenue is ~$115.84B; disaggregated sub-segment revenues
        # without a dimensional XBRL match must abstain instead of flagging ARITHMETIC_ERROR.
        sub_claims = [
            _make_claim(
                "c_apps",
                metric="Apps Revenue",
                raw="Apps Revenue $7.4B",
                val=7.4,
                scale="BILLION",
                basis="GAAP",
            ),
            _make_claim(
                "c_platform",
                metric="Data 360, Platform, and Other",
                raw="Data 360, Platform, and Other $3.7B",
                val=3.7,
                scale="BILLION",
                basis="GAAP",
            ),
        ]
        for claim in sub_claims:
            verdict = engine.reconcile_claim(claim)
            assert verdict.verdict != "ARITHMETIC_ERROR"
            assert verdict.verdict == "OUT_OF_FILING_SCOPE"
            assert verdict.xbrl_value is None

        # Coarse 1-decimal billion rounding on cash flows ($1.5B vs $1.466B = 2.3% rel)
        # should verify as BENIGN_ROUNDING, not ARITHMETIC_ERROR.
        rounding_verdict, rounding_proof = check_display_rounding(
            1_500_000_000.0,
            1_466_000_000.0,
            "$1.5B",
            "BILLION",
        )
        assert rounding_verdict == "BENIGN_ROUNDING"
        assert rounding_proof.passed is True
        assert rounding_proof.residual == 34_000_000.0


def test_percent_claim_and_subsidiary_revenue_guards(tmp_path: Path) -> None:
    """PERCENT claims must not compare against raw USD facts; acquired entities must abstain."""
    with _seed_store(tmp_path) as store:
        matcher = XBRLMatcher(store)
        retriever = HybridRetriever(
            store,
            slides_dir=tmp_path / "slides",
            extractions_dir=tmp_path / "extractions",
            enable_visual=False,
        )
        engine = ReconciliationEngine(
            matcher=matcher,
            retriever=retriever,
            max_hops=2,
            enable_llm_hop2=False,
            reconcile_cache_dir=tmp_path / "reconcile_cache",
        )

        # (1) Subsidiary / acquired-entity revenue must never compare to consolidated revenue.
        sub_claim = _make_claim(
            "c_informatica",
            metric="Revenue",
            raw="Informatica Total Revenue Q3'27 $470M",
            val=470.0,
            scale="MILLION",
            basis="GAAP",
        )
        sub_verdict = engine.reconcile_claim(sub_claim)
        assert sub_verdict.verdict == "OUT_OF_FILING_SCOPE"
        assert sub_verdict.xbrl_value is None

        # (2) PERCENT claim must never trigger ARITHMETIC_ERROR against a raw USD fact.
        pct_claim = _make_claim(
            "c_cogs_pct",
            metric="Cost of Revenue",
            raw="Cost of Revenue Q3 2026 21%",
            val=21.0,
            unit="PERCENT",
            scale="PERCENT",
            basis="GAAP",
        )
        pct_verdict = engine.reconcile_claim(pct_claim)
        assert pct_verdict.verdict != "ARITHMETIC_ERROR"
