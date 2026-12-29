"""Offline unit tests for controlled baselines, caching, and ablation report serialization."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image

from filingdiff.deck.render import DeckManifest, SlideManifestEntry
from filingdiff.evals.baselines import (
    BaselineCache,
    FullSlideVLMBaseline,
    NaiveTextRAGBaseline,
)
from filingdiff.evals.schemas import GoldenClaim, PredictedClaim
from filingdiff.evals.scorer import evaluate_golden_predictions_by_deck
from filingdiff.models import FilingRecord, NarrativeChunk
from filingdiff.reconcile.schemas import AuditVerdict
from filingdiff.sec.store import SecTruthStore
from filingdiff.vision.extraction_schemas import SlideExtractionResult
from filingdiff.vision.vlm_extractor import RateLimiter, VLMProviderConfig

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_ablation import render_benchmarks_md, run_ablation_pipeline


class _FakeCompletions:
    def __init__(self, payloads: list[str]) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        idx = min(len(self.calls) - 1, len(self._payloads) - 1)
        content = self._payloads[idx]
        msg = SimpleNamespace(content=content, refusal=None)
        choice = SimpleNamespace(message=msg, finish_reason="stop")
        usage = SimpleNamespace(prompt_tokens=110, completion_tokens=35)
        return SimpleNamespace(choices=[choice], usage=usage)


class _FakeOpenAI:
    def __init__(self, payloads: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(payloads))


def _make_store(tmp_path: Path) -> SecTruthStore:
    store = SecTruthStore(tmp_path / "test.duckdb", tmp_path / "test.sqlite")
    filing = FilingRecord(
        ticker="CRM",
        cik="0001108524",
        company_name="Salesforce, Inc.",
        form_type="10-Q",
        accession_no="0001108524-26-000260",
        filing_date=date(2026, 12, 2),
        period_of_report=date(2026, 10, 31),
    )
    chunk = NarrativeChunk(
        chunk_id="chunk_crm_rev_01",
        accession_no="0001108524-26-000260",
        ticker="CRM",
        form_type="10-Q",
        filing_date=date(2026, 12, 2),
        section="MDA",
        chunk_index=0,
        text="Total revenue for the three months ended October 31, 2026 was $11,630 million.",
    )
    store.upsert_filing(filing, [], [chunk])
    return store


def _make_config(model: str = "gemini-3.5-flash-lite") -> VLMProviderConfig:
    return VLMProviderConfig(
        provider="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key="dummy-key",
        model=model,
        rpm_limit=60,
        supports_penalties=False,
        supports_json_object_mode=True,
    )


def test_baseline_a_skips_empty_text_without_api_call(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    fake_client = _FakeOpenAI(
        ['{"claims": [{"metric_name": "Revenue", "extracted_value": 11.6, "predicted_verdict": "BENIGN_ROUNDING", "confidence": 0.9, "rationale": "ok"}]}']
    )
    try:
        runner = NaiveTextRAGBaseline(
            store,
            _make_config(),
            cache=BaselineCache(tmp_path / "ablation_cache"),
            rate_limiter=RateLimiter(60, sleeper=lambda _: None),
            client=fake_client,
            sleeper=lambda _: None,
        )
        res = runner.evaluate_slide(
            deck_id="SYNTH_CRM_MARGIN_pert_chart_op_margin_clean",
            ticker="CRM",
            slide_index=1,
            slide_text="   \n  ",
        )
        assert res.skipped_empty_text is True
        assert res.claims == []
        assert len(fake_client.chat.completions.calls) == 0
    finally:
        store.close()


def test_baseline_cache_hits_and_invalidates_on_model_or_prompt_change(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    slide_png = tmp_path / "slide.png"
    Image.new("RGB", (240, 135), color=(255, 255, 255)).save(slide_png)

    payload = json.dumps(
        {
            "claims": [
                {
                    "metric_name": "Revenue",
                    "extracted_value": 11630.0,
                    "period_label": "Q3 FY27",
                    "predicted_verdict": "VERIFIED_MATCH",
                    "confidence": 0.95,
                    "rationale": "Matches 10-Q revenue",
                }
            ]
        }
    )
    fake_a = _FakeOpenAI([payload])
    fake_b = _FakeOpenAI([payload])
    cache = BaselineCache(tmp_path / "ablation_cache")
    limiter = RateLimiter(60, sleeper=lambda _: None)

    try:
        run_a1 = NaiveTextRAGBaseline(
            store,
            _make_config("model-v1"),
            cache=cache,
            rate_limiter=limiter,
            client=fake_a,
            prompt_version="baseline_v1",
            sleeper=lambda _: None,
        )
        first_a = run_a1.evaluate_slide(
            deck_id="CRM_Q3_FY27",
            ticker="CRM",
            slide_index=9,
            slide_text="Q3 FY27 Revenue $11,630M",
        )
        assert first_a.cached is False
        assert len(fake_a.chat.completions.calls) == 1

        # Exact same parameters hit disk cache -> 0 new API calls
        second_a = run_a1.evaluate_slide(
            deck_id="CRM_Q3_FY27",
            ticker="CRM",
            slide_index=9,
            slide_text="Q3 FY27 Revenue $11,630M",
        )
        assert second_a.cached is True
        assert len(fake_a.chat.completions.calls) == 1

        # Changing model_id invalidates Baseline A cache
        run_a_other_model = NaiveTextRAGBaseline(
            store,
            _make_config("model-v2"),
            cache=cache,
            rate_limiter=limiter,
            client=fake_a,
            prompt_version="baseline_v1",
            sleeper=lambda _: None,
        )
        third_a = run_a_other_model.evaluate_slide(
            deck_id="CRM_Q3_FY27",
            ticker="CRM",
            slide_index=9,
            slide_text="Q3 FY27 Revenue $11,630M",
        )
        assert third_a.cached is False
        assert len(fake_a.chat.completions.calls) == 2

        # Changing prompt_version invalidates Baseline B cache
        run_b1 = FullSlideVLMBaseline(
            store,
            _make_config("model-v1"),
            cache=cache,
            rate_limiter=limiter,
            client=fake_b,
            prompt_version="baseline_v1",
            sleeper=lambda _: None,
        )
        first_b = run_b1.evaluate_slide(
            deck_id="CRM_Q3_FY27",
            ticker="CRM",
            slide_index=9,
            slide_image_path=slide_png,
        )
        assert first_b.cached is False
        second_b = run_b1.evaluate_slide(
            deck_id="CRM_Q3_FY27",
            ticker="CRM",
            slide_index=9,
            slide_image_path=slide_png,
        )
        assert second_b.cached is True
        assert len(fake_b.chat.completions.calls) == 1

        run_b_other_prompt = FullSlideVLMBaseline(
            store,
            _make_config("model-v1"),
            cache=cache,
            rate_limiter=limiter,
            client=fake_b,
            prompt_version="baseline_v2",
            sleeper=lambda _: None,
        )
        third_b = run_b_other_prompt.evaluate_slide(
            deck_id="CRM_Q3_FY27",
            ticker="CRM",
            slide_index=9,
            slide_image_path=slide_png,
        )
        assert third_b.cached is False
        assert len(fake_b.chat.completions.calls) == 2

        # Changing image pixels invalidates Baseline B fast-ref cache cleanly
        Image.new("RGB", (240, 135), color=(10, 20, 30)).save(slide_png)
        fourth_b = run_b1.evaluate_slide(
            deck_id="CRM_Q3_FY27",
            ticker="CRM",
            slide_index=9,
            slide_image_path=slide_png,
        )
        assert fourth_b.cached is False
        assert len(fake_b.chat.completions.calls) == 3
    finally:
        store.close()


def test_ablation_report_serializer_outputs_valid_json_and_markdown(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    slides_dir = tmp_path / "slides"
    deck_dir = slides_dir / "CRM_Q3_FY27"
    deck_dir.mkdir(parents=True)
    Image.new("RGB", (320, 180), color=(255, 255, 255)).save(deck_dir / "slide_009.png")

    manifest = DeckManifest(
        deck_id="CRM_Q3_FY27",
        ticker="CRM",
        source_pdf="CRM_Q3_FY27.pdf",
        deck_sha256="abc123",
        dpi=150,
        page_count=1,
        slides=[
            SlideManifestEntry(
                slide_index=9,
                image_filename="slide_009.png",
                width=320,
                height=180,
                text="Q3 FY27 GAAP Revenue $11,630M",
            )
        ],
    )

    perturbed_dir = tmp_path / "eval_perturbed"
    perturbed_dir.mkdir(parents=True)
    Image.new("RGB", (320, 180), color=(255, 255, 255)).save(
        perturbed_dir / "pert_chart_op_margin_clean.png"
    )

    golden_real = [
        GoldenClaim(
            claim_id="crm_real_04",
            deck_id="CRM_Q3_FY27",
            ticker="CRM",
            slide_index=9,
            bbox_xyxy=[0.1, 0.2, 0.3, 0.4],
            claim_text="Q3 FY27 Revenue $11,630M",
            expected_metric="Revenue",
            expected_value=11630.0,
            expected_unit="USD_MILLIONS",
            period_end="2026-10-31",
            gaap_basis="GAAP",
            expected_verdict="VERIFIED_MATCH",
            source_kind="REAL",
        )
    ]
    golden_all = [
        *golden_real,
        GoldenClaim(
            claim_id="pert_chart_op_margin_clean",
            deck_id="SYNTH_CRM_MARGIN_pert_chart_op_margin_clean",
            ticker="CRM",
            slide_index=1,
            bbox_xyxy=[0.1, 0.2, 0.8, 0.8],
            claim_text="GAAP Operating Margin 22.8%",
            expected_metric="GAAP Operating Margin",
            expected_value=22.8,
            expected_unit="%",
            period_end="2026-10-31",
            gaap_basis="GAAP",
            expected_verdict="VERIFIED_MATCH",
            source_kind="SYNTHETIC_PERTURBATION",
            perturbation_type="synthetic_clean_chart",
        ),
    ]

    audits_dir = tmp_path / "audits"
    audits_dir.mkdir(parents=True)
    verdicts = [
        AuditVerdict(
            claim_id="fd_crm_04",
            deck_id="CRM_Q3_FY27",
            ticker="CRM",
            slide_index=9,
            bbox_xyxy=[0.1, 0.2, 0.3, 0.4],
            metric_name="Revenue",
            raw_text="$11,630",
            claimed_value=11630.0,
            claimed_unit="USD",
            claimed_scale="MILLION",
            verdict="VERIFIED_MATCH",
            severity="INFO",
            rationale="Exact match",
        ),
        AuditVerdict(
            claim_id="fd_pert_chart",
            deck_id="SYNTH_CRM_MARGIN_pert_chart_op_margin_clean",
            ticker="CRM",
            slide_index=1,
            bbox_xyxy=[0.1, 0.2, 0.8, 0.8],
            metric_name="GAAP Operating Margin",
            raw_text="22.8%",
            claimed_value=22.8,
            claimed_unit="PERCENT",
            claimed_scale="PERCENT",
            verdict="VERIFIED_MATCH",
            severity="INFO",
            rationale="Zero baseline chart",
        ),
    ]
    (audits_dir / "CRM_Q3_FY27_audit.json").write_text(
        json.dumps({"total_claims": 2, "verdicts": [v.model_dump() for v in verdicts]}),
        encoding="utf-8",
    )

    extractions_dir = tmp_path / "extractions"
    extractions_dir.mkdir(parents=True)
    ext_slides = [
        SlideExtractionResult(
            deck_id="CRM_Q3_FY27",
            slide_index=9,
            model_id="gemini-3.5-flash-lite",
            prompt_version="v2",
            latency_ms=1000.0,
            prompt_tokens=500,
            completion_tokens=100,
        ),
        SlideExtractionResult(
            deck_id="SYNTH_CRM_MARGIN_pert_chart_op_margin_clean",
            slide_index=1,
            model_id="gemini-3.5-flash-lite",
            prompt_version="v2",
            latency_ms=900.0,
            prompt_tokens=400,
            completion_tokens=80,
        ),
    ]
    (extractions_dir / "CRM_Q3_FY27_claims.json").write_text(
        json.dumps(
            {
                "model_id": "gemini-3.5-flash-lite",
                "prompt_version": "v2",
                "slides": [s.model_dump() for s in ext_slides],
            }
        ),
        encoding="utf-8",
    )

    payload = json.dumps(
        {
            "claims": [
                {
                    "metric_name": "Revenue",
                    "extracted_value": 11630.0,
                    "predicted_verdict": "VERIFIED_MATCH",
                    "confidence": 0.9,
                    "rationale": "Exact match",
                },
                {
                    "metric_name": "GAAP Operating Margin",
                    "extracted_value": 22.8,
                    "predicted_verdict": "VERIFIED_MATCH",
                    "confidence": 0.9,
                    "rationale": "Matched",
                },
            ]
        }
    )
    fake_client = _FakeOpenAI([payload, payload, payload, payload])

    try:
        results = run_ablation_pipeline(
            store=store,
            manifests={"CRM_Q3_FY27": manifest},
            golden_real=golden_real,
            golden_all=golden_all,
            slides_dir=slides_dir,
            layout_dir=tmp_path / "layout",
            extractions_dir=extractions_dir,
            audits_dir=audits_dir,
            perturbed_dir=perturbed_dir,
            ablation_cache_dir=tmp_path / "ablation_cache",
            retrieval_dataset=tmp_path / "missing_retrieval.jsonl",
            colqwen_cache_dir=tmp_path / "colqwen_cache",
            provider="gemini",
            model="gemini-3.5-flash-lite",
            rpm_limit=60,
            config=_make_config(),
            client=fake_client,
            sleeper=lambda _: None,
        )
    finally:
        store.close()

    # Valid JSON round-trip and both datasets scored
    serialized = json.loads(json.dumps(results))
    assert set(serialized["real_27"].keys()) == {"baseline_a", "baseline_b", "filingdiff"}
    assert serialized["real_27"]["filingdiff"]["verdict_accuracy"] == 1.0
    assert serialized["combined_42"]["baseline_a"]["matched_claims"] == 1  # skips raster PNG

    md = render_benchmarks_md(serialized)
    assert "Baseline A (Naive Text RAG)" in md
    assert "Baseline B (Full-Slide VLM)" in md
    assert "FilingDiff (Track A+B+C)" in md
    assert "Post-Mortem 5" in md


def test_scorer_numeric_closeness_tiebreaker_is_verdict_blind() -> None:
    golden = [
        GoldenClaim(
            claim_id="nvda_real_04",
            deck_id="NVDA_Q3_FY27",
            ticker="NVDA",
            slide_index=13,
            bbox_xyxy=[0.83, 0.36, 0.88, 0.38],
            claim_text="Q3 GAAP Gross Profit $86,676M",
            expected_metric="Gross Profit",
            expected_value=86676.0,
            expected_unit="USD_MILLIONS",
            gaap_basis="GAAP",
            expected_verdict="VERIFIED_MATCH",
            source_kind="REAL",
        )
    ]
    # Non-GAAP 86724 sits within 0.1% of 86676 on the same table box; exact 86676 must win.
    preds = {
        ("NVDA_Q3_FY27", 13): [
            PredictedClaim(
                claim_id="other_row",
                slide_index=13,
                bbox_xyxy=[0.06, 0.23, 0.90, 0.80],
                extracted_value=86724.0,
                predicted_verdict="OUT_OF_FILING_SCOPE",
                extracted_metric="Gross Profit",
            ),
            PredictedClaim(
                claim_id="exact_row",
                slide_index=13,
                bbox_xyxy=[0.06, 0.23, 0.90, 0.80],
                extracted_value=86676.0,
                predicted_verdict="VERIFIED_MATCH",
                extracted_metric="Gross Profit",
            ),
        ]
    }
    report, matched, mis = evaluate_golden_predictions_by_deck(golden, preds)
    assert len(matched) == 1
    assert matched[0][1].claim_id == "exact_row"
    assert mis == []
    assert report.verdict_accuracy == 1.0
