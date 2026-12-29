"""Offline unit tests for evaluation schemas, scorer metrics, and perturbations."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from filingdiff.evals.perturb import (
    apply_digit_mutation,
    apply_strip_non_gaap_label,
    generate_truncated_chart_pair,
)
from filingdiff.evals.schemas import GoldenClaim, PredictedClaim
from filingdiff.evals.scorer import (
    bbox_iou,
    load_golden_jsonl,
    save_golden_jsonl,
    score_predictions,
    values_match,
)


def _sample_claim(
    *,
    claim_id: str,
    slide_index: int = 1,
    bbox_xyxy: list[float] | None = None,
    expected_metric: str = "Revenue",
    expected_value: float | None = 100.0,
    expected_verdict: str = "VERIFIED_MATCH",
    gaap_basis: str = "GAAP",
) -> GoldenClaim:
    return GoldenClaim(
        claim_id=claim_id,
        deck_id="TEST_DECK",
        ticker="TEST",
        slide_index=slide_index,
        bbox_xyxy=bbox_xyxy,
        claim_text=f"{expected_metric}: {expected_value}",
        expected_metric=expected_metric,
        expected_value=expected_value,
        expected_unit="USD_MILLIONS",
        period_end="2026-09-30",
        gaap_basis=gaap_basis,  # type: ignore[arg-type]
        expected_verdict=expected_verdict,  # type: ignore[arg-type]
        source_kind="REAL",
    )


def test_bbox_iou_edge_cases() -> None:
    """bbox_iou returns 1.0 for identical boxes, 0.0 for disjoint, exact partial overlap."""
    box = [0.1, 0.2, 0.5, 0.6]
    assert bbox_iou(box, box) == pytest.approx(1.0)
    assert bbox_iou([0.0, 0.0, 0.2, 0.2], [0.3, 0.3, 0.6, 0.6]) == pytest.approx(0.0)
    assert bbox_iou([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]) == pytest.approx(0.0)

    # Partial overlap: [0, 0, 0.5, 0.5] and [0.25, 0, 0.75, 0.5] -> inter=0.125, union=0.375
    assert bbox_iou([0.0, 0.0, 0.5, 0.5], [0.25, 0.0, 0.75, 0.5]) == pytest.approx(1.0 / 3.0)


def test_numeric_exact_match_tolerance() -> None:
    """Numeric tolerance allows ±0.1% relative or ±0.01 absolute for small values."""
    assert values_match(1000.0, 1000.9)
    assert not values_match(1000.0, 1001.5)

    # Small EPS / percentage values governed by ±0.01 absolute tolerance.
    assert values_match(2.70, 2.71)
    assert not values_match(2.70, 2.72)

    assert values_match(None, None)
    assert not values_match(10.0, None)
    assert not values_match(None, 10.0)


def test_scorer_metrics_and_false_positive_rate() -> None:
    """Scorer computes extraction F1, accuracy, discrepancy P/R, benign FPR, and IoU."""
    golden = [
        _sample_claim(
            claim_id="g1",
            slide_index=1,
            bbox_xyxy=[0.0, 0.0, 0.5, 0.5],
            expected_value=100.0,
            expected_verdict="VERIFIED_MATCH",
        ),
        _sample_claim(
            claim_id="g2",
            slide_index=2,
            bbox_xyxy=[0.1, 0.1, 0.3, 0.3],
            expected_value=50.0,
            expected_verdict="BENIGN_ROUNDING",
        ),
        _sample_claim(
            claim_id="g3",
            slide_index=3,
            bbox_xyxy=[0.2, 0.2, 0.6, 0.6],
            expected_value=22.4,
            expected_verdict="ARITHMETIC_ERROR",
        ),
        _sample_claim(
            claim_id="g4",
            slide_index=4,
            bbox_xyxy=[0.0, 0.0, 0.4, 0.4],
            expected_value=10.0,
            expected_verdict="VISUAL_DISTORTION",
        ),
    ]
    preds = [
        # Exact match on g1
        PredictedClaim(
            claim_id="g1",
            slide_index=1,
            bbox_xyxy=[0.0, 0.0, 0.5, 0.5],
            extracted_value=100.05,
            predicted_verdict="VERIFIED_MATCH",
        ),
        # False-positive discrepancy alarm on benign g2
        PredictedClaim(
            claim_id="g2",
            slide_index=2,
            bbox_xyxy=[0.1, 0.1, 0.3, 0.3],
            extracted_value=50.0,
            predicted_verdict="ARITHMETIC_ERROR",
        ),
        # True positive discrepancy on g3 with partial IoU (0.5)
        PredictedClaim(
            claim_id="g3",
            slide_index=3,
            bbox_xyxy=[0.4, 0.2, 0.6, 0.6],
            extracted_value=22.4,
            predicted_verdict="ARITHMETIC_ERROR",
        ),
        # Spurious extra prediction on slide 5 (unmatched FP)
        PredictedClaim(
            claim_id="extra",
            slide_index=5,
            bbox_xyxy=[0.0, 0.0, 0.1, 0.1],
            extracted_value=999.0,
            predicted_verdict="MDA_VERIFIED",
        ),
    ]

    report = score_predictions(golden, preds)
    assert report.matched_claims == 3
    assert report.claim_extraction_precision == pytest.approx(3 / 4)
    assert report.claim_extraction_recall == pytest.approx(3 / 4)
    assert report.claim_extraction_f1 == pytest.approx(3 / 4)
    assert report.numeric_exact_match == pytest.approx(3 / 4)
    assert report.verdict_accuracy == pytest.approx(2 / 4)

    # Discrepancy: TP=1 (g3), FP=1 (g2), FN=1 (g4) -> P=0.5, R=0.5
    assert report.discrepancy_precision == pytest.approx(0.5)
    assert report.discrepancy_recall == pytest.approx(0.5)
    assert report.discrepancy_f1 == pytest.approx(0.5)

    # Benign/abstain claims: g1 (ok), g2 (false discrepancy) -> FPR = 0.5
    assert report.benign_false_positive_rate == pytest.approx(0.5)

    # IoUs: g1=1.0, g2=1.0, g3=0.5, g4=0.0 (unmatched) -> mean = 2.5 / 4 = 0.625
    assert report.mean_bbox_iou == pytest.approx(0.625)
    assert "## Evaluation Report" in report.to_markdown()
    assert '"claim_extraction_f1": 0.75' in report.to_json()


def test_synthetic_truncated_chart_deterministic_and_distorted(tmp_path: Path) -> None:
    """Seeded truncated chart creates valid PNGs with reproducible distortion > 2.0x."""
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    art_a = generate_truncated_chart_pair(
        output_dir=dir_a,
        chart_id="margin_pair",
        values=(20.1, 22.4),
        truncated_baseline=19.0,
        seed=42,
    )
    art_b = generate_truncated_chart_pair(
        output_dir=dir_b,
        chart_id="margin_pair",
        values=(20.1, 22.4),
        truncated_baseline=19.0,
        seed=42,
    )

    assert art_a.clean_image_path.is_file()
    assert art_a.truncated_image_path.is_file()
    assert art_a.metadata_path.is_file()
    assert art_a.distortion_ratio > 2.0
    assert art_a.clean_claim.expected_verdict == "VERIFIED_MATCH"
    assert art_a.truncated_claim.expected_verdict == "VISUAL_DISTORTION"

    # Verify generated files are valid PNGs and byte-identical across seeded runs.
    with Image.open(art_a.truncated_image_path) as img:
        assert img.size == (960, 540)
    assert art_a.clean_image_path.read_bytes() == art_b.clean_image_path.read_bytes()
    assert art_a.truncated_image_path.read_bytes() == art_b.truncated_image_path.read_bytes()


def test_pdf_perturbations_offline_and_jsonl_roundtrip(tmp_path: Path) -> None:
    """apply_digit_mutation and apply_strip_non_gaap_label work cleanly on a PDF."""
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=720, height=405)
    page.insert_text(pymupdf.Point(72, 120), "Non-GAAP Revenue: $100.0B", fontsize=18)
    doc.save(pdf_path)
    doc.close()

    out_dir = tmp_path / "perturbed"
    png_digit, claim_digit = apply_digit_mutation(
        source_pdf=pdf_path,
        output_dir=out_dir,
        claim_id="p_digit",
        deck_id="SAMPLE",
        ticker="TEST",
        slide_index=1,
        search_text="$100.0B",
        mutated_text="$112.0B",
        expected_metric="Revenue",
        mutated_value=112.0,
        expected_unit="USD_BILLIONS",
        period_end="2026-09-30",
        gaap_basis="GAAP",
        original_value=100.0,
        seed=42,
    )
    png_strip, claim_strip = apply_strip_non_gaap_label(
        source_pdf=pdf_path,
        output_dir=out_dir,
        claim_id="p_strip",
        deck_id="SAMPLE",
        ticker="TEST",
        slide_index=1,
        label_to_strip="Non-GAAP",
        value_search_text="$100.0B",
        expected_metric="Non-GAAP Revenue",
        expected_value=100.0,
        expected_unit="USD_BILLIONS",
        period_end="2026-09-30",
        seed=42,
    )

    assert png_digit.is_file()
    assert png_strip.is_file()
    assert claim_digit.expected_verdict == "ARITHMETIC_ERROR"
    assert claim_strip.expected_verdict == "UNRECONCILED_NON_GAAP"
    assert claim_digit.bbox_xyxy is not None
    assert claim_strip.bbox_xyxy is not None

    jsonl_path = tmp_path / "claims.jsonl"
    save_golden_jsonl([claim_digit, claim_strip], jsonl_path)
    loaded = load_golden_jsonl(jsonl_path)
    assert [c.claim_id for c in loaded] == ["p_digit", "p_strip"]
