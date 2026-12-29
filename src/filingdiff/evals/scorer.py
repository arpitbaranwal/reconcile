"""Deterministic evaluation scorer for slide claim extraction and reconciliation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from filingdiff.evals.schemas import (
    BENIGN_OR_ABSTAIN_VERDICTS,
    DISCREPANCY_VERDICTS,
    GoldenClaim,
    PredictedClaim,
)


class ClassMetrics(BaseModel):
    """Precision, recall, F1, and support for a single verdict class."""

    precision: float
    recall: float
    f1: float
    support: int
    predicted_count: int


class EvalReport(BaseModel):
    """Aggregated evaluation report across extraction, numeric accuracy, and verdicts."""

    total_golden: int
    total_predicted: int
    matched_claims: int
    claim_extraction_precision: float
    claim_extraction_recall: float
    claim_extraction_f1: float
    numeric_exact_match: float
    verdict_accuracy: float
    discrepancy_precision: float
    discrepancy_recall: float
    discrepancy_f1: float
    benign_false_positive_rate: float
    mean_bbox_iou: float | None = None
    per_class: dict[str, ClassMetrics]

    def to_json(self, indent: int = 2) -> str:
        """Serialize report to formatted JSON."""
        return json.dumps(self.model_dump(), indent=indent)

    def to_markdown(self) -> str:
        """Render report as a concise Markdown summary table."""
        iou_str = f"{self.mean_bbox_iou:.3f}" if self.mean_bbox_iou is not None else "N/A"
        lines = [
            "## Evaluation Report",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Golden Claims | {self.total_golden} |",
            f"| Predicted Claims | {self.total_predicted} |",
            f"| Matched Claims | {self.matched_claims} |",
            f"| Claim Extraction F1 | {self.claim_extraction_f1:.3f} |",
            f"| Numeric Exact Match | {self.numeric_exact_match:.3f} |",
            f"| Verdict Accuracy | {self.verdict_accuracy:.3f} |",
            f"| Discrepancy Precision | {self.discrepancy_precision:.3f} |",
            f"| Discrepancy Recall | {self.discrepancy_recall:.3f} |",
            f"| Benign False-Positive Rate | {self.benign_false_positive_rate:.3f} |",
            f"| Mean BBox IoU | {iou_str} |",
            "",
            "### Per-Class Metrics",
            "",
            "| Verdict | Support | Pred | Precision | Recall | F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for cls_name in sorted(self.per_class):
            m = self.per_class[cls_name]
            lines.append(
                f"| {cls_name} | {m.support} | {m.predicted_count} | "
                f"{m.precision:.3f} | {m.recall:.3f} | {m.f1:.3f} |"
            )
        return "\n".join(lines)


def bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    if len(box_a) != 4 or len(box_b) != 4:
        raise ValueError("Both bounding boxes must have 4 coordinates")
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def values_match(
    expected: float | None,
    predicted: float | None,
    rel_tol: float = 0.001,
    abs_tol: float = 0.01,
) -> bool:
    """Check numeric equality within ±0.1% relative or ±0.01 absolute tolerance."""
    if expected is None and predicted is None:
        return True
    if expected is None or predicted is None:
        return False
    tol = max(rel_tol * abs(expected), abs_tol) + 1e-9
    return abs(predicted - expected) <= tol


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Compute (precision, recall, f1) safely handling zero denominators."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _match_score(gold: GoldenClaim, pred: PredictedClaim) -> float | None:
    """Compute matching affinity between a golden and predicted claim on the same slide."""
    if gold.claim_id == pred.claim_id and gold.slide_index == pred.slide_index:
        return 100.0
    if gold.slide_index != pred.slide_index:
        return None

    iou = (
        bbox_iou(gold.bbox_xyxy, pred.bbox_xyxy)
        if gold.bbox_xyxy is not None and pred.bbox_xyxy is not None
        else None
    )
    num_ok = values_match(gold.expected_value, pred.extracted_value)
    metric_ok = (
        pred.extracted_metric is not None
        and pred.extracted_metric.strip().lower() == gold.expected_metric.strip().lower()
    )

    if num_ok and (gold.expected_value is not None or metric_ok or (iou is not None and iou >= 0.3)):
        return 10.0 + (iou or 0.0) + (1.0 if metric_ok else 0.0)
    if metric_ok and iou is not None and iou >= 0.3:
        return 5.0 + iou
    if iou is not None and iou >= 0.5:
        return 2.0 + iou
    return None


def _pair_claims(
    golden: Sequence[GoldenClaim],
    predictions: Sequence[PredictedClaim],
) -> tuple[list[tuple[GoldenClaim, PredictedClaim]], list[GoldenClaim], list[PredictedClaim]]:
    """Greedily match predictions to golden claims (by ID first, then slide+value/bbox)."""
    matched_g: set[int] = set()
    matched_p: set[int] = set()
    pairs: list[tuple[GoldenClaim, PredictedClaim]] = []

    gold_by_id = {g.claim_id: idx for idx, g in enumerate(golden)}
    for p_idx, pred in enumerate(predictions):
        g_idx = gold_by_id.get(pred.claim_id)
        if g_idx is not None and g_idx not in matched_g and golden[g_idx].slide_index == pred.slide_index:
            matched_g.add(g_idx)
            matched_p.add(p_idx)
            pairs.append((golden[g_idx], pred))

    candidates: list[tuple[float, int, int]] = []
    for g_idx, gold in enumerate(golden):
        if g_idx in matched_g:
            continue
        for p_idx, pred in enumerate(predictions):
            if p_idx in matched_p:
                continue
            score = _match_score(gold, pred)
            if score is not None:
                candidates.append((score, g_idx, p_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, g_idx, p_idx in candidates:
        if g_idx in matched_g or p_idx in matched_p:
            continue
        matched_g.add(g_idx)
        matched_p.add(p_idx)
        pairs.append((golden[g_idx], predictions[p_idx]))

    unmatched_gold = [g for idx, g in enumerate(golden) if idx not in matched_g]
    unmatched_pred = [p for idx, p in enumerate(predictions) if idx not in matched_p]
    return pairs, unmatched_gold, unmatched_pred


def score_predictions(
    golden: Sequence[GoldenClaim],
    predictions: Sequence[PredictedClaim],
) -> EvalReport:
    """Compute deterministic extraction, numeric, verdict, discrepancy, and IoU metrics."""
    pairs, unmatched_gold, unmatched_pred = _pair_claims(golden, predictions)
    tp_extract = len(pairs)
    fp_extract = len(unmatched_pred)
    fn_extract = len(unmatched_gold)
    ext_p, ext_r, ext_f1 = _prf(tp_extract, fp_extract, fn_extract)

    numeric_targets = [g for g in golden if g.expected_value is not None]
    numeric_hits = sum(
        1
        for g, p in pairs
        if g.expected_value is not None and values_match(g.expected_value, p.extracted_value)
    )
    numeric_exact_match = numeric_hits / len(numeric_targets) if numeric_targets else 1.0

    verdict_hits = sum(1 for g, p in pairs if g.expected_verdict == p.predicted_verdict)
    verdict_accuracy = verdict_hits / len(golden) if golden else 1.0

    classes = sorted(
        {g.expected_verdict for g in golden} | {p.predicted_verdict for p in predictions}
    )
    per_class: dict[str, ClassMetrics] = {}
    for cls_name in classes:
        cls_tp = sum(
            1 for g, p in pairs if g.expected_verdict == cls_name and p.predicted_verdict == cls_name
        )
        cls_fp = sum(
            1 for g, p in pairs if g.expected_verdict != cls_name and p.predicted_verdict == cls_name
        ) + sum(1 for p in unmatched_pred if p.predicted_verdict == cls_name)
        cls_fn = sum(
            1 for g, p in pairs if g.expected_verdict == cls_name and p.predicted_verdict != cls_name
        ) + sum(1 for g in unmatched_gold if g.expected_verdict == cls_name)
        cp, cr, cf1 = _prf(cls_tp, cls_fp, cls_fn)
        per_class[cls_name] = ClassMetrics(
            precision=cp,
            recall=cr,
            f1=cf1,
            support=cls_tp + cls_fn,
            predicted_count=cls_tp + cls_fp,
        )

    disc_tp = sum(
        1
        for g, p in pairs
        if g.expected_verdict in DISCREPANCY_VERDICTS
        and p.predicted_verdict in DISCREPANCY_VERDICTS
    )
    disc_fp = sum(
        1
        for g, p in pairs
        if g.expected_verdict not in DISCREPANCY_VERDICTS
        and p.predicted_verdict in DISCREPANCY_VERDICTS
    ) + sum(1 for p in unmatched_pred if p.predicted_verdict in DISCREPANCY_VERDICTS)
    disc_fn = sum(
        1
        for g, p in pairs
        if g.expected_verdict in DISCREPANCY_VERDICTS
        and p.predicted_verdict not in DISCREPANCY_VERDICTS
    ) + sum(1 for g in unmatched_gold if g.expected_verdict in DISCREPANCY_VERDICTS)
    disc_p, disc_r, disc_f1 = _prf(disc_tp, disc_fp, disc_fn)

    benign_golden = [g for g in golden if g.expected_verdict in BENIGN_OR_ABSTAIN_VERDICTS]
    benign_fps = sum(
        1
        for g, p in pairs
        if g.expected_verdict in BENIGN_OR_ABSTAIN_VERDICTS
        and p.predicted_verdict in DISCREPANCY_VERDICTS
    )
    benign_fpr = benign_fps / len(benign_golden) if benign_golden else 0.0

    pair_by_gold_id = {id(g): p for g, p in pairs}
    ious: list[float] = []
    for g in golden:
        if g.bbox_xyxy is None:
            continue
        matched_pred = pair_by_gold_id.get(id(g))
        if matched_pred is not None and matched_pred.bbox_xyxy is not None:
            ious.append(bbox_iou(g.bbox_xyxy, matched_pred.bbox_xyxy))
        else:
            ious.append(0.0)
    mean_bbox_iou = sum(ious) / len(ious) if ious else None

    return EvalReport(
        total_golden=len(golden),
        total_predicted=len(predictions),
        matched_claims=tp_extract,
        claim_extraction_precision=ext_p,
        claim_extraction_recall=ext_r,
        claim_extraction_f1=ext_f1,
        numeric_exact_match=numeric_exact_match,
        verdict_accuracy=verdict_accuracy,
        discrepancy_precision=disc_p,
        discrepancy_recall=disc_r,
        discrepancy_f1=disc_f1,
        benign_false_positive_rate=benign_fpr,
        mean_bbox_iou=mean_bbox_iou,
        per_class=per_class,
    )


def load_golden_jsonl(path: Path | str) -> list[GoldenClaim]:
    """Load golden claims from a JSONL file."""
    src = Path(path)
    claims: list[GoldenClaim] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            claims.append(GoldenClaim.model_validate_json(stripped))
    return claims


def save_golden_jsonl(claims: Sequence[GoldenClaim], path: Path | str) -> None:
    """Write golden claims to a deterministic JSONL file."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(c.model_dump(), ensure_ascii=False) for c in claims]
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
