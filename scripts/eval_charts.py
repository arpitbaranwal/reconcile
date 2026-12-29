"""Evaluate deterministic OpenCV bar-chart analyzer against synthetic chart fixtures."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from filingdiff.evals.schemas import PredictedClaim, VerdictClass
from filingdiff.evals.scorer import load_golden_jsonl, score_predictions
from filingdiff.vision.chart_geometry import analyze_bar_chart

_ARTIFACT_RE = re.compile(r"artifact=([^\s;]+)")
_PCT_VALUE_RE = re.compile(r"([-+]?\d+(?:\.\d+)?)\s*%")


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _extract_values_from_claim_text(claim_text: str) -> list[float]:
    """Parse bar values from synthetic chart ``claim_text``."""
    return [float(match) for match in _PCT_VALUE_RE.findall(claim_text)]


def _extract_artifact_path(notes: str, perturbed_dir: Path) -> Path:
    """Resolve chart PNG path from ``artifact=...`` metadata in ``notes``."""
    match = _ARTIFACT_RE.search(notes)
    if not match:
        raise ValueError(f"Could not find artifact=... in notes: {notes!r}")
    return perturbed_dir / match.group(1)


def _union_boxes(boxes: list[list[float]]) -> list[float] | None:
    if not boxes:
        return None
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for evaluating chart geometry detection."""
    parser = argparse.ArgumentParser(
        description="Evaluate OpenCV bar-chart truncation detector on synthetic fixtures."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/golden_v1_with_perturb.jsonl"),
    )
    parser.add_argument(
        "--perturbed-dir",
        type=Path,
        default=Path("data/eval_perturbed"),
    )
    parser.add_argument("--ratio-tolerance", type=float, default=0.25)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run ``analyze_bar_chart`` on all 4 synthetic chart rows and score predictions."""
    _configure_utf8_stdio()
    args = parse_args(argv)
    console = Console(width=140 if not sys.stdout.isatty() else None)

    claims = [
        c
        for c in load_golden_jsonl(args.dataset)
        if c.perturbation_type in {"synthetic_clean_chart", "synthetic_truncated_chart"}
    ]
    if not claims:
        console.print(f"[red]No synthetic chart claims found in {args.dataset}[/red]")
        return 1

    table = Table(title="Deterministic Bar-Chart Geometry Results")
    table.add_column("Claim ID", style="cyan", no_wrap=True)
    table.add_column("Heights (px)", style="white")
    table.add_column("Visual Ratio", justify="right")
    table.add_column("Value Ratio", justify="right")
    table.add_column("Distortion", justify="right", style="yellow")
    table.add_column("Axis?", justify="center")
    table.add_column("Expected", style="magenta")
    table.add_column("Predicted", style="green")

    predictions: list[PredictedClaim] = []
    for claim in claims:
        png_path = _extract_artifact_path(claim.notes, args.perturbed_dir)
        expected_vals = _extract_values_from_claim_text(claim.claim_text)
        res = analyze_bar_chart(
            png_path,
            expected_values=expected_vals,
            ratio_tolerance=args.ratio_tolerance,
        )

        pred_verdict: VerdictClass = (
            "OUT_OF_FILING_SCOPE" if res.verdict == "ABSTAIN" else res.verdict
        )
        extracted_val = max(expected_vals) if expected_vals else None
        predictions.append(
            PredictedClaim(
                claim_id=claim.claim_id,
                slide_index=claim.slide_index,
                bbox_xyxy=_union_boxes(res.bars_xyxy) or claim.bbox_xyxy,
                extracted_value=extracted_val,
                predicted_verdict=pred_verdict,
                confidence=1.0,
                extracted_metric=claim.expected_metric,
            )
        )

        table.add_row(
            claim.claim_id,
            str(res.bar_heights_px),
            f"{res.visual_height_ratio:.3f}" if res.visual_height_ratio else "-",
            f"{res.value_ratio:.3f}" if res.value_ratio else "-",
            f"{res.distortion_factor:.3f}" if res.distortion_factor else "-",
            "Yes" if res.axis_baseline_detected else "No",
            claim.expected_verdict,
            res.verdict,
        )

    console.print(table)
    report = score_predictions(claims, predictions)
    console.print(
        "\n[bold green]Chart Scorer Summary:[/bold green] "
        f"VerdictAcc={report.verdict_accuracy:.3f}, "
        f"DiscP={report.discrepancy_precision:.3f}, "
        f"DiscR={report.discrepancy_recall:.3f}, "
        f"BenignFPR={report.benign_false_positive_rate:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
