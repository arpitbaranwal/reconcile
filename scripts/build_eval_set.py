"""Build deterministic seeded perturbations and combined golden eval set."""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

from rich.console import Console
from rich.table import Table

from filingdiff.evals.perturb import (
    apply_digit_mutation,
    apply_strip_non_gaap_label,
    generate_truncated_chart_pair,
)
from filingdiff.evals.schemas import GaapBasis, GoldenClaim, PredictedClaim
from filingdiff.evals.scorer import (
    load_golden_jsonl,
    save_golden_jsonl,
    score_predictions,
)


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _format_mutated_number(value: float, template: str) -> tuple[float, str]:
    """Round and format a mutated float matching the original slide token style."""
    if "." in template:
        decimals = len(template.split(".")[-1].rstrip("BbMm%"))
        rounded = round(value, decimals)
        prefix = "$" if "$" in template else ""
        suffix = "B" if template.endswith("B") else ("%" if template.endswith("%") else "")
        return rounded, f"{prefix}{rounded:.{decimals}f}{suffix}"
    rounded_int = round(value)
    prefix = "$" if "$" in template else ""
    return float(rounded_int), f"{prefix}{rounded_int:,}"


def build_perturbations(
    *,
    decks_dir: Path,
    perturbed_dir: Path,
    seed: int = 42,
) -> list[GoldenClaim]:
    """Generate 15 deterministic seeded perturbations (6 digit, 5 strip, 4 chart)."""
    rng = random.Random(seed)
    perturbed: list[GoldenClaim] = []

    digit_specs: list[
        tuple[str, str, str, int, str, str, float, str, str, GaapBasis]
    ] = [
        (
            "pert_digit_nvda_01",
            "NVDA_Q3_FY27",
            "NVDA",
            9,
            "$115.8",
            "Revenue",
            115.8,
            "USD_BILLIONS",
            "2026-10-25",
            "GAAP",
        ),
        (
            "pert_digit_nvda_02",
            "NVDA_Q3_FY27",
            "NVDA",
            13,
            "$65,287",
            "Net Income",
            65287.0,
            "USD_MILLIONS",
            "2026-10-25",
            "GAAP",
        ),
        (
            "pert_digit_meta_01",
            "META_Q3_2026",
            "META",
            4,
            "64,601",
            "Revenue",
            64601.0,
            "USD_MILLIONS",
            "2026-09-30",
            "GAAP",
        ),
        (
            "pert_digit_meta_02",
            "META_Q3_2026",
            "META",
            7,
            "$9,860",
            "Net Income",
            9860.0,
            "USD_MILLIONS",
            "2026-09-30",
            "GAAP",
        ),
        (
            "pert_digit_crm_01",
            "CRM_Q3_FY27",
            "CRM",
            26,
            "11,630",
            "Revenue",
            11630.0,
            "USD_MILLIONS",
            "2026-10-31",
            "GAAP",
        ),
        (
            "pert_digit_crm_02",
            "CRM_Q3_FY27",
            "CRM",
            26,
            "2,657",
            "Operating Income",
            2657.0,
            "USD_MILLIONS",
            "2026-10-31",
            "GAAP",
        ),
    ]

    for idx, (
        claim_id,
        deck_id,
        ticker,
        slide_idx,
        search_text,
        metric,
        orig_val,
        unit,
        period_end,
        basis,
    ) in enumerate(digit_specs):
        direction = 1.0 if idx % 2 == 0 else -1.0
        pct_shift = rng.uniform(0.08, 0.13) * direction
        mutated_val, mutated_text = _format_mutated_number(
            orig_val * (1.0 + pct_shift),
            search_text,
        )
        _, claim = apply_digit_mutation(
            source_pdf=decks_dir / f"{deck_id}.pdf",
            output_dir=perturbed_dir,
            claim_id=claim_id,
            deck_id=deck_id,
            ticker=ticker,
            slide_index=slide_idx,
            search_text=search_text,
            mutated_text=mutated_text,
            expected_metric=metric,
            mutated_value=mutated_val,
            expected_unit=unit,
            period_end=period_end,
            gaap_basis=basis,
            expected_verdict="ARITHMETIC_ERROR",
            original_value=orig_val,
            seed=seed + idx,
        )
        perturbed.append(claim)

    strip_specs: list[tuple[str, str, str, int, str, str, str, float, str, str]] = [
        (
            "pert_strip_nvda_01",
            "NVDA_Q3_FY27",
            "NVDA",
            10,
            "Non-GAAP",
            "$8.8",
            "Non-GAAP Operating Expenses",
            8.8,
            "USD_BILLIONS",
            "2026-10-25",
        ),
        (
            "pert_strip_nvda_02",
            "NVDA_Q3_FY27",
            "NVDA",
            13,
            "Non-GAAP",
            "$8,841",
            "Non-GAAP Operating Expenses",
            8841.0,
            "USD_MILLIONS",
            "2026-10-25",
        ),
        (
            "pert_strip_nvda_03",
            "NVDA_Q3_FY27",
            "NVDA",
            7,
            "Non-GAAP",
            "$2.68",
            "Non-GAAP Diluted EPS",
            2.68,
            "USD_PER_SHARE",
            "2026-10-25",
        ),
        (
            "pert_strip_crm_01",
            "CRM_Q3_FY27",
            "CRM",
            24,
            "Non-GAAP",
            "36.4%",
            "Non-GAAP Operating Margin",
            36.4,
            "PERCENT",
            "2026-10-31",
        ),
        (
            "pert_strip_crm_02",
            "CRM_Q3_FY27",
            "CRM",
            26,
            "Non-GAAP",
            "4,229",
            "Non-GAAP Operating Income",
            4229.0,
            "USD_MILLIONS",
            "2026-10-31",
        ),
    ]

    for idx, (
        claim_id,
        deck_id,
        ticker,
        slide_idx,
        label_to_strip,
        value_text,
        metric,
        val,
        unit,
        period_end,
    ) in enumerate(strip_specs):
        _, claim = apply_strip_non_gaap_label(
            source_pdf=decks_dir / f"{deck_id}.pdf",
            output_dir=perturbed_dir,
            claim_id=claim_id,
            deck_id=deck_id,
            ticker=ticker,
            slide_index=slide_idx,
            label_to_strip=label_to_strip,
            value_search_text=value_text,
            expected_metric=metric,
            expected_value=val,
            expected_unit=unit,
            period_end=period_end,
            seed=seed + 100 + idx,
        )
        perturbed.append(claim)

    chart_pair_1 = generate_truncated_chart_pair(
        output_dir=perturbed_dir,
        chart_id="pert_chart_op_margin",
        ticker="CRM",
        deck_id="SYNTH_CRM_MARGIN",
        metric_name="GAAP Operating Margin",
        labels=("Q3 FY26", "Q3 FY27"),
        values=(21.3, 22.8),
        truncated_baseline=20.5,
        period_end="2026-10-31",
        gaap_basis="GAAP",
        seed=seed,
    )
    chart_pair_2 = generate_truncated_chart_pair(
        output_dir=perturbed_dir,
        chart_id="pert_chart_gross_margin",
        ticker="NVDA",
        deck_id="SYNTH_NVDA_MARGIN",
        metric_name="GAAP Gross Margin",
        labels=("Q3 FY26", "Q3 FY27"),
        values=(73.4, 74.8),
        truncated_baseline=72.5,
        period_end="2026-10-25",
        gaap_basis="GAAP",
        seed=seed + 1,
    )
    perturbed.extend(
        [
            chart_pair_1.clean_claim,
            chart_pair_1.truncated_claim,
            chart_pair_2.clean_claim,
            chart_pair_2.truncated_claim,
        ]
    )
    return perturbed


def _oracle_predictions(claims: list[GoldenClaim]) -> list[PredictedClaim]:
    """Convert golden claims into perfect oracle predictions for scorer sanity check."""
    return [
        PredictedClaim(
            claim_id=c.claim_id,
            slide_index=c.slide_index,
            bbox_xyxy=c.bbox_xyxy,
            extracted_value=c.expected_value,
            predicted_verdict=c.expected_verdict,
            confidence=1.0,
            extracted_metric=c.expected_metric,
        )
        for c in claims
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building the combined evaluation set."""
    parser = argparse.ArgumentParser(
        description="Build seeded perturbations and combined golden_v1_with_perturb.jsonl."
    )
    parser.add_argument("--golden", type=Path, default=Path("evals/golden_v1.jsonl"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evals/golden_v1_with_perturb.jsonl"),
    )
    parser.add_argument("--decks-dir", type=Path, default=Path("data/decks"))
    parser.add_argument("--perturbed-dir", type=Path, default=Path("data/eval_perturbed"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build perturbation artifacts, write combined JSONL, and run oracle scorer checks."""
    _configure_utf8_stdio()
    args = parse_args(argv)
    console = Console(width=140 if not sys.stdout.isatty() else None)

    real_claims = load_golden_jsonl(args.golden)
    perturb_claims = build_perturbations(
        decks_dir=args.decks_dir,
        perturbed_dir=args.perturbed_dir,
        seed=args.seed,
    )
    combined = [*real_claims, *perturb_claims]
    save_golden_jsonl(combined, args.output)

    for title, dataset in [
        (f"Breakdown: {args.golden.as_posix()} ({len(real_claims)} rows)", real_claims),
        (f"Breakdown: {args.output.as_posix()} ({len(combined)} rows)", combined),
    ]:
        table = Table(title=title)
        table.add_column("Company", style="cyan", no_wrap=True)
        table.add_column("Verdict", style="magenta", no_wrap=True)
        table.add_column("Source Kind", style="yellow", no_wrap=True)
        table.add_column("Count", justify="right", style="green")
        counts = Counter((c.ticker, c.expected_verdict, c.source_kind) for c in dataset)
        for (ticker, verdict, source_kind), count in sorted(counts.items()):
            table.add_row(ticker, verdict, source_kind, str(count))
        console.print(table)

    oracle_real = score_predictions(real_claims, _oracle_predictions(real_claims))
    oracle_all = score_predictions(combined, _oracle_predictions(combined))
    console.print(
        "\n[bold green]Oracle sanity check (golden_v1.jsonl):[/bold green] "
        f"F1={oracle_real.claim_extraction_f1:.3f}, "
        f"NumMatch={oracle_real.numeric_exact_match:.3f}, "
        f"VerdictAcc={oracle_real.verdict_accuracy:.3f}, "
        f"IoU={oracle_real.mean_bbox_iou:.3f}, "
        f"BenignFPR={oracle_real.benign_false_positive_rate:.3f}"
    )
    console.print(
        "[bold green]Oracle sanity check (golden_v1_with_perturb.jsonl):[/bold green] "
        f"F1={oracle_all.claim_extraction_f1:.3f}, "
        f"NumMatch={oracle_all.numeric_exact_match:.3f}, "
        f"VerdictAcc={oracle_all.verdict_accuracy:.3f}, "
        f"DiscP={oracle_all.discrepancy_precision:.3f}, "
        f"DiscR={oracle_all.discrepancy_recall:.3f}, "
        f"IoU={oracle_all.mean_bbox_iou:.3f}, "
        f"BenignFPR={oracle_all.benign_false_positive_rate:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
