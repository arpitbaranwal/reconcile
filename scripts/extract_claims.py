"""Extract structured claims from investor deck slide crops using VLM + layout hygiene."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from filingdiff.evals.schemas import GoldenClaim, PredictedClaim, VerdictClass
from filingdiff.evals.scorer import (
    bbox_iou,
    load_golden_jsonl,
    score_predictions,
    values_match,
)
from filingdiff.vision.extraction_schemas import SlideExtractionResult
from filingdiff.vision.layout import (
    HeronLayoutDetector,
    LayoutRegion,
    box_containment,
    filter_financial_regions,
    is_extraction_crop_candidate,
    is_financial_slide,
)
from filingdiff.vision.vlm_extractor import (
    DEFAULT_EXTRACTION_CACHE_DIR,
    PROMPT_VERSION,
    ExtractionCache,
    RateLimiter,
    VLMClaimExtractor,
    resolve_provider_config,
)

DEFAULT_MODEL_DIR = Path("data/models/docling-layout-heron-onnx")
DEFAULT_PERTURBED_DIR = Path("data/eval_perturbed")


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for VLM structured claim extraction."""
    parser = argparse.ArgumentParser(
        description="Run pre-VLM layout filtering and structured VLM claim extraction."
    )
    parser.add_argument("--deck", action="append", default=[], help="Deck ID to process")
    parser.add_argument("--all", action="store_true", help="Process all decks under data/layout")
    parser.add_argument(
        "--slides",
        default="",
        help="Comma-separated 1-based slide indices to extract (e.g. 3,5,6)",
    )
    parser.add_argument(
        "--golden-slides-only",
        action="store_true",
        help="Extract only slides referenced in golden_v1.jsonl + data/eval_perturbed PNGs",
    )
    parser.add_argument(
        "--skip-perturbed",
        action="store_true",
        help="Skip perturbed/synthetic slides during --golden-slides-only",
    )
    parser.add_argument("--provider", default=None, help="gemini | openrouter | custom")
    parser.add_argument("--model", default=None, help="Override VLM model ID")
    parser.add_argument("--rpm", type=int, default=None, help="Override requests-per-minute limit")
    parser.add_argument("--max-edge", type=int, default=1280)
    parser.add_argument("--force", action="store_true", help="Ignore extraction cache")
    parser.add_argument("--cache-only", action="store_true", help="Require cache hits; no API calls")
    parser.add_argument("--layout-dir", type=Path, default=Path("data/layout"))
    parser.add_argument("--slides-dir", type=Path, default=Path("data/slides"))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_EXTRACTION_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("data/extractions"))
    parser.add_argument("--golden", type=Path, default=Path("evals/golden_v1.jsonl"))
    parser.add_argument(
        "--perturbed-golden",
        type=Path,
        default=Path("evals/golden_v1_with_perturb.jsonl"),
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--perturbed-dir", type=Path, default=DEFAULT_PERTURBED_DIR)
    return parser.parse_args(argv)


def _map_placeholder_verdict(basis: str) -> VerdictClass:
    """Map extraction GAAP basis into a placeholder PredictedClaim verdict pre-reconciliation."""
    if basis == "GUIDANCE":
        return "FORWARD_GUIDANCE_UNVERIFIABLE"
    if basis == "NON_GAAP":
        return "RECONCILED_NON_GAAP"
    if basis == "OPERATIONAL_KPI":
        return "MDA_VERIFIED"
    return "VERIFIED_MATCH"


def _to_predicted_claims(results: list[SlideExtractionResult]) -> list[PredictedClaim]:
    """Convert extracted claims into PredictedClaim objects for extraction evaluation."""
    preds: list[PredictedClaim] = []
    for res in results:
        for claim in res.claims:
            preds.append(
                PredictedClaim(
                    claim_id=claim.claim_id,
                    slide_index=claim.slide_index,
                    bbox_xyxy=claim.bbox_xyxy,
                    extracted_value=claim.numeric_value,
                    predicted_verdict=_map_placeholder_verdict(claim.gaap_basis),
                    confidence=claim.confidence,
                    extracted_metric=claim.metric_name,
                )
            )
    return preds


def _eval_extraction_per_deck(
    golden_claims: list[GoldenClaim],
    results_by_deck: dict[str, list[SlideExtractionResult]],
) -> dict[str, Any]:
    """Compute per-deck scorer metrics plus golden recall and region containment."""
    all_golden_scope: list[GoldenClaim] = []
    all_pairs_count = 0
    total_predicted = 0
    numeric_targets = 0
    numeric_hits = 0
    all_ious: list[float] = []
    all_containments: list[float] = []
    per_deck_reports: dict[str, dict[str, float]] = {}

    for deck_id, slide_results in sorted(results_by_deck.items()):
        extracted_slides = {r.slide_index for r in slide_results}
        deck_golden = [
            g
            for g in golden_claims
            if g.deck_id == deck_id and g.slide_index in extracted_slides
        ]
        if not deck_golden:
            continue

        deck_preds = _to_predicted_claims(slide_results)
        rep = score_predictions(deck_golden, deck_preds)
        all_golden_scope.extend(deck_golden)
        all_pairs_count += rep.matched_claims
        total_predicted += rep.total_predicted

        # Compute exact numeric match, IoU, and containment on matched pairs cleanly.
        matched_ids: set[int] = set()
        for g in deck_golden:
            if g.expected_value is not None:
                numeric_targets += 1
            best_p: PredictedClaim | None = None
            best_key = (-1, -1.0)
            for idx, p in enumerate(deck_preds):
                if idx in matched_ids or p.slide_index != g.slide_index:
                    continue
                val_ok = values_match(g.expected_value, p.extracted_value)
                metric_ok = (
                    p.extracted_metric is not None
                    and p.extracted_metric.strip().lower() == g.expected_metric.strip().lower()
                )
                if not (val_ok or metric_ok):
                    continue
                iou = (
                    bbox_iou(g.bbox_xyxy, p.bbox_xyxy)
                    if g.bbox_xyxy is not None and p.bbox_xyxy is not None
                    else 0.0
                )
                rank_key = (int(val_ok) + int(metric_ok), iou)
                if rank_key > best_key:
                    best_key = rank_key
                    best_p = p
            if best_p is not None:
                matched_ids.add(deck_preds.index(best_p))
                if g.expected_value is not None and values_match(
                    g.expected_value, best_p.extracted_value
                ):
                    numeric_hits += 1
                if g.bbox_xyxy is not None and best_p.bbox_xyxy is not None:
                    all_ious.append(bbox_iou(g.bbox_xyxy, best_p.bbox_xyxy))
                    all_containments.append(box_containment(g.bbox_xyxy, best_p.bbox_xyxy))
            elif g.bbox_xyxy is not None:
                all_ious.append(0.0)
                all_containments.append(0.0)

        per_deck_reports[deck_id] = {
            "golden": float(len(deck_golden)),
            "predicted": float(rep.total_predicted),
            "matched": float(rep.matched_claims),
            "f1": rep.claim_extraction_f1,
            "num_match": rep.numeric_exact_match,
            "bbox_iou": rep.mean_bbox_iou or 0.0,
        }

    total_g = len(all_golden_scope)
    prec = all_pairs_count / total_predicted if total_predicted > 0 else 0.0
    rec = all_pairs_count / total_g if total_g > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "total_golden": total_g,
        "total_predicted": total_predicted,
        "matched_claims": all_pairs_count,
        "golden_recall": rec,
        "claim_extraction_precision": prec,
        "claim_extraction_f1": f1,
        "numeric_exact_match": numeric_hits / numeric_targets if numeric_targets > 0 else 1.0,
        "mean_bbox_iou": sum(all_ious) / len(all_ious) if all_ious else None,
        "mean_region_containment": (
            sum(all_containments) / len(all_containments) if all_containments else None
        ),
        "per_deck": per_deck_reports,
    }


def _collect_target_slides(
    args: argparse.Namespace,
    golden_claims: list[GoldenClaim],
) -> tuple[dict[str, set[int] | None], list[GoldenClaim]]:
    """Resolve target real deck slides and optional perturbed slides."""
    deck_slides: dict[str, set[int] | None] = {}
    perturbed_targets: list[GoldenClaim] = []

    if args.golden_slides_only:
        for g in golden_claims:
            deck_slides.setdefault(g.deck_id, set()).add(g.slide_index)  # type: ignore[union-attr]
        if not args.skip_perturbed and args.perturbed_golden.is_file():
            all_p = load_golden_jsonl(args.perturbed_golden)
            for item in all_p:
                if item.source_kind != "REAL":
                    png_path = args.perturbed_dir / f"{item.claim_id}.png"
                    if png_path.is_file():
                        perturbed_targets.append(item)
        return deck_slides, perturbed_targets

    selected_slides: set[int] | None = None
    if args.slides.strip():
        selected_slides = {int(s.strip()) for s in args.slides.split(",") if s.strip()}

    decks = list(args.deck)
    if args.all or not decks:
        decks = sorted(p.parent.name for p in args.layout_dir.glob("*/layout.json"))

    for d in decks:
        deck_slides[d] = selected_slides
    return deck_slides, perturbed_targets


def main(argv: list[str] | None = None) -> int:
    """Run VLM extraction on deck crops and score against golden_v1.jsonl."""
    _configure_utf8_stdio()
    load_dotenv()
    args = parse_args(argv)
    console = Console(width=140 if not sys.stdout.isatty() else None)

    golden_claims = load_golden_jsonl(args.golden) if args.golden.is_file() else []
    deck_targets, perturbed_targets = _collect_target_slides(args, golden_claims)
    if not deck_targets and not perturbed_targets:
        console.print("[red]No target decks or slides matched your arguments.[/red]")
        return 1

    try:
        config = resolve_provider_config(
            provider=args.provider,
            model=args.model,
            rpm_limit=args.rpm,
        )
    except ValueError as exc:
        if args.cache_only:
            # Allow --cache-only with fallback metadata when inspecting cached runs offline.
            model_name = args.model or "gemini-3.5-flash-lite"
            config = resolve_provider_config(
                provider="custom",
                model=model_name,
                rpm_limit=60,
                env={"VLM_BASE_URL": "http://offline.local/v1", "VLM_MODEL": model_name},
            )
        else:
            console.print(f"[red]{exc}[/red]")
            return 1

    cache = ExtractionCache(args.cache_dir)
    extractor = VLMClaimExtractor(
        config,
        cache=cache,
        rate_limiter=RateLimiter(config.rpm_limit),
    )

    console.print(
        f"[bold cyan]VLM Extractor:[/bold cyan] provider={config.provider} | "
        f"model={config.model} | rpm={config.rpm_limit} | prompt={PROMPT_VERSION}"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_by_deck: dict[str, list[SlideExtractionResult]] = defaultdict(list)

    stats = {
        "slides_processed": 0,
        "slides_skipped_non_financial": 0,
        "crops_sent": 0,
        "regions_filtered_out": 0,
        "total_claims": 0,
        "cache_hits": 0,
        "json_retries": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_ms": 0.0,
    }

    for deck_id, wanted_slides in sorted(deck_targets.items()):
        layout_path = args.layout_dir / deck_id / "layout.json"
        if not layout_path.is_file():
            console.print(f"[yellow]Skipping {deck_id}: missing {layout_path}[/yellow]")
            continue

        layout_data = json.loads(layout_path.read_text(encoding="utf-8"))
        ticker = str(layout_data["ticker"])
        deck_results: list[SlideExtractionResult] = []

        for slide_obj in layout_data["slides"]:
            slide_idx = int(slide_obj["slide_index"])
            if wanted_slides is not None and slide_idx not in wanted_slides:
                continue

            regions_raw = [LayoutRegion.model_validate(r) for r in slide_obj["regions"]]
            slide_w = int(slide_obj["width"])
            slide_h = int(slide_obj["height"])
            filtered_regions = filter_financial_regions(regions_raw, (slide_w, slide_h))
            raw_count = int(slide_obj.get("raw_region_count", len(regions_raw)))
            stats["regions_filtered_out"] += max(0, raw_count - len(filtered_regions))

            fin_flag = bool(slide_obj.get("is_financial_slide", is_financial_slide(filtered_regions)))
            if not fin_flag and wanted_slides is None:
                stats["slides_skipped_non_financial"] += 1
                continue

            slide_img_path = args.slides_dir / deck_id / str(slide_obj["image_filename"])
            res = extractor.extract_slide(
                deck_id=deck_id,
                ticker=ticker,
                slide_index=slide_idx,
                slide_image_path=slide_img_path,
                regions=filtered_regions,
                max_edge=args.max_edge,
                force=args.force,
                cache_only=args.cache_only,
            )
            deck_results.append(res)
            results_by_deck[deck_id].append(res)

            n_crops = sum(1 for r in filtered_regions if is_extraction_crop_candidate(r))
            stats["slides_processed"] += 1
            stats["crops_sent"] += n_crops
            stats["total_claims"] += len(res.claims)
            stats["cache_hits"] += int(res.cached)
            stats["json_retries"] += res.json_retries
            stats["prompt_tokens"] += res.prompt_tokens
            stats["completion_tokens"] += res.completion_tokens
            stats["latency_ms"] += res.latency_ms

        out_file = args.out_dir / f"{deck_id}_claims.json"
        out_file.write_text(
            json.dumps(
                {
                    "deck_id": deck_id,
                    "ticker": ticker,
                    "model_id": config.model,
                    "prompt_version": PROMPT_VERSION,
                    "slides": [r.model_dump() for r in deck_results],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    perturbed_results: list[SlideExtractionResult] = []
    if perturbed_targets:
        detector: HeronLayoutDetector | None = None
        if args.model_dir.is_file() or (args.model_dir / "model.onnx").is_file():
            detector = HeronLayoutDetector(args.model_dir)
        for p_claim in perturbed_targets:
            png_path = args.perturbed_dir / f"{p_claim.claim_id}.png"
            if detector is not None and not str(p_claim.claim_id).startswith("pert_chart_"):
                from PIL import Image

                with Image.open(png_path).convert("RGB") as im:
                    img_size = im.size
                    raw_regs = detector.detect(
                        png_path,
                        deck_id=p_claim.deck_id,
                        slide_index=1,
                        image=im,
                    )
                filt_regs = filter_financial_regions(raw_regs, img_size)
                stats["regions_filtered_out"] += max(0, len(raw_regs) - len(filt_regs))
            else:
                filt_regs = []

            res = extractor.extract_slide(
                deck_id=p_claim.deck_id,
                ticker=p_claim.ticker,
                slide_index=1,
                slide_image_path=png_path,
                regions=filt_regs,
                max_edge=args.max_edge,
                force=args.force,
                cache_only=args.cache_only,
            )
            perturbed_results.append(res)
            n_c = max(1, sum(1 for r in filt_regs if is_extraction_crop_candidate(r)))
            stats["slides_processed"] += 1
            stats["crops_sent"] += n_c
            stats["total_claims"] += len(res.claims)
            stats["cache_hits"] += int(res.cached)
            stats["json_retries"] += res.json_retries
            stats["prompt_tokens"] += res.prompt_tokens
            stats["completion_tokens"] += res.completion_tokens
            stats["latency_ms"] += res.latency_ms

        (args.out_dir / "PERTURBED_claims.json").write_text(
            json.dumps(
                {
                    "model_id": config.model,
                    "prompt_version": PROMPT_VERSION,
                    "slides": [r.model_dump() for r in perturbed_results],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    summary = Table(title="VLM Extraction Summary")
    summary.add_column("Metric", style="cyan")
    summary.add_column("Value", justify="right", style="green")
    summary.add_row("Slides Processed", str(stats["slides_processed"]))
    summary.add_row("Skipped Non-Financial Slides", str(stats["slides_skipped_non_financial"]))
    summary.add_row("Candidate Crops Sent", str(stats["crops_sent"]))
    summary.add_row("Raw Regions Filtered Out", str(stats["regions_filtered_out"]))
    summary.add_row("Total Claims Extracted", str(stats["total_claims"]))
    summary.add_row("Cache Hits", f"{stats['cache_hits']}/{stats['slides_processed']}")
    summary.add_row("JSON Repair Retries", str(stats["json_retries"]))
    summary.add_row(
        "Tokens (Prompt / Completion)",
        f"{stats['prompt_tokens']:,} / {stats['completion_tokens']:,}",
    )
    summary.add_row("Cumulative Request Latency", f"{stats['latency_ms']:.1f} ms")
    console.print(summary)

    if golden_claims and results_by_deck:
        eval_res = _eval_extraction_per_deck(golden_claims, dict(results_by_deck))
        eval_table = Table(
            title=f"Extraction Eval vs golden_v1.jsonl ({eval_res['total_golden']} golden claims)"
        )
        eval_table.add_column("Metric", style="cyan")
        eval_table.add_column("Score", justify="right", style="magenta")
        eval_table.add_row("Matched Golden Claims", f"{eval_res['matched_claims']}/{eval_res['total_golden']}")
        eval_table.add_row("Golden Extraction Recall", f"{eval_res['golden_recall']:.3f}")
        eval_table.add_row("Unfiltered Precision (incl. extra table cells)", f"{eval_res['claim_extraction_precision']:.3f}")
        eval_table.add_row("Claim Extraction F1 (scorer)", f"{eval_res['claim_extraction_f1']:.3f}")
        eval_table.add_row("Numeric Exact Match", f"{eval_res['numeric_exact_match']:.3f}")
        iou_s = f"{eval_res['mean_bbox_iou']:.3f}" if eval_res["mean_bbox_iou"] is not None else "N/A"
        cont_s = (
            f"{eval_res['mean_region_containment']:.3f}"
            if eval_res["mean_region_containment"] is not None
            else "N/A"
        )
        eval_table.add_row("Mean BBox IoU (region vs cell)", iou_s)
        eval_table.add_row("Mean Golden Box Containment in Region", cont_s)
        console.print(eval_table)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
