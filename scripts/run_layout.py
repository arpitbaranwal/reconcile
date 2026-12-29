"""Run Heron CPU layout detection, region cropping, overlays, and golden box coverage."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont
from rich.console import Console
from rich.table import Table

from filingdiff.deck.render import DeckManifest
from filingdiff.evals.scorer import load_golden_jsonl
from filingdiff.vision.layout import (
    CROP_LABELS,
    HeronLayoutDetector,
    LayoutRegion,
    compute_padded_crop_bbox,
    crop_region,
    filter_financial_regions,
    is_extraction_crop_candidate,
    is_financial_slide,
)

_LABEL_COLORS: dict[str, tuple[int, int, int]] = {
    "table": (16, 185, 129),
    "picture": (59, 130, 246),
    "key_value_region": (245, 158, 11),
    "footnote": (168, 85, 247),
    "page_footer": (139, 92, 246),
    "caption": (236, 72, 153),
    "section_header": (239, 68, 68),
    "title": (249, 115, 22),
    "text": (107, 114, 128),
    "list_item": (75, 85, 99),
}


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _containment(gold_box: list[float], det_box: list[float]) -> float:
    """Return fraction of ``gold_box`` area covered by ``det_box``."""
    gx1, gy1, gx2, gy2 = gold_box
    dx1, dy1, dx2, dy2 = det_box
    ix1 = max(gx1, dx1)
    iy1 = max(gy1, dy1)
    ix2 = min(gx2, dx2)
    iy2 = min(gy2, dy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    gold_area = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
    return inter / gold_area if gold_area > 0.0 else 0.0


def _draw_overlay(
    image: Image.Image,
    regions: list[LayoutRegion],
    out_path: Path,
) -> None:
    """Render annotated layout bounding boxes onto a slide copy for visual inspection."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = image.copy()
    max_w = 1800
    scale = 1.0
    if canvas.width > max_w:
        scale = max_w / float(canvas.width)
        canvas = canvas.resize(
            (max_w, max(1, round(canvas.height * scale))),
            Image.Resampling.LANCZOS,
        )

    draw = ImageDraw.Draw(canvas)
    font = _load_font(18)
    stroke = max(2, round(3 * scale))

    for region in regions:
        color = _LABEL_COLORS.get(region.label, (148, 163, 184))
        x1, y1, x2, y2 = (round(coord * scale) for coord in region.bbox_px)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)
        tag = f"{region.label} {region.score:.2f}"
        ty = max(2, y1 - 22)
        draw.rectangle([x1, ty, x1 + len(tag) * 10 + 8, ty + 20], fill=color)
        draw.text((x1 + 4, ty + 1), tag, fill=(255, 255, 255), font=font)

    canvas.save(out_path)


def _is_content_table_chart_slide(
    slide_index: int,
    regions: list[LayoutRegion],
) -> bool:
    """Identify substantive table/chart/KPI slides (excluding title covers)."""
    if slide_index <= 1:
        return False
    for r in regions:
        if r.label in {"table", "key_value_region"}:
            return True
        if r.label == "picture":
            area = (r.bbox_xyxy[2] - r.bbox_xyxy[0]) * (r.bbox_xyxy[3] - r.bbox_xyxy[1])
            if area >= 0.03:
                return True
    return False


def _extract_native_text_in_box(
    pdf_page: pymupdf.Page,
    bbox_xyxy: list[float],
) -> str | None:
    """Extract PDF text inside ``bbox_xyxy`` purely as an offline eval diagnostic."""
    rect = pymupdf.Rect(
        bbox_xyxy[0] * pdf_page.rect.width,
        bbox_xyxy[1] * pdf_page.rect.height,
        bbox_xyxy[2] * pdf_page.rect.width,
        bbox_xyxy[3] * pdf_page.rect.height,
    )
    txt = pdf_page.get_text("text", clip=rect).strip()
    return txt or None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for layout detection across rendered decks."""
    parser = argparse.ArgumentParser(
        description="Run Heron CPU layout detection over rendered slides."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("data/models/docling-layout-heron-onnx"),
    )
    parser.add_argument("--slides-dir", type=Path, default=Path("data/slides"))
    parser.add_argument("--decks-dir", type=Path, default=Path("data/decks"))
    parser.add_argument("--layout-dir", type=Path, default=Path("data/layout"))
    parser.add_argument("--golden", type=Path, default=Path("evals/golden_v1.jsonl"))
    parser.add_argument("--score-threshold", type=float, default=0.35)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--max-edge", type=int, default=1600)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run layout detection, save crops and overlays, and report coverage metrics."""
    _configure_utf8_stdio()
    args = parse_args(argv)
    console = Console(width=140 if not sys.stdout.isatty() else None)

    manifest_paths = sorted(args.slides_dir.glob("*/manifest.json"))
    if not manifest_paths:
        console.print(f"[red]No manifest.json files found under {args.slides_dir}[/red]")
        return 1

    detector = HeronLayoutDetector(
        model_dir=args.model_dir,
        score_threshold=args.score_threshold,
        nms_iou=args.nms_iou,
    )

    total_slides = 0
    financial_slides = 0
    skipped_slides: list[tuple[str, int]] = []
    total_infer_sec = 0.0
    total_wall_start = time.perf_counter()

    all_regions_by_slide: dict[tuple[str, int], list[LayoutRegion]] = {}
    deck_label_counts: dict[str, Counter[str]] = {}
    deck_raw_crop_counts: dict[str, int] = {}
    deck_crop_counts: dict[str, int] = {}

    for mpath in manifest_paths:
        manifest = DeckManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
        deck_id = manifest.deck_id
        deck_slide_dir = mpath.parent
        out_deck_dir = args.layout_dir / deck_id
        crops_dir = out_deck_dir / "crops"
        overlays_dir = out_deck_dir / "overlays"
        out_deck_dir.mkdir(parents=True, exist_ok=True)
        crops_dir.mkdir(parents=True, exist_ok=True)
        overlays_dir.mkdir(parents=True, exist_ok=True)
        for stale_crop in crops_dir.glob("*.png"):
            stale_crop.unlink()
        for stale_overlay in overlays_dir.glob("*.png"):
            stale_overlay.unlink()

        pdf_path = args.decks_dir / manifest.source_pdf
        pdf_doc = pymupdf.open(pdf_path) if pdf_path.is_file() else None

        counts: Counter[str] = Counter()
        raw_crop_count = 0
        crop_count = 0
        overlays_saved = 0
        deck_slides_payload: list[dict[str, object]] = []

        try:
            for slide in manifest.slides:
                img_path = deck_slide_dir / slide.image_filename
                with Image.open(img_path).convert("RGB") as slide_img:
                    t0 = time.perf_counter()
                    raw_regions = detector.detect(
                        img_path,
                        deck_id=deck_id,
                        slide_index=slide.slide_index,
                        image=slide_img,
                    )
                    total_infer_sec += time.perf_counter() - t0
                    total_slides += 1
                    raw_crop_count += sum(
                        1 for r in raw_regions if r.label in CROP_LABELS
                    )

                    regions = filter_financial_regions(raw_regions, slide_img.size)
                    fin_slide = is_financial_slide(regions)
                    if fin_slide:
                        financial_slides += 1
                    else:
                        skipped_slides.append((deck_id, slide.slide_index))

                    pdf_page = pdf_doc[slide.slide_index - 1] if pdf_doc is not None else None
                    for region in regions:
                        counts[region.label] += 1
                        if pdf_page is not None:
                            region.contained_native_text = _extract_native_text_in_box(
                                pdf_page,
                                region.bbox_xyxy,
                            )
                        if fin_slide and is_extraction_crop_candidate(region):
                            pad_ratio = 0.025 if region.is_kpi_callout else 0.015
                            _, crop_norm = compute_padded_crop_bbox(
                                region.bbox_px,
                                slide_img.size,
                                padding_ratio=pad_ratio,
                            )
                            crop_out = crops_dir / f"{region.region_id}.png"
                            cw, ch = crop_region(
                                img_path,
                                region,
                                crop_out,
                                padding_ratio=pad_ratio,
                                max_edge=args.max_edge,
                                image=slide_img,
                            )
                            region.crop_path = crop_out.as_posix()
                            region.crop_size = [cw, ch]
                            region.crop_bbox_xyxy = crop_norm
                            crop_count += 1

                    if fin_slide and overlays_saved < 3 and _is_content_table_chart_slide(
                        slide.slide_index,
                        regions,
                    ):
                        overlay_out = overlays_dir / f"overlay_{slide.slide_index:03d}.png"
                        _draw_overlay(slide_img, regions, overlay_out)
                        overlays_saved += 1

                all_regions_by_slide[(deck_id, slide.slide_index)] = regions
                deck_slides_payload.append(
                    {
                        "slide_index": slide.slide_index,
                        "image_filename": slide.image_filename,
                        "width": slide.width,
                        "height": slide.height,
                        "is_financial_slide": fin_slide,
                        "raw_region_count": len(raw_regions),
                        "regions": [r.model_dump() for r in regions],
                    }
                )
        finally:
            if pdf_doc is not None:
                pdf_doc.close()

        deck_label_counts[deck_id] = counts
        deck_raw_crop_counts[deck_id] = raw_crop_count
        deck_crop_counts[deck_id] = crop_count
        layout_payload = {
            "deck_id": deck_id,
            "ticker": manifest.ticker,
            "page_count": manifest.page_count,
            "score_threshold": args.score_threshold,
            "nms_iou": args.nms_iou,
            "slides": deck_slides_payload,
        }
        (out_deck_dir / "layout.json").write_text(
            json.dumps(layout_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    total_wall_sec = time.perf_counter() - total_wall_start
    infer_ms = (total_infer_sec * 1000.0) / max(1, total_slides)
    wall_ms = (total_wall_sec * 1000.0) / max(1, total_slides)

    console.print(
        f"\n[bold cyan]CPU Inference Speed:[/bold cyan] {total_slides} slides "
        f"(financial={financial_slides}, skipped_divider={len(skipped_slides)}) | "
        f"ONNX infer={total_infer_sec:.2f}s ({infer_ms:.1f} ms/slide) | "
        f"End-to-end (incl. crops/overlays)={total_wall_sec:.2f}s ({wall_ms:.1f} ms/slide)"
    )
    if skipped_slides:
        skipped_fmt = ", ".join(f"{d}#s{s}" for d, s in skipped_slides)
        console.print(f"[dim]Skipped non-financial slides: {skipped_fmt}[/dim]")

    all_labels = sorted({lbl for cnt in deck_label_counts.values() for lbl in cnt})
    label_table = Table(title="Filtered Region Counts & Crops by Label per Deck")
    label_table.add_column("Label", style="cyan", no_wrap=True)
    for deck_id in sorted(deck_label_counts):
        label_table.add_column(deck_id, justify="right", style="green")
    label_table.add_column("Total", justify="right", style="magenta")

    for lbl in all_labels:
        row_vals = [str(deck_label_counts[d].get(lbl, 0)) for d in sorted(deck_label_counts)]
        total_lbl = sum(deck_label_counts[d].get(lbl, 0) for d in deck_label_counts)
        label_table.add_row(lbl, *row_vals, str(total_lbl))
    label_table.add_row(
        "[dim]Raw Crop Candidates[/dim]",
        *[str(deck_raw_crop_counts[d]) for d in sorted(deck_label_counts)],
        str(sum(deck_raw_crop_counts.values())),
    )
    label_table.add_row(
        "[bold]Filtered Saved Crops[/bold]",
        *[str(deck_crop_counts[d]) for d in sorted(deck_label_counts)],
        str(sum(deck_crop_counts.values())),
    )
    console.print(label_table)

    if args.golden.is_file():
        golden_claims = [c for c in load_golden_jsonl(args.golden) if c.bbox_xyxy is not None]
        covered_all = 0
        covered_crop = 0
        missed: list[tuple[str, str, int, str, float, str]] = []

        for claim in golden_claims:
            assert claim.bbox_xyxy is not None
            slide_regions = all_regions_by_slide.get((claim.deck_id, claim.slide_index), [])
            best_all = 0.0
            best_all_lbl = "-"
            best_crop = 0.0
            for region in slide_regions:
                raw_cont = _containment(claim.bbox_xyxy, region.bbox_xyxy)
                if raw_cont > best_all:
                    best_all = raw_cont
                    best_all_lbl = region.label
                if region.crop_path is not None:
                    eff_box = region.crop_bbox_xyxy or region.bbox_xyxy
                    crop_cont = _containment(claim.bbox_xyxy, eff_box)
                    best_crop = max(best_crop, crop_cont)

            if best_all >= 0.70:
                covered_all += 1
            if best_crop >= 0.70:
                covered_crop += 1
            if best_crop < 0.70:
                missed.append(
                    (
                        claim.claim_id,
                        claim.deck_id,
                        claim.slide_index,
                        claim.gaap_basis,
                        best_crop,
                        best_all_lbl,
                    )
                )

        total_g = max(1, len(golden_claims))
        console.print(
            f"\n[bold green]Golden Claim Box Coverage (containment >= 0.70):[/bold green] "
            f"Raw regions={covered_all}/{len(golden_claims)} ({covered_all / total_g:.1%}) | "
            f"Filtered saved crops={covered_crop}/{len(golden_claims)} "
            f"({covered_crop / total_g:.1%})"
        )
        if missed:
            miss_table = Table(title="Missed Golden Claims (Saved Crops < 0.70)")
            miss_table.add_column("Claim ID", style="cyan")
            miss_table.add_column("Deck", style="white")
            miss_table.add_column("Slide", justify="right")
            miss_table.add_column("Basis", style="yellow")
            miss_table.add_column("Best Crop Containment", justify="right", style="red")
            miss_table.add_column("Best Raw Label", style="magenta")
            for cid, did, sidx, basis, best_c, best_l in missed:
                miss_table.add_row(cid, did, str(sidx), basis, f"{best_c:.3f}", best_l)
            console.print(miss_table)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
