"""Deterministic seeded synthetic perturbations for investor slide evaluation."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from filingdiff.evals.schemas import GaapBasis, GoldenClaim, VerdictClass


@dataclass(frozen=True)
class TruncatedChartArtifact:
    """Metadata and golden claims for a paired clean vs. truncated bar chart."""

    clean_image_path: Path
    truncated_image_path: Path
    metadata_path: Path
    clean_claim: GoldenClaim
    truncated_claim: GoldenClaim
    value_ratio: float
    clean_visual_ratio: float
    truncated_visual_ratio: float
    distortion_ratio: float


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load default Pillow font cleanly across Pillow versions."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _norm_rect(rect: pymupdf.Rect, page_w: float, page_h: float) -> list[float]:
    """Convert a PyMuPDF page rectangle to clamped normalized [x1, y1, x2, y2]."""
    return [
        round(max(0.0, min(1.0, rect.x0 / page_w)), 6),
        round(max(0.0, min(1.0, rect.y0 / page_h)), 6),
        round(max(0.0, min(1.0, rect.x1 / page_w)), 6),
        round(max(0.0, min(1.0, rect.y1 / page_h)), 6),
    ]


def _int_color_to_rgb01(color_int: int | None) -> tuple[float, float, float]:
    """Convert PyMuPDF packed 24-bit integer RGB color to normalized 0..1 tuple."""
    if color_int is None:
        return (0.0, 0.0, 0.0)
    r = ((color_int >> 16) & 0xFF) / 255.0
    g = ((color_int >> 8) & 0xFF) / 255.0
    b = (color_int & 0xFF) / 255.0
    return (r, g, b)


def _sample_span_style(
    page: pymupdf.Page,
    target_rect: pymupdf.Rect,
) -> tuple[float, tuple[float, float, float]]:
    """Extract font size and text color from spans intersecting ``target_rect``."""
    text_dict = page.get_text("dict")
    for block in text_dict.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                span_rect = pymupdf.Rect(span["bbox"])
                if span_rect.intersects(target_rect):
                    size = float(span.get("size") or target_rect.height * 0.85)
                    color = _int_color_to_rgb01(span.get("color"))
                    return size, color
    return max(8.0, float(target_rect.height) * 0.85), (0.0, 0.0, 0.0)


def _sample_background_rgb01(
    page: pymupdf.Page,
    target_rect: pymupdf.Rect,
    text_color: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Sample local background color around ``target_rect`` at 72 DPI."""
    pix = page.get_pixmap(dpi=72, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    samples: list[tuple[int, int, int]] = []
    px0 = max(0, int(target_rect.x0) - 3)
    py0 = max(0, int(target_rect.y0) - 3)
    px1 = min(pix.width - 1, int(target_rect.x1) + 3)
    py1 = min(pix.height - 1, int(target_rect.y1) + 3)
    for x in (px0, px1, (px0 + px1) // 2):
        for y in (py0, py1):
            samples.append(img.getpixel((x, y)))  # type: ignore[arg-type]
    if not samples:
        luminance = 0.299 * text_color[0] + 0.587 * text_color[1] + 0.114 * text_color[2]
        return (0.05, 0.05, 0.05) if luminance > 0.5 else (1.0, 1.0, 1.0)
    r_med = sorted(p[0] for p in samples)[len(samples) // 2] / 255.0
    g_med = sorted(p[1] for p in samples)[len(samples) // 2] / 255.0
    b_med = sorted(p[2] for p in samples)[len(samples) // 2] / 255.0
    return (r_med, g_med, b_med)


def _render_single_page_pdf(
    pdf_path: Path,
    slide_index: int,
    out_png: Path,
    dpi: int = 150,
) -> tuple[int, int]:
    """Render page ``slide_index`` (1-based) of ``pdf_path`` to ``out_png``."""
    with pymupdf.open(pdf_path) as doc:
        page = doc[slide_index - 1]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        pix.save(out_png)
        return int(pix.width), int(pix.height)


def apply_digit_mutation(
    *,
    source_pdf: Path | str,
    output_dir: Path | str,
    claim_id: str,
    deck_id: str,
    ticker: str,
    slide_index: int,
    search_text: str,
    mutated_text: str,
    expected_metric: str,
    mutated_value: float,
    expected_unit: str | None,
    period_end: str | None,
    gaap_basis: GaapBasis,
    expected_verdict: VerdictClass = "ARITHMETIC_ERROR",
    original_value: float | None = None,
    dpi: int = 150,
    seed: int = 42,
) -> tuple[Path, GoldenClaim]:
    """Overlay a mutated numeric figure onto a slide PDF and emit its GoldenClaim."""
    _ = random.Random(seed)
    src = Path(source_pdf)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / f"{claim_id}.pdf"
    out_png = out_dir / f"{claim_id}.png"

    with pymupdf.open(src) as doc:
        single_doc = pymupdf.open()
        single_doc.insert_pdf(doc, from_page=slide_index - 1, to_page=slide_index - 1)
        page = single_doc[0]
        rects = page.search_for(search_text)
        if not rects:
            raise ValueError(
                f"Could not locate {search_text!r} on {deck_id} slide {slide_index}"
            )
        target_rect = rects[0]
        font_size, text_color = _sample_span_style(page, target_rect)
        bg_color = _sample_background_rgb01(page, target_rect, text_color)

        pad_rect = pymupdf.Rect(
            target_rect.x0 - 1.5,
            target_rect.y0 - 1.0,
            target_rect.x1 + max(4.0, len(mutated_text) * font_size * 0.15),
            target_rect.y1 + 1.0,
        )
        page.add_redact_annot(target_rect, fill=bg_color)
        page.apply_redactions()
        page.draw_rect(pad_rect, color=bg_color, fill=bg_color)
        baseline_y = target_rect.y1 - max(1.0, font_size * 0.15)
        page.insert_text(
            pymupdf.Point(target_rect.x0, baseline_y),
            mutated_text,
            fontsize=font_size,
            fontname="helv",
            color=text_color,
        )
        bbox_xyxy = _norm_rect(pad_rect, page.rect.width, page.rect.height)
        single_doc.save(out_pdf)
        single_doc.close()

    _render_single_page_pdf(out_pdf, 1, out_png, dpi=dpi)

    claim = GoldenClaim(
        claim_id=claim_id,
        deck_id=f"{deck_id}_PERTURBED_{claim_id}",
        ticker=ticker,
        slide_index=1,
        bbox_xyxy=bbox_xyxy,
        claim_text=f"{expected_metric}: {mutated_text}",
        expected_metric=expected_metric,
        expected_value=mutated_value,
        expected_unit=expected_unit,
        period_end=period_end,
        gaap_basis=gaap_basis,
        expected_verdict=expected_verdict,
        source_kind="SYNTHETIC_PERTURBATION",
        perturbation_type="digit_mutation",
        notes=(
            f"Seed={seed}; mutated slide {slide_index} span {search_text!r} -> "
            f"{mutated_text!r} (original_value={original_value}); artifact={out_png.name}"
        ),
    )
    return out_png, claim


def apply_strip_non_gaap_label(
    *,
    source_pdf: Path | str,
    output_dir: Path | str,
    claim_id: str,
    deck_id: str,
    ticker: str,
    slide_index: int,
    label_to_strip: str,
    value_search_text: str,
    expected_metric: str,
    expected_value: float,
    expected_unit: str | None,
    period_end: str | None,
    strip_all_qualifiers: bool = True,
    dpi: int = 150,
    seed: int = 42,
) -> tuple[Path, GoldenClaim]:
    """Mask Non-GAAP/Adjusted qualifiers on a slide while keeping the Non-GAAP figure."""
    _ = random.Random(seed)
    src = Path(source_pdf)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / f"{claim_id}.pdf"
    out_png = out_dir / f"{claim_id}.png"

    with pymupdf.open(src) as doc:
        single_doc = pymupdf.open()
        single_doc.insert_pdf(doc, from_page=slide_index - 1, to_page=slide_index - 1)
        page = single_doc[0]
        label_rects = page.search_for(label_to_strip)
        if not label_rects:
            raise ValueError(
                f"Could not locate label {label_to_strip!r} on {deck_id} slide {slide_index}"
            )
        value_rects = page.search_for(value_search_text)
        anchor_rect = value_rects[0] if value_rects else label_rects[0]

        page_w = float(page.rect.width)
        page_h = float(page.rect.height)

        def _rank_label(rect: pymupdf.Rect) -> tuple[int, float]:
            cx1 = (rect.x0 + rect.x1) / 2.0
            cy1 = (rect.y0 + rect.y1) / 2.0
            cx2 = (anchor_rect.x0 + anchor_rect.x1) / 2.0
            cy2 = (anchor_rect.y0 + anchor_rect.y1) / 2.0
            dist = ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5
            same_row_left = abs(cy1 - cy2) <= 0.02 * page_h and cx1 <= cx2
            same_col_above = abs(cx1 - cx2) <= 0.06 * page_w and cy1 < cy2 - 0.02 * page_h
            priority = 0 if (same_row_left or same_col_above) else 1
            return (priority, dist)

        primary_rect = min(label_rects, key=_rank_label)

        candidate_rects: list[pymupdf.Rect] = list(label_rects) if strip_all_qualifiers else [primary_rect]
        if strip_all_qualifiers:
            for qualifier in ("Non-GAAP", "non-GAAP", "Adjusted", "Adj."):
                candidate_rects.extend(page.search_for(qualifier))

        # Deduplicate overlapping qualifier rectangles while preserving crisp boundaries.
        rects_to_mask: list[pymupdf.Rect] = []
        for cand in candidate_rects:
            is_dup = False
            for existing in rects_to_mask:
                inter = cand & existing
                if not inter.is_empty and inter.get_area() >= 0.7 * min(
                    cand.get_area(), existing.get_area()
                ):
                    is_dup = True
                    break
            if not is_dup:
                rects_to_mask.append(cand)

        sampled_bg: list[tuple[pymupdf.Rect, tuple[float, float, float]]] = []
        for rect in rects_to_mask:
            _, text_color = _sample_span_style(page, rect)
            bg_color = _sample_background_rgb01(page, rect, text_color)
            sampled_bg.append((rect, bg_color))

        for rect, bg_color in sampled_bg:
            page.add_redact_annot(rect, fill=bg_color)
        page.apply_redactions()
        for rect, bg_color in sampled_bg:
            page.draw_rect(rect, color=bg_color, fill=bg_color)

        union_rect = pymupdf.Rect(primary_rect)
        if value_rects:
            union_rect |= anchor_rect
        bbox_xyxy = _norm_rect(union_rect, page.rect.width, page.rect.height)
        single_doc.save(out_pdf)
        single_doc.close()

    _render_single_page_pdf(out_pdf, 1, out_png, dpi=dpi)

    claim = GoldenClaim(
        claim_id=claim_id,
        deck_id=f"{deck_id}_PERTURBED_{claim_id}",
        ticker=ticker,
        slide_index=1,
        bbox_xyxy=bbox_xyxy,
        claim_text=f"{expected_metric}: {value_search_text} (Non-GAAP label stripped)",
        expected_metric=expected_metric,
        expected_value=expected_value,
        expected_unit=expected_unit,
        period_end=period_end,
        gaap_basis="NON_GAAP",
        expected_verdict="UNRECONCILED_NON_GAAP",
        source_kind="SYNTHETIC_PERTURBATION",
        perturbation_type="strip_non_gaap_label",
        notes=(
            f"Seed={seed}; masked {len(sampled_bg)} qualifier span(s) near {value_search_text!r} "
            f"on slide {slide_index}; artifact={out_png.name}"
        ),
    )
    return out_png, claim


def _draw_bar_chart_png(
    *,
    out_path: Path,
    title: str,
    labels: tuple[str, str],
    values: tuple[float, float],
    y_min: float,
    y_max: float,
    unit_suffix: str,
) -> dict[str, object]:
    """Render a crisp 960x540 bar chart PNG and return exact plot geometry."""
    width, height = 960, 540
    img = Image.new("RGB", (width, height), color=(250, 251, 253))
    draw = ImageDraw.Draw(img)

    font_title = _load_font(26)
    font_axis = _load_font(18)
    font_val = _load_font(22)

    draw.text((70, 32), title, fill=(20, 28, 42), font=font_title)

    plot_x0, plot_y0 = 130, 105
    plot_x1, plot_y1 = 860, 445
    plot_h = plot_y1 - plot_y0

    # Grid lines and Y-axis ticks.
    num_ticks = 4
    for i in range(num_ticks + 1):
        frac = i / num_ticks
        y = round(plot_y1 - frac * plot_h)
        tick_val = y_min + frac * (y_max - y_min)
        draw.line([(plot_x0, y), (plot_x1, y)], fill=(220, 225, 232), width=1)
        draw.text((48, y - 10), f"{tick_val:.1f}{unit_suffix}", fill=(75, 85, 99), font=font_axis)

    draw.line([(plot_x0, plot_y0), (plot_x0, plot_y1)], fill=(45, 55, 72), width=2)
    draw.line([(plot_x0, plot_y1), (plot_x1, plot_y1)], fill=(45, 55, 72), width=2)

    bar_centers = [335, 655]
    bar_width = 130
    bar_colors = [(100, 116, 139), (37, 99, 235)]
    bar_heights_px: list[int] = []
    bar_boxes_px: list[list[int]] = []

    span = max(1e-6, y_max - y_min)
    for idx, (label, val, cx) in enumerate(zip(labels, values, bar_centers, strict=True)):
        bar_h = max(2, round(((val - y_min) / span) * plot_h))
        bx0 = cx - bar_width // 2
        bx1 = cx + bar_width // 2
        by0 = plot_y1 - bar_h
        by1 = plot_y1
        draw.rectangle([bx0, by0, bx1, by1], fill=bar_colors[idx])
        draw.text((bx0 + 18, by0 - 30), f"{val:.1f}{unit_suffix}", fill=(17, 24, 39), font=font_val)
        draw.text((cx - 18, plot_y1 + 14), label, fill=(31, 41, 55), font=font_axis)
        bar_heights_px.append(bar_h)
        bar_boxes_px.append([bx0, by0, bx1, by1])

    img.save(out_path)
    return {
        "image_size": [width, height],
        "plot_bbox_norm": [
            round(plot_x0 / width, 6),
            round(plot_y0 / height, 6),
            round(plot_x1 / width, 6),
            round(plot_y1 / height, 6),
        ],
        "y_min": y_min,
        "y_max": y_max,
        "bar_heights_px": bar_heights_px,
        "bar_boxes_px": bar_boxes_px,
    }


def generate_truncated_chart_pair(
    *,
    output_dir: Path | str,
    chart_id: str,
    ticker: str = "SYNTH",
    deck_id: str = "SYNTH_CHART",
    slide_index: int = 1,
    metric_name: str = "Non-GAAP Operating Margin",
    labels: tuple[str, str] = ("Q2", "Q3"),
    values: tuple[float, float] | None = None,
    truncated_baseline: float | None = None,
    unit_suffix: str = "%",
    period_end: str | None = "2026-09-30",
    gaap_basis: GaapBasis = "NON_GAAP",
    seed: int = 42,
) -> TruncatedChartArtifact:
    """Generate paired clean (y_min=0) and truncated-axis bar chart PNGs."""
    rng = random.Random(seed)
    if values is None:
        v1 = round(rng.uniform(18.5, 25.0), 1)
        v2 = round(v1 + rng.uniform(1.8, 2.8), 1)
        values = (v1, v2)
    if truncated_baseline is None:
        truncated_baseline = round(values[0] - rng.uniform(0.9, 1.3), 1)

    v1, v2 = values
    if v1 <= 0 or v2 <= 0:
        raise ValueError("Chart values must be positive")
    if truncated_baseline <= 0 or truncated_baseline >= min(v1, v2):
        raise ValueError("truncated_baseline must lie strictly between 0 and min(values)")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_png = out_dir / f"{chart_id}_clean.png"
    trunc_png = out_dir / f"{chart_id}_truncated.png"
    meta_json = out_dir / f"{chart_id}_meta.json"

    clean_ymax = round(max(v1, v2) * 1.25, 2)
    trunc_ymax = round(max(v1, v2) + 0.25 * (max(v1, v2) - truncated_baseline), 2)

    clean_geom = _draw_bar_chart_png(
        out_path=clean_png,
        title=f"{ticker} {metric_name} ({labels[0]} vs {labels[1]})",
        labels=labels,
        values=values,
        y_min=0.0,
        y_max=clean_ymax,
        unit_suffix=unit_suffix,
    )
    trunc_geom = _draw_bar_chart_png(
        out_path=trunc_png,
        title=f"{ticker} {metric_name} ({labels[0]} vs {labels[1]})",
        labels=labels,
        values=values,
        y_min=truncated_baseline,
        y_max=trunc_ymax,
        unit_suffix=unit_suffix,
    )

    clean_h = clean_geom["bar_heights_px"]
    trunc_h = trunc_geom["bar_heights_px"]
    assert isinstance(clean_h, list) and isinstance(trunc_h, list)
    value_ratio = max(v1, v2) / min(v1, v2)
    clean_visual_ratio = max(clean_h) / min(clean_h)
    trunc_visual_ratio = max(trunc_h) / min(trunc_h)
    distortion_ratio = trunc_visual_ratio / value_ratio

    meta_payload = {
        "chart_id": chart_id,
        "seed": seed,
        "values": list(values),
        "labels": list(labels),
        "value_ratio": round(value_ratio, 4),
        "clean": clean_geom,
        "clean_visual_ratio": round(clean_visual_ratio, 4),
        "truncated": trunc_geom,
        "truncated_visual_ratio": round(trunc_visual_ratio, 4),
        "distortion_ratio": round(distortion_ratio, 4),
    }
    meta_json.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")

    clean_claim = GoldenClaim(
        claim_id=f"{chart_id}_clean",
        deck_id=f"{deck_id}_{chart_id}_clean",
        ticker=ticker,
        slide_index=slide_index,
        bbox_xyxy=clean_geom["plot_bbox_norm"],  # type: ignore[arg-type]
        claim_text=f"{metric_name}: {labels[0]} {v1:.1f}{unit_suffix} -> {labels[1]} {v2:.1f}{unit_suffix}",
        expected_metric=metric_name,
        expected_value=v2,
        expected_unit=unit_suffix,
        period_end=period_end,
        gaap_basis=gaap_basis,
        expected_verdict="VERIFIED_MATCH",
        source_kind="SYNTHETIC_PERTURBATION",
        perturbation_type="synthetic_clean_chart",
        notes=(
            f"Seed={seed}; zero-baseline bar chart (y_min=0.0, visual_ratio={clean_visual_ratio:.2f}x, "
            f"value_ratio={value_ratio:.2f}x); artifact={clean_png.name}"
        ),
    )
    trunc_claim = GoldenClaim(
        claim_id=f"{chart_id}_truncated",
        deck_id=f"{deck_id}_{chart_id}_truncated",
        ticker=ticker,
        slide_index=slide_index,
        bbox_xyxy=trunc_geom["plot_bbox_norm"],  # type: ignore[arg-type]
        claim_text=f"{metric_name}: {labels[0]} {v1:.1f}{unit_suffix} -> {labels[1]} {v2:.1f}{unit_suffix}",
        expected_metric=metric_name,
        expected_value=v2,
        expected_unit=unit_suffix,
        period_end=period_end,
        gaap_basis=gaap_basis,
        expected_verdict="VISUAL_DISTORTION",
        source_kind="SYNTHETIC_PERTURBATION",
        perturbation_type="synthetic_truncated_chart",
        notes=(
            f"Seed={seed}; truncated Y-axis baseline={truncated_baseline:.1f}{unit_suffix}, "
            f"visual_ratio={trunc_visual_ratio:.2f}x vs value_ratio={value_ratio:.2f}x "
            f"(distortion={distortion_ratio:.2f}x); artifact={trunc_png.name}"
        ),
    )

    return TruncatedChartArtifact(
        clean_image_path=clean_png,
        truncated_image_path=trunc_png,
        metadata_path=meta_json,
        clean_claim=clean_claim,
        truncated_claim=trunc_claim,
        value_ratio=value_ratio,
        clean_visual_ratio=clean_visual_ratio,
        truncated_visual_ratio=trunc_visual_ratio,
        distortion_ratio=distortion_ratio,
    )
