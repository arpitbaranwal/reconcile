"""Deterministic OpenCV/NumPy bar-chart geometry and Y-axis truncation analyzer.

Supports light-mode and dark-mode charts as well as side-by-side multi-panel
bar charts separated by an X-axis gap.

Limitations:
    Designed for vertical solid-filled bar charts sharing a uniform horizontal
    X-axis baseline. Abstains gracefully (``verdict="ABSTAIN"``) on pie charts,
    line charts, dual-axis combo charts, stacked/negative bars, or visuals with
    fewer than two aligned bar candidates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

ChartVerdict = Literal["VERIFIED_MATCH", "VISUAL_DISTORTION", "ABSTAIN"]
BackgroundTheme = Literal["light", "dark"]


class ChartPanelSummary(BaseModel):
    """Geometry and truncation breakdown for a single horizontal chart panel."""

    panel_index: int = Field(ge=0)
    bar_count: int = Field(ge=0)
    bar_heights_px: list[int]
    bars_xyxy: list[list[float]]
    visual_height_ratio: float | None = None
    expected_values: list[float] | None = None
    value_ratio: float | None = None
    distortion_factor: float | None = None
    is_truncated: bool | None = None
    verdict: ChartVerdict | None = None


class ChartGeometryResult(BaseModel):
    """Structured output of deterministic bar-chart truncation analysis."""

    image_path: str
    background_theme: BackgroundTheme = "light"
    background_luminance: float | None = None
    bar_count: int
    bar_heights_px: list[int]
    bars_xyxy: list[list[float]]
    panels: list[ChartPanelSummary] = Field(default_factory=list)
    visual_height_ratio: float | None = None
    expected_values: list[float] | None = None
    value_ratio: float | None = None
    distortion_factor: float | None = None
    is_truncated: bool | None = None
    verdict: ChartVerdict
    axis_baseline_detected: bool
    baseline_y_norm: float | None = None
    notes: str = ""


@dataclass(frozen=True)
class _BarCandidate:
    x0: int
    y0: int
    x1: int
    y1: int
    width: int
    height: int
    area: float


def _bgr_luminance(bgr: np.ndarray) -> float:
    """Compute ITU-R BT.601 luminance from a BGR 3-element array."""
    return float(0.114 * bgr[0] + 0.587 * bgr[1] + 0.299 * bgr[2])


def _estimate_background_bgr(img_bgr: np.ndarray) -> tuple[np.ndarray, float, BackgroundTheme]:
    """Estimate dominant canvas background BGR color and luminance from image borders."""
    img_h, img_w = img_bgr.shape[:2]
    ring = min(3, img_h, img_w)
    top = img_bgr[:ring, :, :].reshape(-1, 3)
    bottom = img_bgr[-ring:, :, :].reshape(-1, 3)
    left = img_bgr[:, :ring, :].reshape(-1, 3)
    right = img_bgr[:, -ring:, :].reshape(-1, 3)
    border = np.concatenate([top, bottom, left, right], axis=0)
    bg_bgr = np.median(border, axis=0).astype(np.float32)
    lum = _bgr_luminance(bg_bgr)
    theme: BackgroundTheme = "dark" if lum < 128.0 else "light"
    return bg_bgr, round(lum, 2), theme


def _compute_foreground_diffs(
    img_bgr: np.ndarray,
    bg_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Euclidean BGR color difference and absolute luminance difference vs background."""
    img_f = img_bgr.astype(np.float32)
    diff_bgr = np.linalg.norm(img_f - bg_bgr, axis=2)
    lum = 0.114 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.299 * img_f[:, :, 2]
    bg_lum = _bgr_luminance(bg_bgr)
    diff_lum = np.abs(lum - bg_lum)
    return diff_bgr, diff_lum


def _extract_bar_candidates(
    img_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    *,
    dark_mode: bool,
) -> list[_BarCandidate]:
    """Segment solid rectangular vertical bar candidates against light or dark background."""
    img_h, img_w = img_bgr.shape[:2]
    diff_bgr, diff_lum = _compute_foreground_diffs(img_bgr, bg_bgr)
    bgr_thresh = 26.0 if dark_mode else 35.0
    lum_thresh = 22.0 if dark_mode else 30.0
    fg_mask = ((diff_bgr > bgr_thresh) | (diff_lum > lum_thresh)).astype(np.uint8) * 255

    # Remove thin 1-4px gridlines, axes, and small text strokes while keeping solid bars.
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, open_kernel)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_w = max(8, round(0.015 * img_w))
    max_w = round(0.35 * img_w)
    min_h = max(8, round(0.015 * img_h))
    max_h = round(0.85 * img_h)

    candidates: list[_BarCandidate] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if not (min_w <= w <= max_w and min_h <= h <= max_h):
            continue
        if w <= round(0.025 * img_w) and h <= round(0.025 * img_h):
            continue
        rect_area = float(w * h)
        cnt_area = float(cv2.contourArea(cnt))
        if rect_area <= 0.0 or (cnt_area / rect_area) < 0.75:
            continue
        candidates.append(
            _BarCandidate(
                x0=x,
                y0=y,
                x1=x + w,
                y1=y + h,
                width=w,
                height=h,
                area=cnt_area,
            )
        )
    return candidates


def _select_aligned_bars(
    candidates: list[_BarCandidate],
    img_h: int,
) -> list[_BarCandidate]:
    """Select the dominant group of bars sharing a uniform horizontal baseline."""
    if len(candidates) < 2:
        return []

    y_tol = max(6, round(0.02 * img_h))
    best_group: list[_BarCandidate] = []
    best_score = -1.0

    for anchor in candidates:
        group = [c for c in candidates if abs(c.y1 - anchor.y1) <= y_tol]
        if len(group) < 2:
            continue
        widths = [c.width for c in group]
        if max(widths) > 2.5 * min(widths):
            median_w = float(np.median(widths))
            group = [c for c in group if 0.5 * median_w <= c.width <= 1.8 * median_w]
        if len(group) < 2:
            continue
        score = sum(c.area for c in group)
        if score > best_score:
            best_score = score
            best_group = group

    if len(best_group) < 2:
        return []
    return sorted(best_group, key=lambda c: c.x0)


def _cluster_bars_into_panels(bars: list[_BarCandidate]) -> list[list[_BarCandidate]]:
    """Split horizontally separated side-by-side panels along wide X-axis gaps."""
    if len(bars) < 4:
        return [bars]

    widths = [b.width for b in bars]
    med_w = float(np.median(widths))
    edge_gaps = [bars[idx + 1].x0 - bars[idx].x1 for idx in range(len(bars) - 1)]
    positive_gaps = [g for g in edge_gaps if g > 0]
    if not positive_gaps:
        return [bars]

    min_pos_gap = float(min(positive_gaps))
    split_indices = [
        idx
        for idx, gap in enumerate(edge_gaps)
        if gap > max(1.2 * med_w, 1.8 * min_pos_gap)
    ]
    if not split_indices:
        return [bars]

    panels: list[list[_BarCandidate]] = []
    start = 0
    for split_idx in split_indices:
        panels.append(bars[start : split_idx + 1])
        start = split_idx + 1
    panels.append(bars[start:])

    if any(len(panel) < 2 for panel in panels):
        return [bars]
    return panels


def _bars_to_xyxy(bars: list[_BarCandidate], img_w: int, img_h: int) -> list[list[float]]:
    """Convert bar candidates into normalized ``[x1, y1, x2, y2]`` coordinates."""
    return [
        [
            round(b.x0 / img_w, 6),
            round(b.y0 / img_h, 6),
            round(b.x1 / img_w, 6),
            round(b.y1 / img_h, 6),
        ]
        for b in bars
    ]


def _evaluate_value_pair(
    heights: list[int],
    values: list[float],
    ratio_tolerance: float,
) -> tuple[float, float, float, bool, ChartVerdict]:
    """Compute height/value ratios, distortion factor, and truncation verdict."""
    visual_ratio = float(max(heights)) / float(max(1, min(heights)))
    value_ratio = float(max(values)) / float(min(values))
    distortion = visual_ratio / value_ratio
    truncated = (
        distortion > (1.0 + ratio_tolerance)
        or distortion < (1.0 - ratio_tolerance)
    )
    verdict: ChartVerdict = "VISUAL_DISTORTION" if truncated else "VERIFIED_MATCH"
    return visual_ratio, value_ratio, distortion, truncated, verdict


def _detect_axis_baseline(
    img_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    bars: list[_BarCandidate],
    *,
    dark_mode: bool,
) -> tuple[bool, int | None]:
    """Check for a horizontal X-axis rule directly beneath the aligned bars."""
    img_h, img_w = img_bgr.shape[:2]
    baseline_y = round(float(np.median([b.y1 for b in bars])))
    diff_bgr, diff_lum = _compute_foreground_diffs(img_bgr, bg_bgr)
    line_thresh = 18.0 if dark_mode else 25.0

    y_start = max(0, baseline_y - 6)
    y_end = min(img_h, baseline_y + 7)
    x_span_min = max(0, min(b.x0 for b in bars) - round(0.08 * img_w))
    x_span_max = min(img_w, max(b.x1 for b in bars) + round(0.08 * img_w))
    span_w = max(1, x_span_max - x_span_min)

    for row_idx in range(y_start, y_end):
        row_active = (diff_bgr[row_idx, x_span_min:x_span_max] > line_thresh) | (
            diff_lum[row_idx, x_span_min:x_span_max] > line_thresh
        )
        if float(np.mean(row_active)) >= 0.60 and span_w >= round(0.20 * img_w):
            return True, row_idx
    return False, baseline_y


def analyze_bar_chart(
    image_path: Path | str,
    expected_values: list[float] | None = None,
    ratio_tolerance: float = 0.25,
    panel_index: int | None = None,
) -> ChartGeometryResult:
    """Measure aligned bar heights across light/dark themes and multi-panel charts."""
    path = Path(image_path)
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read chart image: {path}")

    img_h, img_w = img_bgr.shape[:2]
    bg_bgr, bg_lum, bg_theme = _estimate_background_bgr(img_bgr)
    dark_mode = bg_theme == "dark"

    candidates = _extract_bar_candidates(img_bgr, bg_bgr, dark_mode=dark_mode)
    bars = _select_aligned_bars(candidates, img_h=img_h)

    if len(bars) < 2:
        return ChartGeometryResult(
            image_path=path.as_posix(),
            background_theme=bg_theme,
            background_luminance=bg_lum,
            bar_count=len(bars),
            bar_heights_px=[b.height for b in bars],
            bars_xyxy=_bars_to_xyxy(bars, img_w=img_w, img_h=img_h),
            expected_values=expected_values,
            verdict="ABSTAIN",
            axis_baseline_detected=False,
            notes="Fewer than 2 aligned vertical bars detected; abstaining.",
        )

    axis_detected, baseline_y = _detect_axis_baseline(
        img_bgr,
        bg_bgr,
        bars,
        dark_mode=dark_mode,
    )
    baseline_norm = round(baseline_y / img_h, 6) if baseline_y is not None else None
    raw_panel_groups = _cluster_bars_into_panels(bars)
    heights = [b.height for b in bars]
    bars_xyxy = _bars_to_xyxy(bars, img_w=img_w, img_h=img_h)
    overall_visual_ratio = float(max(heights)) / float(max(1, min(heights)))

    panels: list[ChartPanelSummary] = []
    for p_idx, group in enumerate(raw_panel_groups):
        g_heights = [b.height for b in group]
        g_ratio = float(max(g_heights)) / float(max(1, min(g_heights)))
        panels.append(
            ChartPanelSummary(
                panel_index=p_idx,
                bar_count=len(group),
                bar_heights_px=g_heights,
                bars_xyxy=_bars_to_xyxy(group, img_w=img_w, img_h=img_h),
                visual_height_ratio=round(g_ratio, 4),
            )
        )

    if expected_values is None:
        return ChartGeometryResult(
            image_path=path.as_posix(),
            background_theme=bg_theme,
            background_luminance=bg_lum,
            bar_count=len(bars),
            bar_heights_px=heights,
            bars_xyxy=bars_xyxy,
            panels=panels,
            visual_height_ratio=round(overall_visual_ratio, 4),
            verdict="ABSTAIN",
            axis_baseline_detected=axis_detected,
            baseline_y_norm=baseline_norm,
            notes=(
                f"theme={bg_theme}; panels={len(panels)}; no expected_values provided; abstaining."
            ),
        )

    if any(v <= 0.0 for v in expected_values):
        return ChartGeometryResult(
            image_path=path.as_posix(),
            background_theme=bg_theme,
            background_luminance=bg_lum,
            bar_count=len(bars),
            bar_heights_px=heights,
            bars_xyxy=bars_xyxy,
            panels=panels,
            visual_height_ratio=round(overall_visual_ratio, 4),
            expected_values=expected_values,
            verdict="ABSTAIN",
            axis_baseline_detected=axis_detected,
            baseline_y_norm=baseline_norm,
            notes="Non-positive expected_values encountered; abstaining.",
        )

    # Full-chart match across single or multi-panel series.
    if len(expected_values) == len(bars):
        offset = 0
        any_panel_truncated = False
        for panel in panels:
            p_vals = expected_values[offset : offset + panel.bar_count]
            offset += panel.bar_count
            p_vr, p_valr, p_dist, p_trunc, p_verdict = _evaluate_value_pair(
                panel.bar_heights_px,
                p_vals,
                ratio_tolerance=ratio_tolerance,
            )
            panel.visual_height_ratio = round(p_vr, 4)
            panel.expected_values = p_vals
            panel.value_ratio = round(p_valr, 4)
            panel.distortion_factor = round(p_dist, 4)
            panel.is_truncated = p_trunc
            panel.verdict = p_verdict
            any_panel_truncated = any_panel_truncated or p_trunc

        vis_r, val_r, dist_f, overall_trunc, overall_verdict = _evaluate_value_pair(
            heights,
            expected_values,
            ratio_tolerance=ratio_tolerance,
        )
        is_truncated = overall_trunc or any_panel_truncated
        verdict: ChartVerdict = "VISUAL_DISTORTION" if is_truncated else overall_verdict
        return ChartGeometryResult(
            image_path=path.as_posix(),
            background_theme=bg_theme,
            background_luminance=bg_lum,
            bar_count=len(bars),
            bar_heights_px=heights,
            bars_xyxy=bars_xyxy,
            panels=panels,
            visual_height_ratio=round(vis_r, 4),
            expected_values=expected_values,
            value_ratio=round(val_r, 4),
            distortion_factor=round(dist_f, 4),
            is_truncated=is_truncated,
            verdict=verdict,
            axis_baseline_detected=axis_detected,
            baseline_y_norm=baseline_norm,
            notes=(
                f"theme={bg_theme}, panels={len(panels)}, bars={heights}, "
                f"visual_ratio={vis_r:.3f}x, value_ratio={val_r:.3f}x, "
                f"distortion={dist_f:.3f}x"
            ),
        )

    # Single-panel match inside a side-by-side multi-panel chart.
    if len(panels) >= 2:
        target_panel: ChartPanelSummary | None = None
        if panel_index is not None:
            if 0 <= panel_index < len(panels) and panels[panel_index].bar_count == len(
                expected_values
            ):
                target_panel = panels[panel_index]
        else:
            matching = [p for p in panels if p.bar_count == len(expected_values)]
            if matching:
                target_panel = matching[0]

        if target_panel is not None:
            p_vr, p_valr, p_dist, p_trunc, p_verdict = _evaluate_value_pair(
                target_panel.bar_heights_px,
                expected_values,
                ratio_tolerance=ratio_tolerance,
            )
            target_panel.visual_height_ratio = round(p_vr, 4)
            target_panel.expected_values = expected_values
            target_panel.value_ratio = round(p_valr, 4)
            target_panel.distortion_factor = round(p_dist, 4)
            target_panel.is_truncated = p_trunc
            target_panel.verdict = p_verdict
            return ChartGeometryResult(
                image_path=path.as_posix(),
                background_theme=bg_theme,
                background_luminance=bg_lum,
                bar_count=target_panel.bar_count,
                bar_heights_px=target_panel.bar_heights_px,
                bars_xyxy=target_panel.bars_xyxy,
                panels=panels,
                visual_height_ratio=round(p_vr, 4),
                expected_values=expected_values,
                value_ratio=round(p_valr, 4),
                distortion_factor=round(p_dist, 4),
                is_truncated=p_trunc,
                verdict=p_verdict,
                axis_baseline_detected=axis_detected,
                baseline_y_norm=baseline_norm,
                notes=(
                    f"theme={bg_theme}, matched panel={target_panel.panel_index}/{len(panels)}, "
                    f"bars={target_panel.bar_heights_px}, visual_ratio={p_vr:.3f}x, "
                    f"value_ratio={p_valr:.3f}x, distortion={p_dist:.3f}x"
                ),
            )

    return ChartGeometryResult(
        image_path=path.as_posix(),
        background_theme=bg_theme,
        background_luminance=bg_lum,
        bar_count=len(bars),
        bar_heights_px=heights,
        bars_xyxy=bars_xyxy,
        panels=panels,
        visual_height_ratio=round(overall_visual_ratio, 4),
        expected_values=expected_values,
        verdict="ABSTAIN",
        axis_baseline_detected=axis_detected,
        baseline_y_norm=baseline_norm,
        notes=(
            f"Bar count ({len(bars)}) / value count ({len(expected_values)}) "
            "mismatch across panels; abstaining."
        ),
    )
