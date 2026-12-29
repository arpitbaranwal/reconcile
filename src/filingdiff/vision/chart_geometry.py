"""Deterministic OpenCV/NumPy bar-chart geometry and Y-axis truncation analyzer.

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
from pydantic import BaseModel

ChartVerdict = Literal["VERIFIED_MATCH", "VISUAL_DISTORTION", "ABSTAIN"]


class ChartGeometryResult(BaseModel):
    """Structured output of deterministic bar-chart truncation analysis."""

    image_path: str
    bar_count: int
    bar_heights_px: list[int]
    bars_xyxy: list[list[float]]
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


def _estimate_background_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """Estimate dominant canvas background color from image borders."""
    top = img_bgr[0, :, :]
    bottom = img_bgr[-1, :, :]
    left = img_bgr[:, 0, :]
    right = img_bgr[:, -1, :]
    border = np.concatenate([top, bottom, left, right], axis=0)
    return np.median(border, axis=0).astype(np.float32)


def _extract_bar_candidates(img_bgr: np.ndarray) -> list[_BarCandidate]:
    """Segment solid rectangular vertical bar candidates from a chart image."""
    img_h, img_w = img_bgr.shape[:2]
    bg_bgr = _estimate_background_bgr(img_bgr)
    diff = np.linalg.norm(img_bgr.astype(np.float32) - bg_bgr, axis=2)

    fg_mask = (diff > 35.0).astype(np.uint8) * 255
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
        # Reject tiny near-square legend swatches.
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


def _detect_axis_baseline(
    img_bgr: np.ndarray,
    bars: list[_BarCandidate],
) -> tuple[bool, int | None]:
    """Check for a horizontal X-axis rule directly beneath the aligned bars."""
    img_h, img_w = img_bgr.shape[:2]
    baseline_y = round(float(np.median([b.y1 for b in bars])))
    bg_bgr = _estimate_background_bgr(img_bgr)
    diff = np.linalg.norm(img_bgr.astype(np.float32) - bg_bgr, axis=2)

    y_start = max(0, baseline_y - 6)
    y_end = min(img_h, baseline_y + 7)
    x_span_min = max(0, min(b.x0 for b in bars) - round(0.08 * img_w))
    x_span_max = min(img_w, max(b.x1 for b in bars) + round(0.08 * img_w))
    span_w = max(1, x_span_max - x_span_min)

    for row_idx in range(y_start, y_end):
        row_diff = diff[row_idx, x_span_min:x_span_max]
        active_frac = float(np.mean(row_diff > 25.0))
        if active_frac >= 0.60 and span_w >= round(0.20 * img_w):
            return True, row_idx
    return False, baseline_y


def analyze_bar_chart(
    image_path: Path | str,
    expected_values: list[float] | None = None,
    ratio_tolerance: float = 0.25,
) -> ChartGeometryResult:
    """Measure aligned bar heights and detect truncated-axis visual distortion."""
    path = Path(image_path)
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read chart image: {path}")

    img_h, img_w = img_bgr.shape[:2]
    candidates = _extract_bar_candidates(img_bgr)
    bars = _select_aligned_bars(candidates, img_h=img_h)

    if len(bars) < 2:
        return ChartGeometryResult(
            image_path=path.as_posix(),
            bar_count=len(bars),
            bar_heights_px=[b.height for b in bars],
            bars_xyxy=[
                [
                    round(b.x0 / img_w, 6),
                    round(b.y0 / img_h, 6),
                    round(b.x1 / img_w, 6),
                    round(b.y1 / img_h, 6),
                ]
                for b in bars
            ],
            expected_values=expected_values,
            verdict="ABSTAIN",
            axis_baseline_detected=False,
            notes="Fewer than 2 aligned vertical bars detected; abstaining.",
        )

    axis_detected, baseline_y = _detect_axis_baseline(img_bgr, bars)
    heights = [b.height for b in bars]
    bars_xyxy = [
        [
            round(b.x0 / img_w, 6),
            round(b.y0 / img_h, 6),
            round(b.x1 / img_w, 6),
            round(b.y1 / img_h, 6),
        ]
        for b in bars
    ]
    visual_ratio = float(max(heights)) / float(max(1, min(heights)))
    baseline_norm = round(baseline_y / img_h, 6) if baseline_y is not None else None

    if expected_values is None:
        return ChartGeometryResult(
            image_path=path.as_posix(),
            bar_count=len(bars),
            bar_heights_px=heights,
            bars_xyxy=bars_xyxy,
            visual_height_ratio=round(visual_ratio, 4),
            verdict="ABSTAIN",
            axis_baseline_detected=axis_detected,
            baseline_y_norm=baseline_norm,
            notes="No expected_values provided; cannot compute value_ratio.",
        )

    if len(expected_values) != len(bars) or any(v <= 0.0 for v in expected_values):
        return ChartGeometryResult(
            image_path=path.as_posix(),
            bar_count=len(bars),
            bar_heights_px=heights,
            bars_xyxy=bars_xyxy,
            visual_height_ratio=round(visual_ratio, 4),
            expected_values=expected_values,
            verdict="ABSTAIN",
            axis_baseline_detected=axis_detected,
            baseline_y_norm=baseline_norm,
            notes=(
                f"Bar count ({len(bars)}) / positive value count "
                f"({len(expected_values)}) mismatch; abstaining."
            ),
        )

    value_ratio = float(max(expected_values)) / float(min(expected_values))
    distortion_factor = visual_ratio / value_ratio
    is_truncated = (
        distortion_factor > (1.0 + ratio_tolerance)
        or distortion_factor < (1.0 - ratio_tolerance)
    )
    verdict: ChartVerdict = "VISUAL_DISTORTION" if is_truncated else "VERIFIED_MATCH"

    return ChartGeometryResult(
        image_path=path.as_posix(),
        bar_count=len(bars),
        bar_heights_px=heights,
        bars_xyxy=bars_xyxy,
        visual_height_ratio=round(visual_ratio, 4),
        expected_values=expected_values,
        value_ratio=round(value_ratio, 4),
        distortion_factor=round(distortion_factor, 4),
        is_truncated=is_truncated,
        verdict=verdict,
        axis_baseline_detected=axis_detected,
        baseline_y_norm=baseline_norm,
        notes=(
            f"bars={heights}, visual_ratio={visual_ratio:.3f}x, "
            f"value_ratio={value_ratio:.3f}x, distortion={distortion_factor:.3f}x"
        ),
    )
