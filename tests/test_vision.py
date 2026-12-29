"""Offline unit tests for layout NMS, cropping/clamping, and bar-chart geometry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from filingdiff.evals.perturb import generate_truncated_chart_pair
from filingdiff.vision.chart_geometry import analyze_bar_chart
from filingdiff.vision.layout import (
    LayoutRegion,
    class_aware_nms,
    crop_region,
    scale_and_clamp_box,
)


def test_class_aware_nms_collapses_same_class_and_keeps_other_classes() -> None:
    """NMS suppresses overlapping boxes of the same class while preserving distinct/other."""
    boxes = [
        [100.0, 100.0, 300.0, 300.0],  # 0: table (high score)
        [105.0, 105.0, 295.0, 295.0],  # 1: table duplicate (IoU > 0.8)
        [102.0, 102.0, 298.0, 298.0],  # 2: picture overlapping table (different class!)
        [400.0, 100.0, 600.0, 300.0],  # 3: distinct adjacent table
    ]
    scores = [0.95, 0.80, 0.88, 0.70]
    labels = ["table", "table", "picture", "table"]

    kept = class_aware_nms(boxes, scores, labels, iou_threshold=0.5)
    assert kept == [0, 2, 3]


def test_coordinate_clamping_and_crop_region_max_edge(tmp_path: Path) -> None:
    """crop_region pads, clamps, and downscales 6000x3375 crops while preserving bbox."""
    slide_path = tmp_path / "big_slide.png"
    Image.new("RGB", (6000, 3375), color=(240, 240, 240)).save(slide_path)

    orig_norm = [0.1, 0.1, 0.9, 0.9]
    region = LayoutRegion(
        region_id="NVDA_s003_r01_table",
        deck_id="NVDA",
        slide_index=3,
        label="table",
        score=0.95,
        bbox_xyxy=list(orig_norm),
        bbox_px=[600, 338, 5400, 3038],
    )

    out_crop = tmp_path / "crops" / "table.png"
    cw, ch = crop_region(slide_path, region, out_crop, padding_ratio=0.015, max_edge=1600)
    assert out_crop.is_file()
    assert max(cw, ch) <= 1600
    assert cw == 1600
    with Image.open(out_crop) as cropped_img:
        assert cropped_img.size == (cw, ch)
    # Original normalized bbox_xyxy must remain untouched in full-res slide coords.
    assert region.bbox_xyxy == orig_norm

    # Verify edge clamping on out-of-bounds box near top-left/bottom-right corners.
    clamped = scale_and_clamp_box([-25.0, -10.0, 2050.0, 1130.0], width=2000, height=1125)
    assert clamped is not None
    px_box, norm_box = clamped
    assert px_box == [0, 0, 2000, 1125]
    assert norm_box == [0.0, 0.0, 1.0, 1.0]


def test_non_square_axis_order_wh_scaling() -> None:
    """Verify [W, H] normalization preserves non-square aspect ratio without swapping X/Y."""
    width, height = 2000, 1125
    pixel_box = [200.0, 225.0, 1000.0, 675.0]  # x in [0.1, 0.5], y in [0.2, 0.6]
    scaled = scale_and_clamp_box(pixel_box, width=width, height=height)
    assert scaled is not None
    px_box, norm_box = scaled
    assert px_box == [200, 225, 1000, 675]
    assert norm_box == pytest.approx([0.1, 0.2, 0.5, 0.6])
    # Denormalizing back via [W, H] recovers exact pixels.
    assert round(norm_box[0] * width) == 200
    assert round(norm_box[1] * height) == 225
    assert round(norm_box[2] * width) == 1000
    assert round(norm_box[3] * height) == 675


def test_analyze_bar_chart_clean_and_truncated(tmp_path: Path) -> None:
    """analyze_bar_chart verifies zero-baseline charts and flags truncated-axis charts."""
    art = generate_truncated_chart_pair(
        output_dir=tmp_path,
        chart_id="test_margin",
        values=(20.1, 22.4),
        truncated_baseline=19.0,
        seed=42,
    )

    clean_res = analyze_bar_chart(art.clean_image_path, expected_values=[20.1, 22.4])
    assert clean_res.bar_count == 2
    assert clean_res.axis_baseline_detected is True
    assert clean_res.distortion_factor is not None
    assert 0.90 <= clean_res.distortion_factor <= 1.10
    assert clean_res.verdict == "VERIFIED_MATCH"
    assert clean_res.is_truncated is False

    trunc_res = analyze_bar_chart(art.truncated_image_path, expected_values=[20.1, 22.4])
    assert trunc_res.bar_count == 2
    assert trunc_res.axis_baseline_detected is True
    assert trunc_res.distortion_factor is not None
    assert trunc_res.distortion_factor > 2.0
    assert trunc_res.verdict == "VISUAL_DISTORTION"
    assert trunc_res.is_truncated is True


def test_analyze_bar_chart_abstains_on_blank_or_non_bar_image(tmp_path: Path) -> None:
    """analyze_bar_chart abstains gracefully when fewer than 2 aligned bars exist."""
    blank_path = tmp_path / "blank.png"
    Image.new("RGB", (640, 360), color=(255, 255, 255)).save(blank_path)

    res_blank = analyze_bar_chart(blank_path, expected_values=[10.0, 20.0])
    assert res_blank.bar_count == 0
    assert res_blank.verdict == "ABSTAIN"
    assert res_blank.is_truncated is None

    # Single diagonal/circle shape (simulating non-bar graphic)
    non_bar_path = tmp_path / "non_bar.png"
    arr = np.full((360, 640, 3), 255, dtype=np.uint8)
    yy, xx = np.ogrid[:360, :640]
    mask = ((xx - 320) ** 2 + (yy - 180) ** 2) <= 90**2
    arr[mask] = (40, 100, 200)
    Image.fromarray(arr).save(non_bar_path)

    res_non_bar = analyze_bar_chart(non_bar_path, expected_values=[50.0, 50.0])
    assert res_non_bar.bar_count < 2
    assert res_non_bar.verdict == "ABSTAIN"
    assert res_non_bar.is_truncated is None
