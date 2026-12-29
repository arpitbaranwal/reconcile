"""Local CPU slide layout detection and region cropping using Heron ONNX."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from pydantic import BaseModel, Field

CROP_LABELS: frozenset[str] = frozenset(
    {
        "table",
        "picture",
        "footnote",
        "page_footer",
        "caption",
        "key_value_region",
    }
)

HEADER_CONTEXT_LABELS: frozenset[str] = frozenset({"title", "section_header", "page_header"})
_NUMERIC_KPI_RE = re.compile(r"[\d$\u20ac\u00a3%]")


class LayoutRegion(BaseModel):
    """Single detected layout region on a rendered investor slide."""

    region_id: str
    deck_id: str
    slide_index: int = Field(ge=1)
    label: str
    score: float
    bbox_xyxy: list[float]
    bbox_px: list[int]
    crop_path: str | None = None
    crop_size: list[int] | None = None
    crop_bbox_xyxy: list[float] | None = None
    is_footnote_candidate: bool = False
    is_kpi_callout: bool = False
    contained_native_text: str | None = None


def compute_box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union between two ``[x1, y1, x2, y2]`` boxes."""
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
    return inter / union if union > 0.0 else 0.0


def box_containment(inner_box: Sequence[float], outer_box: Sequence[float]) -> float:
    """Compute fraction of ``inner_box`` area contained within ``outer_box``."""
    ix1 = max(float(inner_box[0]), float(outer_box[0]))
    iy1 = max(float(inner_box[1]), float(outer_box[1]))
    ix2 = min(float(inner_box[2]), float(outer_box[2]))
    iy2 = min(float(inner_box[3]), float(outer_box[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    inner_area = max(0.0, float(inner_box[2]) - float(inner_box[0])) * max(
        0.0, float(inner_box[3]) - float(inner_box[1])
    )
    return inter / inner_area if inner_area > 0.0 else 0.0


def compute_padded_crop_bbox(
    bbox_px: Sequence[int],
    slide_size: tuple[int, int],
    padding_ratio: float = 0.015,
) -> tuple[list[int], list[float]]:
    """Expand ``bbox_px`` by slide-relative padding clamped to image bounds."""
    img_w, img_h = slide_size
    if img_w <= 0 or img_h <= 0:
        raise ValueError("slide_size dimensions must be positive")
    pad_x = round(padding_ratio * img_w)
    pad_y = round(padding_ratio * img_h)
    cx1 = max(0, int(bbox_px[0]) - pad_x)
    cy1 = max(0, int(bbox_px[1]) - pad_y)
    cx2 = min(img_w, int(bbox_px[2]) + pad_x)
    cy2 = min(img_h, int(bbox_px[3]) + pad_y)
    norm = [
        round(cx1 / img_w, 6),
        round(cy1 / img_h, 6),
        round(cx2 / img_w, 6),
        round(cy2 / img_h, 6),
    ]
    return [cx1, cy1, cx2, cy2], norm


def is_extraction_crop_candidate(region: LayoutRegion) -> bool:
    """Return True if ``region`` should be cropped for financial VLM extraction."""
    return (
        region.label in CROP_LABELS
        or region.is_footnote_candidate
        or region.is_kpi_callout
    )


def _is_corner_logo_picture(bbox_xyxy: Sequence[float]) -> bool:
    """Identify small corner brand logos along top/bottom/left/right margins."""
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    area_ratio = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area_ratio >= 0.025:
        return False
    near_h_edge = x1 <= 0.12 or x2 >= 0.88
    near_v_edge = y1 <= 0.15 or y2 >= 0.85
    return near_h_edge and near_v_edge


def _is_kpi_section_header(
    region: LayoutRegion,
    higher_titles: Sequence[LayoutRegion],
) -> bool:
    """Identify numeric/KPI ``section_header`` callouts without duplicating slide titles."""
    if region.label != "section_header":
        return False
    x1, y1, x2, y2 = region.bbox_xyxy
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    if any(
        t.score > region.score and compute_box_iou(region.bbox_xyxy, t.bbox_xyxy) > 0.70
        for t in higher_titles
    ):
        return False

    if region.contained_native_text:
        has_num = bool(_NUMERIC_KPI_RE.search(region.contained_native_text))
        return has_num and (y1 >= 0.16 or width <= 0.25) and y2 <= 0.88

    # Vision-only geometry fallback: compact mid-slide callout boxes (not speaker/divider headers).
    return y1 >= 0.16 and y2 <= 0.88 and width <= 0.16 and height <= 0.25


def _is_redundant_subregion(region: LayoutRegion, peers: Sequence[LayoutRegion]) -> bool:
    """Return True if ``region`` is heavily contained inside a larger, equal/higher-score peer."""
    r_area = max(0.0, region.bbox_xyxy[2] - region.bbox_xyxy[0]) * max(
        0.0, region.bbox_xyxy[3] - region.bbox_xyxy[1]
    )
    for other in peers:
        if other.region_id == region.region_id or other.score < region.score:
            continue
        o_area = max(0.0, other.bbox_xyxy[2] - other.bbox_xyxy[0]) * max(
            0.0, other.bbox_xyxy[3] - other.bbox_xyxy[1]
        )
        if o_area < r_area:
            continue
        if (
            compute_box_iou(region.bbox_xyxy, other.bbox_xyxy) > 0.70
            or box_containment(region.bbox_xyxy, other.bbox_xyxy) > 0.85
        ):
            return True
    return False


def filter_financial_regions(
    regions: list[LayoutRegion],
    slide_size: tuple[int, int],
) -> list[LayoutRegion]:
    """Filter Heron layout detections to remove slide noise and promote KPI/footnote boxes."""
    if slide_size[0] <= 0 or slide_size[1] <= 0:
        raise ValueError("slide_size must be positive")

    headers_for_overlap = [r for r in regions if r.label in {"section_header", "title"}]
    title_regions = [r for r in regions if r.label == "title"]

    stage1: list[LayoutRegion] = []
    for region in regions:
        x1, y1, x2, y2 = region.bbox_xyxy
        area_ratio = max(0.0, x2 - x1) * max(0.0, y2 - y1)

        if region.label == "picture":
            if (
                area_ratio >= 0.85
                or area_ratio < 0.0025
                or _is_corner_logo_picture(region.bbox_xyxy)
            ):
                continue
            overlapped_by_header = any(
                hdr.score > region.score
                and (
                    compute_box_iou(region.bbox_xyxy, hdr.bbox_xyxy) > 0.65
                    or box_containment(region.bbox_xyxy, hdr.bbox_xyxy) > 0.80
                )
                for hdr in headers_for_overlap
            )
            if overlapped_by_header:
                continue

        stage1.append(region)

    # Deduplicate contained sub-tables/sub-pictures and text copies of footnotes/footers/charts.
    kept_tables = [r for r in stage1 if r.label == "table"]
    kept_pictures = [r for r in stage1 if r.label == "picture"]
    kept_footers = [r for r in stage1 if r.label in {"footnote", "page_footer"}]

    kept: list[LayoutRegion] = []
    for region in stage1:
        if region.label == "table" and _is_redundant_subregion(region, kept_tables):
            continue
        if region.label == "picture" and _is_redundant_subregion(region, kept_pictures):
            continue

        dup_of_footer = region.label == "text" and any(
            compute_box_iou(region.bbox_xyxy, fn.bbox_xyxy) > 0.75
            for fn in kept_footers
        )
        inside_visual_crop = region.label == "text" and any(
            box_containment(region.bbox_xyxy, vis.bbox_xyxy) > 0.85
            for vis in (*kept_tables, *kept_pictures)
        )
        is_fn = (
            region.label == "text"
            and region.bbox_xyxy[3] >= 0.84
            and not dup_of_footer
            and not inside_visual_crop
        )
        is_kpi = _is_kpi_section_header(region, title_regions)
        kept.append(
            region.model_copy(
                update={
                    "is_footnote_candidate": region.is_footnote_candidate or is_fn,
                    "is_kpi_callout": region.is_kpi_callout or is_kpi,
                }
            )
        )

    return kept


def is_financial_slide(regions: list[LayoutRegion]) -> bool:
    """Return True if filtered regions indicate financial content rather than cover/divider."""
    if not regions:
        return False

    has_structured_fin = any(
        r.label in {"table", "key_value_region", "footnote", "caption"}
        or r.is_footnote_candidate
        or r.is_kpi_callout
        for r in regions
    )
    if has_structured_fin:
        return True

    pic_areas = [
        max(0.0, r.bbox_xyxy[2] - r.bbox_xyxy[0]) * max(0.0, r.bbox_xyxy[3] - r.bbox_xyxy[1])
        for r in regions
        if r.label == "picture"
    ]
    substantive_pics = [a for a in pic_areas if a >= 0.03]
    text_regions = [r for r in regions if r.label == "text"]
    total_text_area = sum(
        max(0.0, r.bbox_xyxy[2] - r.bbox_xyxy[0]) * max(0.0, r.bbox_xyxy[3] - r.bbox_xyxy[1])
        for r in text_regions
    )

    if substantive_pics:
        has_title = any(r.label == "title" for r in regions)
        has_footer = any(r.label == "page_footer" for r in regions)
        looks_like_speaker_divider = (
            has_title
            and not has_footer
            and total_text_area < 0.05
            and len(text_regions) <= 4
            and max(substantive_pics) <= 0.36
        )
        return not looks_like_speaker_divider

    return total_text_area >= 0.06


def scale_and_clamp_box(
    box_px: Sequence[float],
    width: int,
    height: int,
) -> tuple[list[int], list[float]] | None:
    """Clamp pixel box to ``[0..width, 0..height]`` and normalize by ``[W, H]``.

    Returns ``None`` if the clamped box has zero area.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    x1 = max(0.0, min(float(width), float(box_px[0])))
    y1 = max(0.0, min(float(height), float(box_px[1])))
    x2 = max(0.0, min(float(width), float(box_px[2])))
    y2 = max(0.0, min(float(height), float(box_px[3])))
    if x2 <= x1 or y2 <= y1:
        return None

    px_box = [round(x1), round(y1), round(x2), round(y2)]
    if px_box[2] <= px_box[0] or px_box[3] <= px_box[1]:
        return None

    norm_box = [
        round(max(0.0, min(1.0, x1 / width)), 6),
        round(max(0.0, min(1.0, y1 / height)), 6),
        round(max(0.0, min(1.0, x2 / width)), 6),
        round(max(0.0, min(1.0, y2 / height)), 6),
    ]
    return px_box, norm_box


def class_aware_nms(
    boxes_px: Sequence[Sequence[float]],
    scores: Sequence[float],
    labels: Sequence[int | str],
    iou_threshold: float = 0.5,
) -> list[int]:
    """Run greedy per-class Non-Maximum Suppression and return kept indices."""
    by_label: dict[int | str, list[int]] = {}
    for idx, label in enumerate(labels):
        by_label.setdefault(label, []).append(idx)

    kept: list[int] = []
    for indices in by_label.values():
        ordered = sorted(indices, key=lambda i: float(scores[i]), reverse=True)
        while ordered:
            best = ordered.pop(0)
            kept.append(best)
            best_box = boxes_px[best]
            ordered = [
                cand
                for cand in ordered
                if compute_box_iou(best_box, boxes_px[cand]) < iou_threshold
            ]

    kept.sort(key=lambda i: float(scores[i]), reverse=True)
    return kept


def crop_region(
    image_path: Path | str,
    region: LayoutRegion,
    out_path: Path | str,
    padding_ratio: float = 0.015,
    max_edge: int = 1600,
    *,
    image: Image.Image | None = None,
) -> tuple[int, int]:
    """Crop ``region`` with slide-relative padding and optional downscaling.

    Preserves ``region.bbox_xyxy`` and ``region.bbox_px`` in full-slide coordinates.
    """
    if max_edge <= 0:
        raise ValueError("max_edge must be positive")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    opened_locally = image is None
    src_img = Image.open(image_path).convert("RGB") if image is None else image
    try:
        img_w, img_h = src_img.size
        crop_px, _ = compute_padded_crop_bbox(
            region.bbox_px,
            (img_w, img_h),
            padding_ratio=padding_ratio,
        )
        cx1, cy1, cx2, cy2 = crop_px
        if cx2 <= cx1 or cy2 <= cy1:
            raise ValueError(f"Invalid crop coordinates for region {region.region_id}")

        cropped = src_img.crop((cx1, cy1, cx2, cy2))
        cw, ch = cropped.size
        if max(cw, ch) > max_edge:
            scale = max_edge / float(max(cw, ch))
            new_w = max(1, round(cw * scale))
            new_h = max(1, round(ch * scale))
            cropped = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        cropped.save(dest)
        return int(cropped.width), int(cropped.height)
    finally:
        if opened_locally:
            src_img.close()


class HeronLayoutDetector:
    """CPU ONNX wrapper for ``docling-project/docling-layout-heron-onnx``."""

    def __init__(
        self,
        model_dir: Path | str,
        score_threshold: float = 0.35,
        nms_iou: float = 0.5,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.score_threshold = score_threshold
        self.nms_iou = nms_iou

        config_path = self.model_dir / "config.json"
        preproc_path = self.model_dir / "preprocessor_config.json"
        model_path = self.model_dir / "model.onnx"
        if not config_path.is_file() or not model_path.is_file():
            raise FileNotFoundError(
                f"Missing ONNX model or config.json in {self.model_dir}. "
                "Run scripts/download_models.py first."
            )

        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        self.id2label: dict[int, str] = {
            int(k): str(v) for k, v in cfg["id2label"].items()
        }

        preproc = (
            json.loads(preproc_path.read_text(encoding="utf-8"))
            if preproc_path.is_file()
            else {}
        )
        size_cfg = preproc.get("size", {})
        self.input_height = int(size_cfg.get("height", 640))
        self.input_width = int(size_cfg.get("width", 640))
        self.do_rescale = bool(preproc.get("do_rescale", False))
        self.do_normalize = bool(preproc.get("do_normalize", False))
        self.rescale_factor = float(preproc.get("rescale_factor", 1.0 / 255.0))
        self.image_mean = np.array(
            preproc.get("image_mean", [0.485, 0.456, 0.406]),
            dtype=np.float32,
        )
        self.image_std = np.array(
            preproc.get("image_std", [0.229, 0.224, 0.225]),
            dtype=np.float32,
        )

        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        inputs = {inp.name: inp for inp in self.session.get_inputs()}
        self._images_input_name = (
            "images" if "images" in inputs else self.session.get_inputs()[0].name
        )
        self._images_dtype = inputs[self._images_input_name].type
        self._has_orig_sizes = "orig_target_sizes" in inputs
        self._sizes_dtype = (
            np.int64
            if self._has_orig_sizes and "int64" in inputs["orig_target_sizes"].type
            else np.float32
        )

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        """Resize RGB slide image to model NCHW tensor matching ONNX input dtype."""
        resized = image.resize(
            (self.input_width, self.input_height),
            Image.Resampling.BILINEAR,
        )
        arr = np.asarray(resized)
        if "uint8" in self._images_dtype:
            return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.uint8)

        arr_f = arr.astype(np.float32)
        if self.do_rescale:
            arr_f = arr_f * self.rescale_factor
        if self.do_normalize:
            arr_f = (arr_f - self.image_mean) / self.image_std
        return np.transpose(arr_f, (2, 0, 1))[None, ...].astype(np.float32)

    def detect(
        self,
        image_path: Path | str,
        *,
        deck_id: str,
        slide_index: int,
        image: Image.Image | None = None,
    ) -> list[LayoutRegion]:
        """Run CPU Heron inference on a slide image and return NMS-filtered regions."""
        opened_locally = image is None
        src_img = Image.open(image_path).convert("RGB") if image is None else image
        try:
            width, height = src_img.size
            tensor = self._preprocess(src_img)
        finally:
            if opened_locally:
                src_img.close()

        feed: dict[str, np.ndarray] = {self._images_input_name: tensor}
        if self._has_orig_sizes:
            # Verified live: RT-DETR ONNX expects [width, height] order.
            feed["orig_target_sizes"] = np.array([[width, height]], dtype=self._sizes_dtype)

        labels_out, boxes_out, scores_out = self.session.run(None, feed)
        raw_labels = labels_out[0]
        raw_boxes = boxes_out[0]
        raw_scores = scores_out[0]

        cand_px: list[list[int]] = []
        cand_norm: list[list[float]] = []
        cand_scores: list[float] = []
        cand_labels: list[str] = []

        for lbl_id, box_raw, score_raw in zip(raw_labels, raw_boxes, raw_scores, strict=True):
            score = float(score_raw)
            if score < self.score_threshold:
                continue
            scaled = scale_and_clamp_box(box_raw, width=width, height=height)
            if scaled is None:
                continue
            px_box, norm_box = scaled
            label_name = self.id2label.get(int(lbl_id), str(int(lbl_id)))
            cand_px.append(px_box)
            cand_norm.append(norm_box)
            cand_scores.append(score)
            cand_labels.append(label_name)

        if not cand_px:
            return []

        kept_indices = class_aware_nms(
            cand_px,
            cand_scores,
            cand_labels,
            iou_threshold=self.nms_iou,
        )
        regions: list[LayoutRegion] = []
        for rank, idx in enumerate(kept_indices, start=1):
            label_name = cand_labels[idx]
            regions.append(
                LayoutRegion(
                    region_id=f"{deck_id}_s{slide_index:03d}_r{rank:02d}_{label_name}",
                    deck_id=deck_id,
                    slide_index=slide_index,
                    label=label_name,
                    score=round(cand_scores[idx], 6),
                    bbox_xyxy=cand_norm[idx],
                    bbox_px=cand_px[idx],
                )
            )
        return regions
