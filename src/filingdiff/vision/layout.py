"""Local CPU slide layout detection and region cropping using Heron ONNX."""

from __future__ import annotations

import json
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
        pad_x = round(padding_ratio * img_w)
        pad_y = round(padding_ratio * img_h)

        x1, y1, x2, y2 = region.bbox_px
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(img_w, x2 + pad_x)
        cy2 = min(img_h, y2 + pad_y)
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
