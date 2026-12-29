"""Local CPU layout detection, region cropping, and bar-chart geometry checks."""

from filingdiff.vision.chart_geometry import ChartGeometryResult, analyze_bar_chart
from filingdiff.vision.layout import (
    CROP_LABELS,
    HeronLayoutDetector,
    LayoutRegion,
    class_aware_nms,
    compute_box_iou,
    crop_region,
    scale_and_clamp_box,
)
from filingdiff.vision.visual_index import (
    DEFAULT_COLLECTION,
    DEFAULT_MODEL_NAME,
    EmbeddingCache,
    SlideEmbeddingRecord,
    VisualSearchHit,
    VisualSlideStore,
    build_colqwen2_collection_config,
    compute_maxsim,
    estimate_storage_bytes,
    make_query_cache_key,
    make_slide_cache_key,
)

__all__ = [
    "CROP_LABELS",
    "DEFAULT_COLLECTION",
    "DEFAULT_MODEL_NAME",
    "ChartGeometryResult",
    "EmbeddingCache",
    "HeronLayoutDetector",
    "LayoutRegion",
    "SlideEmbeddingRecord",
    "VisualSearchHit",
    "VisualSlideStore",
    "analyze_bar_chart",
    "build_colqwen2_collection_config",
    "class_aware_nms",
    "compute_box_iou",
    "compute_maxsim",
    "crop_region",
    "estimate_storage_bytes",
    "make_query_cache_key",
    "make_slide_cache_key",
    "scale_and_clamp_box",
]
