"""Evaluation schemas, deterministic scorer, and synthetic perturbation harness."""

from filingdiff.evals.perturb import (
    TruncatedChartArtifact,
    apply_digit_mutation,
    apply_strip_non_gaap_label,
    generate_truncated_chart_pair,
)
from filingdiff.evals.retrieval import (
    RetrievalEvalQuery,
    bm25_rank_slides,
    bm25_search_manifest,
    compute_mrr_at_k,
    compute_recall_at_k,
    load_retrieval_eval_jsonl,
    save_retrieval_eval_jsonl,
)
from filingdiff.evals.schemas import (
    GaapBasis,
    GoldenClaim,
    PredictedClaim,
    SourceKind,
    VerdictClass,
)
from filingdiff.evals.scorer import (
    ClassMetrics,
    EvalReport,
    bbox_iou,
    load_golden_jsonl,
    save_golden_jsonl,
    score_predictions,
    values_match,
)

__all__ = [
    "ClassMetrics",
    "EvalReport",
    "GaapBasis",
    "GoldenClaim",
    "PredictedClaim",
    "RetrievalEvalQuery",
    "SourceKind",
    "TruncatedChartArtifact",
    "VerdictClass",
    "apply_digit_mutation",
    "apply_strip_non_gaap_label",
    "bbox_iou",
    "bm25_rank_slides",
    "bm25_search_manifest",
    "compute_mrr_at_k",
    "compute_recall_at_k",
    "generate_truncated_chart_pair",
    "load_golden_jsonl",
    "load_retrieval_eval_jsonl",
    "save_golden_jsonl",
    "save_retrieval_eval_jsonl",
    "score_predictions",
    "values_match",
]
