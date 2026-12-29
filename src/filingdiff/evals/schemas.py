"""Pydantic v2 evaluation contracts for golden claims and model predictions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

VerdictClass = Literal[
    "VERIFIED_MATCH",
    "BENIGN_ROUNDING",
    "RECONCILED_NON_GAAP",
    "UNRECONCILED_NON_GAAP",
    "PERIOD_OR_BASIS_MISMATCH",
    "RESTATED_HISTORICAL",
    "ARITHMETIC_ERROR",
    "VISUAL_DISTORTION",
    "MDA_VERIFIED",
    "FORWARD_GUIDANCE_UNVERIFIABLE",
    "OUT_OF_FILING_SCOPE",
]

GaapBasis = Literal["GAAP", "NON_GAAP", "OPERATIONAL_KPI", "GUIDANCE"]
SourceKind = Literal["REAL", "SYNTHETIC_PERTURBATION"]

DISCREPANCY_VERDICTS: frozenset[str] = frozenset(
    {
        "UNRECONCILED_NON_GAAP",
        "PERIOD_OR_BASIS_MISMATCH",
        "RESTATED_HISTORICAL",
        "ARITHMETIC_ERROR",
        "VISUAL_DISTORTION",
    }
)

BENIGN_OR_ABSTAIN_VERDICTS: frozenset[str] = frozenset(
    {
        "VERIFIED_MATCH",
        "BENIGN_ROUNDING",
        "RECONCILED_NON_GAAP",
        "MDA_VERIFIED",
        "FORWARD_GUIDANCE_UNVERIFIABLE",
        "OUT_OF_FILING_SCOPE",
    }
)


def _validate_bbox(value: list[float] | None) -> list[float] | None:
    """Validate normalized [x1, y1, x2, y2] bounding box coordinates in [0, 1]."""
    if value is None:
        return None
    if len(value) != 4:
        raise ValueError("bbox_xyxy must contain exactly 4 coordinates [x1, y1, x2, y2]")
    x1, y1, x2, y2 = (float(coord) for coord in value)
    if not (0.0 <= x1 <= x2 <= 1.0 and 0.0 <= y1 <= y2 <= 1.0):
        raise ValueError(f"bbox_xyxy coordinates must satisfy 0 <= x1<=x2 <= 1 and y: {value}")
    return [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)]


class GoldenClaim(BaseModel):
    """Ground-truth slide claim for Track B/C evaluation and perturbation testing."""

    claim_id: str
    deck_id: str
    ticker: str
    slide_index: int = Field(ge=1)
    bbox_xyxy: list[float] | None = None
    claim_text: str
    expected_metric: str
    expected_value: float | None = None
    expected_unit: str | None = None
    period_end: str | None = None
    gaap_basis: GaapBasis
    expected_verdict: VerdictClass
    source_kind: SourceKind
    perturbation_type: str | None = None
    notes: str = ""

    @field_validator("ticker")
    @classmethod
    def _normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("bbox_xyxy")
    @classmethod
    def _check_bbox(cls, value: list[float] | None) -> list[float] | None:
        return _validate_bbox(value)


class PredictedClaim(BaseModel):
    """Model output for a single extracted and reconciled slide claim."""

    claim_id: str
    slide_index: int = Field(ge=1)
    bbox_xyxy: list[float] | None = None
    extracted_value: float | None = None
    predicted_verdict: VerdictClass
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    extracted_metric: str | None = None

    @field_validator("bbox_xyxy")
    @classmethod
    def _check_bbox(cls, value: list[float] | None) -> list[float] | None:
        return _validate_bbox(value)
