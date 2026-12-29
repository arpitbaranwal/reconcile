"""Pydantic v2 structured schemas for Vision-Language slide claim extraction."""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ClaimUnit = Literal["USD", "PERCENT", "USD_PER_SHARE", "COUNT", "BPS", "RATIO", "OTHER"]
ClaimScale = Literal["ONE", "THOUSAND", "MILLION", "BILLION", "PERCENT", "BPS"]
ExtractedGaapBasis = Literal["GAAP", "NON_GAAP", "OPERATIONAL_KPI", "GUIDANCE", "UNSPECIFIED"]


def make_extracted_claim_id(
    *,
    deck_id: str,
    slide_index: int,
    source_region_id: str | None,
    metric_name: str,
    numeric_value: float,
    period_label: str | None,
    occurrence: int = 0,
) -> str:
    """Build a deterministic SHA-256 prefix claim identifier."""
    canonical = (
        f"{deck_id}|{slide_index}|{source_region_id or ''}|"
        f"{metric_name.strip().lower()}|{numeric_value:.6g}|"
        f"{(period_label or '').strip().lower()}|{occurrence}"
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class ChartBarItem(BaseModel):
    """Single bar datum extracted visually from a bar chart."""

    label: str
    value: float
    unit: str | None = None


class ExtractedClaim(BaseModel):
    """Structured financial or operational claim extracted purely from slide imagery."""

    claim_id: str
    deck_id: str
    ticker: str
    slide_index: int = Field(ge=1)
    source_region_id: str | None = None
    bbox_xyxy: list[float] | None = None
    raw_text: str
    metric_name: str
    numeric_value: float
    unit: ClaimUnit
    scale: ClaimScale
    period_label: str | None = None
    gaap_basis: ExtractedGaapBasis
    is_explicitly_labeled_non_gaap: bool
    footnote_markers: list[str] = Field(default_factory=list)
    footnote_text: str | None = None
    chart_series: list[ChartBarItem] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("ticker")
    @classmethod
    def _normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()


class SlideExtractionResult(BaseModel):
    """Per-slide VLM extraction bundle with latency, token, retry, and cache metadata."""

    deck_id: str
    slide_index: int = Field(ge=1)
    model_id: str
    prompt_version: str
    claims: list[ExtractedClaim] = Field(default_factory=list)
    slide_footnotes: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    json_retries: int = Field(default=0, ge=0)
    cached: bool = False


class VLMRawClaim(BaseModel):
    """Strict JSON schema returned by the VLM for each extracted claim before hydration."""

    source_region_id: str | None = None
    raw_text: str
    metric_name: str
    numeric_value: float
    unit: ClaimUnit
    scale: ClaimScale
    period_label: str | None = None
    gaap_basis: ExtractedGaapBasis
    is_explicitly_labeled_non_gaap: bool
    footnote_markers: list[str] = Field(default_factory=list)
    footnote_text: str | None = None
    chart_series: list[ChartBarItem] = Field(default_factory=list)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class VLMSlidePayload(BaseModel):
    """Top-level JSON schema enforced on the VLM response per slide."""

    claims: list[VLMRawClaim] = Field(default_factory=list)
    slide_footnotes: list[str] = Field(default_factory=list)
