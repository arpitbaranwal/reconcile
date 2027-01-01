"""Pydantic v2 request and response schemas for the FilingDiff FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from filingdiff.reconcile.schemas import AuditVerdict


class HealthResponse(BaseModel):
    """Service health and dependency readiness payload."""

    status: Literal["ok", "degraded"]
    duckdb_ready: bool
    sqlite_ready: bool
    qdrant_reachable: bool
    langfuse_enabled: bool
    available_decks: int = Field(ge=0)
    version: str
    live_upload_enabled: bool


class DeckSummary(BaseModel):
    """Summary card metadata for an audited presentation deck."""

    deck_id: str
    ticker: str
    slide_count: int = Field(ge=0)
    deck_sha256: str | None = None
    source_kind: Literal["REAL", "PERTURBED"]
    total_claims: int = Field(ge=0)
    verdict_counts: dict[str, int] = Field(default_factory=dict)
    high_severity_count: int = Field(ge=0)
    slide_indices: list[int] = Field(default_factory=list)


class DecksResponse(BaseModel):
    """List of available presentation decks."""

    decks: list[DeckSummary] = Field(default_factory=list)
    total_decks: int = Field(ge=0)


class SlideMetadataItem(BaseModel):
    """Rendered slide dimensions, image route, and claim count."""

    slide_index: int = Field(ge=1)
    width: int | None = None
    height: int | None = None
    image_url: str
    claims_count: int = Field(ge=0)
    source_deck_id: str | None = None
    label: str | None = None
    perturbation_category: str | None = None


class AuditedClaimItem(AuditVerdict):
    """API verdict item enriched with resolved display slide index and image route."""

    image_url: str
    display_slide_index: int = Field(ge=1)
    perturbation_category: str | None = None


class DeckAuditResponse(BaseModel):
    """Full or filtered audit response for one presentation deck."""

    deck_id: str
    ticker: str
    source_kind: Literal["REAL", "PERTURBED"]
    total_claims: int = Field(ge=0)
    filtered_claims: int = Field(ge=0)
    verdict_counts: dict[str, int] = Field(default_factory=dict)
    severity_counts: dict[str, int] = Field(default_factory=dict)
    slides: list[SlideMetadataItem] = Field(default_factory=list)
    verdicts: list[AuditedClaimItem] = Field(default_factory=list)


class OpsRunSummary(BaseModel):
    """Single recent audit run record from telemetry JSONL."""

    run_id: str | None = None
    trace_id: str | None = None
    timestamp: str | None = None
    deck_id: str | None = None
    ticker: str | None = None
    mode: str = "stream"
    claims_audited: int = 0
    p50_claim_latency_ms: float = 0.0
    p95_claim_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    cache_hits: int = 0
    verdict_counts: dict[str, int] = Field(default_factory=dict)
    hop_counts: dict[str, int] = Field(default_factory=dict)


class CumulativeTokenUsage(BaseModel):
    """Aggregated token counts across recorded audit runs."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class OpsMetricsResponse(BaseModel):
    """Aggregated LLMOps telemetry returned by ``GET /api/ops/metrics``."""

    total_runs: int = 0
    total_claims_audited: int = 0
    verdict_breakdown: dict[str, int] = Field(default_factory=dict)
    hop_distribution: dict[str, int] = Field(default_factory=dict)
    p50_claim_latency_ms: float = 0.0
    p95_claim_latency_ms: float = 0.0
    cache_hit_rate: float = 0.0
    cumulative_tokens: CumulativeTokenUsage = Field(default_factory=CumulativeTokenUsage)
    langfuse_enabled: bool = False
    langfuse_base_url: str | None = None
    recent_runs: list[OpsRunSummary] = Field(default_factory=list)


class UploadAuditResponse(BaseModel):
    """Audit result returned by ``POST /api/audits/upload``."""

    deck_id: str
    ticker: str
    slides_processed: int = Field(ge=0)
    total_claims: int = Field(ge=0)
    verdict_counts: dict[str, int] = Field(default_factory=dict)
    trace_id: str
    verdicts: list[AuditVerdict] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IssuerCoverageItem(BaseModel):
    """Database-verified SEC filing and XBRL coverage stats for one public issuer."""

    ticker: str
    company_name: str
    filings_count: int = Field(ge=0)
    ten_k_count: int = Field(ge=0)
    ten_q_count: int = Field(ge=0)
    eight_k_count: int = Field(ge=0)
    latest_period_end: str | None = None
    latest_filing_date: str | None = None
    xbrl_facts_count: int = Field(ge=0)
    narrative_chunks_count: int = Field(ge=0)
    deck_id: str | None = None
    deck_slide_count: int = Field(ge=0)


class FilingsCoverageResponse(BaseModel):
    """Aggregated issuer filing coverage hydrated directly from DuckDB & SQLite."""

    total_companies: int = Field(ge=0)
    total_filings: int = Field(ge=0)
    total_xbrl_facts: int = Field(ge=0)
    total_narrative_chunks: int = Field(ge=0)
    issuers: list[IssuerCoverageItem] = Field(default_factory=list)


class TickerMatchItem(BaseModel):
    """Single ticker autocomplete result from cached SEC company_tickers.json."""

    ticker: str
    title: str
    cik_str: str


class TickerSearchResponse(BaseModel):
    """Autocomplete response for ``GET /api/tickers/search``."""

    query: str
    results: list[TickerMatchItem] = Field(default_factory=list)


class ThumbnailPreviewItem(BaseModel):
    """Compact low-res JPEG preview thumbnail returned by PDF inspect."""

    slide_index: int = Field(ge=1)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    data_url: str


class InspectPdfResponse(BaseModel):
    """Stage 1 inspect result containing draft slot and page thumbnails."""

    draft_id: str
    page_count: int = Field(ge=1)
    thumbnails: list[ThumbnailPreviewItem] = Field(default_factory=list)


class SessionDeleteResponse(BaseModel):
    """Result of deleting a temporary session directory."""

    deleted: bool
    session_id: str
