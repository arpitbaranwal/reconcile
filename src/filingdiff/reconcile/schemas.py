"""Pydantic v2 contracts for Track C deterministic reconciliation and audit citations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from filingdiff.evals.schemas import VerdictClass

CitationSourceType = Literal[
    "SLIDE_BBOX",
    "XBRL_FACT",
    "SEC_MDA",
    "SEC_8K_EX99",
    "APPENDIX_SLIDE",
    "CHART_GEOMETRY",
]

AuditSeverity = Literal["INFO", "WARNING", "HIGH"]


class EvidenceCitation(BaseModel):
    """Auditable source pointer tying a claim or verdict to SEC filings or slide pixels."""

    source_type: CitationSourceType
    label: str
    snippet: str
    accession_no: str | None = None
    xbrl_concept: str | None = None
    slide_index: int | None = None
    bbox_xyxy: list[float] | None = None


class MathProof(BaseModel):
    """Deterministic Python calculation record emitted by the AST-safe math sandbox."""

    expression: str
    inputs: dict[str, float]
    computed_value: float
    expected_value: float | None = None
    residual: float | None = None
    passed: bool


class AuditVerdict(BaseModel):
    """Final reconciled verdict for a single slide claim with proof and citations."""

    claim_id: str
    deck_id: str
    ticker: str
    slide_index: int = Field(ge=1)
    bbox_xyxy: list[float] | None = None
    metric_name: str
    raw_text: str
    claimed_value: float
    claimed_unit: str
    claimed_scale: str
    period_label: str | None = None
    xbrl_value: float | None = None
    xbrl_concept: str | None = None
    xbrl_accession_no: str | None = None
    verdict: VerdictClass
    severity: AuditSeverity
    warnings: list[str] = Field(default_factory=list)
    rationale: str
    python_proof: MathProof | None = None
    citations: list[EvidenceCitation] = Field(default_factory=list)
    hops_used: int = Field(default=0, ge=0)
    trace_events: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
