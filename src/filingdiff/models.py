"""Pydantic v2 data contracts for the Track A deterministic SEC truth store."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

FormType = Literal["10-K", "10-Q", "8-K"]
PeriodType = Literal["instant", "duration"]


class FilingRecord(BaseModel):
    """Metadata for a single ingested SEC filing."""

    ticker: str
    cik: str
    company_name: str
    form_type: FormType
    accession_no: str
    filing_date: date
    period_of_report: date | None = None

    @field_validator("ticker")
    @classmethod
    def _normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()


class XBRLFactRecord(BaseModel):
    """Normalized numeric XBRL fact extracted from a 10-K or 10-Q filing."""

    accession_no: str
    ticker: str
    form_type: FormType
    filing_date: date
    concept: str
    standard_concept: str | None = None
    label: str | None = None
    statement_type: str | None = None
    numeric_value: float
    unit: str | None = None
    decimals: str | None = None
    period_type: PeriodType
    period_start: date | None = None
    period_end: date
    duration_days: int | None = None
    is_dimensional: bool
    dimensions_json: str = Field(default="{}")

    @field_validator("ticker")
    @classmethod
    def _normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("dimensions_json")
    @classmethod
    def _canonicalize_dimensions_json(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            return "{}"
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            msg = "dimensions_json must encode a JSON object"
            raise TypeError(msg)
        return json.dumps(parsed, sort_keys=True, separators=(",", ":"))


class NarrativeChunk(BaseModel):
    """Chunked filing narrative section (MD&A, 8-K press release, or footnote)."""

    chunk_id: str
    accession_no: str
    ticker: str
    form_type: FormType
    filing_date: date
    section: str
    chunk_index: int
    text: str

    @field_validator("ticker")
    @classmethod
    def _normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()

    @staticmethod
    def make_chunk_id(accession_no: str, section: str, chunk_index: int, text: str) -> str:
        """Compute a deterministic SHA-256 prefix ID for a narrative chunk."""
        payload = f"{accession_no}:{section}:{chunk_index}:{text}".encode()
        return hashlib.sha256(payload).hexdigest()[:16]


class RestatementRecord(BaseModel):
    """Detected numeric restatement of an identical XBRL fact across filings."""

    concept: str
    period_start: date | None = None
    period_end: date
    original_accession_no: str
    original_filing_date: date
    original_value: float
    latest_accession_no: str
    latest_filing_date: date
    latest_value: float
    delta: float
    pct_change: float | None = None
