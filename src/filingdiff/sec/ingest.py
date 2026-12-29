"""SEC EDGAR ingestion pipeline for 10-K, 10-Q, and earnings 8-K filings."""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

import edgar
import pandas as pd
from dotenv import find_dotenv, load_dotenv
from edgar.xbrl.standardization import get_default_store

from filingdiff.models import FilingRecord, FormType, NarrativeChunk, XBRLFactRecord
from filingdiff.sec.store import SecTruthStore

logger = logging.getLogger(__name__)

_PRIMARY_STATEMENT_TYPES = frozenset(
    {
        "IncomeStatement",
        "BalanceSheet",
        "CashFlowStatement",
        "StatementOfEquity",
        "ComprehensiveIncome",
    }
)
_RECOVERABLE_ERRORS = (
    AttributeError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


def configure_edgar() -> str:
    """Load ``EDGAR_IDENTITY`` from ``.env``/environment and configure ``edgar``."""
    dotenv_path = find_dotenv(usecwd=True)
    if not dotenv_path:
        repo_env = Path(__file__).resolve().parents[3] / ".env"
        if repo_env.is_file():
            dotenv_path = str(repo_env)
    if dotenv_path:
        load_dotenv(dotenv_path)

    identity = os.environ.get("EDGAR_IDENTITY", "").strip()
    if not identity:
        raise RuntimeError(
            "EDGAR_IDENTITY is not set. Set it in your environment or .env file."
        )
    edgar.set_identity(identity)
    return identity


def _parse_date(value: Any) -> date | None:
    """Coerce a date, datetime, ISO string, or null value into ``datetime.date``."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"nat", "nan", "none"}:
        return None
    for fmt in ("%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _clean_narrative_text(text: str) -> str:
    """Normalize whitespace and non-breaking spaces in extracted filing narrative."""
    normalized = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def chunk_text(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> list[str]:
    """Split narrative text into overlapping chunks near whitespace boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    cleaned = _clean_narrative_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)
    while start < total_len:
        end = min(start + chunk_size, total_len)
        if end < total_len:
            split_floor = start + (chunk_size // 2)
            for sep in ("\n\n", "\n", " "):
                pos = cleaned.rfind(sep, split_floor, end)
                if pos > split_floor:
                    end = pos
                    break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break

        next_start = max(end - overlap, start + 1)
        if next_start > 0 and next_start < total_len and not cleaned[next_start - 1].isspace():
            ws_pos = cleaned.find(" ", next_start, min(next_start + 40, total_len))
            if ws_pos != -1 and ws_pos + 1 < end:
                next_start = ws_pos + 1
        start = next_start
    return chunks


def _decimals_rank(decimals: str | None) -> float:
    """Rank XBRL ``decimals`` so higher-precision values win deduplication."""
    if not decimals:
        return -1_000_000.0
    upper = decimals.strip().upper()
    if upper == "INF":
        return 1_000_000.0
    try:
        return float(int(upper))
    except ValueError:
        return -1_000_000.0


def _fact_priority(fact: XBRLFactRecord) -> tuple[float, int]:
    """Return comparison tuple prioritizing precision, then primary statements."""
    stmt_bonus = 1 if fact.statement_type in _PRIMARY_STATEMENT_TYPES else 0
    return (_decimals_rank(fact.decimals), stmt_bonus)


def _clean_str(value: Any) -> str | None:
    """Convert scalar DataFrame cell to stripped string or None."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    text = str(value).strip()
    return text or None


def _try_call(fn: Callable[[], Any], context: str) -> Any:
    """Invoke ``fn`` and return None while logging recoverable lookup failures."""
    try:
        return fn()
    except _RECOVERABLE_ERRORS as exc:
        logger.debug("%s failed: %s", context, exc)
        return None


def extract_xbrl_facts(
    filing: Any,
    ticker: str,
    form_type: FormType,
    filing_date: date,
) -> list[XBRLFactRecord]:
    """Extract and deduplicate numeric XBRL facts from a 10-K or 10-Q filing."""
    xbrl = filing.xbrl()
    if xbrl is None:
        return []

    df = xbrl.facts.query().with_dimensions().to_dataframe()
    if df is None or df.empty:
        return []

    dim_cols = sorted(col for col in df.columns if col.startswith("dim_"))
    std_store = get_default_store()
    std_cache: dict[str, str | None] = {}

    best_by_key: dict[tuple[str, str, date | None, date, str], XBRLFactRecord] = {}
    accession_no = str(filing.accession_no)

    for row in df.to_dict("records"):
        is_nil = row.get("is_nil")
        if is_nil is not None and not pd.isna(is_nil) and bool(is_nil):
            continue

        raw_num = row.get("numeric_value")
        if raw_num is None or pd.isna(raw_num):
            continue
        numeric_value = float(raw_num)
        if not math.isfinite(numeric_value):
            continue

        concept = _clean_str(row.get("concept"))
        if not concept:
            continue

        period_type_raw = (_clean_str(row.get("period_type")) or "").lower()
        if period_type_raw == "instant":
            period_type = "instant"
            period_start: date | None = None
            period_end = _parse_date(row.get("period_instant")) or _parse_date(
                row.get("period_end")
            )
            if period_end is None:
                continue
            duration_days: int | None = None
        elif period_type_raw == "duration":
            period_type = "duration"
            period_start = _parse_date(row.get("period_start"))
            period_end = _parse_date(row.get("period_end"))
            if period_start is None or period_end is None:
                continue
            duration_days = (period_end - period_start).days
        else:
            continue

        dims: dict[str, str] = {}
        for col in dim_cols:
            dim_val = _clean_str(row.get(col))
            if dim_val is not None:
                dims[col[4:]] = dim_val

        row_is_dim = row.get("is_dimensioned")
        flagged_dim = bool(row_is_dim) if row_is_dim is not None and not pd.isna(row_is_dim) else False
        if not dims and flagged_dim:
            dim_axis = _clean_str(row.get("dimension"))
            dim_member = _clean_str(row.get("member"))
            if dim_axis is not None:
                dims[dim_axis] = dim_member or ""

        is_dimensional = bool(dims) or flagged_dim
        dimensions_json = json.dumps(dims, sort_keys=True, separators=(",", ":"))

        if concept not in std_cache:
            std_cache[concept] = _try_call(
                lambda c=concept: std_store.get_standard_concept(c),
                f"get_standard_concept({concept})",
            )

        unit = _clean_str(row.get("currency")) or _clean_str(row.get("unit_ref"))
        fact = XBRLFactRecord(
            accession_no=accession_no,
            ticker=ticker,
            form_type=form_type,
            filing_date=filing_date,
            concept=concept,
            standard_concept=std_cache[concept],
            label=_clean_str(row.get("label")),
            statement_type=_clean_str(row.get("statement_type")),
            numeric_value=numeric_value,
            unit=unit,
            decimals=_clean_str(row.get("decimals")),
            period_type=period_type,  # type: ignore[arg-type]
            period_start=period_start,
            period_end=period_end,
            duration_days=duration_days,
            is_dimensional=is_dimensional,
            dimensions_json=dimensions_json,
        )

        dedup_key = (concept, period_type, period_start, period_end, dimensions_json)
        existing = best_by_key.get(dedup_key)
        if existing is None or _fact_priority(fact) > _fact_priority(existing):
            best_by_key[dedup_key] = fact

    return list(best_by_key.values())


def extract_mda_text(filing: Any, form_type: FormType) -> str | None:
    """Extract MD&A narrative text from a 10-K or 10-Q filing with fallbacks."""
    report = _try_call(filing.obj, f"{filing.accession_no}.obj()")
    if report is None:
        return None

    lookups: list[Callable[[], Any]] = []
    if form_type == "10-K":
        lookups.extend(
            [
                lambda: getattr(report, "management_discussion", None),
                lambda: report["Item 7"],
                lambda: report["ITEM 7"],
            ]
        )
        if hasattr(report, "get_item_with_part"):
            lookups.append(lambda: report.get_item_with_part("Part II", "Item 7"))
        target_keys = ("part_ii_item_7", "item_7", "Item 7")
    else:
        if hasattr(report, "get_item_with_part"):
            lookups.append(lambda: report.get_item_with_part("Part I", "Item 2"))
        lookups.extend(
            [
                lambda: report["Part I, Item 2"],
                lambda: getattr(report, "management_discussion", None),
            ]
        )
        target_keys = ("part_i_item_2", "Item 2")

    for lookup in lookups:
        candidate = _try_call(lookup, f"{filing.accession_no} MD&A lookup")
        if isinstance(candidate, str) and candidate.strip():
            return candidate

    sections = _try_call(lambda: getattr(report, "sections", None) or {}, "sections") or {}
    for key in target_keys:
        if key in sections:
            section_text = _try_call(sections[key].text, f"section[{key}].text()")
            if isinstance(section_text, str) and section_text.strip():
                return section_text
    return None


def extract_8k_press_release_texts(filing: Any) -> list[str]:
    """Extract earnings press release exhibit text from an 8-K filing when present."""
    eightk = _try_call(filing.obj, f"{filing.accession_no}.obj()")
    if eightk is None:
        return []

    items = getattr(eightk, "items", None) or []
    has_item_202 = any("2.02" in str(item) for item in items)
    has_pr = bool(getattr(eightk, "has_press_release", False))
    press_releases = getattr(eightk, "press_releases", None)

    if not has_pr and not (has_item_202 and press_releases is not None):
        return []

    texts: list[str] = []
    if press_releases is not None:
        for idx in range(len(press_releases)):
            pr = press_releases[idx]
            if pr is None:
                continue
            for method_name in ("text", "to_markdown"):
                method = getattr(pr, method_name, None)
                if callable(method):
                    raw = _try_call(method, f"{filing.accession_no} pr[{idx}].{method_name}()")
                    if isinstance(raw, str) and raw.strip():
                        texts.append(raw)
                        break
    return texts


def _build_chunks(
    *,
    accession_no: str,
    ticker: str,
    form_type: FormType,
    filing_date: date,
    section: str,
    texts: list[str],
) -> list[NarrativeChunk]:
    """Chunk one or more section texts into sequential ``NarrativeChunk`` models."""
    chunks: list[NarrativeChunk] = []
    chunk_index = 0
    for raw_text in texts:
        for piece in chunk_text(raw_text):
            chunks.append(
                NarrativeChunk(
                    chunk_id=NarrativeChunk.make_chunk_id(
                        accession_no=accession_no,
                        section=section,
                        chunk_index=chunk_index,
                        text=piece,
                    ),
                    accession_no=accession_no,
                    ticker=ticker,
                    form_type=form_type,
                    filing_date=filing_date,
                    section=section,
                    chunk_index=chunk_index,
                    text=piece,
                )
            )
            chunk_index += 1
    return chunks


def _fetch_latest_filings(company: edgar.Company, form: FormType, count: int) -> list[Any]:
    """Fetch up to ``count`` latest filings for ``form`` without amendments."""
    if count <= 0:
        return []
    filings_obj = company.get_filings(form=form, amendments=False)
    if filings_obj is None or len(filings_obj) == 0:
        return []
    latest = filings_obj.latest(count)
    if latest is None:
        return []
    if hasattr(latest, "accession_no"):
        return [latest]
    return list(latest)


def ingest_company(
    ticker: str,
    store: SecTruthStore,
    num_10k: int = 2,
    num_10q: int = 4,
    num_8k: int = 4,
    force: bool = False,
) -> dict[str, Any]:
    """Ingest recent 10-K, 10-Q, and earnings 8-K filings for ``ticker`` into ``store``."""
    configure_edgar()
    clean_ticker = ticker.strip().upper()
    company = edgar.Company(clean_ticker)
    cik = str(company.cik).zfill(10)
    company_name = str(company.name)

    filings_processed = 0
    filings_ingested = 0
    filings_skipped = 0
    facts_ingested = 0
    chunks_ingested = 0
    errors: list[str] = []

    form_plan: list[tuple[FormType, int]] = [
        ("10-K", num_10k),
        ("10-Q", num_10q),
        ("8-K", num_8k),
    ]

    for form_type, count in form_plan:
        for filing in _fetch_latest_filings(company, form_type, count):
            filings_processed += 1
            accession_no = str(filing.accession_no)

            if not force and store.has_filing(accession_no):
                filings_skipped += 1
                continue

            # Isolate third-party HTTP/XML/XBRL errors per filing so one bad filing
            # never aborts the rest of the company ingestion batch.
            try:
                filing_date = _parse_date(filing.filing_date)
                if filing_date is None:
                    raise ValueError(f"Invalid filing_date for {accession_no}")

                period_of_report = _parse_date(getattr(filing, "period_of_report", None))
                record = FilingRecord(
                    ticker=clean_ticker,
                    cik=cik,
                    company_name=company_name,
                    form_type=form_type,
                    accession_no=accession_no,
                    filing_date=filing_date,
                    period_of_report=period_of_report,
                )

                facts: list[XBRLFactRecord] = []
                chunks: list[NarrativeChunk] = []

                if form_type in ("10-K", "10-Q"):
                    try:
                        facts = extract_xbrl_facts(
                            filing=filing,
                            ticker=clean_ticker,
                            form_type=form_type,
                            filing_date=filing_date,
                        )
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"{accession_no} XBRL extraction failed: {exc}")

                    mda_text = extract_mda_text(filing, form_type)
                    if mda_text:
                        chunks = _build_chunks(
                            accession_no=accession_no,
                            ticker=clean_ticker,
                            form_type=form_type,
                            filing_date=filing_date,
                            section="MDA",
                            texts=[mda_text],
                        )
                elif form_type == "8-K":
                    pr_texts = extract_8k_press_release_texts(filing)
                    if pr_texts:
                        chunks = _build_chunks(
                            accession_no=accession_no,
                            ticker=clean_ticker,
                            form_type=form_type,
                            filing_date=filing_date,
                            section="8K_EX99_1",
                            texts=pr_texts,
                        )

                store.upsert_filing(record, facts, chunks)
                filings_ingested += 1
                facts_ingested += len(facts)
                chunks_ingested += len(chunks)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{accession_no} ({form_type}) failed: {exc}")

    return {
        "ticker": clean_ticker,
        "filings_processed": filings_processed,
        "filings_ingested": filings_ingested,
        "filings_skipped": filings_skipped,
        "facts_ingested": facts_ingested,
        "chunks_ingested": chunks_ingested,
        "errors": errors,
        "store_stats": store.get_stats(clean_ticker),
    }
