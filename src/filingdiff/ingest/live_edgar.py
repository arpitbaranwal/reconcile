"""Lightweight async SEC EDGAR fetcher building isolated per-session DuckDB truth stores."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from filingdiff.models import FilingRecord, XBRLFactRecord
from filingdiff.sec.store import SecTruthStore

SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik10}.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"

TICKER_CACHE_TTL_SECONDS = 86_400
DEFAULT_MAX_RPS = 5.0
DEFAULT_CUTOFF_YEARS = 3

_SUPPORTED_FORMS: dict[str, Literal["10-K", "10-Q", "8-K"]] = {
    "10-K": "10-K",
    "10-K/A": "10-K",
    "10-Q": "10-Q",
    "10-Q/A": "10-Q",
    "8-K": "8-K",
    "8-K/A": "8-K",
}


class SecEdgarError(RuntimeError):
    """Structured error raised for SEC EDGAR configuration or HTTP failures."""

    def __init__(self, message: str, *, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class TickerMatch(BaseModel):
    """Resolved public company ticker entry from SEC company_tickers.json."""

    ticker: str
    title: str
    cik_str: str = Field(min_length=10, max_length=10)


@dataclass(frozen=True)
class SessionStoreSummary:
    """Summary of an isolated per-session DuckDB store built from SEC EDGAR."""

    ticker: str
    cik: str
    company_name: str
    facts_duckdb_path: Path
    text_sqlite_path: Path
    filings_count: int
    facts_count: int
    latest_period_end: str | None


def default_cache_dir() -> Path:
    """Return cross-platform cache dir (/tmp/reconcile_cache on Linux/Docker)."""
    override = os.environ.get("RECONCILE_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    if os.name != "nt":
        return Path("/tmp/reconcile_cache")
    return Path(tempfile.gettempdir()) / "reconcile_cache"


def normalize_cik10(cik: str | int) -> str:
    """Normalize a CIK string/integer to 10 zero-padded digits."""
    digits = "".join(ch for ch in str(cik) if ch.isdigit())
    if not digits or len(digits) > 10:
        raise SecEdgarError(f"Invalid CIK value: {cik!r}", status_code=400)
    return digits.zfill(10)


def resolve_sec_user_agent(
    explicit: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Require a valid SEC_USER_AGENT header (format: 'ReconcileApp <email>')."""
    src_env = os.environ if env is None else env
    ua = (explicit or src_env.get("SEC_USER_AGENT") or "").strip()
    if not ua or "@" not in ua:
        raise SecEdgarError(
            "SEC_USER_AGENT environment variable is required "
            "(format: 'ReconcileApp your.email@example.com').",
            status_code=503,
        )
    return ua


class AsyncRateLimiter:
    """Simple async minimum-interval rate limiter keeping SEC requests <= 5 req/s."""

    def __init__(self, max_rps: float = DEFAULT_MAX_RPS) -> None:
        self._min_interval = 1.0 / max(max_rps, 0.1)
        self._lock = asyncio.Lock()
        self._last_ts = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._min_interval - (now - self._last_ts)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_ts = time.monotonic()


def _parse_iso_date(raw: str | None) -> date | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return None


def _rank_ticker_match(entry: TickerMatch, q_low: str) -> tuple[int, str] | None:
    t_low = entry.ticker.lower()
    name_low = entry.title.lower()
    if t_low == q_low:
        return (0, entry.ticker)
    if t_low.startswith(q_low):
        return (1, entry.ticker)
    if q_low in t_low:
        return (2, entry.ticker)
    if name_low.startswith(q_low):
        return (3, entry.ticker)
    if q_low in name_low:
        return (4, entry.ticker)
    return None


def _parse_company_tickers_payload(payload: Any) -> list[TickerMatch]:
    entries: list[TickerMatch] = []
    if not isinstance(payload, dict):
        return entries
    for val in payload.values():
        if not isinstance(val, dict):
            continue
        ticker = str(val.get("ticker") or "").strip().upper()
        title = str(val.get("title") or "").strip()
        raw_cik = val.get("cik_str")
        if not ticker or raw_cik is None:
            continue
        try:
            cik10 = normalize_cik10(raw_cik)
        except SecEdgarError:
            continue
        entries.append(TickerMatch(ticker=ticker, title=title, cik_str=cik10))
    return entries


def extract_recent_submissions_meta(
    submissions: Mapping[str, Any],
    *,
    cutoff_years: int = DEFAULT_CUTOFF_YEARS,
    reference_date: date | None = None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Extract recent 10-K/10-Q/8-K accession metadata from SEC submissions JSON."""
    company_name = str(submissions.get("name") or "").strip()
    recent = (submissions.get("filings") or {}).get("recent") or {}
    forms = recent.get("form") or []
    accns = recent.get("accessionNumber") or []
    filing_dates = recent.get("filingDate") or []
    report_dates = recent.get("reportDate") or []

    ref = reference_date or date.today()
    cutoff = ref - timedelta(days=int(cutoff_years * 366))

    meta: dict[str, dict[str, Any]] = {}
    n = min(len(forms), len(accns), len(filing_dates))
    for i in range(n):
        raw_form = str(forms[i] or "").strip().upper()
        norm_form = _SUPPORTED_FORMS.get(raw_form)
        if norm_form is None:
            continue
        fdate = _parse_iso_date(str(filing_dates[i] or ""))
        if fdate is None or fdate < cutoff:
            continue
        accn = str(accns[i] or "").strip()
        if not accn:
            continue
        rdate = _parse_iso_date(str(report_dates[i])) if i < len(report_dates) else None
        meta[accn] = {
            "form_type": norm_form,
            "filing_date": fdate,
            "period_of_report": rdate,
        }
    return company_name, meta


def extract_companyfacts_records(
    companyfacts: Mapping[str, Any],
    *,
    ticker: str,
    cik: str,
    company_name: str = "",
    filings_by_accn: Mapping[str, Mapping[str, Any]] | None = None,
    cutoff_years: int = DEFAULT_CUTOFF_YEARS,
    reference_date: date | None = None,
) -> tuple[list[FilingRecord], list[XBRLFactRecord]]:
    """Extract deduplicated recent us-gaap XBRL facts keeping the latest ``filed`` date.

    Handles restated/duplicate period entries by keying on
    ``(concept, unit, period_type, period_start, period_end, dimensions_json)``
    and retaining the row with the newest ``filed`` date (ties broken by accession number).
    """
    clean_ticker = ticker.strip().upper()
    cik10 = normalize_cik10(cik)
    us_gaap = (companyfacts.get("facts") or {}).get("us-gaap")
    if not isinstance(us_gaap, dict) or not us_gaap:
        return [], []

    ref = reference_date or date.today()
    cutoff = ref - timedelta(days=int(cutoff_years * 366))
    sub_meta = filings_by_accn or {}

    # Track latest filed entry per (concept, unit, period_type, period_start, period_end)
    dedup: dict[tuple[str, str, str, date | None, date], tuple[date, str, XBRLFactRecord]] = {}
    filing_dates_seen: dict[str, tuple[Literal["10-K", "10-Q", "8-K"], date, date | None]] = {}

    for tag, tag_obj in us_gaap.items():
        if not isinstance(tag_obj, dict):
            continue
        concept = f"us-gaap:{tag}"
        label = str(tag_obj.get("label") or "").strip() or None
        units_map = tag_obj.get("units")
        if not isinstance(units_map, dict):
            continue

        for unit_name, rows in units_map.items():
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                val_raw = row.get("val")
                if not isinstance(val_raw, (int, float)) or isinstance(val_raw, bool):
                    continue

                raw_form = str(row.get("form") or "").strip().upper()
                norm_form = _SUPPORTED_FORMS.get(raw_form)
                if norm_form is None:
                    continue

                filed_date = _parse_iso_date(row.get("filed"))
                period_end = _parse_iso_date(row.get("end"))
                if filed_date is None or period_end is None:
                    continue
                if filed_date < cutoff and period_end < cutoff:
                    continue

                period_start = _parse_iso_date(row.get("start"))
                if period_start is not None:
                    period_type: Literal["instant", "duration"] = "duration"
                    duration_days: int | None = (period_end - period_start).days
                else:
                    period_type = "instant"
                    duration_days = None

                accn = str(row.get("accn") or "").strip()
                if not accn:
                    continue

                dedup_key = (concept, unit_name, period_type, period_start, period_end)
                prev = dedup.get(dedup_key)
                if prev is not None:
                    prev_filed, prev_accn, _ = prev
                    if (filed_date, accn) <= (prev_filed, prev_accn):
                        continue

                record = XBRLFactRecord(
                    accession_no=accn,
                    ticker=clean_ticker,
                    form_type=norm_form,
                    filing_date=filed_date,
                    concept=concept,
                    standard_concept=tag,
                    label=label,
                    statement_type=None,
                    numeric_value=float(val_raw),
                    unit=unit_name,
                    decimals=None,
                    period_type=period_type,
                    period_start=period_start,
                    period_end=period_end,
                    duration_days=duration_days,
                    is_dimensional=False,
                    dimensions_json="{}",
                )
                dedup[dedup_key] = (filed_date, accn, record)

    facts = [item[2] for item in dedup.values()]
    for fact in facts:
        s_info = sub_meta.get(fact.accession_no)
        rdate = (
            s_info.get("period_of_report")
            if s_info and s_info.get("period_of_report") is not None
            else fact.period_end
        )
        prev_f = filing_dates_seen.get(fact.accession_no)
        if prev_f is None or fact.filing_date > prev_f[1]:
            filing_dates_seen[fact.accession_no] = (fact.form_type, fact.filing_date, rdate)

    resolved_name = company_name or str(companyfacts.get("entityName") or "").strip() or clean_ticker
    filings: list[FilingRecord] = []
    for accn, (f_form, f_date, r_date) in sorted(
        filing_dates_seen.items(), key=lambda kv: kv[1][1]
    ):
        filings.append(
            FilingRecord(
                ticker=clean_ticker,
                cik=cik10,
                company_name=resolved_name,
                form_type=f_form,
                accession_no=accn,
                filing_date=f_date,
                period_of_report=r_date,
            )
        )

    return filings, facts


class LiveSecEdgarClient:
    """Async rate-limited SEC EDGAR client with cached ticker lookup and isolated DuckDB."""

    def __init__(
        self,
        *,
        user_agent: str | None = None,
        cache_dir: Path | None = None,
        max_rps: float = DEFAULT_MAX_RPS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._explicit_user_agent = user_agent
        self.cache_dir = cache_dir or default_cache_dir()
        self.tickers_cache_path = self.cache_dir / "company_tickers.json"
        self._rate_limiter = AsyncRateLimiter(max_rps=max_rps)
        self._transport = transport
        self._tickers_mem: tuple[float, list[TickerMatch]] | None = None

    def _headers(self) -> dict[str, str]:
        ua = resolve_sec_user_agent(self._explicit_user_agent)
        return {
            "User-Agent": ua,
            "Accept": "application/json",
            "Accept-Encoding": "gzip, deflate",
        }

    async def _get_json(self, url: str, *, client: httpx.AsyncClient) -> Any:
        await self._rate_limiter.acquire()
        try:
            resp = await client.get(url, headers=self._headers(), timeout=30.0)
        except httpx.HTTPError as exc:
            raise SecEdgarError(
                f"Failed to contact SEC EDGAR ({url}): {exc}",
                status_code=502,
            ) from exc

        if resp.status_code == 404:
            raise SecEdgarError("Company or XBRL filings not found on SEC EDGAR.", status_code=404)
        if resp.status_code == 403:
            raise SecEdgarError(
                "SEC EDGAR rejected the request (HTTP 403). Check SEC_USER_AGENT format.",
                status_code=403,
            )
        if resp.status_code == 429:
            raise SecEdgarError(
                "SEC EDGAR rate limit reached (HTTP 429). Please retry in a few seconds.",
                status_code=429,
            )
        if resp.status_code >= 400:
            raise SecEdgarError(
                f"SEC EDGAR returned HTTP {resp.status_code}.",
                status_code=502,
            )
        try:
            return resp.json()
        except ValueError as exc:
            raise SecEdgarError("SEC EDGAR returned invalid JSON payload.", status_code=502) from exc

    async def load_tickers(self, *, force_refresh: bool = False) -> list[TickerMatch]:
        """Load SEC company_tickers.json from local 24h cache or fetch from SEC."""
        now = time.time()
        if (
            not force_refresh
            and self._tickers_mem is not None
            and (now - self._tickers_mem[0]) < TICKER_CACHE_TTL_SECONDS
        ):
            return self._tickers_mem[1]

        if not force_refresh and self.tickers_cache_path.is_file():
            age = now - self.tickers_cache_path.stat().st_mtime
            if age < TICKER_CACHE_TTL_SECONDS:
                raw = json.loads(self.tickers_cache_path.read_text(encoding="utf-8"))
                parsed = _parse_company_tickers_payload(raw)
                del raw
                if parsed:
                    self._tickers_mem = (now, parsed)
                    return parsed

        async with httpx.AsyncClient(transport=self._transport) as client:
            raw = await self._get_json(SEC_COMPANY_TICKERS_URL, client=client)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tickers_cache_path.write_text(json.dumps(raw), encoding="utf-8")
        parsed = _parse_company_tickers_payload(raw)
        del raw
        gc.collect()
        self._tickers_mem = (now, parsed)
        return parsed

    async def search_tickers(self, query: str, *, limit: int = 8) -> list[TickerMatch]:
        """Return top matching US public tickers for a symbol or company-name query."""
        q_low = query.strip().lower()
        if not q_low:
            return []
        entries = await self.load_tickers()
        ranked: list[tuple[int, str, TickerMatch]] = []
        for entry in entries:
            rk = _rank_ticker_match(entry, q_low)
            if rk is not None:
                ranked.append((rk[0], rk[1], entry))
        ranked.sort(key=lambda item: (item[0], len(item[1]), item[1]))
        return [item[2] for item in ranked[: max(1, min(limit, 25))]]

    async def resolve_ticker(self, ticker: str) -> TickerMatch:
        """Resolve an exact ticker symbol to its 10-digit CIK and official company title."""
        clean = ticker.strip().upper()
        if not clean:
            raise SecEdgarError("Ticker symbol is required.", status_code=400)
        entries = await self.load_tickers()
        for entry in entries:
            if entry.ticker == clean:
                return entry
        raise SecEdgarError(
            f"Ticker '{clean}' was not found in SEC company_tickers.json.",
            status_code=404,
        )

    async def build_session_truth_store(
        self,
        *,
        cik: str,
        ticker: str,
        session_dir: Path,
        cutoff_years: int = DEFAULT_CUTOFF_YEARS,
    ) -> SessionStoreSummary:
        """Fetch SEC submissions + companyfacts into an isolated session DuckDB file."""
        cik10 = normalize_cik10(cik)
        clean_ticker = ticker.strip().upper()
        session_dir.mkdir(parents=True, exist_ok=True)
        facts_duckdb = session_dir / "facts.duckdb"
        text_sqlite = session_dir / "text.sqlite"

        async with httpx.AsyncClient(transport=self._transport) as client:
            raw_sub = await self._get_json(
                SEC_SUBMISSIONS_URL.format(cik10=cik10),
                client=client,
            )
            company_name, sub_meta = extract_recent_submissions_meta(
                raw_sub,
                cutoff_years=cutoff_years,
            )
            del raw_sub
            gc.collect()

            raw_facts = await self._get_json(
                SEC_COMPANYFACTS_URL.format(cik10=cik10),
                client=client,
            )
            filings, facts = extract_companyfacts_records(
                raw_facts,
                ticker=clean_ticker,
                cik=cik10,
                company_name=company_name,
                filings_by_accn=sub_meta,
                cutoff_years=cutoff_years,
            )
            entity_fallback = str(raw_facts.get("entityName") or "").strip()
            del raw_facts
            gc.collect()

        if not facts:
            raise SecEdgarError(
                f"No recent us-gaap XBRL facts found for {clean_ticker} (CIK {cik10}).",
                status_code=404,
            )

        grouped: dict[str, list[XBRLFactRecord]] = defaultdict(list)
        for fact in facts:
            grouped[fact.accession_no].append(fact)

        latest_period: date | None = max((f.period_end for f in facts), default=None)
        final_name = company_name or entity_fallback or clean_ticker

        # Replace any stale temp store atomically in this isolated session directory.
        for path in (facts_duckdb, text_sqlite):
            if path.exists():
                path.unlink()

        with SecTruthStore(facts_duckdb, text_sqlite) as store:
            for filing in filings:
                store.upsert_filing(filing, grouped.get(filing.accession_no, []), [])

        return SessionStoreSummary(
            ticker=clean_ticker,
            cik=cik10,
            company_name=final_name,
            facts_duckdb_path=facts_duckdb,
            text_sqlite_path=text_sqlite,
            filings_count=len(filings),
            facts_count=len(facts),
            latest_period_end=latest_period.isoformat() if latest_period else None,
        )
