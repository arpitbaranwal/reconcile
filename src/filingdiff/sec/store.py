"""DuckDB and SQLite FTS5 storage layer for deterministic SEC truth retrieval."""

from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import duckdb

from filingdiff.models import (
    FilingRecord,
    NarrativeChunk,
    RestatementRecord,
    XBRLFactRecord,
)

_FTS_TOKEN_RE = re.compile(r"[0-9A-Za-z]+")


def _escape_like(term: str) -> str:
    """Escape SQL LIKE wildcard characters using backslash."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _parse_date_arg(value: date | str) -> date:
    """Convert an ISO date string or date instance to a ``datetime.date``."""
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value).strip())


def _sanitize_fts_query(query: str) -> str:
    """Convert arbitrary user text into a safe SQLite FTS5 MATCH expression."""
    tokens = list(dict.fromkeys(_FTS_TOKEN_RE.findall(query)))
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens)


class SecTruthStore:
    """Dual DuckDB (structured XBRL) + SQLite FTS5 (narrative) truth store."""

    def __init__(
        self,
        duckdb_path: Path | str,
        sqlite_path: Path | str,
        *,
        read_only: bool = False,
    ) -> None:
        self.duckdb_path = Path(duckdb_path)
        self.sqlite_path = Path(sqlite_path)
        self.read_only = read_only
        self._lock = threading.RLock()
        if not read_only:
            self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        self._duck = duckdb.connect(str(self.duckdb_path), read_only=read_only)
        self._sqlite = sqlite3.connect(str(self.sqlite_path), check_same_thread=False)
        self._sqlite.row_factory = sqlite3.Row
        if not read_only:
            self._init_schemas()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close underlying DuckDB and SQLite connections."""
        with self._lock:
            if getattr(self, "_duck", None) is not None:
                self._duck.close()
                self._duck = None  # type: ignore[assignment]
            if getattr(self, "_sqlite", None) is not None:
                self._sqlite.close()
                self._sqlite = None  # type: ignore[assignment]

    def _init_schemas(self) -> None:
        """Create DuckDB and SQLite tables idempotently."""
        self._duck.execute(
            """
            CREATE TABLE IF NOT EXISTS filings (
                accession_no VARCHAR PRIMARY KEY,
                ticker VARCHAR NOT NULL,
                cik VARCHAR NOT NULL,
                company_name VARCHAR NOT NULL,
                form_type VARCHAR NOT NULL,
                filing_date DATE NOT NULL,
                period_of_report DATE,
                ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._duck.execute(
            """
            CREATE TABLE IF NOT EXISTS xbrl_facts (
                accession_no VARCHAR NOT NULL,
                ticker VARCHAR NOT NULL,
                form_type VARCHAR NOT NULL,
                filing_date DATE NOT NULL,
                concept VARCHAR NOT NULL,
                standard_concept VARCHAR,
                label VARCHAR,
                statement_type VARCHAR,
                numeric_value DOUBLE NOT NULL,
                unit VARCHAR,
                decimals VARCHAR,
                period_type VARCHAR NOT NULL,
                period_start DATE,
                period_end DATE NOT NULL,
                duration_days INTEGER,
                is_dimensional BOOLEAN NOT NULL,
                dimensions_json VARCHAR NOT NULL
            )
            """
        )

        with self._sqlite:
            self._sqlite.execute(
                """
                CREATE TABLE IF NOT EXISTS narrative_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    accession_no TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    form_type TEXT NOT NULL,
                    filing_date TEXT NOT NULL,
                    section TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL
                )
                """
            )
            self._sqlite.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_narrative_chunks_accession
                ON narrative_chunks (accession_no)
                """
            )
            self._sqlite.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_narrative_chunks_ticker_form
                ON narrative_chunks (ticker, form_type)
                """
            )
            self._sqlite.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS narrative_chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    accession_no UNINDEXED,
                    ticker UNINDEXED,
                    form_type UNINDEXED,
                    filing_date UNINDEXED,
                    section UNINDEXED,
                    text,
                    tokenize = 'porter unicode61'
                )
                """
            )

    def has_filing(self, accession_no: str) -> bool:
        """Return True if the accession number is already stored in DuckDB."""
        with self._lock:
            row = self._duck.execute(
                "SELECT 1 FROM filings WHERE accession_no = ? LIMIT 1",
                [accession_no],
            ).fetchone()
            return row is not None

    def upsert_filing(
        self,
        filing: FilingRecord,
        facts: list[XBRLFactRecord],
        chunks: list[NarrativeChunk],
    ) -> None:
        """Atomically insert or replace a filing's metadata, XBRL facts, and text chunks."""
        with self._lock:
            self._upsert_filing_locked(filing, facts, chunks)

    def _upsert_filing_locked(
        self,
        filing: FilingRecord,
        facts: list[XBRLFactRecord],
        chunks: list[NarrativeChunk],
    ) -> None:
        self._duck.execute("BEGIN TRANSACTION")
        try:
            self._duck.execute(
                "DELETE FROM xbrl_facts WHERE accession_no = ?",
                [filing.accession_no],
            )
            self._duck.execute(
                "DELETE FROM filings WHERE accession_no = ?",
                [filing.accession_no],
            )
            self._duck.execute(
                """
                INSERT INTO filings (
                    accession_no, ticker, cik, company_name,
                    form_type, filing_date, period_of_report
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    filing.accession_no,
                    filing.ticker,
                    filing.cik,
                    filing.company_name,
                    filing.form_type,
                    filing.filing_date,
                    filing.period_of_report,
                ],
            )
            if facts:
                self._duck.executemany(
                    """
                    INSERT INTO xbrl_facts (
                        accession_no, ticker, form_type, filing_date,
                        concept, standard_concept, label, statement_type,
                        numeric_value, unit, decimals, period_type,
                        period_start, period_end, duration_days,
                        is_dimensional, dimensions_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        [
                            fact.accession_no,
                            fact.ticker,
                            fact.form_type,
                            fact.filing_date,
                            fact.concept,
                            fact.standard_concept,
                            fact.label,
                            fact.statement_type,
                            fact.numeric_value,
                            fact.unit,
                            fact.decimals,
                            fact.period_type,
                            fact.period_start,
                            fact.period_end,
                            fact.duration_days,
                            fact.is_dimensional,
                            fact.dimensions_json,
                        ]
                        for fact in facts
                    ],
                )
            self._duck.execute("COMMIT")
        except Exception:
            self._duck.execute("ROLLBACK")
            raise

        with self._sqlite:
            self._sqlite.execute(
                "DELETE FROM narrative_chunks_fts WHERE accession_no = ?",
                (filing.accession_no,),
            )
            self._sqlite.execute(
                "DELETE FROM narrative_chunks WHERE accession_no = ?",
                (filing.accession_no,),
            )
            if chunks:
                self._sqlite.executemany(
                    """
                    INSERT INTO narrative_chunks (
                        chunk_id, accession_no, ticker, form_type,
                        filing_date, section, chunk_index, text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.accession_no,
                            chunk.ticker,
                            chunk.form_type,
                            chunk.filing_date.isoformat(),
                            chunk.section,
                            chunk.chunk_index,
                            chunk.text,
                        )
                        for chunk in chunks
                    ],
                )
                self._sqlite.executemany(
                    """
                    INSERT INTO narrative_chunks_fts (
                        chunk_id, accession_no, ticker, form_type,
                        filing_date, section, text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.accession_no,
                            chunk.ticker,
                            chunk.form_type,
                            chunk.filing_date.isoformat(),
                            chunk.section,
                            chunk.text,
                        )
                        for chunk in chunks
                    ],
                )

    def _run_fact_query(
        self,
        *,
        ticker: str,
        match_clause: str,
        match_params: list[Any],
        period_end: date | str | None,
        min_days: int | None,
        max_days: int | None,
        undimensioned_only: bool,
        latest_filing_only: bool,
    ) -> list[XBRLFactRecord]:
        clauses = ["UPPER(ticker) = UPPER(?)", f"({match_clause})"]
        params: list[Any] = [ticker.strip(), *match_params]

        if period_end is not None:
            clauses.append("period_end = ?")
            params.append(_parse_date_arg(period_end))

        if min_days is not None or max_days is not None:
            clauses.append("period_type = 'duration'")
            clauses.append("duration_days IS NOT NULL")
        if min_days is not None:
            clauses.append("duration_days >= ?")
            params.append(min_days)
        if max_days is not None:
            clauses.append("duration_days <= ?")
            params.append(max_days)

        if undimensioned_only:
            clauses.append("is_dimensional = FALSE")
            clauses.append("dimensions_json = '{}'")

        qualify = ""
        if latest_filing_only:
            qualify = (
                "QUALIFY ROW_NUMBER() OVER ("
                "PARTITION BY concept, period_type, period_start, period_end, dimensions_json "
                "ORDER BY filing_date DESC, accession_no DESC"
                ") = 1"
            )

        sql = f"""
            SELECT
                accession_no, ticker, form_type, filing_date,
                concept, standard_concept, label, statement_type,
                numeric_value, unit, decimals, period_type,
                period_start, period_end, duration_days,
                is_dimensional, dimensions_json
            FROM xbrl_facts
            WHERE {' AND '.join(clauses)}
            {qualify}
            ORDER BY period_end DESC, filing_date DESC, concept ASC
        """
        with self._lock:
            rows = self._duck.execute(sql, params).fetchall()
        return [
            XBRLFactRecord(
                accession_no=row[0],
                ticker=row[1],
                form_type=row[2],
                filing_date=row[3],
                concept=row[4],
                standard_concept=row[5],
                label=row[6],
                statement_type=row[7],
                numeric_value=row[8],
                unit=row[9],
                decimals=row[10],
                period_type=row[11],
                period_start=row[12],
                period_end=row[13],
                duration_days=row[14],
                is_dimensional=row[15],
                dimensions_json=row[16],
            )
            for row in rows
        ]

    def query_facts(
        self,
        ticker: str,
        concept_or_label: str,
        period_end: date | str | None = None,
        min_days: int | None = None,
        max_days: int | None = None,
        undimensioned_only: bool = True,
        latest_filing_only: bool = True,
    ) -> list[XBRLFactRecord]:
        """Query XBRL facts with strict duration and dimensional isolation.

        Attempts an exact case-insensitive match on ``concept``, concept local name,
        ``standard_concept``, or ``label`` first; if no rows match, falls back to a
        substring ``LIKE`` search across those columns.
        """
        needle = concept_or_label.strip()
        if not needle:
            return []

        exact_clause = (
            "LOWER(concept) = LOWER(?) "
            "OR LOWER(SPLIT_PART(concept, ':', 2)) = LOWER(?) "
            "OR LOWER(COALESCE(standard_concept, '')) = LOWER(?) "
            "OR LOWER(COALESCE(label, '')) = LOWER(?)"
        )
        exact_rows = self._run_fact_query(
            ticker=ticker,
            match_clause=exact_clause,
            match_params=[needle, needle, needle, needle],
            period_end=period_end,
            min_days=min_days,
            max_days=max_days,
            undimensioned_only=undimensioned_only,
            latest_filing_only=latest_filing_only,
        )
        if exact_rows:
            return exact_rows

        like_pattern = f"%{_escape_like(needle.lower())}%"
        like_clause = (
            "LOWER(concept) LIKE ? ESCAPE '\\' "
            "OR LOWER(COALESCE(standard_concept, '')) LIKE ? ESCAPE '\\' "
            "OR LOWER(COALESCE(label, '')) LIKE ? ESCAPE '\\'"
        )
        return self._run_fact_query(
            ticker=ticker,
            match_clause=like_clause,
            match_params=[like_pattern, like_pattern, like_pattern],
            period_end=period_end,
            min_days=min_days,
            max_days=max_days,
            undimensioned_only=undimensioned_only,
            latest_filing_only=latest_filing_only,
        )

    def detect_restatements(
        self,
        ticker: str,
        concept: str | None = None,
        tolerance: float = 1e-6,
    ) -> list[RestatementRecord]:
        """Detect numeric value changes for identical XBRL facts across filings."""
        clauses = ["UPPER(ticker) = UPPER(?)"]
        params: list[Any] = [ticker.strip()]

        if concept is not None and concept.strip():
            c_clean = concept.strip()
            clauses.append(
                "(LOWER(concept) = LOWER(?) OR LOWER(COALESCE(standard_concept, '')) = LOWER(?))"
            )
            params.extend([c_clean, c_clean])

        params.append(tolerance)

        sql = f"""
            WITH ranked AS (
                SELECT
                    concept,
                    period_type,
                    period_start,
                    period_end,
                    dimensions_json,
                    accession_no,
                    filing_date,
                    numeric_value,
                    ROW_NUMBER() OVER (
                        PARTITION BY concept, period_type, period_start, period_end, dimensions_json
                        ORDER BY filing_date ASC, accession_no ASC
                    ) AS rn_first,
                    ROW_NUMBER() OVER (
                        PARTITION BY concept, period_type, period_start, period_end, dimensions_json
                        ORDER BY filing_date DESC, accession_no DESC
                    ) AS rn_last
                FROM xbrl_facts
                WHERE {' AND '.join(clauses)}
            )
            SELECT
                orig.concept,
                orig.period_start,
                orig.period_end,
                orig.accession_no AS original_accession_no,
                orig.filing_date AS original_filing_date,
                orig.numeric_value AS original_value,
                lat.accession_no AS latest_accession_no,
                lat.filing_date AS latest_filing_date,
                lat.numeric_value AS latest_value,
                (lat.numeric_value - orig.numeric_value) AS delta,
                CASE
                    WHEN ABS(orig.numeric_value) > 0
                    THEN ((lat.numeric_value - orig.numeric_value) / ABS(orig.numeric_value))
                         * 100.0
                    ELSE NULL
                END AS pct_change
            FROM ranked AS orig
            JOIN ranked AS lat
              ON orig.concept = lat.concept
             AND orig.period_type = lat.period_type
             AND orig.period_start IS NOT DISTINCT FROM lat.period_start
             AND orig.period_end = lat.period_end
             AND orig.dimensions_json = lat.dimensions_json
            WHERE orig.rn_first = 1
              AND lat.rn_last = 1
              AND orig.accession_no <> lat.accession_no
              AND ABS(lat.numeric_value - orig.numeric_value) > ?
            ORDER BY ABS(lat.numeric_value - orig.numeric_value) DESC,
                     orig.period_end DESC,
                     orig.concept ASC
        """
        with self._lock:
            rows = self._duck.execute(sql, params).fetchall()
        return [
            RestatementRecord(
                concept=row[0],
                period_start=row[1],
                period_end=row[2],
                original_accession_no=row[3],
                original_filing_date=row[4],
                original_value=row[5],
                latest_accession_no=row[6],
                latest_filing_date=row[7],
                latest_value=row[8],
                delta=row[9],
                pct_change=row[10],
            )
            for row in rows
        ]

    def search_narrative(
        self,
        ticker: str,
        query: str,
        form_types: Sequence[str] | None = None,
        limit: int = 5,
    ) -> list[NarrativeChunk]:
        """Search ingested narrative chunks using SQLite FTS5 BM25 ranking."""
        if limit <= 0:
            return []
        fts_query = _sanitize_fts_query(query)
        if not fts_query:
            return []

        clauses = ["narrative_chunks_fts MATCH ?", "UPPER(c.ticker) = UPPER(?)"]
        params: list[Any] = [fts_query, ticker.strip()]

        if form_types:
            clean_forms = [ft.strip().upper() for ft in form_types if ft and ft.strip()]
            if not clean_forms:
                return []
            placeholders = ", ".join("?" for _ in clean_forms)
            clauses.append(f"UPPER(c.form_type) IN ({placeholders})")
            params.extend(clean_forms)

        params.append(limit)
        sql = f"""
            SELECT
                c.chunk_id,
                c.accession_no,
                c.ticker,
                c.form_type,
                c.filing_date,
                c.section,
                c.chunk_index,
                c.text
            FROM narrative_chunks_fts
            JOIN narrative_chunks AS c
              ON c.chunk_id = narrative_chunks_fts.chunk_id
            WHERE {' AND '.join(clauses)}
            ORDER BY bm25(narrative_chunks_fts) ASC, c.filing_date DESC, c.chunk_index ASC
            LIMIT ?
        """
        with self._lock:
            rows = self._sqlite.execute(sql, params).fetchall()
        return [
            NarrativeChunk(
                chunk_id=row["chunk_id"],
                accession_no=row["accession_no"],
                ticker=row["ticker"],
                form_type=row["form_type"],
                filing_date=date.fromisoformat(row["filing_date"]),
                section=row["section"],
                chunk_index=row["chunk_index"],
                text=row["text"],
            )
            for row in rows
        ]

    def list_filings(self, ticker: str | None = None) -> list[FilingRecord]:
        """List stored filings ordered newest-first."""
        with self._lock:
            if ticker is not None and ticker.strip():
                rows = self._duck.execute(
                    """
                    SELECT ticker, cik, company_name, form_type,
                           accession_no, filing_date, period_of_report
                    FROM filings
                    WHERE UPPER(ticker) = UPPER(?)
                    ORDER BY filing_date DESC, accession_no DESC
                    """,
                    [ticker.strip()],
                ).fetchall()
            else:
                rows = self._duck.execute(
                    """
                    SELECT ticker, cik, company_name, form_type,
                           accession_no, filing_date, period_of_report
                    FROM filings
                    ORDER BY filing_date DESC, accession_no DESC
                    """
                ).fetchall()
        return [
            FilingRecord(
                ticker=row[0],
                cik=row[1],
                company_name=row[2],
                form_type=row[3],
                accession_no=row[4],
                filing_date=row[5],
                period_of_report=row[6],
            )
            for row in rows
        ]

    def get_stats(self, ticker: str | None = None) -> dict[str, int]:
        """Return counts of ingested filings, XBRL facts, and narrative chunks."""
        with self._lock:
            if ticker is not None and ticker.strip():
                clean_ticker = ticker.strip()
                filings_count = self._duck.execute(
                    "SELECT COUNT(*) FROM filings WHERE UPPER(ticker) = UPPER(?)",
                    [clean_ticker],
                ).fetchone()[0]
                facts_count = self._duck.execute(
                    "SELECT COUNT(*) FROM xbrl_facts WHERE UPPER(ticker) = UPPER(?)",
                    [clean_ticker],
                ).fetchone()[0]
                chunks_count = self._sqlite.execute(
                    "SELECT COUNT(*) FROM narrative_chunks WHERE UPPER(ticker) = UPPER(?)",
                    (clean_ticker,),
                ).fetchone()[0]
            else:
                filings_count = self._duck.execute("SELECT COUNT(*) FROM filings").fetchone()[0]
                facts_count = self._duck.execute("SELECT COUNT(*) FROM xbrl_facts").fetchone()[0]
                chunks_count = self._sqlite.execute(
                    "SELECT COUNT(*) FROM narrative_chunks"
                ).fetchone()[0]

        return {
            "filings": int(filings_count),
            "xbrl_facts": int(facts_count),
            "narrative_chunks": int(chunks_count),
        }

    def get_issuer_coverage(self) -> list[dict[str, Any]]:
        """Return per-company SEC filing, XBRL fact, and narrative chunk coverage counts."""
        with self._lock:
            filing_rows = self._duck.execute(
                """
                SELECT
                    UPPER(ticker) AS ticker,
                    MIN(company_name) AS company_name,
                    COUNT(*) AS filings_count,
                    SUM(CASE WHEN UPPER(form_type) = '10-K' THEN 1 ELSE 0 END) AS ten_k_count,
                    SUM(CASE WHEN UPPER(form_type) = '10-Q' THEN 1 ELSE 0 END) AS ten_q_count,
                    SUM(CASE WHEN UPPER(form_type) = '8-K' THEN 1 ELSE 0 END) AS eight_k_count,
                    MAX(period_of_report) AS latest_period_end,
                    MAX(filing_date) AS latest_filing_date
                FROM filings
                GROUP BY UPPER(ticker)
                ORDER BY filings_count DESC, UPPER(ticker) ASC
                """
            ).fetchall()

            fact_rows = self._duck.execute(
                """
                SELECT UPPER(ticker) AS ticker, COUNT(*) AS facts_count
                FROM xbrl_facts
                GROUP BY UPPER(ticker)
                """
            ).fetchall()
            fact_map = {str(r[0]): int(r[1]) for r in fact_rows}

            chunk_rows = self._sqlite.execute(
                """
                SELECT UPPER(ticker) AS ticker, COUNT(*) AS chunks_count
                FROM narrative_chunks
                GROUP BY UPPER(ticker)
                """
            ).fetchall()
            chunk_map = {str(row["ticker"]): int(row["chunks_count"]) for row in chunk_rows}

        return [
            {
                "ticker": str(row[0]),
                "company_name": str(row[1]),
                "filings_count": int(row[2]),
                "ten_k_count": int(row[3] or 0),
                "ten_q_count": int(row[4] or 0),
                "eight_k_count": int(row[5] or 0),
                "latest_period_end": row[6].isoformat() if row[6] is not None else None,
                "latest_filing_date": row[7].isoformat() if row[7] is not None else None,
                "xbrl_facts_count": fact_map.get(str(row[0]), 0),
                "narrative_chunks_count": chunk_map.get(str(row[0]), 0),
            }
            for row in filing_rows
        ]
