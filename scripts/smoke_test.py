"""Phase 1 smoke test for filingdiff dependencies and EDGAR XBRL retrieval."""

from __future__ import annotations

import os
import sys

import duckdb
import edgar
from dotenv import load_dotenv
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table


class FilingSummary(BaseModel):
    """Validated metadata for an SEC EDGAR filing."""

    form: str
    filing_date: str
    accession_number: str


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 output on Windows consoles when rendering Rich tables."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    """Run Phase 1 verification checks for dotenv, duckdb, pydantic, edgartools, and rich."""
    _configure_utf8_stdio()
    console = Console()

    load_dotenv()
    identity = os.environ["EDGAR_IDENTITY"]
    edgar.set_identity(identity)

    with duckdb.connect(":memory:") as conn:
        duckdb_result = conn.execute("SELECT 1").fetchone()
    if duckdb_result != (1,):
        raise RuntimeError(f"Unexpected DuckDB SELECT 1 result: {duckdb_result}")

    # Verify Pydantic validation cleanly before and with fetched metadata.
    sample = FilingSummary(
        form="TEST",
        filing_date="2026-01-01",
        accession_number="0000000000-00-000000",
    )
    assert sample.form == "TEST"

    filing = edgar.Company("AAPL").get_filings(form="10-Q").latest()
    if filing is None:
        raise RuntimeError("No 10-Q filing returned for AAPL.")

    summary = FilingSummary(
        form=str(filing.form),
        filing_date=str(filing.filing_date),
        accession_number=str(filing.accession_number),
    )

    xbrl = filing.xbrl()
    if xbrl is None:
        raise RuntimeError(f"No XBRL payload found for filing {summary.accession_number}.")

    income_statement = xbrl.statements.income_statement()
    if income_statement is None:
        raise RuntimeError(
            f"No XBRL income statement found for filing {summary.accession_number}."
        )

    meta_table = Table(title="filingdiff Phase 1 Smoke Test")
    meta_table.add_column("Check", style="cyan", no_wrap=True)
    meta_table.add_column("Result", style="green")
    meta_table.add_row("DuckDB (SELECT 1)", str(duckdb_result[0]))
    meta_table.add_row("Pydantic", f"Validated {FilingSummary.__name__}")
    meta_table.add_row("Form Type", summary.form)
    meta_table.add_row("Filing Date", summary.filing_date)
    meta_table.add_row("Accession Number", summary.accession_number)

    console.print(meta_table)
    console.print("\n[bold]AAPL Latest 10-Q Income Statement[/bold]")
    console.print(income_statement)


if __name__ == "__main__":
    main()
