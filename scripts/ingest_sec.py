"""CLI runner for Track A SEC EDGAR ingestion into DuckDB and SQLite FTS5."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from filingdiff.sec.ingest import ingest_company
from filingdiff.sec.store import SecTruthStore


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows when rendering Rich tables."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for SEC truth store ingestion."""
    parser = argparse.ArgumentParser(
        description="Ingest SEC 10-K, 10-Q, and earnings 8-K filings into SecTruthStore."
    )
    parser.add_argument("--ticker", default="AAPL", help="Company ticker symbol (default: AAPL)")
    parser.add_argument("--num-10k", type=int, default=2, help="Number of 10-K filings to fetch")
    parser.add_argument("--num-10q", type=int, default=4, help="Number of 10-Q filings to fetch")
    parser.add_argument("--num-8k", type=int, default=4, help="Number of 8-K filings to fetch")
    parser.add_argument(
        "--duckdb-path",
        type=Path,
        default=Path("data/filingdiff.duckdb"),
        help="Path to DuckDB database file",
    )
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=Path("data/filingdiff_text.sqlite"),
        help="Path to SQLite FTS5 database file",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest filings even if already present in store",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run SEC ingestion and print a Rich verification report."""
    _configure_utf8_stdio()
    args = parse_args(argv)
    console = Console(width=140 if not sys.stdout.isatty() else None)

    with SecTruthStore(args.duckdb_path, args.sqlite_path) as store:
        summary = ingest_company(
            ticker=args.ticker,
            store=store,
            num_10k=args.num_10k,
            num_10q=args.num_10q,
            num_8k=args.num_8k,
            force=args.force,
        )
        ticker = summary["ticker"]
        stats = summary["store_stats"]

        summary_table = Table(title=f"Track A SEC Ingestion Summary ({ticker})")
        summary_table.add_column("Metric", style="cyan", no_wrap=True)
        summary_table.add_column("Value", style="green")
        summary_table.add_row("Filings Processed", str(summary["filings_processed"]))
        summary_table.add_row("Filings Ingested", str(summary["filings_ingested"]))
        summary_table.add_row("Filings Skipped", str(summary["filings_skipped"]))
        summary_table.add_row("Total Stored Filings", str(stats["filings"]))
        summary_table.add_row("Total XBRL Facts", str(stats["xbrl_facts"]))
        summary_table.add_row("Total Narrative Chunks", str(stats["narrative_chunks"]))
        console.print(summary_table)

        if summary["errors"]:
            console.print("[yellow]Ingestion warnings/errors:[/yellow]")
            for err in summary["errors"]:
                console.print(f"  - {err}")

        quarterly_rev = store.query_facts(
            ticker=ticker,
            concept_or_label="Revenue",
            min_days=75,
            max_days=105,
            undimensioned_only=True,
            latest_filing_only=True,
        )
        annual_rev = store.query_facts(
            ticker=ticker,
            concept_or_label="Revenue",
            min_days=340,
            max_days=390,
            undimensioned_only=True,
            latest_filing_only=True,
        )

        rev_table = Table(title=f"{ticker} Revenue Comparison (Quarterly vs Annual)")
        rev_table.add_column("Granularity", style="cyan")
        rev_table.add_column("Concept", style="white")
        rev_table.add_column("Period", style="magenta")
        rev_table.add_column("Days", justify="right")
        rev_table.add_column("Value", justify="right", style="green")
        rev_table.add_column("Accession", style="dim")

        for label, rows in [("Quarterly (~90d)", quarterly_rev[:2]), ("Annual (~365d)", annual_rev[:2])]:
            for row in rows:
                rev_table.add_row(
                    label,
                    row.concept,
                    f"{row.period_start} -> {row.period_end}",
                    str(row.duration_days),
                    f"{row.numeric_value:,.0f} {row.unit or ''}".strip(),
                    row.accession_no,
                )
        console.print(rev_table)

        hits = store.search_narrative(ticker, "Services revenue gross margin", limit=2)
        fts_table = Table(title=f"{ticker} Sample FTS5 Narrative Search")
        fts_table.add_column("Form", style="cyan", no_wrap=True)
        fts_table.add_column("Filing Date", style="magenta", no_wrap=True)
        fts_table.add_column("Section", style="yellow", no_wrap=True)
        fts_table.add_column("Snippet", style="white")
        for hit in hits:
            snippet = " ".join(hit.text.split())[:180]
            fts_table.add_row(
                hit.form_type,
                hit.filing_date.isoformat(),
                hit.section,
                f"{snippet}...",
            )
        console.print(fts_table)

        restatements = store.detect_restatements(ticker)
        rest_table = Table(title=f"{ticker} Detected Restatements ({len(restatements)})")
        rest_table.add_column("Concept", style="cyan")
        rest_table.add_column("Period End", style="magenta")
        rest_table.add_column("Original", justify="right")
        rest_table.add_column("Latest", justify="right")
        rest_table.add_column("Delta", justify="right", style="yellow")
        for r in restatements[:10]:
            rest_table.add_row(
                r.concept,
                r.period_end.isoformat(),
                f"{r.original_value:,.2f} ({r.original_filing_date})",
                f"{r.latest_value:,.2f} ({r.latest_filing_date})",
                f"{r.delta:+,.2f}",
            )
        console.print(rest_table)


if __name__ == "__main__":
    main()
