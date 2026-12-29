"""CLI runner to render all downloaded PDF decks in data/decks/ to PNGs + manifests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from filingdiff.deck.render import render_deck


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for rendering investor PDF decks."""
    parser = argparse.ArgumentParser(
        description="Render all PDF decks in data/decks/ into data/slides/."
    )
    parser.add_argument(
        "--decks-dir",
        type=Path,
        default=Path("data/decks"),
        help="Directory containing input PDF decks",
    )
    parser.add_argument(
        "--slides-dir",
        type=Path,
        default=Path("data/slides"),
        help="Root output directory for rendered slide PNGs and manifest.json",
    )
    parser.add_argument("--dpi", type=int, default=150, help="Render DPI (default: 150)")
    parser.add_argument("--force", action="store_true", help="Re-render existing slides")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Render every PDF in ``--decks-dir`` and summarize page counts + SHA-256 prefixes."""
    _configure_utf8_stdio()
    args = parse_args(argv)
    console = Console(width=140 if not sys.stdout.isatty() else None)

    pdf_files = sorted(args.decks_dir.glob("*.pdf"))
    if not pdf_files:
        console.print(f"[yellow]No PDF files found in {args.decks_dir}[/yellow]")
        return 1

    table = Table(title=f"Rendered Investor Decks ({args.dpi} DPI)")
    table.add_column("Deck ID", style="cyan", no_wrap=True)
    table.add_column("Ticker", style="magenta", no_wrap=True)
    table.add_column("Slides", justify="right", style="green")
    table.add_column("Dimensions (slide 1)", style="white")
    table.add_column("SHA-256 (prefix)", style="dim")

    for pdf_path in pdf_files:
        manifest = render_deck(
            pdf_path=pdf_path,
            slides_root=args.slides_dir,
            dpi=args.dpi,
            force=args.force,
        )
        dims = (
            f"{manifest.slides[0].width}x{manifest.slides[0].height}"
            if manifest.slides
            else "-"
        )
        table.add_row(
            manifest.deck_id,
            manifest.ticker,
            str(manifest.page_count),
            dims,
            manifest.deck_sha256[:16],
        )

    console.print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
