"""Download official Q3 investor presentation PDFs into data/decks/."""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from rich.console import Console
from rich.table import Table

DECK_SOURCES: list[tuple[str, str]] = [
    (
        "NVDA_Q3_FY27.pdf",
        "https://s201.q4cdn.com/141608511/files/doc_financials/2027/Q327/NVDA-F3Q27-Quarterly-Presentation.pdf",
    ),
    (
        "META_Q3_2026.pdf",
        "https://s21.q4cdn.com/399680738/files/content_files/Earnings-Presentation-Q3-2026.pdf",
    ),
    (
        "CRM_Q3_FY27.pdf",
        "https://s205.q4cdn.com/626266368/files/content_files/Q3-FY27-Quarterly-Investor-Deck.pdf",
    ),
]

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _is_valid_pdf(path: Path) -> bool:
    """Check whether an existing file looks like a non-empty PDF."""
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    with path.open("rb") as handle:
        return handle.read(5) == b"%PDF-"


def _download_pdf(url: str, dest: Path) -> bytes:
    """Fetch PDF bytes over HTTPS using browser-like headers."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Refusing non-HTTPS URL: {url}")

    req = urllib.request.Request(url, headers=_BROWSER_HEADERS)
    with urllib.request.urlopen(req, timeout=60) as response:
        payload = response.read()
    if not payload.startswith(b"%PDF-"):
        raise ValueError(
            f"Response from {url} did not return a PDF payload (starts with {payload[:32]!r})."
        )
    tmp_path = dest.with_suffix(".pdf.tmp")
    tmp_path.write_bytes(payload)
    tmp_path.replace(dest)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for fetching investor decks."""
    parser = argparse.ArgumentParser(
        description="Download official Q3 investor decks into data/decks/."
    )
    parser.add_argument(
        "--decks-dir",
        type=Path,
        default=Path("data/decks"),
        help="Destination directory for downloaded PDF decks",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download PDFs even if already present",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Download configured investor decks and print status / manual instructions."""
    _configure_utf8_stdio()
    args = parse_args(argv)
    args.decks_dir.mkdir(parents=True, exist_ok=True)
    console = Console(width=140 if not sys.stdout.isatty() else None)

    table = Table(title="Investor Deck Download Status")
    table.add_column("Deck File", style="cyan", no_wrap=True)
    table.add_column("Status", style="green")
    table.add_column("Size (KB)", justify="right")

    blocked: list[tuple[str, str, Path, str]] = []
    for filename, url in DECK_SOURCES:
        dest = args.decks_dir / filename
        if not args.force and _is_valid_pdf(dest):
            size_kb = dest.stat().st_size / 1024
            table.add_row(filename, "Skipped (already present)", f"{size_kb:,.1f}")
            continue
        try:
            payload = _download_pdf(url, dest)
            table.add_row(filename, "Downloaded", f"{len(payload) / 1024:,.1f}")
        except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
            table.add_row(filename, f"[red]Blocked / Failed[/red] ({exc})", "-")
            blocked.append((filename, url, dest, str(exc)))

    console.print(table)
    if blocked:
        console.print("\n[bold yellow]Manual download required for blocked URLs:[/bold yellow]")
        for filename, url, dest, reason in blocked:
            console.print(f"  - {filename}: {reason}")
            console.print(f"    Download in a browser from:\n      {url}")
            console.print(f"    Save to:\n      {dest.resolve()}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
