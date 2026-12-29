"""Render PDF investor decks into PNG slide images and deterministic manifests."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pymupdf
from pydantic import BaseModel


class SlideManifestEntry(BaseModel):
    """Per-slide rendered image metadata and native PDF text (eval Baseline A only)."""

    slide_index: int
    image_filename: str
    width: int
    height: int
    text: str


class DeckManifest(BaseModel):
    """Deterministic manifest for a rendered investor presentation deck."""

    deck_id: str
    ticker: str
    source_pdf: str
    deck_sha256: str
    dpi: int
    page_count: int
    slides: list[SlideManifestEntry]


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_ticker_from_deck_id(deck_id: str) -> str:
    """Extract leading ticker symbol from a deck identifier like ``NVDA_Q3_FY27``."""
    match = re.match(r"^([A-Za-z0-9.-]+?)(?:_|$)", deck_id.strip())
    if not match:
        return deck_id.strip().upper()
    return match.group(1).upper()


def render_deck(
    pdf_path: Path | str,
    slides_root: Path | str = Path("data/slides"),
    *,
    deck_id: str | None = None,
    ticker: str | None = None,
    dpi: int = 150,
    force: bool = False,
) -> DeckManifest:
    """Render all slides of ``pdf_path`` to PNGs and save ``manifest.json``.

    Images are written to ``<slides_root>/<deck_id>/slide_XXX.png`` (1-indexed).
    """
    src_path = Path(pdf_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Deck PDF not found: {src_path}")
    if dpi <= 0:
        raise ValueError("dpi must be positive")

    resolved_deck_id = (deck_id or src_path.stem).strip()
    resolved_ticker = (ticker or infer_ticker_from_deck_id(resolved_deck_id)).strip().upper()
    deck_sha256 = compute_sha256(src_path)

    deck_dir = Path(slides_root) / resolved_deck_id
    deck_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = deck_dir / "manifest.json"

    if not force and manifest_path.is_file():
        try:
            existing = DeckManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
            all_pngs_exist = all(
                (deck_dir / s.image_filename).is_file() for s in existing.slides
            )
            if (
                existing.deck_sha256 == deck_sha256
                and existing.dpi == dpi
                and existing.page_count == len(existing.slides)
                and all_pngs_exist
            ):
                return existing
        except (OSError, ValueError):
            pass

    slides: list[SlideManifestEntry] = []
    with pymupdf.open(src_path) as doc:
        page_count = len(doc)
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            filename = f"slide_{idx:03d}.png"
            out_png = deck_dir / filename
            pix.save(out_png)
            slides.append(
                SlideManifestEntry(
                    slide_index=idx,
                    image_filename=filename,
                    width=int(pix.width),
                    height=int(pix.height),
                    text=page.get_text("text"),
                )
            )

    manifest = DeckManifest(
        deck_id=resolved_deck_id,
        ticker=resolved_ticker,
        source_pdf=src_path.name,
        deck_sha256=deck_sha256,
        dpi=dpi,
        page_count=page_count,
        slides=slides,
    )
    manifest_path.write_text(
        json.dumps(manifest.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest
