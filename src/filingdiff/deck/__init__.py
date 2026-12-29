"""Investor presentation PDF rendering and manifest utilities."""

from filingdiff.deck.render import (
    DeckManifest,
    SlideManifestEntry,
    compute_sha256,
    infer_ticker_from_deck_id,
    render_deck,
)

__all__ = [
    "DeckManifest",
    "SlideManifestEntry",
    "compute_sha256",
    "infer_ticker_from_deck_id",
    "render_deck",
]
