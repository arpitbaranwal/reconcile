"""Visual vs. BM25 slide retrieval evaluation contracts, metrics, and text baseline."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from filingdiff.deck.render import DeckManifest

_TOKEN_RE = re.compile(r"[0-9A-Za-z]+")


class RetrievalEvalQuery(BaseModel):
    """Single slide-level retrieval test query with ground-truth slide indices."""

    query_id: str
    ticker: str
    deck_id: str
    query: str
    relevant_slides: list[int] = Field(min_length=1)
    category: str = ""

    @field_validator("ticker")
    @classmethod
    def _normalize_ticker(cls, value: str) -> str:
        return value.strip().upper()


def load_retrieval_eval_jsonl(path: Path | str) -> list[RetrievalEvalQuery]:
    """Load retrieval benchmark queries from a JSONL file."""
    src = Path(path)
    items: list[RetrievalEvalQuery] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            items.append(RetrievalEvalQuery.model_validate_json(stripped))
    return items


def save_retrieval_eval_jsonl(
    queries: Sequence[RetrievalEvalQuery],
    path: Path | str,
) -> None:
    """Save retrieval benchmark queries to a JSONL file."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(q.model_dump(), ensure_ascii=False) for q in queries]
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def compute_recall_at_k(
    ranked_slides: Sequence[int],
    relevant_slides: Sequence[int],
    k: int,
) -> float:
    """Return 1.0 if any relevant slide appears in top-``k`` results, else 0.0."""
    if k <= 0 or not relevant_slides:
        return 0.0
    rel = set(relevant_slides)
    return 1.0 if any(s in rel for s in ranked_slides[:k]) else 0.0


def compute_mrr_at_k(
    ranked_slides: Sequence[int],
    relevant_slides: Sequence[int],
    k: int = 5,
) -> float:
    """Compute reciprocal rank of the first relevant slide within top-``k``."""
    if k <= 0 or not relevant_slides:
        return 0.0
    rel = set(relevant_slides)
    for rank, slide_idx in enumerate(ranked_slides[:k], start=1):
        if slide_idx in rel:
            return 1.0 / float(rank)
    return 0.0


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def bm25_rank_slides(
    query: str,
    slides: Sequence[tuple[int, str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[int, float]]:
    """Rank ``(slide_index, native_pdf_text)`` pairs using Okapi BM25."""
    if not slides:
        return []
    q_tokens = list(dict.fromkeys(_tokenize(query)))
    if not q_tokens:
        return [(slide_idx, 0.0) for slide_idx, _ in slides]

    doc_tokens: list[tuple[int, Counter[str], int]] = []
    df: Counter[str] = Counter()
    total_len = 0
    for slide_idx, text in slides:
        tokens = _tokenize(text)
        tf = Counter(tokens)
        doc_len = len(tokens)
        total_len += doc_len
        doc_tokens.append((slide_idx, tf, doc_len))
        for tok in tf:
            df[tok] += 1

    n_docs = len(slides)
    avg_len = max(1.0, total_len / float(n_docs))

    scored: list[tuple[int, float]] = []
    for slide_idx, tf, doc_len in doc_tokens:
        score = 0.0
        for tok in q_tokens:
            freq = tf.get(tok, 0)
            if freq == 0:
                continue
            doc_freq = df.get(tok, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1.0 - b + b * (doc_len / avg_len))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        scored.append((slide_idx, score))

    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored


def bm25_search_manifest(
    manifest: DeckManifest,
    query: str,
    top_k: int = 5,
) -> list[tuple[int, float]]:
    """Run BM25 text baseline over a single deck's native PDF slide text."""
    pairs = [(s.slide_index, s.text) for s in manifest.slides]
    return bm25_rank_slides(query, pairs)[:top_k]
