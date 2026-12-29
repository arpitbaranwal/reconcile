"""Hybrid RRF slide retrieval + SEC narrative & appendix evidence loader."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from filingdiff.deck.render import DeckManifest
from filingdiff.evals.retrieval import bm25_search_manifest
from filingdiff.models import NarrativeChunk
from filingdiff.sec.store import SecTruthStore
from filingdiff.vision.extraction_schemas import ExtractedClaim

_TOKEN_RE = re.compile(r"[0-9A-Za-z]+")


class AppendixSlideHit(BaseModel):
    """Retrieved slide candidate with RRF score and cached VLM claims."""

    deck_id: str
    slide_index: int = Field(ge=1)
    rrf_score: float
    text_snippet: str = ""
    claims: list[ExtractedClaim] = Field(default_factory=list)


class ReconciliationEvidence(BaseModel):
    """Evidence bundle returned by Hop 1 hybrid retrieval across SEC & deck sources."""

    ex99_chunks: list[NarrativeChunk] = Field(default_factory=list)
    mda_chunks: list[NarrativeChunk] = Field(default_factory=list)
    appendix_slides: list[AppendixSlideHit] = Field(default_factory=list)


def rrf_fuse(
    rankings: Sequence[Sequence[tuple[Any, float]]],
    k: int = 60,
) -> list[tuple[Any, float]]:
    """Fuse multiple ranked ``(item_id, score)`` lists via Reciprocal Rank Fusion."""
    scores: dict[Any, float] = {}
    for ranking in rankings:
        seen_in_list: set[Any] = set()
        rank = 0
        for item_id, _ in ranking:
            if item_id in seen_in_list:
                continue
            seen_in_list.add(item_id)
            rank += 1
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (float(k) + float(rank))

    return sorted(scores.items(), key=lambda pair: (-pair[1], str(pair[0])))


def _numeric_text_variants(value: float) -> list[str]:
    """Build plausible textual numeric formatting variants for exact snippet lookup."""
    mag = abs(value)
    variants: list[str] = []
    if mag >= 1000 and abs(mag - round(mag)) < 1e-4:
        variants.append(f"{round(mag):,}")
        variants.append(str(round(mag)))
    elif abs(mag - round(mag)) < 1e-4:
        variants.append(str(round(mag)))
    else:
        for dec in (2, 1):
            formatted = f"{mag:.{dec}f}"
            if formatted not in variants:
                variants.append(formatted)
                if formatted.endswith("0"):
                    trimmed = formatted.rstrip("0").rstrip(".")
                    if trimmed not in variants:
                        variants.append(trimmed)
    return variants


def _score_chunk_match(
    chunk: NarrativeChunk,
    query_tokens: set[str],
    num_variants: list[str],
) -> tuple[int, int]:
    """Rank chunks prioritizing exact numeric hits plus query keyword overlap."""
    txt_low = chunk.text.lower()
    num_hit = int(any(v in chunk.text for v in num_variants)) if num_variants else 0
    kw_hits = sum(1 for tok in query_tokens if len(tok) >= 3 and tok in txt_low)
    return (num_hit, kw_hits)


def _search_chunks_boosted(
    store: SecTruthStore,
    *,
    ticker: str,
    query: str,
    form_types: Sequence[str],
    numeric_value: float | None,
    limit: int = 5,
) -> list[NarrativeChunk]:
    """Combine FTS5 BM25 hits with numeric+keyword reranking across filing chunks."""
    num_variants = _numeric_text_variants(numeric_value) if numeric_value is not None else []
    fts_queries = [query]
    if num_variants:
        fts_queries.append(f"{query} {' '.join(num_variants[:2])}")

    pool_by_id: dict[str, NarrativeChunk] = {}
    for q in fts_queries:
        for chunk in store.search_narrative(
            ticker=ticker,
            query=q,
            form_types=form_types,
            limit=max(12, limit * 3),
        ):
            pool_by_id[chunk.chunk_id] = chunk

    # Fallback SQL LIKE scan when numeric tokens like '3.64' split ambiguously in FTS5 OR mode.
    if num_variants and hasattr(store, "_sqlite"):
        clean_forms = [ft.strip().upper() for ft in form_types if ft and ft.strip()]
        placeholders = ", ".join("?" for _ in clean_forms)
        for variant in num_variants[:2]:
            rows = store._sqlite.execute(
                f"""
                SELECT chunk_id, accession_no, ticker, form_type, filing_date, section, chunk_index, text
                FROM narrative_chunks
                WHERE UPPER(ticker) = UPPER(?)
                  AND UPPER(form_type) IN ({placeholders})
                  AND text LIKE ?
                ORDER BY filing_date DESC, chunk_index ASC
                LIMIT 8
                """,
                (ticker.strip(), *clean_forms, f"%{variant}%"),
            ).fetchall()
            for row in rows:
                chunk = NarrativeChunk(
                    chunk_id=row["chunk_id"],
                    accession_no=row["accession_no"],
                    ticker=row["ticker"],
                    form_type=row["form_type"],
                    filing_date=row["filing_date"],
                    section=row["section"],
                    chunk_index=row["chunk_index"],
                    text=row["text"],
                )
                pool_by_id[chunk.chunk_id] = chunk

    q_tokens = {t.lower() for t in _TOKEN_RE.findall(query)}
    ranked = sorted(
        pool_by_id.values(),
        key=lambda c: (
            _score_chunk_match(c, q_tokens, num_variants),
            c.filing_date.toordinal(),
            -c.chunk_index,
        ),
        reverse=True,
    )
    return ranked[:limit]


class HybridRetriever:
    """Combines BM25 slide text, optional Qdrant ColQwen2 SQ8+Rescore, and SEC FTS5."""

    def __init__(
        self,
        store: SecTruthStore,
        *,
        slides_dir: Path | str = Path("data/slides"),
        extractions_dir: Path | str = Path("data/extractions"),
        visual_cache_dir: Path | str = Path("data/colqwen2_embeddings"),
        qdrant_url: str | None = None,
        enable_visual: bool = True,
    ) -> None:
        self.store = store
        self.slides_dir = Path(slides_dir)
        self.extractions_dir = Path(extractions_dir)
        self.visual_cache_dir = Path(visual_cache_dir)
        self.qdrant_url = qdrant_url
        self.enable_visual = enable_visual

        self._manifests: dict[str, DeckManifest] = {}
        self._deck_claims: dict[str, dict[int, list[ExtractedClaim]]] = {}
        self._query_vecs: dict[str, Any] | None = None
        self._visual_store: Any = None
        self._visual_checked = False

    def _get_manifest(self, deck_id: str) -> DeckManifest | None:
        if deck_id not in self._manifests:
            mpath = self.slides_dir / deck_id / "manifest.json"
            if not mpath.is_file():
                return None
            self._manifests[deck_id] = DeckManifest.model_validate_json(
                mpath.read_text(encoding="utf-8")
            )
        return self._manifests[deck_id]

    def _get_deck_claims(self, deck_id: str) -> dict[int, list[ExtractedClaim]]:
        if deck_id not in self._deck_claims:
            out: dict[int, list[ExtractedClaim]] = {}
            cpath = self.extractions_dir / f"{deck_id}_claims.json"
            if cpath.is_file():
                payload = json.loads(cpath.read_text(encoding="utf-8"))
                for s_obj in payload.get("slides", []):
                    s_idx = int(s_obj["slide_index"])
                    out[s_idx] = [ExtractedClaim.model_validate(c) for c in s_obj.get("claims", [])]
            self._deck_claims[deck_id] = out
        return self._deck_claims[deck_id]

    def _search_visual_slides(
        self,
        *,
        ticker: str,
        deck_id: str,
        query: str,
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        """Run optional cached-query ColQwen2 Qdrant search; return [] gracefully if offline."""
        if not self.enable_visual:
            return []
        try:
            from filingdiff.vision.visual_index import (
                DEFAULT_COLLECTION,
                DEFAULT_MODEL_NAME,
                EmbeddingCache,
                VisualSlideStore,
            )

            if not self._visual_checked:
                self._visual_checked = True
                if self.visual_cache_dir.is_dir():
                    cache = EmbeddingCache(self.visual_cache_dir)
                    self._query_vecs = cache.load_query_embeddings(DEFAULT_MODEL_NAME)
                    store = VisualSlideStore(url=self.qdrant_url)
                    store.client.get_collections()
                    self._visual_store = store

            if self._visual_store is None or not self._query_vecs or query not in self._query_vecs:
                return []

            hits = self._visual_store.search(
                self._query_vecs[query],
                collection_name=DEFAULT_COLLECTION,
                top_k=top_k,
                ticker=ticker,
                deck_id=deck_id,
                use_quantization=True,
                rescore=True,
                oversampling=2.0,
            )
            return [(h.slide_index, h.score) for h in hits]
        except (ImportError, OSError, RuntimeError, ValueError):
            return []

    def retrieve_reconciliation_evidence(
        self,
        *,
        ticker: str,
        deck_id: str,
        metric_name: str,
        period_label: str | None = None,
        numeric_value: float | None = None,
        limit: int = 5,
    ) -> ReconciliationEvidence:
        """Retrieve 8-K press release chunks, MD&A chunks, and RRF-fused appendix slides."""
        q_parts = [metric_name]
        if period_label:
            q_parts.append(period_label)
        query_str = " ".join(q_parts).strip()

        ex99 = _search_chunks_boosted(
            self.store,
            ticker=ticker,
            query=f"{query_str} non-GAAP reconciliation",
            form_types=["8-K"],
            numeric_value=numeric_value,
            limit=limit,
        )
        mda = _search_chunks_boosted(
            self.store,
            ticker=ticker,
            query=query_str,
            form_types=["10-Q", "10-K"],
            numeric_value=numeric_value,
            limit=limit,
        )

        # Normalize perturbed deck IDs (e.g. NVDA_Q3_FY27_PERTURBED_... -> NVDA_Q3_FY27)
        base_deck_id = deck_id.split("_PERTURBED_")[0]
        manifest = self._get_manifest(base_deck_id)
        claims_by_slide = self._get_deck_claims(base_deck_id)

        appendix_hits: list[AppendixSlideHit] = []
        if manifest is not None:
            slide_query = f"{query_str} reconciliation free cash flow non-gaap"
            bm25_hits = bm25_search_manifest(manifest, slide_query, top_k=limit)
            visual_hits = self._search_visual_slides(
                ticker=ticker,
                deck_id=base_deck_id,
                query=slide_query,
                top_k=limit,
            )
            rankings = [r for r in (bm25_hits, visual_hits) if r]
            fused = rrf_fuse(rankings, k=60)[:limit]
            slide_text_map = {s.slide_index: s.text for s in manifest.slides}
            for slide_idx, score in fused:
                appendix_hits.append(
                    AppendixSlideHit(
                        deck_id=base_deck_id,
                        slide_index=int(slide_idx),
                        rrf_score=round(score, 6),
                        text_snippet=slide_text_map.get(int(slide_idx), "")[:300],
                        claims=claims_by_slide.get(int(slide_idx), []),
                    )
                )

        return ReconciliationEvidence(
            ex99_chunks=ex99,
            mda_chunks=mda,
            appendix_slides=appendix_hits,
        )
