"""Content-addressed ColQwen2 embedding cache and Qdrant multi-vector store."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

DEFAULT_MODEL_NAME = "vidore/colqwen2-v1.0-hf"
DEFAULT_COLLECTION = "filingdiff_slides_v1"
DEFAULT_QDRANT_URL = "http://localhost:6333"
_MB = 1024.0 * 1024.0


class SlideEmbeddingRecord(BaseModel):
    """Metadata and embedding matrix stats for one slide."""

    deck_id: str
    ticker: str
    slide_index: int
    n_tokens: int
    raw_tokens: int
    dim: int
    normalized: bool
    image_path: str | None = None


class VisualSearchHit(BaseModel):
    """Single slide result from Qdrant MaxSim multi-vector retrieval."""

    point_id: str
    deck_id: str
    ticker: str
    slide_index: int
    score: float
    image_path: str | None = None
    n_tokens: int | None = None


def compute_maxsim(query_vecs: np.ndarray, doc_vecs: np.ndarray) -> float:
    """Compute ColBERT/ColQwen2 late-interaction MaxSim score in float32 NumPy.

    When vectors are L2 unit-normalized, ``q @ d.T`` equals cosine similarity
    and matches Qdrant ``Distance.DOT`` + ``MultiVectorComparator.MAX_SIM``.
    """
    q = np.asarray(query_vecs, dtype=np.float32)
    d = np.asarray(doc_vecs, dtype=np.float32)
    if q.ndim != 2 or d.ndim != 2 or q.shape[0] == 0 or d.shape[0] == 0:
        return 0.0
    if q.shape[1] != d.shape[1]:
        raise ValueError(f"Dimension mismatch: query dim={q.shape[1]} vs doc dim={d.shape[1]}")
    sim_matrix = q @ d.T
    return float(sim_matrix.max(axis=1).sum())


def estimate_storage_bytes(
    n_tokens_total: int,
    dim: int = 128,
    *,
    n_slides: int | None = None,
) -> dict[str, float | int]:
    """Estimate float32 disk vs. INT8 scalar-quantized RAM storage footprint."""
    raw_float32_bytes = 4 * dim * n_tokens_total
    sq8_int8_bytes = 1 * dim * n_tokens_total
    result: dict[str, float | int] = {
        "n_tokens_total": int(n_tokens_total),
        "dim": int(dim),
        "raw_float32_bytes": int(raw_float32_bytes),
        "sq8_int8_bytes": int(sq8_int8_bytes),
        "raw_float32_mb": round(raw_float32_bytes / _MB, 3),
        "sq8_int8_mb": round(sq8_int8_bytes / _MB, 3),
        "compression_ratio": 4.0 if n_tokens_total > 0 else 0.0,
    }
    if n_slides and n_slides > 0:
        scale = 1000.0 / float(n_slides)
        result["per_1000_slides_float32_mb"] = round((raw_float32_bytes * scale) / _MB, 2)
        result["per_1000_slides_sq8_mb"] = round((sq8_int8_bytes * scale) / _MB, 2)
    return result


def make_slide_cache_key(
    *,
    deck_sha256: str,
    model_name: str = DEFAULT_MODEL_NAME,
    max_edge: int = 1280,
    image_tokens_only: bool = True,
) -> str:
    """Build deterministic 16-char SHA-256 cache key for deck embeddings."""
    payload = json.dumps(
        {
            "deck_sha256": deck_sha256,
            "model_name": model_name,
            "max_edge": max_edge,
            "image_tokens_only": image_tokens_only,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def make_query_cache_key(model_name: str = DEFAULT_MODEL_NAME) -> str:
    """Build deterministic 16-char SHA-256 cache key for query embeddings."""
    return hashlib.sha256(model_name.encode("utf-8")).hexdigest()[:16]


class EmbeddingCache:
    """Content-addressed ``.npz`` cache for slide and query multi-vector embeddings."""

    def __init__(self, cache_dir: Path | str = Path("data/colqwen2_embeddings")) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def slide_cache_path(
        self,
        *,
        deck_id: str,
        deck_sha256: str,
        model_name: str = DEFAULT_MODEL_NAME,
        max_edge: int = 1280,
        image_tokens_only: bool = True,
    ) -> Path:
        """Return ``.npz`` path keyed by deck ID and config hash."""
        key = make_slide_cache_key(
            deck_sha256=deck_sha256,
            model_name=model_name,
            max_edge=max_edge,
            image_tokens_only=image_tokens_only,
        )
        return self.cache_dir / f"{deck_id}_{key}.npz"

    def save_deck_embeddings(
        self,
        *,
        deck_id: str,
        deck_sha256: str,
        slides: Sequence[tuple[SlideEmbeddingRecord, np.ndarray]],
        model_name: str = DEFAULT_MODEL_NAME,
        max_edge: int = 1280,
        image_tokens_only: bool = True,
    ) -> Path:
        """Persist all slide embeddings and metadata for a deck to ``.npz``."""
        path = self.slide_cache_path(
            deck_id=deck_id,
            deck_sha256=deck_sha256,
            model_name=model_name,
            max_edge=max_edge,
            image_tokens_only=image_tokens_only,
        )
        arrays: dict[str, np.ndarray] = {}
        metadata: list[dict[str, Any]] = []
        for record, mat in slides:
            arr_key = f"s_{record.slide_index:03d}"
            arrays[arr_key] = np.ascontiguousarray(mat, dtype=np.float16)
            metadata.append(record.model_dump())

        arrays["meta_json"] = np.array([json.dumps(metadata, ensure_ascii=False)])
        tmp_path = path.with_suffix(".tmp.npz")
        np.savez(tmp_path, **arrays)
        tmp_path.replace(path)
        return path

    def load_deck_embeddings(
        self,
        *,
        deck_id: str,
        deck_sha256: str,
        model_name: str = DEFAULT_MODEL_NAME,
        max_edge: int = 1280,
        image_tokens_only: bool = True,
    ) -> list[tuple[SlideEmbeddingRecord, np.ndarray]] | None:
        """Load cached slide embeddings in float32, or ``None`` if absent."""
        path = self.slide_cache_path(
            deck_id=deck_id,
            deck_sha256=deck_sha256,
            model_name=model_name,
            max_edge=max_edge,
            image_tokens_only=image_tokens_only,
        )
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            meta_list = json.loads(str(data["meta_json"][0]))
            loaded: list[tuple[SlideEmbeddingRecord, np.ndarray]] = []
            for item in meta_list:
                rec = SlideEmbeddingRecord.model_validate(item)
                arr_key = f"s_{rec.slide_index:03d}"
                mat_f32 = np.asarray(data[arr_key], dtype=np.float32)
                loaded.append((rec, mat_f32))
            return loaded

    def query_cache_path(self, model_name: str = DEFAULT_MODEL_NAME) -> Path:
        """Return ``.npz`` path for cached query embeddings."""
        key = make_query_cache_key(model_name=model_name)
        return self.cache_dir / f"queries_{key}.npz"

    @staticmethod
    def _query_hash(query: str) -> str:
        return hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]

    def load_query_embeddings(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> dict[str, np.ndarray]:
        """Load all cached query -> float32 embedding matrices."""
        path = self.query_cache_path(model_name=model_name)
        if not path.is_file():
            return {}
        with np.load(path, allow_pickle=False) as data:
            mapping: dict[str, str] = json.loads(str(data["queries_json"][0]))
            return {
                query_text: np.asarray(data[arr_key], dtype=np.float32)
                for query_text, arr_key in mapping.items()
                if arr_key in data
            }

    def save_query_embeddings(
        self,
        query_vectors: dict[str, np.ndarray],
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> Path:
        """Merge and persist query embeddings to ``queries_<key>.npz``."""
        existing = self.load_query_embeddings(model_name=model_name)
        existing.update(query_vectors)

        path = self.query_cache_path(model_name=model_name)
        arrays: dict[str, np.ndarray] = {}
        mapping: dict[str, str] = {}
        for query_text, mat in existing.items():
            arr_key = f"q_{self._query_hash(query_text)}"
            arrays[arr_key] = np.ascontiguousarray(mat, dtype=np.float16)
            mapping[query_text] = arr_key

        arrays["queries_json"] = np.array([json.dumps(mapping, ensure_ascii=False)])
        tmp_path = path.with_suffix(".tmp.npz")
        np.savez(tmp_path, **arrays)
        tmp_path.replace(path)
        return path


def build_colqwen2_collection_config(
    *,
    dim: int = 128,
    quantized: bool = True,
) -> tuple[dict[str, models.VectorParams], models.ScalarQuantization | None]:
    """Build Qdrant multi-vector MaxSim + optional INT8 scalar quantization config.

    ColQwen2 produces unit L2-normed embeddings per token/patch, so
    ``Distance.DOT`` equals cosine similarity while enabling INT8 quantization
    and avoiding HNSW graph traversal (``m=0``) for MaxSim scoring.
    """
    vectors_config = {
        "colqwen2": models.VectorParams(
            size=dim,
            distance=models.Distance.DOT,
            multivector_config=models.MultiVectorConfig(
                comparator=models.MultiVectorComparator.MAX_SIM
            ),
            hnsw_config=models.HnswConfigDiff(m=0),
            memory=models.Memory.COLD,
        )
    }
    quant_config = (
        models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8,
                quantile=0.99,
                memory=models.Memory.PINNED,
            )
        )
        if quantized
        else None
    )
    return vectors_config, quant_config


class VisualSlideStore:
    """Qdrant multi-vector MaxSim storage and search client for slide embeddings."""

    def __init__(
        self,
        url: str | None = None,
        *,
        client: QdrantClient | None = None,
        timeout: int = 30,
    ) -> None:
        if client is not None:
            self.client = client
            self.url = ":injected:"
        else:
            self.url = (url or os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL)).strip()
            self.client = QdrantClient(url=self.url, timeout=timeout)

    @staticmethod
    def make_point_id(deck_sha256: str, slide_index: int) -> str:
        """Compute deterministic UUIDv5 point ID for idempotent slide upserts."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{deck_sha256}:{slide_index}"))

    def ensure_collection(
        self,
        collection_name: str = DEFAULT_COLLECTION,
        *,
        dim: int = 128,
        quantized: bool = True,
    ) -> None:
        """Create the multi-vector collection and payload indexes if absent."""
        if not self.client.collection_exists(collection_name):
            vectors_config, quant_config = build_colqwen2_collection_config(
                dim=dim,
                quantized=quantized,
            )
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=vectors_config,
                quantization_config=quant_config,
            )

        for field_name, schema in (
            ("deck_id", models.PayloadSchemaType.KEYWORD),
            ("ticker", models.PayloadSchemaType.KEYWORD),
            ("slide_index", models.PayloadSchemaType.INTEGER),
        ):
            self.client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=schema,
            )

    def upsert_slides(
        self,
        *,
        collection_name: str = DEFAULT_COLLECTION,
        deck_id: str,
        ticker: str,
        deck_sha256: str,
        slides: Sequence[tuple[SlideEmbeddingRecord, np.ndarray]],
        batch_size: int = 16,
    ) -> int:
        """Idempotently upsert slide multi-vectors and payload metadata into Qdrant."""
        points: list[models.PointStruct] = []
        clean_ticker = ticker.strip().upper()
        for record, mat in slides:
            point_id = self.make_point_id(deck_sha256, record.slide_index)
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={"colqwen2": np.asarray(mat, dtype=np.float32).tolist()},
                    payload={
                        "deck_id": deck_id,
                        "ticker": clean_ticker,
                        "deck_sha256": deck_sha256,
                        "slide_index": int(record.slide_index),
                        "image_path": record.image_path,
                        "n_tokens": int(record.n_tokens),
                        "raw_tokens": int(record.raw_tokens),
                    },
                )
            )

        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=collection_name,
                points=points[start : start + batch_size],
            )
        return len(points)

    def search(
        self,
        query_vector: np.ndarray,
        *,
        collection_name: str = DEFAULT_COLLECTION,
        top_k: int = 5,
        ticker: str | None = None,
        deck_id: str | None = None,
        use_quantization: bool = True,
        rescore: bool = True,
        oversampling: float = 2.0,
    ) -> list[VisualSearchHit]:
        """Query Qdrant using MaxSim over multi-vector ``colqwen2`` embeddings."""
        conditions: list[models.FieldCondition] = []
        if ticker is not None and ticker.strip():
            conditions.append(
                models.FieldCondition(
                    key="ticker",
                    match=models.MatchValue(value=ticker.strip().upper()),
                )
            )
        if deck_id is not None and deck_id.strip():
            conditions.append(
                models.FieldCondition(
                    key="deck_id",
                    match=models.MatchValue(value=deck_id.strip()),
                )
            )
        query_filter = models.Filter(must=conditions) if conditions else None  # type: ignore[arg-type]

        q_list = np.asarray(query_vector, dtype=np.float32).tolist()
        search_params = models.SearchParams(
            quantization=models.QuantizationSearchParams(
                ignore=not use_quantization,
                rescore=rescore,
                oversampling=oversampling,
            )
        )
        response = self.client.query_points(
            collection_name=collection_name,
            query=q_list,
            using="colqwen2",
            query_filter=query_filter,
            limit=top_k,
            search_params=search_params,
            with_payload=True,
        )

        hits: list[VisualSearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                VisualSearchHit(
                    point_id=str(point.id),
                    deck_id=str(payload.get("deck_id", "")),
                    ticker=str(payload.get("ticker", "")),
                    slide_index=int(payload.get("slide_index", 0)),
                    score=float(point.score),
                    image_path=payload.get("image_path"),
                    n_tokens=payload.get("n_tokens"),
                )
            )
        return hits
