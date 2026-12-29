"""Offline unit tests for ColQwen2 cache, Qdrant multi-vector store, and retrieval eval."""

from __future__ import annotations

import json
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from qdrant_client import QdrantClient, models

from filingdiff.deck.render import DeckManifest, SlideManifestEntry
from filingdiff.evals.retrieval import (
    RetrievalEvalQuery,
    bm25_rank_slides,
    compute_mrr_at_k,
    compute_recall_at_k,
    load_retrieval_eval_jsonl,
    save_retrieval_eval_jsonl,
)
from filingdiff.vision.visual_index import (
    DEFAULT_MODEL_NAME,
    EmbeddingCache,
    SlideEmbeddingRecord,
    VisualSlideStore,
    build_colqwen2_collection_config,
    compute_maxsim,
    estimate_storage_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import (
    eval_retrieval,
    export_colab_bundle,
    import_colab_embeddings,
    index_slides_visual,
)


def test_compute_maxsim_exact_hand_calculation() -> None:
    """compute_maxsim matches hand-computed sum of per-query-token max dot products."""
    query = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    doc = np.array(
        [
            [0.8, 0.2, 0.0],
            [0.1, 0.9, 0.0],
            [-0.5, 0.4, 0.0],
        ],
        dtype=np.float32,
    )
    # Row 0 max dot = 0.8; row 1 max dot = 0.9 -> MaxSim = 1.7
    assert compute_maxsim(query, doc) == pytest.approx(1.7)
    assert compute_maxsim(np.empty((0, 3)), doc) == 0.0

    with pytest.raises(ValueError, match="Dimension mismatch"):
        compute_maxsim(np.ones((2, 3)), np.ones((2, 4)))


def test_embedding_cache_roundtrip_and_key_invalidation(tmp_path: Path) -> None:
    """EmbeddingCache round-trips deck/query vectors and invalidates on config changes."""
    cache = EmbeddingCache(tmp_path / "cache")
    mat1 = np.array([[0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
    rec1 = SlideEmbeddingRecord(
        deck_id="DECK_A",
        ticker="NVDA",
        slide_index=1,
        n_tokens=2,
        raw_tokens=5,
        dim=2,
        normalized=True,
        image_path="slide_001.png",
    )

    cache.save_deck_embeddings(
        deck_id="DECK_A",
        deck_sha256="abc123",
        slides=[(rec1, mat1)],
        max_edge=1280,
        image_tokens_only=True,
    )

    loaded = cache.load_deck_embeddings(
        deck_id="DECK_A",
        deck_sha256="abc123",
        max_edge=1280,
        image_tokens_only=True,
    )
    assert loaded is not None
    assert len(loaded) == 1
    assert loaded[0][0].slide_index == 1
    assert np.allclose(loaded[0][1], mat1, atol=1e-3)

    # Changing max_edge or image_tokens_only misses cache cleanly.
    assert (
        cache.load_deck_embeddings(
            deck_id="DECK_A",
            deck_sha256="abc123",
            max_edge=1024,
            image_tokens_only=True,
        )
        is None
    )
    assert (
        cache.load_deck_embeddings(
            deck_id="DECK_A",
            deck_sha256="abc123",
            max_edge=1280,
            image_tokens_only=False,
        )
        is None
    )

    # Query cache round-trip and merge.
    q1 = np.array([[1.0, 0.0]], dtype=np.float32)
    q2 = np.array([[0.0, 1.0]], dtype=np.float32)
    cache.save_query_embeddings({"revenue q3": q1})
    cache.save_query_embeddings({"free cash flow": q2})
    loaded_q = cache.load_query_embeddings()
    assert set(loaded_q.keys()) == {"revenue q3", "free cash flow"}
    assert np.allclose(loaded_q["revenue q3"], q1, atol=1e-3)


def test_qdrant_memory_store_idempotent_upsert_and_quant_config() -> None:
    """VisualSlideStore supports deterministic UUID upserts and MaxSim search offline."""
    vectors_cfg, quant_cfg = build_colqwen2_collection_config(dim=128, quantized=True)
    vp = vectors_cfg["colqwen2"]
    assert vp.size == 128
    assert vp.distance == models.Distance.DOT
    assert vp.memory == models.Memory.COLD
    assert vp.hnsw_config is not None and vp.hnsw_config.m == 0
    assert vp.multivector_config is not None
    assert vp.multivector_config.comparator == models.MultiVectorComparator.MAX_SIM
    assert quant_cfg is not None
    assert quant_cfg.scalar.type == models.ScalarType.INT8
    assert quant_cfg.scalar.quantile == 0.99
    assert quant_cfg.scalar.memory == models.Memory.PINNED

    pid_a = VisualSlideStore.make_point_id("sha_abc", 4)
    pid_b = VisualSlideStore.make_point_id("sha_abc", 4)
    pid_c = VisualSlideStore.make_point_id("sha_abc", 5)
    assert pid_a == pid_b
    assert pid_a != pid_c

    mem_client = QdrantClient(":memory:")
    store = VisualSlideStore(client=mem_client)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        store.ensure_collection("slides_test", dim=4, quantized=False)

    rec1 = SlideEmbeddingRecord(
        deck_id="META_Q3",
        ticker="META",
        slide_index=4,
        n_tokens=2,
        raw_tokens=4,
        dim=4,
        normalized=True,
    )
    vec1 = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)

    rec2 = SlideEmbeddingRecord(
        deck_id="META_Q3",
        ticker="META",
        slide_index=10,
        n_tokens=2,
        raw_tokens=4,
        dim=4,
        normalized=True,
    )
    vec2 = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)

    store.upsert_slides(
        collection_name="slides_test",
        deck_id="META_Q3",
        ticker="META",
        deck_sha256="sha_meta",
        slides=[(rec1, vec1), (rec2, vec2)],
    )
    # Re-upsert same slides must remain idempotent (still 2 points).
    store.upsert_slides(
        collection_name="slides_test",
        deck_id="META_Q3",
        ticker="META",
        deck_sha256="sha_meta",
        slides=[(rec1, vec1), (rec2, vec2)],
    )
    assert mem_client.count("slides_test").count == 2

    q_vec = np.array([[0.9, 0.1, 0.0, 0.0]], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        hits = store.search(
            q_vec,
            collection_name="slides_test",
            ticker="META",
            use_quantization=False,
        )
    assert len(hits) == 2
    assert hits[0].slide_index == 4
    assert hits[0].score == pytest.approx(compute_maxsim(q_vec, vec1), abs=1e-4)


def test_estimate_storage_bytes_math() -> None:
    """Storage estimator computes exact 4x float32 vs 1x SQ8 byte footprints."""
    est = estimate_storage_bytes(n_tokens_total=10_000, dim=128, n_slides=10)
    assert est["raw_float32_bytes"] == 4 * 128 * 10_000
    assert est["sq8_int8_bytes"] == 1 * 128 * 10_000
    assert est["compression_ratio"] == 4.0
    assert est["per_1000_slides_float32_mb"] == pytest.approx(
        (4 * 128 * 10_000 * 100.0) / (1024 * 1024),
        abs=0.05,
    )


def test_retrieval_metrics_and_bm25_baseline() -> None:
    """Verify Recall@k, MRR@k, BM25 ranking, and retrieval_eval_v1.jsonl schema."""
    ranked = [12, 9, 4, 2, 1]
    assert compute_recall_at_k(ranked, [9], 1) == 0.0
    assert compute_recall_at_k(ranked, [9], 3) == 1.0
    assert compute_mrr_at_k(ranked, [9], 5) == pytest.approx(0.5)
    assert compute_mrr_at_k(ranked, [99], 5) == 0.0

    slides = [
        (1, "Cover slide November 2026"),
        (9, "GAAP P&L Financial Measures Revenue Operating Income Diluted EPS"),
        (13, "Reconciliation of Non-GAAP to GAAP Operating Expenses Net Income"),
    ]
    bm25_res = bm25_rank_slides("GAAP P&L revenue operating income diluted EPS", slides)
    assert bm25_res[0][0] == 9

    eval_path = Path("evals/retrieval_eval_v1.jsonl")
    if eval_path.is_file():
        queries = load_retrieval_eval_jsonl(eval_path)
        assert len(queries) == 18


def test_colab_bundle_npz_roundtrip_and_cache_only_failures(tmp_path: Path) -> None:
    """Colab bundle export, notebook-format .npz import, and --cache-only guards work offline."""
    # Verify notebook file is valid nbformat JSON with 6 code cells.
    nb_path = REPO_ROOT / "notebooks" / "embed_colqwen2_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 6

    slides_dir = tmp_path / "slides"
    deck_dir = slides_dir / "TEST_Q3"
    deck_dir.mkdir(parents=True)
    # Oversized 2560x1440 slide should be downscaled to max_edge=1280 in bundle.
    Image.new("RGB", (2560, 1440), color=(20, 40, 80)).save(deck_dir / "slide_001.png")

    manifest = DeckManifest(
        deck_id="TEST_Q3",
        ticker="TEST",
        source_pdf="TEST_Q3.pdf",
        deck_sha256="deadbeef1234",
        dpi=150,
        page_count=1,
        slides=[
            SlideManifestEntry(
                slide_index=1,
                image_filename="slide_001.png",
                width=2560,
                height=1440,
                text="Test Q3 revenue summary",
            )
        ],
    )
    (deck_dir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(), indent=2),
        encoding="utf-8",
    )

    dataset_path = tmp_path / "retrieval_eval.jsonl"
    save_retrieval_eval_jsonl(
        [
            RetrievalEvalQuery(
                query_id="q1",
                ticker="TEST",
                deck_id="TEST_Q3",
                query="Test Q3 revenue",
                relevant_slides=[1],
            )
        ],
        dataset_path,
    )

    bundle_dir = tmp_path / "colab_bundle"
    bundle_zip = tmp_path / "colab_bundle.zip"
    summary = export_colab_bundle.export_colab_bundle(
        slides_dir=slides_dir,
        dataset_path=dataset_path,
        bundle_dir=bundle_dir,
        zip_path=bundle_zip,
        max_edge=1280,
    )
    assert bundle_zip.is_file()
    assert summary["total_slides"] == 1
    assert summary["total_queries"] == 1

    bundle_manifest = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    slide_meta = bundle_manifest["decks"][0]["slides"][0]
    assert slide_meta["width"] == 1280
    assert slide_meta["height"] == 720

    # Empty cache directory -> --cache-only must fail gracefully without Modal calls.
    empty_cache = tmp_path / "empty_cache"
    assert (
        index_slides_visual.main(
            [
                "--slides-dir",
                str(slides_dir),
                "--cache-dir",
                str(empty_cache),
                "--cache-only",
                "--skip-qdrant",
            ]
        )
        == 1
    )
    assert (
        eval_retrieval.main(
            [
                "--dataset",
                str(dataset_path),
                "--slides-dir",
                str(slides_dir),
                "--cache-dir",
                str(empty_cache),
                "--cache-only",
            ]
        )
        == 1
    )

    # Simulate Colab Cell 6 writing exact .npz files into a zip, then import & validate.
    colab_out = tmp_path / "colab_out"
    colab_out.mkdir()
    deck_info = bundle_manifest["decks"][0]
    slide_vec = np.ones((4, 128), dtype=np.float16) / np.sqrt(128.0)
    np.savez(
        colab_out / deck_info["cache_filename"],
        **{
            slide_meta["arr_key"]: slide_vec,
            "meta_json": np.array(
                [
                    json.dumps(
                        [
                            {
                                "deck_id": deck_info["deck_id"],
                                "ticker": deck_info["ticker"],
                                "slide_index": 1,
                                "n_tokens": 4,
                                "raw_tokens": 8,
                                "dim": 128,
                                "normalized": True,
                                "image_path": slide_meta["local_image_path"],
                            }
                        ]
                    )
                ]
            ),
        },
    )

    q_info = bundle_manifest["queries"][0]
    q_vec = np.ones((3, 128), dtype=np.float16) / np.sqrt(128.0)
    np.savez(
        colab_out / bundle_manifest["query_cache_filename"],
        **{
            q_info["arr_key"]: q_vec,
            "queries_json": np.array([json.dumps({q_info["query"]: q_info["arr_key"]})]),
        },
    )

    emb_zip = tmp_path / "colqwen2_embeddings.zip"
    with zipfile.ZipFile(emb_zip, "w") as zf:
        for fpath in colab_out.glob("*.npz"):
            zf.write(fpath, arcname=f"colqwen2_embeddings/{fpath.name}")

    import_dir = tmp_path / "imported_cache"
    imported = import_colab_embeddings.import_and_validate_embeddings(
        zip_path=emb_zip,
        cache_dir=import_dir,
        slides_dir=slides_dir,
        dataset_path=dataset_path,
        model_name=DEFAULT_MODEL_NAME,
        max_edge=1280,
    )
    assert imported["total_queries"] == 1
    assert imported["decks"][0]["slides"] == 1

    cache = EmbeddingCache(import_dir)
    loaded_slides = cache.load_deck_embeddings(
        deck_id="TEST_Q3",
        deck_sha256="deadbeef1234",
        model_name=DEFAULT_MODEL_NAME,
        max_edge=1280,
    )
    assert loaded_slides is not None
    assert loaded_slides[0][1].dtype == np.float32
    assert loaded_slides[0][1].shape == (4, 128)
    assert len(cache.load_query_embeddings(DEFAULT_MODEL_NAME)) == 1

    # Now --cache-only indexing (with --skip-qdrant) succeeds cleanly!
    assert (
        index_slides_visual.main(
            [
                "--slides-dir",
                str(slides_dir),
                "--cache-dir",
                str(import_dir),
                "--cache-only",
                "--skip-qdrant",
            ]
        )
        == 0
    )
