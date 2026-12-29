"""Head-to-head visual retrieval benchmark: BM25 Slide Text vs ColQwen2 Exact vs SQ8."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
from rich.console import Console
from rich.table import Table

from filingdiff.deck.render import DeckManifest
from filingdiff.evals.retrieval import (
    RetrievalEvalQuery,
    bm25_search_manifest,
    compute_mrr_at_k,
    compute_recall_at_k,
    load_retrieval_eval_jsonl,
)
from filingdiff.vision.modal_colqwen2 import (
    ColQwen2Embedder,
    app,
    deserialize_embeddings,
)
from filingdiff.vision.visual_index import (
    DEFAULT_COLLECTION,
    DEFAULT_MODEL_NAME,
    EmbeddingCache,
    VisualSlideStore,
    compute_maxsim,
)


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(0.95 * (len(ordered) - 1))))
    return ordered[idx]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for 3-way slide retrieval evaluation."""
    parser = argparse.ArgumentParser(
        description="Benchmark BM25 Slide Text vs ColQwen2 Exact vs SQ8+Rescore."
    )
    parser.add_argument("--dataset", type=Path, default=Path("evals/retrieval_eval_v1.jsonl"))
    parser.add_argument("--slides-dir", type=Path, default=Path("data/slides"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/colqwen2_embeddings"))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--qdrant-url", default=None)
    parser.add_argument("--max-edge", type=int, default=1280)
    parser.add_argument("--oversampling", type=float, default=2.0)
    parser.add_argument(
        "--bm25-only",
        action="store_true",
        help="Run only the offline BM25 Slide Text baseline without Qdrant/Modal",
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="Require query embeddings in local .npz cache; never call Modal",
    )
    return parser.parse_args(argv)


def _eval_bm25(
    queries: list[RetrievalEvalQuery],
    manifests: dict[str, DeckManifest],
) -> dict[str, float]:
    r1: list[float] = []
    r3: list[float] = []
    r5: list[float] = []
    mrr5: list[float] = []
    lat_ms: list[float] = []

    for q in queries:
        manifest = manifests[q.deck_id]
        t0 = time.perf_counter()
        ranked = [slide_idx for slide_idx, _ in bm25_search_manifest(manifest, q.query, top_k=5)]
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        r1.append(compute_recall_at_k(ranked, q.relevant_slides, 1))
        r3.append(compute_recall_at_k(ranked, q.relevant_slides, 3))
        r5.append(compute_recall_at_k(ranked, q.relevant_slides, 5))
        mrr5.append(compute_mrr_at_k(ranked, q.relevant_slides, 5))

    return {
        "r1": sum(r1) / len(r1),
        "r3": sum(r3) / len(r3),
        "r5": sum(r5) / len(r5),
        "mrr5": sum(mrr5) / len(mrr5),
        "p50_ms": median(lat_ms),
        "p95_ms": _p95(lat_ms),
    }


def _eval_qdrant_mode(
    *,
    store: VisualSlideStore,
    collection: str,
    queries: list[RetrievalEvalQuery],
    q_vecs: dict[str, np.ndarray],
    use_quantization: bool,
    rescore: bool,
    oversampling: float,
) -> tuple[dict[str, float], dict[str, list[tuple[int, float]]]]:
    r1: list[float] = []
    r3: list[float] = []
    r5: list[float] = []
    mrr5: list[float] = []
    lat_ms: list[float] = []
    per_query_hits: dict[str, list[tuple[int, float]]] = {}

    for q in queries:
        t0 = time.perf_counter()
        hits = store.search(
            q_vecs[q.query],
            collection_name=collection,
            top_k=5,
            ticker=q.ticker,
            deck_id=q.deck_id,
            use_quantization=use_quantization,
            rescore=rescore,
            oversampling=oversampling,
        )
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        ranked = [h.slide_index for h in hits]
        per_query_hits[q.query_id] = [(h.slide_index, h.score) for h in hits]
        r1.append(compute_recall_at_k(ranked, q.relevant_slides, 1))
        r3.append(compute_recall_at_k(ranked, q.relevant_slides, 3))
        r5.append(compute_recall_at_k(ranked, q.relevant_slides, 5))
        mrr5.append(compute_mrr_at_k(ranked, q.relevant_slides, 5))

    metrics = {
        "r1": sum(r1) / len(r1),
        "r3": sum(r3) / len(r3),
        "r5": sum(r5) / len(r5),
        "mrr5": sum(mrr5) / len(mrr5),
        "p50_ms": median(lat_ms),
        "p95_ms": _p95(lat_ms),
    }
    return metrics, per_query_hits


def main(argv: list[str] | None = None) -> int:
    """Run retrieval evaluation across BM25 text and Qdrant ColQwen2 modes."""
    _configure_utf8_stdio()
    args = parse_args(argv)
    console = Console(width=140 if not sys.stdout.isatty() else None)

    queries = load_retrieval_eval_jsonl(args.dataset)
    manifests: dict[str, DeckManifest] = {}
    for mpath in sorted(args.slides_dir.glob("*/manifest.json")):
        m = DeckManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
        manifests[m.deck_id] = m

    bm25_metrics = _eval_bm25(queries, manifests)

    rows: list[tuple[str, dict[str, float]]] = [("BM25 Slide Text", bm25_metrics)]
    exact_hits: dict[str, list[tuple[int, float]]] = {}
    sq8_hits: dict[str, list[tuple[int, float]]] = {}
    q_vecs: dict[str, np.ndarray] = {}

    if not args.bm25_only:
        cache = EmbeddingCache(args.cache_dir)
        q_vecs = cache.load_query_embeddings(model_name=DEFAULT_MODEL_NAME)
        missing_queries = [q.query for q in queries if q.query not in q_vecs]
        if missing_queries:
            if args.cache_only:
                expected_q = cache.query_cache_path(DEFAULT_MODEL_NAME).name
                console.print(
                    f"[red]Missing {len(missing_queries)}/{len(queries)} query embeddings in "
                    f"{args.cache_dir.as_posix()} (expected {expected_q}).[/red]\n"
                    "Run notebooks/embed_colqwen2_colab.ipynb and import via "
                    "`uv run python scripts/import_colab_embeddings.py --zip colqwen2_embeddings.zip`."
                )
                return 1
            console.print(
                f"[cyan]Embedding {len(missing_queries)} retrieval queries on Modal...[/cyan]"
            )
            with app.run():
                embedder = ColQwen2Embedder()
                res_list = embedder.embed_queries.remote(missing_queries)
            new_vecs = {
                txt: deserialize_embeddings(res)
                for txt, res in zip(missing_queries, res_list, strict=True)
            }
            cache.save_query_embeddings(new_vecs, model_name=DEFAULT_MODEL_NAME)
            q_vecs.update(new_vecs)

        store = VisualSlideStore(url=args.qdrant_url)
        exact_metrics, exact_hits = _eval_qdrant_mode(
            store=store,
            collection=args.collection,
            queries=queries,
            q_vecs=q_vecs,
            use_quantization=False,
            rescore=False,
            oversampling=1.0,
        )
        sq8_metrics, sq8_hits = _eval_qdrant_mode(
            store=store,
            collection=args.collection,
            queries=queries,
            q_vecs=q_vecs,
            use_quantization=True,
            rescore=True,
            oversampling=args.oversampling,
        )
        rows.append(("ColQwen2 Exact (f32)", exact_metrics))
        rows.append((f"ColQwen2 SQ8+Rescore (x{args.oversampling:.1f})", sq8_metrics))

    table = Table(title=f"Visual Slide Retrieval Benchmark ({len(queries)} queries)")
    table.add_column("Retriever", style="cyan", no_wrap=True)
    table.add_column("Recall@1", justify="right", style="green")
    table.add_column("Recall@3", justify="right", style="green")
    table.add_column("Recall@5", justify="right", style="green")
    table.add_column("MRR@5", justify="right", style="magenta")
    table.add_column("p50 (ms)", justify="right")
    table.add_column("p95 (ms)", justify="right")

    for name, m in rows:
        table.add_row(
            name,
            f"{m['r1']:.3f}",
            f"{m['r3']:.3f}",
            f"{m['r5']:.3f}",
            f"{m['mrr5']:.3f}",
            f"{m['p50_ms']:.2f}",
            f"{m['p95_ms']:.2f}",
        )
    console.print(table)

    if exact_hits and sq8_hits:
        top1_matches = sum(
            1
            for q in queries
            if exact_hits[q.query_id]
            and sq8_hits[q.query_id]
            and exact_hits[q.query_id][0][0] == sq8_hits[q.query_id][0][0]
        )
        score_diffs = [
            abs(exact_hits[q.query_id][0][1] - sq8_hits[q.query_id][0][1])
            for q in queries
            if exact_hits[q.query_id] and sq8_hits[q.query_id]
        ]
        console.print(
            f"\n[bold]Exact vs SQ8+Rescore Parity:[/bold] "
            f"Top-1 agreement={top1_matches}/{len(queries)} ({top1_matches / len(queries):.1%}) | "
            f"Mean top-1 score diff={sum(score_diffs) / max(1, len(score_diffs)):.5f}"
        )

        # Verify Qdrant MAX_SIM score parity against pure NumPy compute_maxsim on 3 queries.
        cache = EmbeddingCache(args.cache_dir)
        deck_cache_vecs: dict[tuple[str, int], np.ndarray] = {}
        for m in manifests.values():
            loaded = cache.load_deck_embeddings(
                deck_id=m.deck_id,
                deck_sha256=m.deck_sha256,
                model_name=DEFAULT_MODEL_NAME,
                max_edge=args.max_edge,
                image_tokens_only=True,
            )
            if loaded:
                for rec, mat in loaded:
                    deck_cache_vecs[(m.deck_id, rec.slide_index)] = mat

        parity_table = Table(title="Qdrant Exact vs NumPy compute_maxsim Parity (3 Samples)")
        parity_table.add_column("Query ID", style="cyan")
        parity_table.add_column("Top Slide", justify="right")
        parity_table.add_column("Qdrant Score", justify="right", style="green")
        parity_table.add_column("NumPy MaxSim", justify="right", style="magenta")
        parity_table.add_column("Abs Diff", justify="right", style="yellow")
        for q in queries[:3]:
            if exact_hits[q.query_id]:
                top_slide, qdrant_score = exact_hits[q.query_id][0]
                doc_mat = deck_cache_vecs.get((q.deck_id, top_slide))
                if doc_mat is not None:
                    np_score = compute_maxsim(q_vecs[q.query], doc_mat)
                    parity_table.add_row(
                        q.query_id,
                        str(top_slide),
                        f"{qdrant_score:.5f}",
                        f"{np_score:.5f}",
                        f"{abs(qdrant_score - np_score):.6f}",
                    )
        console.print(parity_table)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
