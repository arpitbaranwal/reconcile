"""Import Colab/Kaggle ColQwen2 .npz embeddings and validate against EmbeddingCache."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from filingdiff.deck.render import DeckManifest
from filingdiff.evals.retrieval import load_retrieval_eval_jsonl
from filingdiff.vision.visual_index import DEFAULT_MODEL_NAME, EmbeddingCache


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def import_and_validate_embeddings(
    *,
    zip_path: Path,
    cache_dir: Path = Path("data/colqwen2_embeddings"),
    slides_dir: Path = Path("data/slides"),
    dataset_path: Path = Path("evals/retrieval_eval_v1.jsonl"),
    model_name: str = DEFAULT_MODEL_NAME,
    max_edge: int = 1280,
    image_tokens_only: bool = True,
) -> dict[str, Any]:
    """Extract ``*.npz`` files from ``zip_path`` and validate all decks & queries."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Embeddings zip not found: {zip_path}")

    cache = EmbeddingCache(cache_dir)
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            member_name = Path(member.filename).name
            if not member_name.endswith(".npz"):
                continue
            dest = (cache.cache_dir / member_name).resolve()
            if dest.parent != cache.cache_dir.resolve():
                raise ValueError(f"Unsafe zip member path: {member.filename}")
            dest.write_bytes(zf.read(member))
            extracted.append(dest)

    if not extracted:
        raise ValueError(f"No .npz files found inside {zip_path}")

    manifest_paths = sorted(slides_dir.glob("*/manifest.json"))
    if not manifest_paths:
        raise FileNotFoundError(f"No manifest.json files found under {slides_dir}")

    deck_summaries: list[dict[str, Any]] = []
    for mpath in manifest_paths:
        manifest = DeckManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
        loaded = cache.load_deck_embeddings(
            deck_id=manifest.deck_id,
            deck_sha256=manifest.deck_sha256,
            model_name=model_name,
            max_edge=max_edge,
            image_tokens_only=image_tokens_only,
        )
        if loaded is None:
            expected = cache.slide_cache_path(
                deck_id=manifest.deck_id,
                deck_sha256=manifest.deck_sha256,
                model_name=model_name,
                max_edge=max_edge,
                image_tokens_only=image_tokens_only,
            )
            raise FileNotFoundError(
                f"Missing deck embeddings for {manifest.deck_id}: expected {expected.name}"
            )
        if len(loaded) != manifest.page_count:
            raise ValueError(
                f"Slide count mismatch for {manifest.deck_id}: "
                f"expected {manifest.page_count}, got {len(loaded)}"
            )
        for rec, mat in loaded:
            if mat.ndim != 2 or mat.shape[0] != rec.n_tokens or mat.shape[1] != rec.dim:
                raise ValueError(
                    f"Invalid matrix shape for {manifest.deck_id} slide {rec.slide_index}: "
                    f"{mat.shape} vs ({rec.n_tokens}, {rec.dim})"
                )
        deck_summaries.append(
            {
                "deck_id": manifest.deck_id,
                "slides": len(loaded),
                "total_tokens": sum(r.n_tokens for r, _ in loaded),
                "dim": loaded[0][0].dim if loaded else 128,
            }
        )

    missing_queries: list[str] = []
    total_queries = 0
    if dataset_path.is_file():
        queries = load_retrieval_eval_jsonl(dataset_path)
        unique_queries = list(dict.fromkeys(q.query for q in queries))
        total_queries = len(unique_queries)
        q_vecs = cache.load_query_embeddings(model_name=model_name)
        missing_queries = [q for q in unique_queries if q not in q_vecs]
        if missing_queries:
            raise ValueError(
                f"Query cache missing {len(missing_queries)}/{total_queries} queries "
                f"(expected {cache.query_cache_path(model_name).name})"
            )

    return {
        "extracted_files": [p.name for p in extracted],
        "decks": deck_summaries,
        "total_queries": total_queries,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for importing Colab embeddings."""
    parser = argparse.ArgumentParser(
        description="Extract and validate colqwen2_embeddings.zip into EmbeddingCache."
    )
    parser.add_argument("--zip", type=Path, required=True, help="Path to colqwen2_embeddings.zip")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/colqwen2_embeddings"))
    parser.add_argument("--slides-dir", type=Path, default=Path("data/slides"))
    parser.add_argument("--dataset", type=Path, default=Path("evals/retrieval_eval_v1.jsonl"))
    parser.add_argument("--max-edge", type=int, default=1280)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Import and validate Colab/Kaggle embedding zip into local cache."""
    _configure_utf8_stdio()
    args = parse_args(argv)
    console = Console(width=140 if not sys.stdout.isatty() else None)

    summary = import_and_validate_embeddings(
        zip_path=args.zip,
        cache_dir=args.cache_dir,
        slides_dir=args.slides_dir,
        dataset_path=args.dataset,
        max_edge=args.max_edge,
    )

    table = Table(title="Imported Colab ColQwen2 Embeddings")
    table.add_column("Deck ID", style="cyan", no_wrap=True)
    table.add_column("Slides", justify="right", style="green")
    table.add_column("Total Tokens", justify="right")
    table.add_column("Dim", justify="right")
    for d in summary["decks"]:
        table.add_row(d["deck_id"], str(d["slides"]), f"{d['total_tokens']:,}", str(d["dim"]))
    console.print(table)
    console.print(
        f"[bold green]Validated {len(summary['extracted_files'])} .npz files and "
        f"{summary['total_queries']} query vectors in {args.cache_dir.as_posix()}.[/bold green]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
