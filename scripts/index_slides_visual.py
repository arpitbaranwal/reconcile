"""Index rendered slide PNGs with Modal ColQwen2 and Qdrant multi-vector MaxSim."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from filingdiff.deck.render import DeckManifest
from filingdiff.vision.modal_colqwen2 import (
    ColQwen2Embedder,
    app,
    deserialize_embeddings,
)
from filingdiff.vision.visual_index import (
    DEFAULT_COLLECTION,
    DEFAULT_MODEL_NAME,
    EmbeddingCache,
    SlideEmbeddingRecord,
    VisualSlideStore,
    estimate_storage_bytes,
)

L4_COST_PER_SEC = 0.000206


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for visual slide indexing."""
    parser = argparse.ArgumentParser(
        description="Embed slides via Modal ColQwen2 (with .npz cache) and upsert to Qdrant."
    )
    parser.add_argument("--slides-dir", type=Path, default=Path("data/slides"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/colqwen2_embeddings"))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--qdrant-url", default=None)
    parser.add_argument("--max-edge", type=int, default=1280)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--all-tokens", action="store_true", help="Disable image-token masking")
    parser.add_argument("--force-embed", action="store_true", help="Ignore local .npz cache")
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="Require all deck embeddings in local .npz cache; never call Modal",
    )
    parser.add_argument("--skip-qdrant", action="store_true", help="Only populate local .npz cache")
    return parser.parse_args(argv)


def _embed_manifest_via_modal(
    embedder: ColQwen2Embedder,
    manifest: DeckManifest,
    slide_dir: Path,
    *,
    max_edge: int,
    image_tokens_only: bool,
    batch_size: int,
) -> tuple[list[tuple[SlideEmbeddingRecord, object]], float]:
    """Embed all slides of a deck in batches on Modal and return records + GPU seconds."""
    slide_entries = manifest.slides
    outputs: list[tuple[SlideEmbeddingRecord, object]] = []
    t0 = time.perf_counter()

    for start in range(0, len(slide_entries), batch_size):
        batch = slide_entries[start : start + batch_size]
        png_bytes = [(slide_dir / s.image_filename).read_bytes() for s in batch]
        res_list = embedder.embed_images.remote(
            png_bytes,
            max_edge=max_edge,
            image_tokens_only=image_tokens_only,
        )
        for slide, res in zip(batch, res_list, strict=True):
            mat = deserialize_embeddings(res)
            rec = SlideEmbeddingRecord(
                deck_id=manifest.deck_id,
                ticker=manifest.ticker,
                slide_index=slide.slide_index,
                n_tokens=int(res["n_tokens"]),
                raw_tokens=int(res["raw_tokens"]),
                dim=int(res["dim"]),
                normalized=bool(res["normalized"]),
                image_path=(slide_dir / slide.image_filename).as_posix(),
            )
            outputs.append((rec, mat))

    elapsed = time.perf_counter() - t0
    return outputs, elapsed


def main(argv: list[str] | None = None) -> int:
    """Embed rendered slides into local cache and upsert into Qdrant."""
    _configure_utf8_stdio()
    args = parse_args(argv)
    console = Console(width=140 if not sys.stdout.isatty() else None)
    image_tokens_only = not args.all_tokens

    manifest_paths = sorted(args.slides_dir.glob("*/manifest.json"))
    if not manifest_paths:
        console.print(f"[red]No manifest.json files found under {args.slides_dir}[/red]")
        return 1

    if args.cache_only and args.force_embed:
        console.print("[red]Cannot combine --cache-only with --force-embed.[/red]")
        return 1

    cache = EmbeddingCache(args.cache_dir)
    manifests = [
        (mpath.parent, DeckManifest.model_validate_json(mpath.read_text(encoding="utf-8")))
        for mpath in manifest_paths
    ]

    deck_slides: dict[str, list[tuple[SlideEmbeddingRecord, object]]] = {}
    missing_decks: list[tuple[Path, DeckManifest]] = []

    t_cache_start = time.perf_counter()
    for slide_dir, manifest in manifests:
        cached = (
            None
            if args.force_embed
            else cache.load_deck_embeddings(
                deck_id=manifest.deck_id,
                deck_sha256=manifest.deck_sha256,
                model_name=DEFAULT_MODEL_NAME,
                max_edge=args.max_edge,
                image_tokens_only=image_tokens_only,
            )
        )
        if cached is not None:
            deck_slides[manifest.deck_id] = cached  # type: ignore[assignment]
        else:
            missing_decks.append((slide_dir, manifest))
    cache_lookup_sec = time.perf_counter() - t_cache_start

    gpu_active_sec = 0.0
    if missing_decks:
        if args.cache_only:
            missing_files = [
                cache.slide_cache_path(
                    deck_id=m.deck_id,
                    deck_sha256=m.deck_sha256,
                    model_name=DEFAULT_MODEL_NAME,
                    max_edge=args.max_edge,
                    image_tokens_only=image_tokens_only,
                ).name
                for _, m in missing_decks
            ]
            console.print(
                f"[red]Missing cached embeddings in {args.cache_dir.as_posix()} for "
                f"{len(missing_decks)} deck(s): {', '.join(missing_files)}[/red]\n"
                "Run notebooks/embed_colqwen2_colab.ipynb and import via "
                "`uv run python scripts/import_colab_embeddings.py --zip colqwen2_embeddings.zip`."
            )
            return 1

        console.print(
            f"[cyan]Embedding {sum(m.page_count for _, m in missing_decks)} slides across "
            f"{len(missing_decks)} decks via Modal L4...[/cyan]"
        )
        with app.run():
            embedder = ColQwen2Embedder()
            for slide_dir, manifest in missing_decks:
                embedded, elapsed = _embed_manifest_via_modal(
                    embedder,
                    manifest,
                    slide_dir,
                    max_edge=args.max_edge,
                    image_tokens_only=image_tokens_only,
                    batch_size=args.batch_size,
                )
                gpu_active_sec += elapsed
                cache.save_deck_embeddings(
                    deck_id=manifest.deck_id,
                    deck_sha256=manifest.deck_sha256,
                    slides=embedded,  # type: ignore[arg-type]
                    model_name=DEFAULT_MODEL_NAME,
                    max_edge=args.max_edge,
                    image_tokens_only=image_tokens_only,
                )
                deck_slides[manifest.deck_id] = embedded
    else:
        console.print(
            f"[green]All {len(manifests)} decks loaded from local .npz cache in "
            f"{cache_lookup_sec:.3f}s (0 GPU calls).[/green]"
        )

    summary_table = Table(title="ColQwen2 Slide Embedding Summary")
    summary_table.add_column("Deck ID", style="cyan", no_wrap=True)
    summary_table.add_column("Slides", justify="right")
    summary_table.add_column("Mean Raw Tokens", justify="right")
    summary_table.add_column("Mean Image Tokens", justify="right", style="green")
    summary_table.add_column("Dim", justify="right")
    summary_table.add_column("Unit-Normed", justify="center")

    total_slides = 0
    total_tokens = 0
    dim_val = 128
    for _, manifest in manifests:
        items = deck_slides[manifest.deck_id]
        n_s = len(items)
        raw_mean = sum(r.raw_tokens for r, _ in items) / max(1, n_s)
        kept_mean = sum(r.n_tokens for r, _ in items) / max(1, n_s)
        all_norm = all(r.normalized for r, _ in items)
        dim_val = items[0][0].dim if items else 128
        total_slides += n_s
        total_tokens += sum(r.n_tokens for r, _ in items)
        summary_table.add_row(
            manifest.deck_id,
            str(n_s),
            f"{raw_mean:.1f}",
            f"{kept_mean:.1f}",
            str(dim_val),
            "Yes" if all_norm else "No",
        )
    console.print(summary_table)

    storage = estimate_storage_bytes(total_tokens, dim=dim_val, n_slides=total_slides)
    est_cost = gpu_active_sec * L4_COST_PER_SEC
    console.print(
        f"[bold]GPU Active Time:[/bold] {gpu_active_sec:.2f}s | "
        f"[bold]Est. Modal Cost:[/bold] ${est_cost:.4f} | "
        f"[bold]Corpus Tokens:[/bold] {total_tokens:,}"
    )
    console.print(
        f"[bold]Storage ({total_slides} slides):[/bold] "
        f"float32={storage['raw_float32_mb']} MB, SQ8={storage['sq8_int8_mb']} MB | "
        f"[bold]Per 1,000 slides:[/bold] "
        f"float32 disk={storage['per_1000_slides_float32_mb']} MB, "
        f"SQ8 RAM={storage['per_1000_slides_sq8_mb']} MB"
    )

    if args.skip_qdrant:
        return 0

    store = VisualSlideStore(url=args.qdrant_url)
    store.ensure_collection(args.collection, dim=dim_val, quantized=True)
    upserted = 0
    t_upsert = time.perf_counter()
    for _, manifest in manifests:
        upserted += store.upsert_slides(
            collection_name=args.collection,
            deck_id=manifest.deck_id,
            ticker=manifest.ticker,
            deck_sha256=manifest.deck_sha256,
            slides=deck_slides[manifest.deck_id],  # type: ignore[arg-type]
        )
    console.print(
        f"[bold green]Upserted {upserted} slide points into Qdrant "
        f"'{args.collection}' in {time.perf_counter() - t_upsert:.2f}s.[/bold green]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
