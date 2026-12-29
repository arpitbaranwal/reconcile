"""Export downscaled slide PNGs and retrieval queries as a Colab/Kaggle bundle zip."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image
from rich.console import Console
from rich.table import Table

from filingdiff.deck.render import DeckManifest
from filingdiff.evals.retrieval import load_retrieval_eval_jsonl
from filingdiff.vision.visual_index import (
    DEFAULT_MODEL_NAME,
    EmbeddingCache,
    make_query_cache_key,
    make_slide_cache_key,
)


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _downscale_and_save_png(src_path: Path, dest_path: Path, max_edge: int) -> tuple[int, int]:
    """Copy/downscale a slide PNG so ``max(w, h) <= max_edge`` and save optimized PNG."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path).convert("RGB") as img:
        w, h = img.size
        if max(w, h) > max_edge:
            scale = max_edge / float(max(w, h))
            new_w = max(1, round(w * scale))
            new_h = max(1, round(h * scale))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        img.save(dest_path, format="PNG", optimize=True)
        return int(img.width), int(img.height)


def export_colab_bundle(
    *,
    slides_dir: Path = Path("data/slides"),
    dataset_path: Path = Path("evals/retrieval_eval_v1.jsonl"),
    bundle_dir: Path = Path("data/colab_bundle"),
    zip_path: Path = Path("data/colab_bundle.zip"),
    model_name: str = DEFAULT_MODEL_NAME,
    max_edge: int = 1280,
    image_tokens_only: bool = True,
) -> dict[str, Any]:
    """Build ``data/colab_bundle/`` with ``bundle_manifest.json`` and zip it."""
    manifest_paths = sorted(slides_dir.glob("*/manifest.json"))
    if not manifest_paths:
        raise FileNotFoundError(f"No manifest.json files found under {slides_dir}")

    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    decks_meta: list[dict[str, Any]] = []
    total_slides = 0

    for mpath in manifest_paths:
        manifest = DeckManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
        cache_key = make_slide_cache_key(
            deck_sha256=manifest.deck_sha256,
            model_name=model_name,
            max_edge=max_edge,
            image_tokens_only=image_tokens_only,
        )
        cache_filename = f"{manifest.deck_id}_{cache_key}.npz"
        slide_entries: list[dict[str, Any]] = []

        for slide in manifest.slides:
            src_png = mpath.parent / slide.image_filename
            rel_bundle_png = Path("slides") / manifest.deck_id / slide.image_filename
            dest_png = bundle_dir / rel_bundle_png
            bw, bh = _downscale_and_save_png(src_png, dest_png, max_edge=max_edge)
            slide_entries.append(
                {
                    "slide_index": slide.slide_index,
                    "arr_key": f"s_{slide.slide_index:03d}",
                    "bundle_image_path": rel_bundle_png.as_posix(),
                    "local_image_path": src_png.as_posix(),
                    "width": bw,
                    "height": bh,
                }
            )
            total_slides += 1

        decks_meta.append(
            {
                "deck_id": manifest.deck_id,
                "ticker": manifest.ticker,
                "deck_sha256": manifest.deck_sha256,
                "cache_key": cache_key,
                "cache_filename": cache_filename,
                "page_count": manifest.page_count,
                "slides": slide_entries,
            }
        )

    eval_queries = load_retrieval_eval_jsonl(dataset_path) if dataset_path.is_file() else []
    query_cache_key = make_query_cache_key(model_name=model_name)
    query_cache_filename = f"queries_{query_cache_key}.npz"
    seen_queries: set[str] = set()
    queries_meta: list[dict[str, str]] = []
    for item in eval_queries:
        if item.query in seen_queries:
            continue
        seen_queries.add(item.query)
        q_hash = EmbeddingCache._query_hash(item.query)
        queries_meta.append(
            {
                "query_id": item.query_id,
                "ticker": item.ticker,
                "deck_id": item.deck_id,
                "query": item.query,
                "arr_key": f"q_{q_hash}",
            }
        )

    bundle_manifest = {
        "model_name": model_name,
        "max_edge": max_edge,
        "image_tokens_only": image_tokens_only,
        "total_slides": total_slides,
        "query_cache_key": query_cache_key,
        "query_cache_filename": query_cache_filename,
        "decks": decks_meta,
        "queries": queries_meta,
    }
    manifest_out = bundle_dir / "bundle_manifest.json"
    manifest_out.write_text(
        json.dumps(bundle_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(bundle_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(bundle_dir).as_posix())
    tmp_zip.replace(zip_path)

    return {
        "bundle_dir": bundle_dir,
        "zip_path": zip_path,
        "zip_size_mb": round(zip_path.stat().st_size / (1024 * 1024), 2),
        "total_slides": total_slides,
        "total_queries": len(queries_meta),
        "decks": decks_meta,
        "query_cache_filename": query_cache_filename,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Colab bundle export."""
    parser = argparse.ArgumentParser(
        description="Export downscaled slides + queries into data/colab_bundle.zip."
    )
    parser.add_argument("--slides-dir", type=Path, default=Path("data/slides"))
    parser.add_argument("--dataset", type=Path, default=Path("evals/retrieval_eval_v1.jsonl"))
    parser.add_argument("--bundle-dir", type=Path, default=Path("data/colab_bundle"))
    parser.add_argument("--zip-path", type=Path, default=Path("data/colab_bundle.zip"))
    parser.add_argument("--max-edge", type=int, default=1280)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Export downscaled slides and queries into ``data/colab_bundle.zip``."""
    _configure_utf8_stdio()
    args = parse_args(argv)
    console = Console(width=140 if not sys.stdout.isatty() else None)

    summary = export_colab_bundle(
        slides_dir=args.slides_dir,
        dataset_path=args.dataset,
        bundle_dir=args.bundle_dir,
        zip_path=args.zip_path,
        max_edge=args.max_edge,
    )

    table = Table(title="Colab Embedding Bundle Export")
    table.add_column("Deck ID", style="cyan", no_wrap=True)
    table.add_column("Ticker", style="magenta", no_wrap=True)
    table.add_column("Slides", justify="right", style="green")
    table.add_column("Target Cache File", style="white")
    for deck in summary["decks"]:
        table.add_row(
            deck["deck_id"],
            deck["ticker"],
            str(deck["page_count"]),
            deck["cache_filename"],
        )
    console.print(table)
    console.print(
        f"[bold green]Created {summary['zip_path'].as_posix()} "
        f"({summary['zip_size_mb']} MB)[/bold green] | "
        f"Slides={summary['total_slides']} | Queries={summary['total_queries']} "
        f"({summary['query_cache_filename']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
