"""Package minimal read-only runtime data into dist/filingdiff-runtime-data.tar.gz."""

from __future__ import annotations

import argparse
import io
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

from PIL import Image
from rich.console import Console
from rich.table import Table

EXCLUDED_DIRS = frozenset(
    {
        "models",
        "decks",
        "layout",
        "colqwen2_embeddings",
        "extraction_cache",
        "ablation_cache",
        "qdrant_storage",
        "reconcile_cache",
        "ops",
        "uploads",
        "colab_bundle",
    }
)


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for packaging the minimal hosted runtime bundle."""
    parser = argparse.ArgumentParser(
        description="Build dist/filingdiff-runtime-data.tar.gz for hosted deployments."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("dist/filingdiff-runtime-data.tar.gz"),
    )
    parser.add_argument("--max-edge", type=int, default=1600)
    parser.add_argument("--gitignore", type=Path, default=Path(".gitignore"))
    return parser.parse_args(argv)


def _downscale_png_if_needed(src: Path, max_edge: int) -> tuple[bytes, bool]:
    """Return PNG bytes downscaled proportionally only if ``max(w, h) > max_edge``."""
    if max_edge <= 0:
        return src.read_bytes(), False
    with Image.open(src) as im:
        w, h = im.size
        longest = max(w, h)
        if longest <= max_edge:
            return src.read_bytes(), False
        scale = float(max_edge) / float(longest)
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        resized = im.convert("RGB").resize(new_size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), True


def verify_dist_gitignored(gitignore_path: Path) -> bool:
    """Verify ``dist/`` (or ``dist``) is ignored by git."""
    if not gitignore_path.is_file():
        return False
    lines = {
        line.strip()
        for line in gitignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    return "dist/" in lines or "dist" in lines or "/dist/" in lines


def collect_runtime_entries(data_dir: Path) -> list[tuple[Path, str, bool]]:
    """Collect ``(local_path, archive_arcname, allow_downscale)`` tuples cleanly."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    entries: list[tuple[Path, str, bool]] = []

    for db_name in ("filingdiff.duckdb", "filingdiff_text.sqlite"):
        db_path = data_dir / db_name
        if not db_path.is_file():
            raise FileNotFoundError(f"Required runtime DB missing: {db_path}")
        entries.append((db_path, f"data/{db_name}", False))

    for sub, pattern, allow_scale in (
        ("audits", "*.json", False),
        ("extractions", "*.json", False),
        ("eval_perturbed", "*.png", True),
    ):
        subdir = data_dir / sub
        if subdir.is_dir():
            for fpath in sorted(subdir.glob(pattern)):
                if fpath.is_file():
                    entries.append((fpath, f"data/{sub}/{fpath.name}", allow_scale))

    slides_dir = data_dir / "slides"
    if slides_dir.is_dir():
        for deck_dir in sorted(p for p in slides_dir.iterdir() if p.is_dir()):
            manifest = deck_dir / "manifest.json"
            if manifest.is_file():
                entries.append(
                    (manifest, f"data/slides/{deck_dir.name}/manifest.json", False)
                )
            for png in sorted(deck_dir.glob("*.png")):
                entries.append(
                    (png, f"data/slides/{deck_dir.name}/{png.name}", True)
                )

    for _, arcname, _ in entries:
        parts = Path(arcname).parts
        if len(parts) >= 2 and parts[1] in EXCLUDED_DIRS:
            raise ValueError(f"Excluded directory accidentally matched: {arcname}")

    return entries


def build_runtime_bundle(
    *,
    data_dir: Path,
    out_path: Path,
    max_edge: int = 1600,
) -> dict[str, object]:
    """Create compressed runtime ``.tar.gz`` archive and return size breakdown."""
    entries = collect_runtime_entries(data_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp.tar.gz")

    folder_bytes: dict[str, int] = defaultdict(int)
    folder_files: dict[str, int] = defaultdict(int)
    downscaled_count = 0
    total_raw_bytes = 0

    with tarfile.open(tmp_out, "w:gz", compresslevel=9) as tar:
        for src, arcname, allow_scale in entries:
            if allow_scale:
                payload, did_scale = _downscale_png_if_needed(src, max_edge)
                if did_scale:
                    downscaled_count += 1
            else:
                payload = src.read_bytes()

            info = tarfile.TarInfo(name=arcname)
            info.size = len(payload)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(payload))

            parts = Path(arcname).parts
            bucket = f"{parts[0]}/{parts[1]}" if len(parts) > 2 else parts[0]
            folder_bytes[bucket] += len(payload)
            folder_files[bucket] += 1
            total_raw_bytes += len(payload)

    tmp_out.replace(out_path)
    compressed_bytes = out_path.stat().st_size

    return {
        "out_path": out_path.as_posix(),
        "total_files": sum(folder_files.values()),
        "downscaled_pngs": downscaled_count,
        "total_raw_bytes": total_raw_bytes,
        "compressed_bytes": compressed_bytes,
        "folders": {
            k: {"files": folder_files[k], "raw_bytes": folder_bytes[k]}
            for k in sorted(folder_bytes)
        },
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint building the minimal deploy runtime archive."""
    _configure_utf8_stdio()
    args = parse_args(argv)
    console = Console(width=120 if not sys.stdout.isatty() else None)

    if not verify_dist_gitignored(args.gitignore):
        console.print(f"[red]Expected dist/ to be ignored in {args.gitignore}[/red]")
        return 1

    summary = build_runtime_bundle(
        data_dir=args.data_dir,
        out_path=args.out,
        max_edge=args.max_edge,
    )

    tbl = Table(title="Runtime Data Bundle Breakdown")
    tbl.add_column("Folder", style="cyan")
    tbl.add_column("Files", justify="right")
    tbl.add_column("Uncompressed Size", justify="right", style="magenta")
    folders = summary["folders"]
    assert isinstance(folders, dict)
    for bucket, meta in folders.items():
        mb = meta["raw_bytes"] / (1024 * 1024)
        tbl.add_row(bucket, str(meta["files"]), f"{mb:.2f} MB")
    console.print(tbl)

    raw_mb = float(summary["total_raw_bytes"]) / (1024 * 1024)  # type: ignore[arg-type]
    gz_mb = float(summary["compressed_bytes"]) / (1024 * 1024)  # type: ignore[arg-type]
    console.print(
        f"[green]Built {summary['out_path']}[/green]: "
        f"{summary['total_files']} files ({summary['downscaled_pngs']} PNGs downscaled "
        f"<= {args.max_edge}px) | raw={raw_mb:.2f} MB | tar.gz={gz_mb:.2f} MB | "
        "dist/ confirmed in .gitignore"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
