"""Download docling-layout-heron-onnx artifacts from Hugging Face Hub."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from rich.console import Console
from rich.table import Table

REPO_ID = "docling-project/docling-layout-heron-onnx"
REQUIRED_FILES = ("model.onnx", "config.json", "preprocessor_config.json")
DEFAULT_MODEL_DIR = Path("data/models/docling-layout-heron-onnx")


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def download_heron_model(
    model_dir: Path = DEFAULT_MODEL_DIR,
    *,
    force: bool = False,
) -> dict[str, Path]:
    """Download model.onnx, config.json, and preprocessor_config.json into ``model_dir``."""
    model_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for filename in REQUIRED_FILES:
        dest = model_dir / filename
        if not force and dest.is_file() and dest.stat().st_size > 0:
            paths[filename] = dest
            continue
        cached = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=filename,
                force_download=force,
            )
        )
        shutil.copy2(cached, dest)
        paths[filename] = dest
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for model artifact download."""
    parser = argparse.ArgumentParser(
        description="Download docling-layout-heron-onnx model and configs."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Destination directory for ONNX model and config files",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Download Heron layout ONNX model artifacts and display file summary."""
    _configure_utf8_stdio()
    args = parse_args(argv)
    console = Console(width=140 if not sys.stdout.isatty() else None)

    paths = download_heron_model(args.model_dir, force=args.force)

    table = Table(title=f"Model Artifacts ({REPO_ID})")
    table.add_column("File", style="cyan", no_wrap=True)
    table.add_column("Path", style="white")
    table.add_column("Size (MB)", justify="right", style="green")
    for filename, path in paths.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        table.add_row(filename, path.as_posix(), f"{size_mb:,.2f}")
    console.print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
