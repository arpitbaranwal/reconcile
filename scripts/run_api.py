"""Launch the FilingDiff FastAPI backend via Uvicorn."""

from __future__ import annotations

import argparse

import uvicorn


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the FilingDiff API server."""
    parser = argparse.ArgumentParser(description="Run the FilingDiff FastAPI server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Start Uvicorn serving ``filingdiff.api.app:app``."""
    args = parse_args(argv)
    uvicorn.run(
        "filingdiff.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
