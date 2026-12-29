#!/bin/sh
set -eu

DATA_DB="/app/data/filingdiff.duckdb"
if [ -n "${RUNTIME_DATA_URL:-}" ] && [ ! -f "$DATA_DB" ]; then
    echo "Downloading runtime data bundle from RUNTIME_DATA_URL..."
    /app/.venv/bin/python - <<'PY'
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import httpx

url = os.environ["RUNTIME_DATA_URL"].strip()
tmp_fd, tmp_path_str = tempfile.mkstemp(suffix=".tar.gz", dir="/tmp")
os.close(tmp_fd)
tmp_path = Path(tmp_path_str)

try:
    with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as handle:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                handle.write(chunk)
    with tarfile.open(tmp_path, "r:gz") as tar:
        tar.extractall(path="/app", filter="data")
except Exception as exc:
    print(f"ERROR: Failed to fetch/extract RUNTIME_DATA_URL ({url}): {exc}", file=sys.stderr)
    sys.exit(1)
finally:
    if tmp_path.exists():
        tmp_path.unlink()

if not Path("/app/data/filingdiff.duckdb").is_file():
    print("ERROR: Extracted archive missing data/filingdiff.duckdb", file=sys.stderr)
    sys.exit(1)
print("Runtime data bundle extracted successfully.")
PY
fi

exec uv run --no-sync uvicorn filingdiff.api.app:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1
