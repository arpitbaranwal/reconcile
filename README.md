# FilingDiff

**Multimodal Visual-Numerical Auditing of Corporate Investor Presentations against SEC EDGAR Filings.**

FilingDiff extracts structured claims, tables, KPI cards, and bar charts from corporate earnings slide decks and reconciles every figure deterministically against structured SEC XBRL financial statements (`10-K`/`10-Q`), MD&A / Exhibit 99.1 disclosures (`8-K`), and chart baseline geometry.

---

## Core Design Principle: Asymmetric Modality Processing

Corporate reporting mixes two fundamentally different artifacts. Treating both as unstructured text breaks financial audits:

- **Track A — SEC Filings (Deterministic Text & SQL Only):** `10-K`, `10-Q`, and earnings `8-K` filings are already machine-structured. Ingested via `edgartools` into **DuckDB** (`xbrl_facts`, `filings`) and **SQLite FTS5** (`narrative_chunks`) with strict reporting-duration isolation (`75–105d` quarterly vs. `250–290d` 9M YTD vs. `345–380d` annual) and dimensional isolation (`dimensions_json = '{}'`). Never OCR'd.
- **Track B — Investor Slides (Vision Only):** Earnings decks are visual artifacts with stylized tables, flattened KPI graphics, multi-column footnotes, and bar charts. Processed via local CPU layout detection (`docling-layout-heron-onnx`), `OpenCV` bar-chart Y-axis geometry checks, `ColQwen2` multi-vector MaxSim retrieval (`Qdrant` + INT8 scalar quantization), and crop-grounded VLM extraction—with native PDF text strictly withheld from production extractors.
- **Track C — Deterministic Reconciliation & AST Sandbox:** A bounded `LangGraph` state machine (`max_hops = 2`) routes claims through XBRL equality & restatement SQL checks, an AST-only Python math sandbox (no `eval`/`exec`), and hybrid RRF evidence retrieval across 8-K reconciliations, MD&A KPIs, and appendix slides. Language models never decide numeric pass/fail.

---

## System Architecture

```mermaid
flowchart LR
    subgraph TrackA["Track A: SEC EDGAR Truth Store"]
        SEC["SEC EDGAR (10-K, 10-Q, 8-K Ex. 99.1)"] --> Duck["DuckDB (17,214 XBRL Facts)"]
        SEC --> SQLite["SQLite FTS5 (1,031 Narrative Chunks)"]
    end

    subgraph TrackB["Track B: Visual Slide Pipeline"]
        PDF["Investor Deck PDF -> 150 DPI PNGs"] --> Heron["Heron ONNX Layout Detector & Filter"]
        Heron --> VLM["Crop-Grounded VLM Extractor"]
        Heron --> CV["OpenCV Bar-Chart Y-Axis Analyzer"]
        PDF --> ColQ["ColQwen2 + Qdrant SQ8 MaxSim Index"]
    end

    subgraph TrackC["Track C: Bounded Reconciliation Engine"]
        VLM --> Graph["LangGraph Reconciler (max_hops=2)"]
        CV --> Graph
        Duck --> Graph
        SQLite --> Graph
        ColQ --> Graph
        Graph --> Sandbox["AST Math Sandbox & Proof Logger"]
    end

    Sandbox --> API["FastAPI + SSE Stream + Langfuse OTel / JSONL"]
    API --> UI["Next.js Review, Accuracy & Filings UI"]
```

---

## Benchmark Results

Measured across **4 public issuers** (`AAPL`, `NVDA`, `META`, `CRM`), **35 SEC filings**, **17,214 XBRL facts**, **62 rendered slides**, and **42 evaluation claims** (`27` real golden claims + `15` seeded numeric, label-redaction, and chart-axis perturbations) using the identical `gemini-3.5-flash-lite` backbone and verdict-blind scorer across all three systems.

### End-to-End 3-Way Ablation (`evals/golden_v1_with_perturb.jsonl`, 42 Claims)

| System | Matched | Num Exact Match | Verdict Accuracy | Discrepancy Precision | Discrepancy Recall | Discrepancy F1 | False-Positive Rate | Region Containment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline A** (Naive Text RAG) | 25 / 42 | 0.595 | 0.262 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| **Baseline B** (Full-Slide VLM) | 41 / 42 | 0.976 | 0.429 | 1.000 | 0.077 | 0.143 | 0.000 | 0.000 |
| **FilingDiff** (Track A+B+C) | **42 / 42** | **1.000** | **0.976** | **1.000** | **0.923** | **0.960** | **0.000** | **0.975** |

- **Real Golden Subset (`27` claims):** FilingDiff achieved **1.000** (`27/27`) verdict accuracy with **0.000** false alarms and **0.981** region containment (vs. **0.407** Baseline A and **0.556** Baseline B).
- **Perturbation Category Catch Rate:** Altered financial figures **6/6**, Missing Non-GAAP labels **4/5**, Truncated Y-axis bar charts **2/2**, Unmodified clean charts **2/2** (`0` false positives).

### Visual Appendix & KPI Slide Retrieval (`18` Queries)

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@5 | p50 Latency | Memory / 1K Slides |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| BM25 Slide Text | 0.944 | 0.944 | 0.944 | 0.944 | 1.59 ms | Text index only |
| ColQwen2 Exact (`float32` disk) | 0.889 | 1.000 | 1.000 | 0.935 | 16.14 ms | 351.6 MB |
| **ColQwen2 SQ8+Rescore (`INT8` RAM)** | 0.889 | **1.000** | **1.000** | 0.935 | **12.22 ms** | **87.9 MB (4.0x reduction)** |

- **Blind-Spot Rescue:** On Salesforce Slide 5 (`ret_crm_01`), where key KPI metrics are rasterized inside an image with minimal PDF text, native BM25 ranked the target slide **#18**, while ColQwen2 recovered it at rank **#1** (`18/18` top-1 parity between SQ8+Rescore and Exact float32).

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for detailed telemetry and **5 engineering failure post-mortems** (ONNX `[H, W]` bounding-box skew, layout crop hygiene, rasterized slide retrieval blindness, same-slide self-corroboration blocking, and Non-GAAP layout memorization).

---

## Local Quickstart

### Prerequisites
- Python `3.11+` and [`uv`](https://docs.astral.sh/uv/)
- Node.js `22+` and `npm`

### 1. Backend & Offline Verification

```powershell
# Install Python dependencies
uv sync

# Copy environment template and set your SEC EDGAR identity
Copy-Item .env.example .env

# Run all 39 offline unit/integration tests and lint checks
uv run pytest -v
uv run ruff check .

# Optional: inspect runtime API benchmarks (ASGI, 100 concurrent requests + SSE)
uv run python scripts/bench_api.py

# Start FastAPI backend on http://localhost:8000
uv run python scripts/run_api.py --port 8000
```

### 2. Next.js Frontend

```powershell
cd frontend
Copy-Item .env.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000`:
- `/` — **Review Workspace**: Live Filings (`NVIDIA`, `Meta`, `Salesforce`) + `Error Simulation` mode, interactive slide filmstrip, zoom/highlight bounding boxes, live SSE `Re-run Live Check`, and collapsible AST math/XBRL proof inspector.
- `/accuracy` — **Accuracy & Methodology**: Ablation comparisons, category catch rates, retrieval benchmarks, and engineering post-mortems.
- `/filings` — **Filings & Activity**: Live DuckDB/SQLite SEC coverage across all 4 issuers, live SSE run history, and system diagnostics.

---

## Zero-Cost Cloud Deployment (Render Free + Vercel Hobby)

FilingDiff deploys with **$0 infrastructure cost** by separating static/read-only runtime data from GPU/ONNX build weights:

1. **Build & Host the Minimal Runtime Data Bundle (`~23.8 MB`):**
   ```powershell
   uv run python scripts/package_deploy_bundle.py
   ```
   Upload `dist/filingdiff-runtime-data.tar.gz` (contains only `duckdb`, `sqlite`, `audits`, `extractions`, downscaled `<=1600px` slide PNGs, and perturbed PNGs—no ONNX/PyTorch/ColQwen2 caches) to a GitHub Release.
2. **Deploy Backend on Render Free (`512 MB` RAM):**
   Use the included [render.yaml](render.yaml) Blueprint and [Dockerfile](Dockerfile):
   - Set `RUNTIME_DATA_URL` to your GitHub Release asset URL (`scripts/docker_entrypoint.sh` fetches and extracts `/app/data/` once on boot).
   - Keep `ENABLE_LIVE_UPLOAD=false` and set `CORS_ORIGINS` to your Vercel domain.
   - Optionally set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` for cloud OpenTelemetry traces (falls back silently to local JSONL when unset).
3. **Deploy Frontend on Vercel Hobby:**
   - Root Directory: `frontend`
   - Set `NEXT_PUBLIC_API_URL` to your Render backend URL (`https://<service>.onrender.com`).
   - Built-in cold-start retry (`502`/`503`/network backoff) automatically displays `"Waking verification server (free-tier cold start, ~20–40s)..."` while Render resumes from idle.
