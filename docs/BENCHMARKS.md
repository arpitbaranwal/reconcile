# FilingDiff Benchmarks & Ablation Report

## 1. Dataset & Methodology

| Dimension | Measured Scope |
| --- | --- |
| Companies | 4 (`AAPL`, `NVDA`, `META`, `CRM`) |
| Ingested SEC Filings (`10-K`/`10-Q`/`8-K`) | 35 |
| Stored XBRL Facts (`DuckDB`) | 17,214 |
| Indexed Narrative Chunks (`SQLite FTS5`) | 1,031 |
| Rendered Presentation Slides (`150 DPI`) | 62 |
| Golden Evaluation Claims (Real) | 27 (across 14 slides) |
| Golden + Perturbed Claims (Combined) | 42 (27 real + 15 seeded perturbations across 29 slides) |
| Shared VLM/LLM Backbone | `gemini-3.5-flash-lite` (identical provider, rate limit, and prompt constraints across systems) |

All three systems are evaluated with the exact same verdict-blind matcher and scorer (`evaluate_golden_predictions_by_deck` in `src/filingdiff/evals/scorer.py`).

Pre-VLM Heron layout filtering summary across the rendered corpus: **874** raw detections reduced to **738** clean regions (**276** extraction crops saved).

## 2. Visual Slide Retrieval Benchmark (Step 4)

Evaluated on 18 realistic reconciliation queries (`evals/retrieval_eval_v1.jsonl`):

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 Slide Text | 0.944 | 0.944 | 0.944 | 0.944 | 1.59 | 1.96 |
| ColQwen2 Exact (f32) | 0.889 | 1.000 | 1.000 | 0.935 | 16.14 | 23.87 |
| ColQwen2 SQ8+Rescore (x2.0) | 0.889 | 1.000 | 1.000 | 0.935 | 12.22 | 34.59 |

- **Exact vs. SQ8+Rescore Top-1 Parity:** 18/18 (100.0%)
- **Raster KPI Blind-Spot Recovery (`ret_crm_01`, CRM Slide 5):** BM25 Slide Text rank **18** -> ColQwen2 rank **1**
- **1,000-Slide Storage Footprint (720.0 image tokens/slide, dim=128):** `351.56 MB` float32 disk vs. `87.89 MB` INT8 scalar quantization RAM (**4.0x** reduction)

## 3. End-to-End 3-Way Ablation

### 3.1 Real Golden Claims (`golden_v1.jsonl`, 27 claims)

| System | Matched | Golden Recall | Num Match | Verdict Acc | Disc Prec | Disc Recall | Benign FPR | Mean IoU | Mean Containment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline A (Naive Text RAG) | 20/27 | 0.741 | 0.741 | 0.407 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Baseline B (Full-Slide VLM) | 27/27 | 1.000 | 1.000 | 0.556 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| FilingDiff (Track A+B+C) | 27/27 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.029 | 0.981 |

### 3.2 Combined Real + Perturbed Claims (`golden_v1_with_perturb.jsonl`, 42 claims)

| System | Matched | Golden Recall | Num Match | Verdict Acc | Disc Prec | Disc Recall | Disc F1 | Benign FPR | Mean IoU | Mean Containment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline A (Naive Text RAG) | 25/42 | 0.595 | 0.595 | 0.262 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Baseline B (Full-Slide VLM) | 41/42 | 0.976 | 0.976 | 0.429 | 1.000 | 0.077 | 0.143 | 0.000 | 0.000 | 0.000 |
| FilingDiff (Track A+B+C) | 42/42 | 1.000 | 1.000 | 0.976 | 1.000 | 0.923 | 0.960 | 0.000 | 0.071 | 0.975 |

### 3.3 Perturbation Category Breakdown

| Perturbation Category | Baseline A Hits (Exact) | Baseline B Hits (Exact) | FilingDiff Hits (Exact) |
| --- | ---: | ---: | ---: |
| `digit_mutation` | 0/6 (exact 0/6) | 1/6 (exact 1/6) | 6/6 (exact 6/6) |
| `strip_non_gaap_label` | 0/5 (exact 0/5) | 0/5 (exact 0/5) | 4/5 (exact 4/5) |
| `synthetic_clean_chart` | 0/2 (exact 0/2) | 2/2 (exact 2/2) | 2/2 (exact 2/2) |
| `synthetic_truncated_chart` | 0/2 (exact 0/2) | 0/2 (exact 0/2) | 2/2 (exact 2/2) |

### 3.4 Compute, Token Usage & Latency Telemetry

| System | Slides | Cache Hits | Prompt Tokens | Completion Tokens | Total Tokens | JSON Retries | Cumulative API Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline A (Naive Text RAG) | 29 | 25 | 58,620 | 30,838 | 89,458 | 0 | 174,538.5 |
| Baseline B (Full-Slide VLM) | 29 | 29 | 78,409 | 42,765 | 121,174 | 0 | 379,823.9 |
| FilingDiff (Track A+B+C) | 29 | 28 | 224,869 | 65,376 | 290,245 | 0 | 641,280.2 |

## 4. Concrete Engineering Failure Post-Mortems

### Post-Mortem 1: ONNX `orig_target_sizes` `[H, W]` vs. `[W, H]` Bounding-Box Skew
- **Failure Mode:** Initial Step 3 layout overlays on 16:9 widescreen slides (`6000x3375`) produced horizontally squished and vertically overflowing bounding boxes.
- **Root Cause:** `docling-layout-heron-onnx` scales predicted coordinates against `orig_target_sizes` in `[height, width]` (`[H, W]`) order rather than Pillow's `[W, H]` order.
- **Fix & Guardrail:** Verified axis orientation live on 16:9 slides and enforced explicit `[height, width]` construction in `HeronLayoutDetector` plus a unit test verifying non-square normalized round-tripping.

### Post-Mortem 2: Layout-Crop Noise, Footnote Tagging, and Hero KPI Callouts
- **Failure Mode:** Unfiltered Heron predictions wasted VLM tokens on tiny brand logos and executive portraits, tagged Meta Slide 3 legal disclaimers as generic `text` instead of `footnote`, and missed tight padding around NVIDIA's standalone `$115.8B` `section_header` callout.
- **Root Cause:** Document-layout pretraining treats slide corners, bottom disclaimer bands, and large typographic hero KPIs differently from dense academic prose.
- **Fix & Guardrail:** Added deterministic `filter_financial_regions()` hygiene (corner logo suppression, overlapping header deduplication, bottom-band `is_footnote_candidate` promotion, and `is_kpi_callout` `padding_ratio=0.025`), bringing Golden Claim Box Containment to **>= 0.97**.

### Post-Mortem 3: Native PDF Text RAG Blindness on Rasterized Slide Charts
- **Failure Mode:** Naive text search on Salesforce Slide 5 (`ret_crm_01`: quarterly revenue and margin KPI graphic) completely failed to surface Slide 5 near the top.
- **Root Cause:** Several investor slides embed key charts and KPI cards as flattened bitmap images containing little or no selectable PDF text in `manifest.json`.
- **Fix & Guardrail:** Indexed full slide pixels with `ColQwen2` multi-vector `MaxSim` + INT8 scalar quantization in Qdrant, rescuing `ret_crm_01` from rank 18 (BM25) to rank 1 (ColQwen2) at ~14 ms p50 latency.

### Post-Mortem 4: Same-Slide Self-Corroboration Loophole in Deterministic Bridges
- **Failure Mode:** During Step 6 reconciliation, an adversarial figure missing external SEC corroboration could look self-consistent against another figure extracted from the same slide.
- **Root Cause:** Slide-to-slide reconciliation matching allowed a claim to match appendix bridge entries sourced from `(claim.deck_id, claim.slide_index)` itself.
- **Fix & Guardrail:** Blocked same-slide self-corroboration in `src/filingdiff/reconcile/graph.py` so bridge checks require independent 8-K Exhibit 99.1 / 10-Q / 10-K evidence or a distinct appendix slide.

### Post-Mortem 5: Subtle Non-GAAP Semantics & BBox IoU vs. Region Containment
- **Failure Mode:** Two evaluation subtleties surfaced during Step 7: (a) redacting `non-GAAP` next to 'Free Cash Flow' leaves an inherently Non-GAAP term name, and even when all 17 'Non-GAAP' strings are masked on `pert_strip_crm_02` (CRM slide 26 reconciliation table), VLMs can infer 'Non-GAAP' from memorized table geometry; (b) tight golden cell boxes inside full-table layout crops yield low cell-to-table `mean_bbox_iou` (`~0.03-0.07`) even when the table crop covers the cell completely.
- **Root Cause:** Pretrained VLMs infer unprinted labels from familiar reconciliation layouts, while layout-region detectors predict table boxes rather than single table cells.
- **Fix & Guardrail:** Replaced the inherently Non-GAAP FCF target with a GAAP-ambiguous EPS target (`pert_strip_nvda_03`) while honestly keeping `pert_strip_crm_02` (`1/13` false-negative on strip sensitivity) visible in benchmarks, and reported both `mean_bbox_iou` and `mean_box_containment` side by side.
