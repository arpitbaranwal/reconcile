export type VerdictClass =
  | "VERIFIED_MATCH"
  | "BENIGN_ROUNDING"
  | "RECONCILED_NON_GAAP"
  | "UNRECONCILED_NON_GAAP"
  | "PERIOD_OR_BASIS_MISMATCH"
  | "RESTATED_HISTORICAL"
  | "ARITHMETIC_ERROR"
  | "VISUAL_DISTORTION"
  | "MDA_VERIFIED"
  | "FORWARD_GUIDANCE_UNVERIFIABLE"
  | "OUT_OF_FILING_SCOPE";

export type AuditSeverity = "INFO" | "WARNING" | "HIGH";

export interface EvidenceCitation {
  source_type:
    | "SLIDE_BBOX"
    | "XBRL_FACT"
    | "SEC_MDA"
    | "SEC_8K_EX99"
    | "APPENDIX_SLIDE"
    | "CHART_GEOMETRY";
  label: string;
  snippet: string;
  accession_no: string | null;
  xbrl_concept: string | null;
  slide_index: number | null;
  bbox_xyxy: [number, number, number, number] | null;
}

export interface MathProof {
  expression: string;
  inputs: Record<string, number>;
  computed_value: number;
  expected_value: number | null;
  residual: number | null;
  passed: boolean;
}

export interface AuditedClaimItem {
  claim_id: string;
  deck_id: string;
  ticker: string;
  slide_index: number;
  display_slide_index: number;
  image_url: string;
  perturbation_category: string | null;
  bbox_xyxy: [number, number, number, number] | null;
  metric_name: string;
  raw_text: string;
  claimed_value: number;
  claimed_unit: string;
  claimed_scale: string;
  period_label: string | null;
  xbrl_value: number | null;
  xbrl_concept: string | null;
  xbrl_accession_no: string | null;
  verdict: VerdictClass;
  severity: AuditSeverity;
  warnings: string[];
  rationale: string;
  python_proof: MathProof | null;
  citations: EvidenceCitation[];
  hops_used: number;
  trace_events: string[];
  confidence: number;
}

export interface SlideMetadataItem {
  slide_index: number;
  width: number | null;
  height: number | null;
  image_url: string;
  claims_count: number;
  source_deck_id: string | null;
  label: string | null;
  perturbation_category: string | null;
}

export interface DeckAuditResponse {
  deck_id: string;
  ticker: string;
  source_kind: "REAL" | "PERTURBED";
  total_claims: number;
  filtered_claims: number;
  verdict_counts: Record<string, number>;
  severity_counts: Record<string, number>;
  slides: SlideMetadataItem[];
  verdicts: AuditedClaimItem[];
}

export interface DeckSummary {
  deck_id: string;
  ticker: string;
  slide_count: number;
  deck_sha256: string | null;
  source_kind: "REAL" | "PERTURBED";
  total_claims: number;
  verdict_counts: Record<string, number>;
  high_severity_count: number;
  slide_indices: number[];
}

export interface DecksResponse {
  decks: DeckSummary[];
  total_decks: number;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  duckdb_ready: boolean;
  sqlite_ready: boolean;
  qdrant_reachable: boolean;
  langfuse_enabled: boolean;
  available_decks: number;
  version: string;
  live_upload_enabled: boolean;
}

export interface OpsRunSummary {
  run_id: string | null;
  trace_id: string | null;
  timestamp: string | null;
  deck_id: string | null;
  ticker: string | null;
  mode: string;
  claims_audited: number;
  p50_claim_latency_ms: number;
  p95_claim_latency_ms: number;
  total_latency_ms: number;
  cache_hits: number;
  verdict_counts: Record<string, number>;
  hop_counts: Record<string, number>;
}

export interface OpsMetricsResponse {
  total_runs: number;
  total_claims_audited: number;
  verdict_breakdown: Record<string, number>;
  hop_distribution: Record<string, number>;
  p50_claim_latency_ms: number;
  p95_claim_latency_ms: number;
  cache_hit_rate: number;
  cumulative_tokens: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
  langfuse_enabled: boolean;
  langfuse_base_url: string | null;
  recent_runs: OpsRunSummary[];
}

export interface IssuerCoverageItem {
  ticker: string;
  company_name: string;
  filings_count: number;
  ten_k_count: number;
  ten_q_count: number;
  eight_k_count: number;
  latest_period_end: string | null;
  latest_filing_date: string | null;
  xbrl_facts_count: number;
  narrative_chunks_count: number;
  deck_id: string | null;
  deck_slide_count: number;
}

export interface FilingsCoverageResponse {
  total_companies: number;
  total_filings: number;
  total_xbrl_facts: number;
  total_narrative_chunks: number;
  issuers: IssuerCoverageItem[];
}

export interface RetrieverBenchmarkRow {
  retriever: string;
  recall_at_1: number;
  recall_at_3: number;
  recall_at_5: number;
  mrr_at_5: number;
  p50_ms: number;
  p95_ms: number;
}

export interface SystemBenchmarkBucket {
  total_golden: number;
  total_predicted: number;
  matched_claims: number;
  golden_recall: number;
  numeric_exact_match: number;
  verdict_accuracy: number;
  discrepancy_precision: number;
  discrepancy_recall: number;
  discrepancy_f1: number;
  benign_false_positive_rate: number;
  mean_bbox_iou: number | null;
  mean_box_containment: number | null;
}

export interface PerturbationCategoryStats {
  total: number;
  matched_claims: number;
  exact_verdict_hits: number;
  discrepancy_or_benign_hits: number;
  discrepancy_recall: number | null;
  benign_pass_rate: number | null;
  exact_verdict_accuracy: number;
}

export interface BenchmarksResponse {
  dataset: {
    companies: number;
    sec_filings: number;
    xbrl_facts: number;
    narrative_chunks: number;
    rendered_slides: number;
    real_claims: number;
    perturbed_claims: number;
    combined_claims: number;
    real_slides: number;
    combined_slides: number;
    model_id: string;
  };
  layout: {
    raw_regions: number;
    filtered_regions: number;
    crops_saved: number;
  } | null;
  retrieval: {
    num_queries: number;
    retrievers: RetrieverBenchmarkRow[];
    exact_vs_sq8_top1_parity: string;
    ret_crm_01_bm25_rank: number | string;
    ret_crm_01_colqwen2_rank: number | null;
    storage_per_1000_slides: {
      n_tokens_total: number;
      dim: number;
      raw_float32_mb: number;
      sq8_int8_mb: number;
      compression_ratio: number;
      avg_tokens_per_slide: number;
    } | null;
  } | null;
  systems: Record<
    string,
    {
      telemetry: {
        model_id: string;
        slides_evaluated: number;
        cache_hits: number;
        total_claims: number;
        prompt_tokens: number;
        completion_tokens: number;
        total_tokens: number;
        json_retries: number;
        cumulative_latency_ms: number;
      };
    }
  >;
  real_27: Record<"baseline_a" | "baseline_b" | "filingdiff", SystemBenchmarkBucket>;
  combined_42: Record<"baseline_a" | "baseline_b" | "filingdiff", SystemBenchmarkBucket>;
  perturbation_breakdown: Record<
    "baseline_a" | "baseline_b" | "filingdiff",
    Record<string, PerturbationCategoryStats>
  >;
  wall_clock_sec: number;
}

export interface TickerMatchItem {
  ticker: string;
  title: string;
  cik_str: string;
}

export interface TickerSearchResponse {
  query: string;
  results: TickerMatchItem[];
}

export interface ThumbnailPreviewItem {
  slide_index: number;
  width: number;
  height: number;
  data_url: string;
}

export interface InspectPdfResponse {
  draft_id: string;
  page_count: number;
  thumbnails: ThumbnailPreviewItem[];
}

export interface SessionDeleteResponse {
  deleted: boolean;
  session_id: string;
}

export interface LiveAuditCompletePayload {
  session_id: string;
  deck_id: string;
  ticker: string;
  company_name: string;
  total_claims: number;
  verdict_counts: Record<string, number>;
  high_severity_count: number;
  slides_processed: number;
}
