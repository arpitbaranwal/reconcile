import type {
  BenchmarksResponse,
  DeckAuditResponse,
  DecksResponse,
  FilingsCoverageResponse,
  HealthResponse,
  OpsMetricsResponse,
} from "@/lib/types";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

const RETRYABLE_HTTP_STATUSES = new Set([502, 503, 504]);
const COLD_START_DELAYS_MS = [2500, 5000, 8000];

export const COLD_START_NOTICE =
  "Waking verification server (free-tier cold start, ~20\u201340s)...";

export interface FetchRetryOptions {
  signal?: AbortSignal;
  onColdStartRetry?: (attempt: number, delayMs: number) => void;
}

export function resolveApiAssetUrl(pathOrUrl: string): string {
  if (pathOrUrl.startsWith("http://") || pathOrUrl.startsWith("https://")) {
    return pathOrUrl;
  }
  const normalized = pathOrUrl.startsWith("/") ? pathOrUrl : `/${pathOrUrl}`;
  return `${API_BASE_URL}${normalized}`;
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

async function fetchJson<T>(path: string, opts?: FetchRetryOptions): Promise<T> {
  const signal = opts?.signal;
  const maxRetries = COLD_START_DELAYS_MS.length;

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const res = await fetch(`${API_BASE_URL}${path}`, {
        cache: "no-store",
        signal,
      });
      if (res.ok) {
        return (await res.json()) as T;
      }
      if (!RETRYABLE_HTTP_STATUSES.has(res.status) || attempt >= maxRetries) {
        throw new Error(`API ${path} failed with HTTP ${res.status}`);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        throw err;
      }
      const isHttpNonRetryable =
        err instanceof Error &&
        err.message.startsWith(`API ${path} failed with HTTP `);
      if (isHttpNonRetryable || attempt >= maxRetries) {
        throw err;
      }
    }

    const delayMs = COLD_START_DELAYS_MS[attempt] ?? 5000;
    opts?.onColdStartRetry?.(attempt + 1, delayMs);
    await sleepWithAbort(delayMs, signal);
  }

  throw new Error(`API ${path} exhausted retries`);
}

function normalizeOpts(
  arg?: AbortSignal | FetchRetryOptions,
): FetchRetryOptions | undefined {
  if (!arg) return undefined;
  if (typeof AbortSignal !== "undefined" && arg instanceof AbortSignal) {
    return { signal: arg };
  }
  return arg as FetchRetryOptions;
}

export function fetchHealth(
  arg?: AbortSignal | FetchRetryOptions,
): Promise<HealthResponse> {
  return fetchJson<HealthResponse>("/api/health", normalizeOpts(arg));
}

export function fetchDecks(
  arg?: AbortSignal | FetchRetryOptions,
): Promise<DecksResponse> {
  return fetchJson<DecksResponse>("/api/decks", normalizeOpts(arg));
}

export function fetchDeckAudit(
  deckId: string,
  arg?: AbortSignal | FetchRetryOptions,
): Promise<DeckAuditResponse> {
  return fetchJson<DeckAuditResponse>(
    `/api/decks/${encodeURIComponent(deckId)}/audit`,
    normalizeOpts(arg),
  );
}

export function fetchBenchmarks(
  arg?: AbortSignal | FetchRetryOptions,
): Promise<BenchmarksResponse> {
  return fetchJson<BenchmarksResponse>("/api/benchmarks", normalizeOpts(arg));
}

export function fetchOpsMetrics(
  arg?: AbortSignal | FetchRetryOptions,
): Promise<OpsMetricsResponse> {
  return fetchJson<OpsMetricsResponse>("/api/ops/metrics", normalizeOpts(arg));
}

export function fetchFilingsCoverage(
  arg?: AbortSignal | FetchRetryOptions,
): Promise<FilingsCoverageResponse> {
  return fetchJson<FilingsCoverageResponse>(
    "/api/filings/coverage",
    normalizeOpts(arg),
  );
}

export function getAuditStreamUrl(deckId: string, slideIndex?: number): string {
  const base = `${API_BASE_URL}/api/audits/${encodeURIComponent(deckId)}/stream`;
  if (slideIndex !== undefined && slideIndex > 0) {
    return `${base}?slide_index=${slideIndex}`;
  }
  return base;
}
