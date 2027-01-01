"use client";

import { ArrowRight, Play, Plus, RefreshCw } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { UploadCompareModal } from "@/components/UploadCompareModal";
import {
  COLD_START_NOTICE,
  fetchDecks,
  fetchFilingsCoverage,
  fetchHealth,
  fetchOpsMetrics,
  getAuditStreamUrl,
} from "@/lib/api";
import type {
  DeckSummary,
  FilingsCoverageResponse,
  HealthResponse,
  OpsMetricsResponse,
} from "@/lib/types";
import { DISCREPANCY_VERDICTS } from "@/lib/verdict-meta";

function formatTimestamp(ts: string | null): string {
  if (!ts) return "—";
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  return d.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function countDiscrepancies(deck: DeckSummary | undefined): number {
  if (!deck) return 0;
  let total = 0;
  for (const [k, v] of Object.entries(deck.verdict_counts)) {
    if (DISCREPANCY_VERDICTS.has(k as never)) {
      total += v;
    }
  }
  return total;
}

export function FilingsView() {
  const router = useRouter();
  const [coverage, setCoverage] = useState<FilingsCoverageResponse | null>(null);
  const [decks, setDecks] = useState<DeckSummary[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [ops, setOps] = useState<OpsMetricsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [wakingNotice, setWakingNotice] = useState<string | null>(null);
  const [runningSample, setRunningSample] = useState<boolean>(false);
  const [compareOpen, setCompareOpen] = useState<boolean>(false);

  const esRef = useRef<EventSource | null>(null);

  const applySnapshot = useCallback(
    (payload: {
      covRes: FilingsCoverageResponse;
      decksRes: { decks: DeckSummary[] };
      healthRes: HealthResponse;
      opsRes: OpsMetricsResponse;
    }) => {
      setCoverage(payload.covRes);
      setDecks(payload.decksRes.decks);
      setHealth(payload.healthRes);
      setOps(payload.opsRes);
      setWakingNotice(null);
      setErrorMsg(null);
    },
    [],
  );

  const handleRefresh = useCallback(() => {
    setLoading(true);
    setErrorMsg(null);
    const retryOpts = {
      onColdStartRetry: () => setWakingNotice(COLD_START_NOTICE),
    };
    Promise.all([
      fetchFilingsCoverage(retryOpts),
      fetchDecks(retryOpts),
      fetchHealth(retryOpts),
      fetchOpsMetrics(retryOpts),
    ])
      .then(([covRes, decksRes, healthRes, opsRes]) => {
        applySnapshot({ covRes, decksRes, healthRes, opsRes });
      })
      .catch((err) => {
        setWakingNotice(null);
        setErrorMsg(err instanceof Error ? err.message : "Failed to load filing coverage");
      })
      .finally(() => {
        setLoading(false);
      });
  }, [applySnapshot]);

  useEffect(() => {
    const controller = new AbortController();
    const retryOpts = {
      signal: controller.signal,
      onColdStartRetry: () => {
        if (!controller.signal.aborted) {
          setWakingNotice(COLD_START_NOTICE);
        }
      },
    };
    Promise.all([
      fetchFilingsCoverage(retryOpts),
      fetchDecks(retryOpts),
      fetchHealth(retryOpts),
      fetchOpsMetrics(retryOpts),
    ])
      .then(([covRes, decksRes, healthRes, opsRes]) => {
        if (controller.signal.aborted) return;
        applySnapshot({ covRes, decksRes, healthRes, opsRes });
      })
      .catch((err) => {
        if (!controller.signal.aborted) {
          setWakingNotice(null);
          setErrorMsg(err instanceof Error ? err.message : "Failed to load filing coverage");
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });
    return () => {
      controller.abort();
      if (esRef.current) {
        esRef.current.close();
      }
    };
  }, [applySnapshot]);

  const handleRunSampleCheck = () => {
    if (runningSample) return;
    if (esRef.current) {
      esRef.current.close();
    }
    setRunningSample(true);
    const es = new EventSource(getAuditStreamUrl("NVDA_Q3_FY27", 3));
    esRef.current = es;

    const finish = () => {
      es.close();
      esRef.current = null;
      setRunningSample(false);
      handleRefresh();
    };

    es.addEventListener("audit_complete", finish);
    es.onerror = finish;
  };

  if (errorMsg) {
    return (
      <div className="mx-auto max-w-[1280px] px-4 py-12 sm:px-6">
        <p className="text-[14px] font-medium text-[var(--text-primary)]">
          Unable to load SEC filing coverage
        </p>
        <p className="mt-1 text-[13px] text-[var(--text-secondary)]">{errorMsg}</p>
      </div>
    );
  }

  if (!coverage && loading) {
    return (
      <div className="mx-auto max-w-[1280px] px-4 py-12 sm:px-6">
        <div className="inline-flex items-center gap-2.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-3 text-[13px] text-[var(--text-secondary)]">
          <RefreshCw className="h-3.5 w-3.5 animate-spin text-[var(--status-context-ink)]" />
          <span>{wakingNotice ?? "Loading SEC filing coverage and diagnostics..."}</span>
        </div>
      </div>
    );
  }

  const decksById = new Map(decks.map((d) => [d.deck_id, d]));

  const diagnostics = [
    {
      label: "Structured Filing Store (DuckDB)",
      ok: health?.duckdb_ready ?? false,
      detail: health?.duckdb_ready
        ? `${coverage?.total_xbrl_facts.toLocaleString() ?? 0} facts online`
        : "Unavailable",
    },
    {
      label: "Narrative Filing Index (SQLite)",
      ok: health?.sqlite_ready ?? false,
      detail: health?.sqlite_ready
        ? `${coverage?.total_narrative_chunks.toLocaleString() ?? 0} chunks indexed`
        : "Unavailable",
    },
    {
      label: "Visual Slide Index (Qdrant)",
      ok: health?.qdrant_reachable ?? false,
      detail: health?.qdrant_reachable ? "Connected on port 6333" : "Offline (local fallback active)",
    },
    {
      label: "Trace Observability (Langfuse)",
      ok: Boolean(health),
      detail: health?.langfuse_enabled
        ? "Cloud OTel Export Active"
        : "Local JSONL Telemetry Active",
      neutralActive: !health?.langfuse_enabled,
    },
  ];

  return (
    <div className="mx-auto w-full max-w-[1280px] px-4 py-8 sm:px-6">
      {/* Header */}
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-[20px] font-semibold tracking-[-0.02em] text-[var(--text-primary)]">
            Filings &amp; Activity
          </h1>
          <p className="mt-1 text-[13px] text-[var(--text-secondary)]">
            Live coverage across SEC EDGAR filings, deck audits, and runtime diagnostics
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!health?.live_upload_enabled}
            title={
              health?.live_upload_enabled
                ? "Upload a PDF deck and verify against any US public company"
                : "Live uploads disabled on this deployment"
            }
            onClick={() => setCompareOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-1.5 text-[12px] font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
          >
            <Plus className="h-3.5 w-3.5" />
            <span>Compare Company</span>
          </button>
          <button
            type="button"
            onClick={handleRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-1.5 text-[12px] font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-subtle)] disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {/* 4-Column Coverage Strip */}
      <section
        aria-label="Database coverage summary"
        className="grid grid-cols-2 divide-y divide-[var(--border-hairline)] rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] lg:grid-cols-4 lg:divide-x lg:divide-y-0"
      >
        <div className="p-5">
          <div className="text-[12px] font-medium text-[var(--text-secondary)]">
            Public Companies
          </div>
          <div className="mt-2 font-mono text-[26px] font-semibold tracking-[-0.02em] tabular-nums text-[var(--text-primary)]">
            {coverage?.total_companies ?? 0}
          </div>
          <div className="mt-1 text-[12px] text-[var(--text-secondary)]">
            SEC EDGAR 10-K, 10-Q &amp; 8-K issuers
          </div>
        </div>

        <div className="p-5">
          <div className="text-[12px] font-medium text-[var(--text-secondary)]">
            Indexed SEC Filings
          </div>
          <div className="mt-2 font-mono text-[26px] font-semibold tracking-[-0.02em] tabular-nums text-[var(--text-primary)]">
            {coverage?.total_filings ?? 0}
          </div>
          <div className="mt-1 text-[12px] text-[var(--text-secondary)]">
            {coverage?.total_narrative_chunks.toLocaleString() ?? 0} MD&amp;A &amp; 8-K snippets
          </div>
        </div>

        <div className="p-5">
          <div className="text-[12px] font-medium text-[var(--text-secondary)]">
            Structured Line Items
          </div>
          <div className="mt-2 font-mono text-[26px] font-semibold tracking-[-0.02em] tabular-nums text-[var(--text-primary)]">
            {coverage?.total_xbrl_facts.toLocaleString() ?? 0}
          </div>
          <div className="mt-1 text-[12px] text-[var(--text-secondary)]">
            Duration-isolated XBRL facts
          </div>
        </div>

        <div className="p-5">
          <div className="text-[12px] font-medium text-[var(--text-secondary)]">
            Median Check Latency
          </div>
          <div className="mt-2 font-mono text-[26px] font-semibold tracking-[-0.02em] tabular-nums text-[var(--text-primary)]">
            {ops && ops.total_claims_audited > 0
              ? `${ops.p50_claim_latency_ms.toFixed(1)} ms`
              : "—"}
          </div>
          <div className="mt-1 text-[12px] text-[var(--text-secondary)]">
            {ops?.total_claims_audited
              ? `Across ${ops.total_claims_audited} live streamed checks`
              : "Run a live check to record latency"}
          </div>
        </div>
      </section>

      {/* Full-Width Indexed Company Filings Table */}
      <section className="mt-6 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)]">
        <div className="border-b border-[var(--border-hairline)] px-5 py-4">
          <h2 className="text-[15px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]">
            Indexed Company Filings
          </h2>
          <p className="mt-1 text-[12px] text-[var(--text-secondary)]">
            Authoritative filings stored locally for cross-checking investor presentation slides
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[13px]">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] text-[11px] font-semibold uppercase tracking-[0.04em] text-[var(--text-secondary)]">
                <th className="px-5 py-3">Company</th>
                <th className="px-5 py-3 text-right">Filings</th>
                <th className="px-5 py-3 text-right">Structured Facts</th>
                <th className="px-5 py-3 text-right">Latest Period</th>
                <th className="px-5 py-3 text-right">Slides Audited</th>
                <th className="px-5 py-3">Status</th>
                <th className="px-5 py-3 text-right">Workspace</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)]">
              {(coverage?.issuers ?? []).map((row) => {
                const deck = row.deck_id ? decksById.get(row.deck_id) : undefined;
                const discCount = countDiscrepancies(deck);
                const hasDeck = Boolean(row.deck_id);

                return (
                  <tr key={row.ticker} className="hover:bg-[var(--bg-subtle)]">
                    <td className="px-5 py-3.5">
                      <div className="flex items-center gap-2.5">
                        <span className="inline-flex min-w-[52px] justify-center rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--text-primary)]">
                          {row.ticker}
                        </span>
                        <span className="font-medium text-[var(--text-primary)]">
                          {row.company_name}
                        </span>
                      </div>
                    </td>

                    <td className="px-5 py-3.5 text-right">
                      <div className="font-mono tabular-nums text-[var(--text-primary)]">
                        {row.filings_count}
                      </div>
                      <div className="font-mono text-[11px] tabular-nums text-[var(--text-secondary)]">
                        {row.ten_k_count} 10-K · {row.ten_q_count} 10-Q · {row.eight_k_count} 8-K
                      </div>
                    </td>

                    <td className="px-5 py-3.5 text-right font-mono tabular-nums text-[var(--text-primary)]">
                      {row.xbrl_facts_count.toLocaleString()}
                    </td>

                    <td className="px-5 py-3.5 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                      {row.latest_filing_date ?? row.latest_period_end ?? "—"}
                    </td>

                    <td className="px-5 py-3.5 text-right font-mono tabular-nums text-[var(--text-primary)]">
                      {hasDeck ? `${row.deck_slide_count} slides (${deck?.total_claims ?? 0})` : "—"}
                    </td>

                    <td className="px-5 py-3.5">
                      {hasDeck ? (
                        <span
                          style={{
                            color: "var(--status-verified-ink)",
                            backgroundColor: "var(--status-verified-bg)",
                            borderColor: "var(--status-verified-border)",
                          }}
                          className="inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium"
                        >
                          {deck?.total_claims ?? 0} claims · {discCount} flagged
                        </span>
                      ) : (
                        <span
                          style={{
                            color: "var(--status-context-ink)",
                            backgroundColor: "var(--status-context-bg)",
                            borderColor: "var(--status-context-border)",
                          }}
                          className="inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium"
                        >
                          Filings Indexed · Baseline
                        </span>
                      )}
                    </td>

                    <td className="px-5 py-3.5 text-right">
                      {row.deck_id ? (
                        <Link
                          href={`/?deck=${encodeURIComponent(row.deck_id)}`}
                          className="inline-flex items-center gap-1 text-[12px] font-medium text-[var(--text-primary)] underline-offset-4 hover:underline"
                        >
                          <span>Open Review</span>
                          <ArrowRight className="h-3.5 w-3.5" />
                        </Link>
                      ) : (
                        <span className="text-[12px] text-[var(--text-secondary)]">
                          SEC Reference Only
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Balanced 2-Column Bottom Grid */}
      <section className="mt-6 grid grid-cols-1 items-stretch gap-5 lg:grid-cols-2">
        {/* Left: Recent Verification Runs */}
        <div className="flex h-full flex-col justify-between rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-5">
          <div>
            <div className="flex items-center justify-between gap-3">
              <div>
                <h2 className="text-[15px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]">
                  Recent Verification Runs
                </h2>
                <p className="mt-1 text-[12px] text-[var(--text-secondary)]">
                  Live streaming verification checks recorded in local LLMOps telemetry
                </p>
              </div>
              <button
                type="button"
                onClick={handleRunSampleCheck}
                disabled={runningSample}
                className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 text-[12px] font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-workspace)] disabled:opacity-50"
              >
                <Play className="h-3 w-3" />
                <span>{runningSample ? "Running..." : "Run Sample Check"}</span>
              </button>
            </div>

            {!ops || ops.recent_runs.length === 0 ? (
              <div className="mt-5 rounded-md border border-dashed border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-4 py-6 text-center">
                <p className="text-[13px] font-medium text-[var(--text-primary)]">
                  No live verification runs recorded yet
                </p>
                <p className="mt-1 text-[12px] text-[var(--text-secondary)]">
                  Trigger a sample live SSE check on NVIDIA Slide 3 or re-run any slide from the
                  Review workspace.
                </p>
              </div>
            ) : (
              <div className="mt-4 divide-y divide-[var(--border-hairline)] rounded-md border border-[var(--border-hairline)]">
                {ops.recent_runs.slice(0, 6).map((run, idx) => (
                  <div
                    key={run.run_id ?? idx}
                    className="flex items-center justify-between gap-3 px-3.5 py-2.5 text-[12px]"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="font-medium text-[var(--text-primary)]">
                          {run.deck_id}
                        </span>
                        <span className="rounded bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
                          {run.mode}
                        </span>
                      </div>
                      <div className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
                        {formatTimestamp(run.timestamp)} · {run.claims_audited} figures verified
                      </div>
                    </div>

                    <div className="shrink-0 text-right font-mono tabular-nums">
                      <div className="text-[12px] text-[var(--text-primary)]">
                        {run.p50_claim_latency_ms.toFixed(1)} ms
                      </div>
                      <div className="text-[11px] text-[var(--text-secondary)]">
                        {run.cache_hits}/{run.claims_audited} cached
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="mt-5 border-t border-[var(--border-hairline)] pt-3 text-[12px] text-[var(--text-secondary)]">
            {ops ? (
              <span>
                Total runs: <span className="font-mono text-[var(--text-primary)]">{ops.total_runs}</span>{" "}
                · Cache hit rate:{" "}
                <span className="font-mono text-[var(--text-primary)]">
                  {(ops.cache_hit_rate * 100).toFixed(0)}%
                </span>
              </span>
            ) : (
              <span>Telemetry ready</span>
            )}
          </div>
        </div>

        {/* Right: System Diagnostics */}
        <div className="flex h-full flex-col justify-between rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-5">
          <div>
            <h2 className="text-[15px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]">
              System Diagnostics
            </h2>
            <p className="mt-1 text-[12px] text-[var(--text-secondary)]">
              Readiness status across storage, visual retrieval, and observability services
            </p>

            <div className="mt-4 divide-y divide-[var(--border-hairline)] rounded-md border border-[var(--border-hairline)]">
              {diagnostics.map((d) => {
                const dotColor = d.ok
                  ? d.neutralActive
                    ? "var(--status-context-ink)"
                    : "var(--status-verified-ink)"
                  : "var(--status-discrepancy-ink)";
                return (
                  <div
                    key={d.label}
                    className="flex items-center justify-between gap-3 px-3.5 py-3 text-[13px]"
                  >
                    <div className="flex items-center gap-2.5">
                      <span
                        className="h-2 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: dotColor }}
                      />
                      <span className="font-medium text-[var(--text-primary)]">{d.label}</span>
                    </div>
                    <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                      {d.detail}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="mt-5 border-t border-[var(--border-hairline)] pt-3 text-[12px] text-[var(--text-secondary)]">
            API v{health?.version ?? "0.1.0"} · Cumulative tokens logged:{" "}
            <span className="font-mono tabular-nums text-[var(--text-primary)]">
              {ops?.cumulative_tokens.total_tokens.toLocaleString() ?? 0}
            </span>
          </div>
        </div>
      </section>

      <UploadCompareModal
        open={compareOpen}
        onClose={() => setCompareOpen(false)}
        onAuditComplete={(payload) => {
          setCompareOpen(false);
          router.push(`/?deck=${encodeURIComponent(payload.deck_id)}`);
        }}
      />
    </div>
  );
}
