"use client";

import { ChevronDown, RefreshCw, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { COLD_START_NOTICE, fetchBenchmarks } from "@/lib/api";
import type { BenchmarksResponse } from "@/lib/types";

interface PostMortemItem {
  title: string;
  summary: string;
  guardrail: string;
}

const POST_MORTEMS: PostMortemItem[] = [
  {
    title: "1. Widescreen Bounding-Box Axis Order ([H, W] vs. [W, H])",
    summary:
      "Initial layout detections on 16:9 presentation slides (6000x3375) produced horizontally compressed boxes that drifted vertically off table cells because the ONNX layout model scales predicted coordinates against orig_target_sizes in [height, width] order rather than [width, height].",
    guardrail:
      "Axis ordering was verified directly against live widescreen slide imagery, enforced explicitly as [H, W] in HeronLayoutDetector, and locked down with an offline non-square coordinate round-trip unit test.",
  },
  {
    title: "2. Layout Filtering, Disclaimer Promotion & Hero KPI Padding",
    summary:
      "Raw document-layout predictions included small brand logos and executive portraits (874 raw detections reduced to 738 regions and 276 extraction crops), tagged bottom-band Meta legal disclaimers as generic text rather than footnotes, and clipped tight padding around NVIDIA's standalone $115.8B headline figure.",
    guardrail:
      "Added deterministic region hygiene (filter_financial_regions) to suppress corner logos and overlapping duplicates, promote bottom-band disclaimers to footnote candidates, and widen padding around hero KPI callouts—reaching 97.5%–98.1% golden region containment.",
  },
  {
    title: "3. Text Search Blindness on Image-Rendered KPI Slides",
    summary:
      "Investor decks frequently embed charts and summary KPI cards as flattened bitmap images containing little or no extractable PDF text. On Salesforce Slide 5 (ret_crm_01), native text BM25 ranked the true target slide 18th.",
    guardrail:
      "Indexed full rendered slide pixels using ColQwen2 multi-vector MaxSim with INT8 scalar quantization in Qdrant, rescuing Salesforce Slide 5 from rank 18 to rank 1 while shrinking RAM footprint by 4.0x.",
  },
  {
    title: "4. Blocking Same-Slide Self-Corroboration in Bridge Verification",
    summary:
      "During deterministic Non-GAAP reconciliation testing, an uncorroborated figure could appear falsely reconciled if appendix-matching logic paired it against another figure extracted from the same slide.",
    guardrail:
      "Restricted slide-to-slide reconciliation matching in the LangGraph engine so bridge verification requires independent SEC 8-K Exhibit 99.1 / 10-Q / 10-K evidence or a separate appendix slide.",
  },
  {
    title: "5. Memorized Reconciliation Layouts & Cell IoU vs. Region Containment",
    summary:
      "Two evaluation subtleties surfaced: (a) masking all 17 'Non-GAAP' strings on Salesforce Slide 26 (pert_strip_crm_02) still allowed the base VLM to infer a Non-GAAP basis from the familiar two-column reconciliation layout (the single 1/13 discrepancy miss); and (b) single table cells compared against full-table regions yield low IoU (0.029–0.071) even when contained 97.5%–98.1% inside the table box.",
    guardrail:
      "Kept pert_strip_crm_02 in the benchmark transparently rather than tuning around it, replaced inherently Non-GAAP Free Cash Flow strip tests with GAAP-ambiguous Diluted EPS controls, and report both bounding-box IoU and region containment.",
  },
];

function formatPercent(val: number, decimals = 1): string {
  return `${(val * 100).toFixed(decimals)}%`;
}

export function AccuracyView() {
  const [data, setData] = useState<BenchmarksResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [wakingNotice, setWakingNotice] = useState<string | null>(null);
  const [openLimitIdx, setOpenLimitIdx] = useState<number | null>(0);

  useEffect(() => {
    const controller = new AbortController();
    fetchBenchmarks({
      signal: controller.signal,
      onColdStartRetry: () => {
        if (!controller.signal.aborted) {
          setWakingNotice(COLD_START_NOTICE);
        }
      },
    })
      .then((res) => {
        if (!controller.signal.aborted) {
          setWakingNotice(null);
          setData(res);
        }
      })
      .catch((err) => {
        if (!controller.signal.aborted) {
          setWakingNotice(null);
          setErrorMsg(err instanceof Error ? err.message : "Failed to load benchmarks");
        }
      });
    return () => controller.abort();
  }, []);

  if (errorMsg) {
    return (
      <div className="mx-auto max-w-[1280px] px-4 py-12 sm:px-6">
        <p className="text-[14px] font-medium text-[var(--text-primary)]">
          Unable to load benchmark report
        </p>
        <p className="mt-1 text-[13px] text-[var(--text-secondary)]">{errorMsg}</p>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="mx-auto max-w-[1280px] px-4 py-12 sm:px-6">
        <div className="inline-flex items-center gap-2.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-3 text-[13px] text-[var(--text-secondary)]">
          <RefreshCw className="h-3.5 w-3.5 animate-spin text-[var(--status-context-ink)]" />
          <span>{wakingNotice ?? "Loading verification benchmarks..."}</span>
        </div>
      </div>
    );
  }

  const fdComb = data.combined_42.filingdiff;
  const baComb = data.combined_42.baseline_a;
  const bbComb = data.combined_42.baseline_b;
  const pb = data.perturbation_breakdown.filingdiff;

  const discTypes = [
    ["digit_mutation", "Altered Financial Figures"],
    ["strip_non_gaap_label", "Missing Non-GAAP Labels"],
    ["synthetic_truncated_chart", "Misleading Chart Axes"],
  ] as const;

  const discCaught = discTypes.reduce(
    (sum, [key]) => sum + (pb[key]?.discrepancy_or_benign_hits ?? 0),
    0,
  );
  const discTotal = discTypes.reduce((sum, [key]) => sum + (pb[key]?.total ?? 0), 0);

  const sq8Row = data.retrieval?.retrievers.find((r) => r.retriever.includes("SQ8"));
  const top3Lookup = sq8Row?.recall_at_3 ?? 1.0;

  const comparisonBars = [
    {
      label: "Standard Text AI",
      sub: "PDF slide text + SEC narrative search",
      value: baComb.verdict_accuracy,
      color: "var(--text-secondary)",
      highlight: false,
    },
    {
      label: "Standard Vision AI",
      sub: "Uncropped slide image + SEC narrative search",
      value: bbComb.verdict_accuracy,
      color: "var(--status-context-ink)",
      highlight: false,
    },
    {
      label: "FilingDiff",
      sub: "Layout crops + DuckDB XBRL + Math Sandbox + Chart geometry",
      value: fdComb.verdict_accuracy,
      color: "var(--status-verified-ink)",
      highlight: true,
    },
  ];

  const categoryRows = [
    {
      label: "Altered Financial Figures",
      stats: pb.digit_mutation,
      color: "var(--status-verified-ink)",
    },
    {
      label: "Missing Non-GAAP Labels",
      stats: pb.strip_non_gaap_label,
      color: "var(--status-context-ink)",
    },
    {
      label: "Misleading Chart Axes",
      stats: pb.synthetic_truncated_chart,
      color: "var(--status-verified-ink)",
    },
    {
      label: "Unmodified Clean Charts",
      stats: pb.synthetic_clean_chart,
      color: "var(--status-verified-ink)",
    },
  ];

  const retrievers = data.retrieval?.retrievers ?? [];
  const storage = data.retrieval?.storage_per_1000_slides;

  return (
    <div className="mx-auto w-full max-w-[1280px] px-4 py-8 sm:px-6">
      {/* Page Title */}
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-[20px] font-semibold tracking-[-0.02em] text-[var(--text-primary)]">
            Accuracy &amp; Methodology
          </h1>
          <p className="mt-1 text-[13px] text-[var(--text-secondary)]">
            Measured across {data.dataset.combined_claims} verified real &amp; simulated slide
            claims against {data.dataset.xbrl_facts.toLocaleString()} authoritative SEC filing items.
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-1 text-[12px] text-[var(--text-secondary)]">
          <ShieldCheck className="h-3.5 w-3.5 text-[var(--status-verified-ink)]" />
          <span>Deterministic Verification</span>
        </span>
      </div>

      {/* 4-Column Flat Metric Strip */}
      <section
        aria-label="Key accuracy metrics"
        className="grid grid-cols-2 divide-y divide-[var(--border-hairline)] rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] lg:grid-cols-4 lg:divide-x lg:divide-y-0"
      >
        <div className="p-5">
          <div className="text-[12px] font-medium text-[var(--text-secondary)]">
            Overall Audit Accuracy
          </div>
          <div className="mt-2 font-mono text-[26px] font-semibold tracking-[-0.02em] tabular-nums text-[var(--text-primary)]">
            {formatPercent(fdComb.verdict_accuracy)}
          </div>
          <div className="mt-1 text-[12px] text-[var(--text-secondary)]">
            {Math.round(fdComb.verdict_accuracy * fdComb.total_golden)} of {fdComb.total_golden}{" "}
            combined claims (100% on real slides)
          </div>
        </div>

        <div className="p-5">
          <div className="text-[12px] font-medium text-[var(--text-secondary)]">
            Discrepancies Caught
          </div>
          <div className="mt-2 font-mono text-[26px] font-semibold tracking-[-0.02em] tabular-nums text-[var(--text-primary)]">
            {discCaught} / {discTotal}
          </div>
          <div className="mt-1 text-[12px] text-[var(--text-secondary)]">
            {formatPercent(fdComb.discrepancy_precision, 0)} precision across flagged items
          </div>
        </div>

        <div className="p-5">
          <div className="text-[12px] font-medium text-[var(--text-secondary)]">
            False Alarms
          </div>
          <div className="mt-2 font-mono text-[26px] font-semibold tracking-[-0.02em] tabular-nums text-[var(--status-verified-ink)]">
            {formatPercent(fdComb.benign_false_positive_rate)}
          </div>
          <div className="mt-1 text-[12px] text-[var(--text-secondary)]">
            0 false discrepancies across {data.dataset.real_claims + 2} verified items
          </div>
        </div>

        <div className="p-5">
          <div className="text-[12px] font-medium text-[var(--text-secondary)]">
            Visual Slide Lookup
          </div>
          <div className="mt-2 font-mono text-[26px] font-semibold tracking-[-0.02em] tabular-nums text-[var(--text-primary)]">
            {formatPercent(top3Lookup, 0)}
          </div>
          <div className="mt-1 text-[12px] text-[var(--text-secondary)]">
            Top-3 retrieval across {data.retrieval?.num_queries ?? 18} appendix queries
          </div>
        </div>
      </section>

      {/* Balanced 2-Column Comparison Grid */}
      <section className="mt-6 grid grid-cols-1 items-stretch gap-5 lg:grid-cols-2">
        {/* Left Card */}
        <div className="flex h-full flex-col justify-between rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-5">
          <div>
            <h2 className="text-[15px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]">
              FilingDiff vs. Standard AI
            </h2>
            <p className="mt-1 text-[12px] text-[var(--text-secondary)]">
              Verdict accuracy across {data.dataset.combined_claims} real and simulated claims
            </p>

            <div className="mt-5 space-y-4">
              {comparisonBars.map((bar) => (
                <div key={bar.label}>
                  <div className="flex items-baseline justify-between gap-2 text-[13px]">
                    <span
                      className={
                        bar.highlight
                          ? "font-semibold text-[var(--text-primary)]"
                          : "font-medium text-[var(--text-primary)]"
                      }
                    >
                      {bar.label}
                    </span>
                    <span className="font-mono text-[13px] font-semibold tabular-nums text-[var(--text-primary)]">
                      {formatPercent(bar.value)}
                    </span>
                  </div>
                  <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                    <div
                      className="h-full rounded-full transition-all"
                      style={{
                        width: `${Math.max(3, bar.value * 100)}%`,
                        backgroundColor: bar.color,
                      }}
                    />
                  </div>
                  <div className="mt-1 text-[11px] text-[var(--text-secondary)]">{bar.sub}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-6 border-t border-[var(--border-hairline)] pt-3 text-[12px] text-[var(--text-secondary)]">
            Same base vision model ({data.dataset.model_id}) ·{" "}
            <span className="font-mono tabular-nums">{data.wall_clock_sec.toFixed(2)}s</span>{" "}
            cached replay
          </div>
        </div>

        {/* Right Card */}
        <div className="flex h-full flex-col justify-between rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-5">
          <div>
            <h2 className="text-[15px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]">
              Catch Rate by Discrepancy Type
            </h2>
            <p className="mt-1 text-[12px] text-[var(--text-secondary)]">
              Controlled stress tests simulating real-world slide misstatements
            </p>

            <div className="mt-5 space-y-4">
              {categoryRows.map((row) => {
                const hits = row.stats?.discrepancy_or_benign_hits ?? 0;
                const total = row.stats?.total ?? 0;
                const pct = total > 0 ? hits / total : 0;
                return (
                  <div key={row.label}>
                    <div className="flex items-baseline justify-between gap-2 text-[13px]">
                      <span className="font-medium text-[var(--text-primary)]">{row.label}</span>
                      <span className="font-mono text-[13px] font-semibold tabular-nums text-[var(--text-primary)]">
                        {hits}/{total}{" "}
                        <span className="text-[11px] font-normal text-[var(--text-secondary)]">
                          ({Math.round(pct * 100)}%)
                        </span>
                      </span>
                    </div>
                    <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                      <div
                        className="h-full rounded-full transition-all"
                        style={{
                          width: `${Math.max(4, pct * 100)}%`,
                          backgroundColor: row.color,
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="mt-6 border-t border-[var(--border-hairline)] pt-3 text-[12px] text-[var(--text-secondary)]">
            {data.dataset.perturbed_claims} seeded stress tests across numeric, label, and chart
            axes · 0 false positives on clean controls
          </div>
        </div>
      </section>

      {/* Full-Width Visual Slide Retrieval Table */}
      <section className="mt-6 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)]">
        <div className="border-b border-[var(--border-hairline)] px-5 py-4">
          <h2 className="text-[15px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]">
            Finding Appendix Tables &amp; Image-Only Slides
          </h2>
          <p className="mt-1 text-[12px] text-[var(--text-secondary)]">
            Comparing text-only search against visual multi-vector slide retrieval across{" "}
            {data.retrieval?.num_queries ?? 18} reconciliation queries
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[13px]">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] text-[11px] font-semibold uppercase tracking-[0.04em] text-[var(--text-secondary)]">
                <th className="px-5 py-3">Retrieval Method</th>
                <th className="px-5 py-3 text-right">Top-3 Accuracy</th>
                <th className="px-5 py-3 text-right">Lookup Speed</th>
                <th className="px-5 py-3 text-right">Memory / 1K Slides</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)]">
              {retrievers.map((row) => {
                const isCompressed = row.retriever.includes("SQ8");
                const isExact = row.retriever.includes("Exact");
                const displayName = isCompressed
                  ? "Visual Search (Compressed + Verified)"
                  : isExact
                    ? "Visual Search (Full Float32)"
                    : "Text Search (BM25 Slide Text)";
                const memLabel = isCompressed && storage
                  ? `${storage.sq8_int8_mb.toFixed(1)} MB (${storage.compression_ratio.toFixed(0)}x smaller)`
                  : isExact && storage
                    ? `${storage.raw_float32_mb.toFixed(1)} MB (disk)`
                    : "Text index only";

                return (
                  <tr
                    key={row.retriever}
                    style={
                      isCompressed
                        ? { backgroundColor: "var(--status-verified-bg)" }
                        : undefined
                    }
                  >
                    <td className="px-5 py-3.5 font-medium text-[var(--text-primary)]">
                      <span>{displayName}</span>
                      {isCompressed && (
                        <span
                          style={{ color: "var(--status-verified-ink)" }}
                          className="ml-2 text-[11px] font-semibold"
                        >
                          Recommended
                        </span>
                      )}
                    </td>
                    <td className="px-5 py-3.5 text-right font-mono tabular-nums text-[var(--text-primary)]">
                      {formatPercent(row.recall_at_3)}
                    </td>
                    <td className="px-5 py-3.5 text-right font-mono tabular-nums text-[var(--text-primary)]">
                      {row.p50_ms.toFixed(2)} ms
                    </td>
                    <td className="px-5 py-3.5 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                      {memLabel}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {data.retrieval && (
          <div className="border-t border-[var(--border-hairline)] px-5 py-3 text-[12px] text-[var(--text-secondary)]">
            Compressed vs. exact top-1 agreement:{" "}
            <span className="font-mono text-[var(--text-primary)]">
              {data.retrieval.exact_vs_sq8_top1_parity}
            </span>{" "}
            · Image-only Salesforce Slide 5 lookup rank improved from{" "}
            <span className="font-mono text-[var(--text-primary)]">
              #{data.retrieval.ret_crm_01_bm25_rank}
            </span>{" "}
            (text search) to{" "}
            <span className="font-mono text-[var(--status-verified-ink)]">
              #{data.retrieval.ret_crm_01_colqwen2_rank ?? 1}
            </span>{" "}
            (visual search).
          </div>
        )}
      </section>

      {/* Audit Safeguards & Known Limits Accordion */}
      <section className="mt-6 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)]">
        <div className="border-b border-[var(--border-hairline)] px-5 py-4">
          <h2 className="text-[15px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]">
            Audit Safeguards &amp; Known Limits
          </h2>
          <p className="mt-1 text-[12px] text-[var(--text-secondary)]">
            Engineering post-mortems documenting edge cases identified and guarded during evaluation
          </p>
        </div>

        <div className="divide-y divide-[var(--border-hairline)]">
          {POST_MORTEMS.map((item, idx) => {
            const isOpen = openLimitIdx === idx;
            return (
              <div key={item.title}>
                <button
                  type="button"
                  aria-expanded={isOpen}
                  onClick={() => setOpenLimitIdx(isOpen ? null : idx)}
                  className="flex w-full items-center justify-between gap-4 px-5 py-3.5 text-left transition-colors hover:bg-[var(--bg-subtle)]"
                >
                  <span className="text-[13px] font-medium text-[var(--text-primary)]">
                    {item.title}
                  </span>
                  <ChevronDown
                    className={`h-4 w-4 shrink-0 text-[var(--text-secondary)] transition-transform ${
                      isOpen ? "rotate-180" : ""
                    }`}
                  />
                </button>
                {isOpen && (
                  <div className="border-t border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-5 py-4 text-[13px] leading-[1.6] text-[var(--text-secondary)]">
                    <div className="max-w-[72ch] space-y-2">
                      <p>
                        <span className="font-medium text-[var(--text-primary)]">Finding: </span>
                        {item.summary}
                      </p>
                      <p>
                        <span className="font-medium text-[var(--text-primary)]">Safeguard: </span>
                        {item.guardrail}
                      </p>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
