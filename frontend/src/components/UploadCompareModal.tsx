"use client";

import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  FileUp,
  Loader2,
  Search,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { inspectPdfUpload, searchTickers, streamLiveAnalyze } from "@/lib/api";
import type {
  InspectPdfResponse,
  LiveAuditCompletePayload,
  TickerMatchItem,
} from "@/lib/types";

const MAX_UPLOAD_MB = 15;
const MAX_SELECTED_SLIDES = 5;

const PROGRESS_STEPS = [
  { key: "resolve_ticker", label: "Resolving ticker with SEC EDGAR" },
  { key: "fetch_edgar", label: "Fetching 10-K / 10-Q XBRL facts" },
  { key: "render_slides", label: "Rendering selected slides" },
  { key: "extract_claims", label: "Extracting figures & bounding boxes" },
  { key: "verify_claims", label: "Verifying against SEC filing statements" },
] as const;

interface UploadCompareModalProps {
  open: boolean;
  onClose: () => void;
  onAuditComplete: (payload: LiveAuditCompletePayload) => void;
}

export function UploadCompareModal({
  open,
  onClose,
  onAuditComplete,
}: UploadCompareModalProps) {
  const [tickerQuery, setTickerQuery] = useState("");
  const [tickerResults, setTickerResults] = useState<TickerMatchItem[]>([]);
  const [searchingTickers, setSearchingTickers] = useState(false);
  const [selectedTicker, setSelectedTicker] = useState<TickerMatchItem | null>(null);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [tickerError, setTickerError] = useState<string | null>(null);

  const [dragActive, setDragActive] = useState(false);
  const [inspecting, setInspecting] = useState(false);
  const [pdfFileName, setPdfFileName] = useState<string | null>(null);
  const [inspected, setInspected] = useState<InspectPdfResponse | null>(null);
  const [selectedSlides, setSelectedSlides] = useState<number[]>([]);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [byokKey, setByokKey] = useState("");

  const [running, setRunning] = useState(false);
  const [activeStepKey, setActiveStepKey] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [progressPct, setProgressPct] = useState(0);
  const [claimsCount, setClaimsCount] = useState(0);
  const [runError, setRunError] = useState<{
    message: string;
    retryWithByok?: boolean;
  } | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const streamAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!open) {
      streamAbortRef.current?.abort();
      streamAbortRef.current = null;
      return;
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !running) {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, running, onClose]);

  useEffect(() => {
    if (!open || !dropdownOpen) return;
    const trimmed = tickerQuery.trim();
    if (!trimmed) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      setSearchingTickers(true);
      searchTickers(trimmed, controller.signal)
        .then((res) => {
          if (!controller.signal.aborted) {
            setTickerResults(res.results);
            setTickerError(null);
          }
        })
        .catch((err) => {
          if (!controller.signal.aborted) {
            setTickerResults([]);
            setTickerError(
              err instanceof Error ? err.message : "Unable to search SEC tickers.",
            );
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) {
            setSearchingTickers(false);
          }
        });
    }, 220);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [open, dropdownOpen, tickerQuery]);

  if (!open) return null;

  const handleFileSelected = async (file: File) => {
    setUploadError(null);
    setRunError(null);

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setUploadError("Please select a valid .pdf presentation file.");
      return;
    }
    if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
      setUploadError(`PDF exceeds the ${MAX_UPLOAD_MB} MB upload limit.`);
      return;
    }

    setInspecting(true);
    setPdfFileName(file.name);
    setInspected(null);
    setSelectedSlides([]);

    try {
      const res = await inspectPdfUpload(file);
      setInspected(res);
      // Pre-select slides 2–4 if available (skipping cover slide 1), else first up to 3.
      const defaults: number[] = [];
      for (const s of [2, 3, 4]) {
        if (s <= res.page_count) defaults.push(s);
      }
      if (defaults.length === 0 && res.page_count >= 1) {
        defaults.push(1);
      }
      setSelectedSlides(defaults);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Failed to inspect PDF.");
      setPdfFileName(null);
    } finally {
      setInspecting(false);
    }
  };

  const toggleSlide = (slideIdx: number) => {
    setSelectedSlides((prev) => {
      if (prev.includes(slideIdx)) {
        return prev.filter((n) => n !== slideIdx);
      }
      if (prev.length >= MAX_SELECTED_SLIDES) {
        return prev;
      }
      return [...prev, slideIdx].sort((a, b) => a - b);
    });
  };

  const canStart =
    Boolean(selectedTicker) &&
    Boolean(inspected) &&
    selectedSlides.length >= 1 &&
    selectedSlides.length <= MAX_SELECTED_SLIDES &&
    !running &&
    !inspecting;

  const handleStartAudit = async () => {
    if (!selectedTicker || !inspected || selectedSlides.length === 0) return;

    setRunning(true);
    setRunError(null);
    setActiveStepKey("resolve_ticker");
    setStatusMessage(`Starting live audit for ${selectedTicker.ticker}...`);
    setProgressPct(5);
    setClaimsCount(0);

    const controller = new AbortController();
    streamAbortRef.current = controller;

    try {
      await streamLiveAnalyze(
        {
          draftId: inspected.draft_id,
          ticker: selectedTicker.ticker,
          slides: selectedSlides,
          byokGeminiKey: byokKey || undefined,
        },
        {
          signal: controller.signal,
          onEvent: (eventName, data) => {
            if (eventName === "status") {
              setActiveStepKey(String(data.step ?? ""));
              setStatusMessage(String(data.message ?? ""));
              if (typeof data.progress === "number") {
                setProgressPct(data.progress);
              }
            } else if (eventName === "verdict_ready") {
              if (typeof data.index === "number") {
                setClaimsCount(data.index);
              }
            } else if (eventName === "error") {
              const retryByok = Boolean(data.retry_with_byok);
              setRunError({
                message: String(data.message ?? "Live audit failed."),
                retryWithByok: retryByok,
              });
              if (retryByok) {
                setAdvancedOpen(true);
              }
              setRunning(false);
            } else if (eventName === "audit_complete") {
              setProgressPct(100);
              setRunning(false);
              setByokKey("");
              onAuditComplete(data as unknown as LiveAuditCompletePayload);
            }
          },
        },
      );
    } catch (err) {
      if (!controller.signal.aborted) {
        setRunError({
          message: err instanceof Error ? err.message : "Connection lost during live audit.",
        });
      }
      setRunning(false);
    } finally {
      streamAbortRef.current = null;
    }
  };

  const stepIndex = activeStepKey
    ? PROGRESS_STEPS.findIndex((s) => s.key === activeStepKey)
    : -1;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="compare-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-[1px]"
    >
      <div className="flex max-h-[90vh] w-full max-w-[720px] flex-col overflow-hidden rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-panel)] shadow-xl">
        {/* Header */}
        <div className="flex shrink-0 items-center justify-between border-b border-[var(--border-hairline)] px-5 py-3.5">
          <div>
            <h2
              id="compare-modal-title"
              className="text-[15px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]"
            >
              Compare Any Company
            </h2>
            <p className="mt-0.5 text-[12px] text-[var(--text-secondary)]">
              Audit up to {MAX_SELECTED_SLIDES} slides against live SEC EDGAR 10-K / 10-Q filings
            </p>
          </div>
          <button
            type="button"
            aria-label="Close modal"
            disabled={running}
            onClick={onClose}
            className="rounded-md p-1.5 text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)] disabled:opacity-40"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 space-y-5 overflow-y-auto px-5 py-4">
          {running ? (
            <div className="space-y-4 py-4">
              <div className="flex items-center justify-between text-[13px]">
                <span className="font-medium text-[var(--text-primary)]">
                  {statusMessage ?? "Running verification pipeline..."}
                </span>
                <span className="font-mono text-[12px] tabular-nums text-[var(--text-secondary)]">
                  {progressPct}%
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                <div
                  className="h-full rounded-full bg-[var(--text-primary)] transition-all duration-300"
                  style={{ width: `${Math.min(100, Math.max(4, progressPct))}%` }}
                />
              </div>

              <div className="space-y-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-4">
                {PROGRESS_STEPS.map((st, idx) => {
                  const done = stepIndex > idx;
                  const active = stepIndex === idx;
                  return (
                    <div
                      key={st.key}
                      className="flex items-center gap-2.5 text-[13px]"
                    >
                      {done ? (
                        <CheckCircle2
                          className="h-4 w-4 shrink-0"
                          style={{ color: "var(--status-verified-ink)" }}
                        />
                      ) : active ? (
                        <Loader2 className="h-4 w-4 shrink-0 animate-spin text-[var(--text-primary)]" />
                      ) : (
                        <span className="h-4 w-4 shrink-0 rounded-full border border-[var(--border-hairline)]" />
                      )}
                      <span
                        className={
                          done || active
                            ? "font-medium text-[var(--text-primary)]"
                            : "text-[var(--text-secondary)]"
                        }
                      >
                        {st.label}
                      </span>
                    </div>
                  );
                })}
                {claimsCount > 0 && (
                  <div className="mt-2 border-t border-[var(--border-hairline)] pt-2 font-mono text-[11px] tabular-nums text-[var(--text-secondary)]">
                    {claimsCount} claims verified so far
                  </div>
                )}
              </div>
            </div>
          ) : (
            <>
              {/* Step 1: Ticker Autocomplete */}
              <div className="relative">
                <label
                  htmlFor="ticker-search-input"
                  className="mb-1.5 block text-[12px] font-medium text-[var(--text-primary)]"
                >
                  1. Public Company Ticker
                </label>
                <div className="relative">
                  <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-secondary)]" />
                  <input
                    id="ticker-search-input"
                    type="text"
                    value={tickerQuery}
                    onFocus={() => setDropdownOpen(true)}
                    onChange={(e) => {
                      const next = e.target.value;
                      setTickerQuery(next);
                      setSelectedTicker(null);
                      setDropdownOpen(true);
                      if (!next.trim()) {
                        setTickerResults([]);
                        setTickerError(null);
                      }
                    }}
                    placeholder="Search ticker or name (e.g., MSFT, GOOGL, TSLA, JPM)..."
                    className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] py-2 pl-9 pr-3 text-[13px] text-[var(--text-primary)] placeholder:text-[var(--text-secondary)] focus:border-[var(--text-primary)] focus:outline-none"
                  />
                  {searchingTickers && (
                    <Loader2 className="absolute right-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 animate-spin text-[var(--text-secondary)]" />
                  )}
                </div>

                {selectedTicker && (
                  <div className="mt-1.5 flex items-center justify-between rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-1.5 text-[12px]">
                    <span className="font-medium text-[var(--text-primary)]">
                      <span className="font-mono font-semibold">{selectedTicker.ticker}</span>
                      {" · "}
                      {selectedTicker.title}
                    </span>
                    <span className="font-mono text-[11px] tabular-nums text-[var(--text-secondary)]">
                      CIK {selectedTicker.cik_str}
                    </span>
                  </div>
                )}

                {dropdownOpen && !selectedTicker && tickerQuery.trim().length > 0 && (
                  <div className="absolute left-0 right-0 z-20 mt-1 max-h-56 overflow-y-auto rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] shadow-lg">
                    {tickerError ? (
                      <div className="px-3 py-2.5 text-[12px] text-[var(--status-discrepancy-ink)]">
                        {tickerError}
                      </div>
                    ) : tickerResults.length === 0 && !searchingTickers ? (
                      <div className="px-3 py-2.5 text-[12px] text-[var(--text-secondary)]">
                        No matching SEC tickers found.
                      </div>
                    ) : (
                      tickerResults.map((item) => (
                        <button
                          key={`${item.ticker}-${item.cik_str}`}
                          type="button"
                          onClick={() => {
                            setSelectedTicker(item);
                            setTickerQuery(`${item.ticker} — ${item.title}`);
                            setDropdownOpen(false);
                          }}
                          className="flex w-full items-center justify-between gap-3 border-b border-[var(--border-hairline)] px-3 py-2 text-left text-[12px] last:border-b-0 hover:bg-[var(--bg-subtle)]"
                        >
                          <div className="min-w-0 truncate">
                            <span className="font-mono font-semibold text-[var(--text-primary)]">
                              {item.ticker}
                            </span>
                            <span className="ml-2 text-[var(--text-secondary)]">
                              {item.title}
                            </span>
                          </div>
                          <span className="shrink-0 font-mono text-[11px] tabular-nums text-[var(--text-secondary)]">
                            CIK {item.cik_str}
                          </span>
                        </button>
                      ))
                    )}
                  </div>
                )}
              </div>

              {/* Step 2: PDF Dropzone */}
              <div>
                <div className="mb-1.5 flex items-center justify-between">
                  <span className="text-[12px] font-medium text-[var(--text-primary)]">
                    2. Investor Presentation PDF (≤ {MAX_UPLOAD_MB} MB)
                  </span>
                  {pdfFileName && !inspecting && (
                    <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                      {pdfFileName}
                    </span>
                  )}
                </div>

                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragActive(true);
                  }}
                  onDragLeave={() => setDragActive(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragActive(false);
                    const file = e.dataTransfer.files?.[0];
                    if (file) {
                      void handleFileSelected(file);
                    }
                  }}
                  className={`flex flex-col items-center justify-center rounded-md border border-dashed px-4 py-6 text-center transition-colors ${
                    dragActive
                      ? "border-[var(--text-primary)] bg-[var(--bg-subtle)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-subtle)]/60"
                  }`}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="application/pdf,.pdf"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file) {
                        void handleFileSelected(file);
                      }
                    }}
                  />
                  {inspecting ? (
                    <div className="flex items-center gap-2 text-[13px] text-[var(--text-secondary)]">
                      <Loader2 className="h-4 w-4 animate-spin" />
                      <span>Rendering preview thumbnails...</span>
                    </div>
                  ) : (
                    <>
                      <FileUp className="mb-2 h-5 w-5 text-[var(--text-secondary)]" />
                      <p className="text-[13px] text-[var(--text-primary)]">
                        Drag and drop a PDF deck here, or{" "}
                        <button
                          type="button"
                          onClick={() => fileInputRef.current?.click()}
                          className="font-medium underline underline-offset-2"
                        >
                          browse files
                        </button>
                      </p>
                      <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
                        Select 1 to {MAX_SELECTED_SLIDES} financial slides after preview loads
                      </p>
                    </>
                  )}
                </div>

                {uploadError && (
                  <p className="mt-1.5 text-[12px] text-[var(--status-discrepancy-ink)]">
                    {uploadError}
                  </p>
                )}
              </div>

              {/* Thumbnail Grid Selector */}
              {inspected && (
                <div>
                  <div className="mb-2 flex items-center justify-between text-[12px]">
                    <span className="font-medium text-[var(--text-primary)]">
                      3. Choose Slides to Audit ({inspected.page_count} pages)
                    </span>
                    <span className="font-mono text-[11px] tabular-nums text-[var(--text-secondary)]">
                      Selected {selectedSlides.length} / {MAX_SELECTED_SLIDES}
                    </span>
                  </div>
                  <div className="grid max-h-[220px] grid-cols-3 gap-2 overflow-y-auto rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2 sm:grid-cols-4 md:grid-cols-5">
                    {inspected.thumbnails.map((thumb) => {
                      const isPicked = selectedSlides.includes(thumb.slide_index);
                      const disabled =
                        !isPicked && selectedSlides.length >= MAX_SELECTED_SLIDES;
                      return (
                        <button
                          key={thumb.slide_index}
                          type="button"
                          disabled={disabled}
                          onClick={() => toggleSlide(thumb.slide_index)}
                          className={`group relative overflow-hidden rounded-[4px] border text-left transition-all ${
                            isPicked
                              ? "border-[var(--text-primary)] ring-1 ring-[var(--text-primary)]"
                              : disabled
                                ? "cursor-not-allowed border-[var(--border-hairline)] opacity-45"
                                : "border-[var(--border-hairline)] hover:border-[var(--text-secondary)]"
                          }`}
                        >
                          <div className="relative aspect-[16/9] w-full bg-[var(--bg-stage)]">
                            <img
                              src={thumb.data_url}
                              alt={`Page ${thumb.slide_index}`}
                              className="h-full w-full object-cover"
                            />
                            {isPicked && (
                              <span className="absolute right-1 top-1 flex h-4 w-4 items-center justify-center rounded-full bg-[var(--text-primary)] text-[var(--bg-panel)]">
                                <Check className="h-2.5 w-2.5" strokeWidth={2.5} />
                              </span>
                            )}
                          </div>
                          <div className="bg-[var(--bg-panel)] px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-[var(--text-secondary)]">
                            Slide {thumb.slide_index}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Run Error */}
              {runError && (
                <div
                  className="flex items-start gap-2 rounded-md border px-3 py-2.5 text-[12px]"
                  style={{
                    color: "var(--status-discrepancy-ink)",
                    backgroundColor: "var(--status-discrepancy-bg)",
                    borderColor: "var(--status-discrepancy-border)",
                  }}
                >
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <div className="min-w-0">
                    <div>{runError.message}</div>
                    {runError.retryWithByok && (
                      <div className="mt-0.5 opacity-90">
                        Enter a personal Gemini API key below and click Start Live Audit again.
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Calm Disclaimer + Collapsed BYOK Drawer */}
              <div className="space-y-2 border-t border-[var(--border-hairline)] pt-3">
                <p className="text-[11px] text-[var(--text-secondary)]">
                  Public investor decks only · Temporary session cleared on server idle.
                </p>

                <div className="rounded-md border border-[var(--border-hairline)]">
                  <button
                    type="button"
                    aria-expanded={advancedOpen}
                    onClick={() => setAdvancedOpen((prev) => !prev)}
                    className="flex w-full items-center justify-between px-3 py-2 text-left text-[12px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  >
                    <span>Advanced: Use your own Gemini API key</span>
                    <ChevronDown
                      className={`h-3.5 w-3.5 transition-transform ${
                        advancedOpen ? "rotate-180" : ""
                      }`}
                    />
                  </button>
                  {advancedOpen && (
                    <div className="border-t border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3">
                      <input
                        type="password"
                        autoComplete="off"
                        value={byokKey}
                        onChange={(e) => setByokKey(e.target.value)}
                        placeholder="AIza... (sent via X-Gemini-Api-Key header only)"
                        className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-1.5 font-mono text-[12px] text-[var(--text-primary)] focus:border-[var(--text-primary)] focus:outline-none"
                      />
                      <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
                        Never stored in browser storage, server logs, or disk.
                      </p>
                    </div>
                  )}
                </div>
              </div>
            </>
          )}
        </div>

        {/* Footer */}
        <div className="flex shrink-0 items-center justify-end gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] px-5 py-3">
          <button
            type="button"
            disabled={running}
            onClick={onClose}
            className="rounded-md border border-[var(--border-hairline)] px-3 py-1.5 text-[12px] font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)] disabled:opacity-40"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={!canStart}
            onClick={handleStartAudit}
            className="inline-flex items-center gap-1.5 rounded-md bg-[var(--text-primary)] px-3.5 py-1.5 text-[12px] font-medium text-[var(--bg-panel)] transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {running && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            <span>Start Live Audit</span>
          </button>
        </div>
      </div>
    </div>
  );
}
