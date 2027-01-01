"use client";

import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Download,
  FileSpreadsheet,
  FileText,
  ImageIcon,
  Info,
  Minus,
  Plus,
  RefreshCw,
  Trash2,
} from "lucide-react";
import { useSearchParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { UploadCompareModal } from "@/components/UploadCompareModal";
import {
  COLD_START_NOTICE,
  deleteSession,
  fetchDeckAudit,
  fetchHealth,
  getAuditStreamUrl,
  resolveApiAssetUrl,
} from "@/lib/api";
import type {
  AuditedClaimItem,
  DeckAuditResponse,
  EvidenceCitation,
  LiveAuditCompletePayload,
  SlideMetadataItem,
} from "@/lib/types";
import {
  DISCREPANCY_VERDICTS,
  formatSecFilingValue,
  formatSlideValue,
  formatStakeholderSummary,
  formatVarianceSummary,
  formatWarningLabel,
  getSlideStatusBucket,
  getVerdictMeta,
  humanizeCitationSnippet,
  humanizeCitationSource,
} from "@/lib/verdict-meta";

type ReviewMode = "live" | "simulation";
type ClaimFilter = "all" | "discrepancies" | "verified" | "non_gaap";
type SimCategory =
  | "all"
  | "digit_mutation"
  | "strip_non_gaap_label"
  | "synthetic_truncated_chart"
  | "synthetic_clean_chart";

const LIVE_COMPANIES: { deckId: string; label: string }[] = [
  { deckId: "NVDA_Q3_FY27", label: "NVIDIA · Q3 FY27" },
  { deckId: "META_Q3_2026", label: "Meta · Q3 2026" },
  { deckId: "CRM_Q3_FY27", label: "Salesforce · Q3 FY27" },
];

const SIM_CATEGORIES: { id: SimCategory; label: string }[] = [
  { id: "all", label: "All Scenarios" },
  { id: "digit_mutation", label: "Altered Figures" },
  { id: "strip_non_gaap_label", label: "Missing Labels" },
  { id: "synthetic_truncated_chart", label: "Chart Distortion" },
  { id: "synthetic_clean_chart", label: "Clean Controls" },
];

const ZOOM_STEPS = [0.75, 1.0, 1.25, 1.5];

function matchesClaimFilter(claim: AuditedClaimItem, filter: ClaimFilter): boolean {
  if (filter === "all") return true;
  if (filter === "discrepancies") {
    return DISCREPANCY_VERDICTS.has(claim.verdict);
  }
  if (filter === "verified") {
    return (
      claim.verdict === "VERIFIED_MATCH" ||
      claim.verdict === "MDA_VERIFIED" ||
      claim.verdict === "BENIGN_ROUNDING"
    );
  }
  return (
    claim.verdict === "RECONCILED_NON_GAAP" ||
    claim.verdict === "UNRECONCILED_NON_GAAP"
  );
}

function CitationIcon({ sourceType }: { sourceType: EvidenceCitation["source_type"] }) {
  if (sourceType === "XBRL_FACT") {
    return <FileSpreadsheet className="h-3.5 w-3.5 shrink-0 text-[var(--text-secondary)]" />;
  }
  if (sourceType === "SLIDE_BBOX" || sourceType === "CHART_GEOMETRY") {
    return <ImageIcon className="h-3.5 w-3.5 shrink-0 text-[var(--text-secondary)]" />;
  }
  return <FileText className="h-3.5 w-3.5 shrink-0 text-[var(--text-secondary)]" />;
}

export function ReviewWorkspace() {
  const searchParams = useSearchParams();
  const deckFromUrl = searchParams.get("deck");
  const slideFromUrl = searchParams.get("slide");

  const initialMode: ReviewMode = deckFromUrl === "PERTURBED" ? "simulation" : "live";
  const initialLiveDeck =
    deckFromUrl &&
    (LIVE_COMPANIES.some((c) => c.deckId === deckFromUrl) ||
      deckFromUrl.startsWith("session_"))
      ? deckFromUrl
      : "NVDA_Q3_FY27";

  const [mode, setMode] = useState<ReviewMode>(initialMode);
  const [liveDeckId, setLiveDeckId] = useState<string>(initialLiveDeck);
  const [liveUploadEnabled, setLiveUploadEnabled] = useState<boolean>(false);
  const [compareOpen, setCompareOpen] = useState<boolean>(false);
  const [clearingSession, setClearingSession] = useState<boolean>(false);
  const [simCategory, setSimCategory] = useState<SimCategory>("all");
  const [claimFilter, setClaimFilter] = useState<ClaimFilter>("all");

  const [auditData, setAuditData] = useState<DeckAuditResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [wakingNotice, setWakingNotice] = useState<string | null>(null);

  const [activeSlideIndex, setActiveSlideIndex] = useState<number>(1);
  const [selectedClaimId, setSelectedClaimId] = useState<string | null>(null);
  const [showHighlights, setShowHighlights] = useState<boolean>(true);
  const [zoom, setZoom] = useState<number>(1.0);
  const [proofOpen, setProofOpen] = useState<boolean>(false);

  const [streaming, setStreaming] = useState<boolean>(false);
  const [streamNotice, setStreamNotice] = useState<string | null>(null);

  const eventSourceRef = useRef<EventSource | null>(null);
  const railItemRefs = useRef<Record<number, HTMLButtonElement | null>>({});

  const activeDeckId = mode === "simulation" ? "PERTURBED" : liveDeckId;
  const activeSessionId =
    mode === "live" && liveDeckId.startsWith("session_")
      ? liveDeckId.slice("session_".length)
      : null;

  useEffect(() => {
    const controller = new AbortController();
    fetchHealth({ signal: controller.signal })
      .then((res) => {
        if (!controller.signal.aborted) {
          setLiveUploadEnabled(Boolean(res.live_upload_enabled));
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setLiveUploadEnabled(false);
        }
      });
    return () => controller.abort();
  }, []);

  const handleDownloadSessionJson = () => {
    if (!auditData) return;
    const blob = new Blob([JSON.stringify(auditData, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${auditData.ticker.toLowerCase()}_reconcile_audit.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleClearSession = async () => {
    if (!activeSessionId) return;
    setClearingSession(true);
    try {
      await deleteSession(activeSessionId);
    } finally {
      setClearingSession(false);
      stopStream();
      setLoading(true);
      setLiveDeckId("NVDA_Q3_FY27");
      setSelectedClaimId(null);
      setClaimFilter("all");
      if (typeof window !== "undefined") {
        window.history.replaceState(null, "", "/");
      }
    }
  };

  const handleLiveAuditComplete = (payload: LiveAuditCompletePayload) => {
    setCompareOpen(false);
    stopStream();
    setMode("live");
    setLoading(true);
    setLiveDeckId(payload.deck_id);
    setSelectedClaimId(null);
    setClaimFilter("all");
    setProofOpen(false);
    if (typeof window !== "undefined") {
      window.history.replaceState(null, "", `/?deck=${encodeURIComponent(payload.deck_id)}`);
    }
  };

  const stopStream = useCallback(() => {
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }
    setStreaming(false);
  }, []);

  useEffect(() => {
    return () => {
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
      }
    };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }

    fetchDeckAudit(activeDeckId, {
      signal: controller.signal,
      onColdStartRetry: () => {
        if (!controller.signal.aborted) {
          setWakingNotice(COLD_START_NOTICE);
        }
      },
    })
      .then((data) => {
        if (controller.signal.aborted) return;
        setStreaming(false);
        setWakingNotice(null);
        setErrorMsg(null);
        setStreamNotice(null);
        setProofOpen(false);
        setAuditData(data);

        const parsedSlide = slideFromUrl ? Number(slideFromUrl) : NaN;
        const hasRequestedSlide =
          Number.isFinite(parsedSlide) &&
          data.slides.some((s) => s.slide_index === parsedSlide);

        if (hasRequestedSlide) {
          setActiveSlideIndex(parsedSlide);
        } else {
          const firstWithClaims =
            data.slides.find((s) => s.claims_count > 0) ?? data.slides[0];
          setActiveSlideIndex(firstWithClaims ? firstWithClaims.slide_index : 1);
        }
      })
      .catch((err) => {
        if (!controller.signal.aborted) {
          setStreaming(false);
          setWakingNotice(null);
          setErrorMsg(err instanceof Error ? err.message : "Failed to load audit report");
          setAuditData(null);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });

    return () => controller.abort();
  }, [activeDeckId, slideFromUrl]);

  // Visible slides depend on simulation category when in Error Simulation mode
  const visibleSlides = useMemo<SlideMetadataItem[]>(() => {
    if (!auditData) return [];
    if (mode === "simulation" && simCategory !== "all") {
      return auditData.slides.filter((s) => s.perturbation_category === simCategory);
    }
    return auditData.slides;
  }, [auditData, mode, simCategory]);

  // Keep activeSlideIndex valid inside visibleSlides cleanly via derived effective index
  const effectiveSlideIndex = useMemo(() => {
    if (visibleSlides.length === 0) return 1;
    if (visibleSlides.some((s) => s.slide_index === activeSlideIndex)) {
      return activeSlideIndex;
    }
    const firstNonEmpty =
      visibleSlides.find((s) => s.claims_count > 0) ?? visibleSlides[0];
    return firstNonEmpty.slide_index;
  }, [visibleSlides, activeSlideIndex]);

  useEffect(() => {
    const btn = railItemRefs.current[effectiveSlideIndex];
    if (btn) {
      btn.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  }, [effectiveSlideIndex]);

  const activeSlideMeta = useMemo(() => {
    return visibleSlides.find((s) => s.slide_index === effectiveSlideIndex) ?? null;
  }, [visibleSlides, effectiveSlideIndex]);

  // Claims scoped to simulation category (for accurate filter chip counts across the deck/category)
  const scopedVerdicts = useMemo<AuditedClaimItem[]>(() => {
    if (!auditData) return [];
    if (mode === "simulation" && simCategory !== "all") {
      return auditData.verdicts.filter((v) => v.perturbation_category === simCategory);
    }
    return auditData.verdicts;
  }, [auditData, mode, simCategory]);

  const filterCounts = useMemo(() => {
    return {
      all: scopedVerdicts.length,
      discrepancies: scopedVerdicts.filter((v) => matchesClaimFilter(v, "discrepancies")).length,
      verified: scopedVerdicts.filter((v) => matchesClaimFilter(v, "verified")).length,
      non_gaap: scopedVerdicts.filter((v) => matchesClaimFilter(v, "non_gaap")).length,
    };
  }, [scopedVerdicts]);

  const allClaimsBySlide = useMemo(() => {
    const map = new Map<number, AuditedClaimItem[]>();
    for (const v of scopedVerdicts) {
      const arr = map.get(v.display_slide_index) ?? [];
      arr.push(v);
      map.set(v.display_slide_index, arr);
    }
    return map;
  }, [scopedVerdicts]);

  const slideAllClaims = useMemo(() => {
    return allClaimsBySlide.get(effectiveSlideIndex) ?? [];
  }, [allClaimsBySlide, effectiveSlideIndex]);

  const slideFilteredClaims = useMemo(() => {
    return slideAllClaims.filter((c) => matchesClaimFilter(c, claimFilter));
  }, [slideAllClaims, claimFilter]);

  const selectedClaim = useMemo<AuditedClaimItem | null>(() => {
    if (slideFilteredClaims.length === 0) return null;
    if (selectedClaimId) {
      const found = slideFilteredClaims.find((c) => c.claim_id === selectedClaimId);
      if (found) return found;
    }
    const firstDiscrepancy = slideFilteredClaims.find(
      (c) => getVerdictMeta(c.verdict).bucket === "discrepancy",
    );
    return firstDiscrepancy ?? slideFilteredClaims[0];
  }, [slideFilteredClaims, selectedClaimId]);

  const overlayGroups = useMemo(() => {
    const groups = new Map<
      string,
      {
        key: string;
        bbox: [number, number, number, number];
        items: Array<{ claim: AuditedClaimItem; pinNum: number }>;
      }
    >();
    slideFilteredClaims.forEach((claim, idx) => {
      if (!claim.bbox_xyxy || claim.bbox_xyxy.length < 4) return;
      const [x1, y1, x2, y2] = claim.bbox_xyxy;
      const key = `${x1.toFixed(3)},${y1.toFixed(3)},${x2.toFixed(3)},${y2.toFixed(3)}`;
      const existing = groups.get(key);
      if (existing) {
        existing.items.push({ claim, pinNum: idx + 1 });
      } else {
        groups.set(key, {
          key,
          bbox: [x1, y1, x2, y2],
          items: [{ claim, pinNum: idx + 1 }],
        });
      }
    });
    return Array.from(groups.values());
  }, [slideFilteredClaims]);

  const activeSlidePos = visibleSlides.findIndex(
    (s) => s.slide_index === effectiveSlideIndex,
  );

  const goPrevSlide = () => {
    if (activeSlidePos > 0) {
      setActiveSlideIndex(visibleSlides[activeSlidePos - 1].slide_index);
      setSelectedClaimId(null);
      setProofOpen(false);
    }
  };

  const goNextSlide = () => {
    if (activeSlidePos >= 0 && activeSlidePos < visibleSlides.length - 1) {
      setActiveSlideIndex(visibleSlides[activeSlidePos + 1].slide_index);
      setSelectedClaimId(null);
      setProofOpen(false);
    }
  };

  const zoomOut = () => {
    const idx = ZOOM_STEPS.indexOf(zoom);
    if (idx > 0) setZoom(ZOOM_STEPS[idx - 1]);
  };

  const zoomIn = () => {
    const idx = ZOOM_STEPS.indexOf(zoom);
    if (idx >= 0 && idx < ZOOM_STEPS.length - 1) setZoom(ZOOM_STEPS[idx + 1]);
  };

  const handleRerunLiveCheck = () => {
    if (!auditData || slideAllClaims.length === 0) return;
    stopStream();

    const streamUrl = getAuditStreamUrl(activeDeckId, effectiveSlideIndex);
    setStreaming(true);
    setStreamNotice("Connecting live verification stream...");

    const streamedClaims: AuditedClaimItem[] = [];
    const es = new EventSource(streamUrl);
    eventSourceRef.current = es;

    es.addEventListener("audit_started", (ev) => {
      try {
        const parsed = JSON.parse((ev as MessageEvent).data) as {
          total_claims: number;
          trace_id: string;
        };
        setStreamNotice(`Verifying 0 of ${parsed.total_claims} figures...`);
      } catch {
        setStreamNotice("Live check started...");
      }
    });

    es.addEventListener("verdict_ready", (ev) => {
      try {
        const parsed = JSON.parse((ev as MessageEvent).data) as {
          index: number;
          total: number;
          claim_latency_ms: number;
          verdict: AuditedClaimItem;
        };
        streamedClaims.push(parsed.verdict);
        setStreamNotice(
          `Verified ${parsed.index} of ${parsed.total} (${parsed.claim_latency_ms.toFixed(0)} ms)`,
        );
        setAuditData((prev) => {
          if (!prev) return prev;
          const byId = new Map(streamedClaims.map((c) => [c.claim_id, c]));
          const nextVerdicts = prev.verdicts.map((v) =>
            v.display_slide_index === effectiveSlideIndex && byId.has(v.claim_id)
              ? (byId.get(v.claim_id) as AuditedClaimItem)
              : v,
          );
          return { ...prev, verdicts: nextVerdicts };
        });
      } catch {
        // Ignore malformed intermediate payload gracefully.
      }
    });

    es.addEventListener("audit_complete", (ev) => {
      try {
        const parsed = JSON.parse((ev as MessageEvent).data) as {
          total_claims: number;
          total_latency_ms: number;
        };
        setStreamNotice(
          `Live check complete: ${parsed.total_claims} figures in ${parsed.total_latency_ms.toFixed(0)} ms`,
        );
      } catch {
        setStreamNotice("Live check complete");
      }
      stopStream();
    });

    es.onerror = () => {
      setStreamNotice("Live check stream disconnected");
      stopStream();
    };
  };

  const handleModeSwitch = (nextMode: ReviewMode) => {
    stopStream();
    setLoading(true);
    setMode(nextMode);
    setClaimFilter("all");
    setSelectedClaimId(null);
    setProofOpen(false);
    setZoom(1.0);
  };

  return (
    <div className="flex flex-1 flex-col min-h-0 lg:overflow-hidden">
      {/* Context Sub-Bar (48px) */}
      <div className="shrink-0 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-2 sm:px-6 lg:py-0 lg:h-[48px]">
        <div className="mx-auto flex h-full max-w-[1760px] flex-wrap items-center justify-between gap-3">
          {/* Left: Mode Switch + Company / Scenario Selector */}
          <div className="flex flex-wrap items-center gap-3">
            <div
              role="group"
              aria-label="Workspace mode"
              className="inline-flex items-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5 text-[12px]"
            >
              <button
                type="button"
                onClick={() => handleModeSwitch("live")}
                className={`rounded-[4px] px-2.5 py-1 font-medium transition-colors ${
                  mode === "live"
                    ? "bg-[var(--bg-panel)] text-[var(--text-primary)] shadow-2xs"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Live Filings
              </button>
              <button
                type="button"
                onClick={() => handleModeSwitch("simulation")}
                className={`rounded-[4px] px-2.5 py-1 font-medium transition-colors ${
                  mode === "simulation"
                    ? "bg-[var(--bg-panel)] text-[var(--text-primary)] shadow-2xs"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Error Simulation
              </button>
            </div>

            <div className="hidden sm:block h-4 w-px bg-[var(--border-hairline)]" />

            {mode === "live" ? (
              <div className="flex flex-wrap items-center gap-1">
                {LIVE_COMPANIES.map((co) => {
                  const active = liveDeckId === co.deckId;
                  return (
                    <button
                      key={co.deckId}
                      type="button"
                      onClick={() => {
                        stopStream();
                        setLoading(true);
                        setLiveDeckId(co.deckId);
                        setSelectedClaimId(null);
                      }}
                      className={`rounded-md px-2.5 py-1 text-[12px] font-medium transition-colors ${
                        active
                          ? "bg-[var(--text-primary)] text-[var(--bg-panel)]"
                          : "text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {co.label}
                    </button>
                  );
                })}
                {activeSessionId && (
                  <div className="ml-1 inline-flex items-center gap-1.5 rounded-md border border-[var(--status-context-border)] bg-[var(--status-context-bg)] px-2 py-0.5 text-[11px] font-medium text-[var(--status-context-ink)]">
                    <span>
                      {auditData?.ticker ?? "Live"} · Temporary Session
                    </span>
                    <button
                      type="button"
                      onClick={handleDownloadSessionJson}
                      title="Download audit JSON"
                      className="inline-flex items-center gap-0.5 rounded px-1 py-0.5 text-[var(--text-primary)] hover:bg-[var(--bg-panel)]/70"
                    >
                      <Download className="h-3 w-3" />
                      <span className="hidden xl:inline">Download JSON</span>
                    </button>
                    <button
                      type="button"
                      disabled={clearingSession}
                      onClick={() => void handleClearSession()}
                      title="Delete temporary session and return to NVIDIA"
                      className="inline-flex items-center gap-0.5 rounded px-1 py-0.5 text-[var(--status-discrepancy-ink)] hover:bg-[var(--bg-panel)]/70 disabled:opacity-50"
                    >
                      <Trash2 className="h-3 w-3" />
                      <span className="hidden xl:inline">Clear</span>
                    </button>
                  </div>
                )}
                <button
                  type="button"
                  disabled={!liveUploadEnabled}
                  title={
                    liveUploadEnabled
                      ? "Upload a PDF deck and verify against any US public company"
                      : "Live uploads disabled on this deployment"
                  }
                  onClick={() => setCompareOpen(true)}
                  className="ml-1 inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2.5 py-1 text-[12px] font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
                >
                  <Plus className="h-3.5 w-3.5" strokeWidth={1.75} />
                  <span>Compare Company</span>
                </button>
              </div>
            ) : (
              <div className="flex flex-wrap items-center gap-1">
                {SIM_CATEGORIES.map((cat) => {
                  const active = simCategory === cat.id;
                  return (
                    <button
                      key={cat.id}
                      type="button"
                      onClick={() => {
                        setSimCategory(cat.id);
                        setSelectedClaimId(null);
                      }}
                      className={`rounded-md px-2.5 py-1 text-[12px] font-medium transition-colors ${
                        active
                          ? "bg-[var(--text-primary)] text-[var(--bg-panel)]"
                          : "text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {cat.label}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Right: Filter Chips + Live SSE Re-run */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1">
              {(
                [
                  ["all", "All", filterCounts.all],
                  ["discrepancies", "Discrepancies", filterCounts.discrepancies],
                  ["verified", "Verified", filterCounts.verified],
                  ["non_gaap", "Non-GAAP", filterCounts.non_gaap],
                ] as const
              ).map(([fid, label, count]) => {
                const active = claimFilter === fid;
                return (
                  <button
                    key={fid}
                    type="button"
                    onClick={() => {
                      setClaimFilter(fid);
                      setSelectedClaimId(null);
                    }}
                    className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[12px] font-medium transition-colors ${
                      active
                        ? "border-[var(--text-primary)] bg-[var(--text-primary)] text-[var(--bg-panel)]"
                        : "border-[var(--border-hairline)] bg-[var(--bg-panel)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    <span>{label}</span>
                    <span className="font-mono text-[11px] tabular-nums opacity-75">
                      {count}
                    </span>
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              disabled={streaming || slideAllClaims.length === 0 || Boolean(activeSessionId)}
              onClick={handleRerunLiveCheck}
              className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-2.5 py-1 text-[12px] font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-45"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${streaming ? "animate-spin" : ""}`}
                strokeWidth={1.75}
              />
              <span>{streaming ? "Checking..." : "Re-run Live Check"}</span>
            </button>
          </div>
        </div>
      </div>

      {/* Main 3-Zone Workspace */}
      {loading && !auditData ? (
        <div className="flex flex-1 items-center justify-center p-12">
          <div className="inline-flex items-center gap-2.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 py-3 text-[13px] text-[var(--text-secondary)]">
            <RefreshCw className="h-3.5 w-3.5 animate-spin text-[var(--status-context-ink)]" />
            <span>{wakingNotice ?? "Loading presentation review workspace..."}</span>
          </div>
        </div>
      ) : errorMsg ? (
        <div className="flex flex-1 flex-col items-center justify-center gap-2 p-12 text-center">
          <p className="text-[14px] font-medium text-[var(--text-primary)]">
            Unable to connect to the Reconcile verification API
          </p>
          <p className="text-[13px] text-[var(--text-secondary)]">{errorMsg}</p>
        </div>
      ) : (
        <div className="mx-auto flex w-full max-w-[1760px] flex-1 min-h-0 flex-col lg:flex-row lg:overflow-hidden">
          {/* Zone 1: Slide Filmstrip Rail (80px) */}
          <aside
            aria-label="Slide filmstrip"
            className="flex w-full shrink-0 gap-2 overflow-x-auto border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2.5 lg:w-[80px] lg:flex-col lg:overflow-x-hidden lg:overflow-y-auto lg:border-b-0 lg:border-r"
          >
            {visibleSlides.map((slide, idx) => {
              const sClaims = allClaimsBySlide.get(slide.slide_index) ?? [];
              const bucket = getSlideStatusBucket(sClaims);
              const isSelected = slide.slide_index === effectiveSlideIndex;
              const dotColor =
                bucket === "discrepancy"
                  ? "var(--status-discrepancy-ink)"
                  : bucket === "verified"
                    ? "var(--status-verified-ink)"
                    : bucket === "context"
                      ? "var(--status-context-ink)"
                      : null;

              return (
                <button
                  key={`${slide.slide_index}-${slide.label ?? idx}`}
                  ref={(el) => {
                    railItemRefs.current[slide.slide_index] = el;
                  }}
                  type="button"
                  onClick={() => {
                    stopStream();
                    setStreamNotice(null);
                    setActiveSlideIndex(slide.slide_index);
                    setSelectedClaimId(null);
                    setProofOpen(false);
                  }}
                  className={`group relative shrink-0 w-[86px] lg:w-full rounded-[4px] border p-0.5 text-left transition-all ${
                    isSelected
                      ? "border-[var(--text-primary)] ring-1 ring-[var(--text-primary)]"
                      : "border-[var(--border-hairline)] opacity-80 hover:opacity-100"
                  }`}
                >
                  <div className="relative aspect-[16/9] w-full overflow-hidden rounded-[2px] bg-[var(--bg-stage)]">
                    <img
                      src={resolveApiAssetUrl(slide.image_url)}
                      alt={`Slide ${slide.slide_index}`}
                      loading="lazy"
                      className="h-full w-full object-cover"
                    />
                    {dotColor && (
                      <span
                        aria-hidden="true"
                        className="absolute right-1 top-1 h-2 w-2 rounded-full ring-1 ring-[var(--bg-panel)]"
                        style={{ backgroundColor: dotColor }}
                      />
                    )}
                  </div>
                  <div className="mt-1 flex items-center justify-between px-0.5 text-[10px] font-mono tabular-nums text-[var(--text-secondary)]">
                    <span>{String(slide.slide_index).padStart(2, "0")}</span>
                    {sClaims.length > 0 && <span>{sClaims.length}</span>}
                  </div>
                </button>
              );
            })}
          </aside>

          {/* Zone 2: Matte Document Stage */}
          <main className="flex min-w-0 flex-1 flex-col bg-[var(--bg-stage)] lg:overflow-hidden">
            {/* Top Stage Bar */}
            <div className="flex h-[40px] shrink-0 items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4">
              <div className="flex items-center gap-2.5 text-[12px]">
                <span className="font-medium text-[var(--text-primary)]">
                  Slide {activeSlidePos >= 0 ? activeSlidePos + 1 : 1} of{" "}
                  {visibleSlides.length || 1}
                </span>
                {mode === "simulation" && (
                  <span
                    className="inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium"
                    style={{
                      color: "var(--status-context-ink)",
                      backgroundColor: "var(--status-context-bg)",
                      borderColor: "var(--status-context-border)",
                    }}
                  >
                    Simulated Error Test
                  </span>
                )}
                {activeSlideMeta?.label && (
                  <span className="hidden md:inline font-mono text-[11px] text-[var(--text-secondary)]">
                    {activeSlideMeta.label}
                  </span>
                )}
                {streamNotice && (
                  <span className="hidden xl:inline text-[11px] text-[var(--status-verified-ink)]">
                    · {streamNotice}
                  </span>
                )}
              </div>

              <div className="flex items-center gap-3">
                {/* Zoom Controls */}
                <div className="inline-flex items-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[12px]">
                  <button
                    type="button"
                    aria-label="Zoom out"
                    onClick={zoomOut}
                    disabled={zoom <= ZOOM_STEPS[0]}
                    className="px-1.5 py-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)] disabled:opacity-35"
                  >
                    <Minus className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setZoom(1.0)}
                    title="Reset to Fit"
                    className="border-x border-[var(--border-hairline)] px-2 py-0.5 font-mono text-[11px] tabular-nums text-[var(--text-primary)]"
                  >
                    {zoom === 1 ? "Fit" : `${Math.round(zoom * 100)}%`}
                  </button>
                  <button
                    type="button"
                    aria-label="Zoom in"
                    onClick={zoomIn}
                    disabled={zoom >= ZOOM_STEPS[ZOOM_STEPS.length - 1]}
                    className="px-1.5 py-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)] disabled:opacity-35"
                  >
                    <Plus className="h-3.5 w-3.5" />
                  </button>
                </div>

                {/* Highlights Switch */}
                <label className="inline-flex cursor-pointer items-center gap-2 text-[12px] font-medium text-[var(--text-secondary)] select-none">
                  <span>Highlights</span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={showHighlights}
                    aria-label="Toggle figure highlights"
                    onClick={() => setShowHighlights((prev) => !prev)}
                    className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors ${
                      showHighlights
                        ? "border-[var(--text-primary)] bg-[var(--text-primary)]"
                        : "border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                    }`}
                  >
                    <span
                      className={`inline-block h-3.5 w-3.5 rounded-full transition-transform ${
                        showHighlights
                          ? "translate-x-[18px] bg-[var(--bg-panel)]"
                          : "translate-x-[2px] bg-[var(--text-secondary)]"
                      }`}
                    />
                  </button>
                </label>
              </div>
            </div>

            {/* Centered Matte Slide Viewport */}
            <div className="flex flex-1 items-center justify-center overflow-auto p-4 sm:p-6">
              {activeSlideMeta ? (
                <div
                  className="relative inline-block rounded-[4px] border border-[var(--border-hairline)] bg-[var(--bg-panel)] shadow-sm"
                >
                  <img
                    src={resolveApiAssetUrl(activeSlideMeta.image_url)}
                    alt={`Slide ${effectiveSlideIndex}`}
                    style={
                      zoom === 1
                        ? {
                            maxHeight: "calc(100vh - 220px)",
                            width: "auto",
                            maxWidth: "100%",
                          }
                        : {
                            width: `${Math.round(zoom * 880)}px`,
                            height: "auto",
                            maxWidth: "none",
                          }
                    }
                    className="block rounded-[4px] select-none"
                  />

                  {showHighlights && (
                    <div className="pointer-events-none absolute inset-0">
                      {overlayGroups.map((group) => {
                        const [x1, y1, x2, y2] = group.bbox;
                        const selectedInGroup = group.items.find(
                          (it) => it.claim.claim_id === selectedClaim?.claim_id,
                        );
                        const isGroupSelected = Boolean(selectedInGroup);

                        const priorityRank = (c: AuditedClaimItem): number => {
                          const b = getVerdictMeta(c.verdict).bucket;
                          return b === "discrepancy" ? 0 : b === "context" ? 1 : 2;
                        };
                        const primaryItem =
                          selectedInGroup ??
                          [...group.items].sort(
                            (a, b) => priorityRank(a.claim) - priorityRank(b.claim),
                          )[0];
                        const boxMeta = getVerdictMeta(primaryItem.claim.verdict);
                        const isTightBox = y2 - y1 < 0.08;
                        const pinPositionClass =
                          y1 > 0.05
                            ? isTightBox
                              ? "-top-1 left-0 -translate-y-full"
                              : "-top-1 -left-0.5 -translate-y-full"
                            : isTightBox
                              ? "-bottom-1 left-0 translate-y-full"
                              : "top-0.5 left-0.5";

                        const handleBoxClick = () => {
                          if (group.items.length === 1 || !selectedInGroup) {
                            setSelectedClaimId(primaryItem.claim.claim_id);
                          } else {
                            const curIdx = group.items.findIndex(
                              (it) => it.claim.claim_id === selectedInGroup.claim.claim_id,
                            );
                            const nextItem = group.items[(curIdx + 1) % group.items.length];
                            setSelectedClaimId(nextItem.claim.claim_id);
                          }
                          setProofOpen(false);
                        };

                        return (
                          <div
                            key={group.key}
                            style={{
                              left: `${x1 * 100}%`,
                              top: `${y1 * 100}%`,
                              width: `${Math.max(0.015, x2 - x1) * 100}%`,
                              height: `${Math.max(0.02, y2 - y1) * 100}%`,
                              borderColor: boxMeta.cssColorVar,
                              backgroundColor: isGroupSelected
                                ? boxMeta.cssOverlayActiveBgVar
                                : boxMeta.cssOverlayBgVar,
                            }}
                            className={`pointer-events-auto absolute rounded-[3px] border-[1.5px] transition-colors ${
                              isGroupSelected ? "z-20 ring-1 ring-inset" : "z-10"
                            }`}
                          >
                            <button
                              type="button"
                              aria-label={
                                group.items.length === 1
                                  ? `Figure ${primaryItem.pinNum}: ${primaryItem.claim.metric_name}`
                                  : `Container with ${group.items.length} reported figures`
                              }
                              onClick={handleBoxClick}
                              className="absolute inset-0 cursor-pointer focus:outline-none"
                            />
                            <div
                              className={`pointer-events-auto absolute z-10 flex flex-wrap items-center gap-0.5 ${pinPositionClass}`}
                            >
                              {group.items.map(({ claim: itemClaim, pinNum }) => {
                                const itemMeta = getVerdictMeta(itemClaim.verdict);
                                const isItemSelected = selectedClaim?.claim_id === itemClaim.claim_id;
                                return (
                                  <button
                                    key={itemClaim.claim_id}
                                    type="button"
                                    aria-label={`Select figure ${pinNum}: ${itemClaim.metric_name}`}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      setSelectedClaimId(itemClaim.claim_id);
                                      setProofOpen(false);
                                    }}
                                    style={{
                                      backgroundColor:
                                        isItemSelected || group.items.length === 1
                                          ? itemMeta.cssColorVar
                                          : "var(--bg-panel)",
                                      color:
                                        isItemSelected || group.items.length === 1
                                          ? "var(--bg-panel)"
                                          : itemMeta.cssColorVar,
                                      borderColor: itemMeta.cssColorVar,
                                    }}
                                    className="flex h-5 min-w-5 cursor-pointer items-center justify-center rounded-full border px-1 font-mono text-[10px] font-semibold tabular-nums shadow-xs transition-transform hover:scale-105"
                                  >
                                    {pinNum}
                                  </button>
                                );
                              })}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              ) : (
                <div className="text-[13px] text-[var(--text-secondary)]">
                  No slides match the selected filter.
                </div>
              )}
            </div>

            {/* Compact Bottom Stage Bar */}
            <div className="flex h-[40px] shrink-0 items-center justify-between border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={goPrevSlide}
                  disabled={activeSlidePos <= 0}
                  className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] px-2.5 py-1 text-[12px] font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                  <span>Previous</span>
                </button>
                <button
                  type="button"
                  onClick={goNextSlide}
                  disabled={activeSlidePos < 0 || activeSlidePos >= visibleSlides.length - 1}
                  className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] px-2.5 py-1 text-[12px] font-medium text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-subtle)] disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <span>Next</span>
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>

              <div className="hidden sm:flex items-center gap-4 text-[11px] text-[var(--text-secondary)]">
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: "var(--status-discrepancy-ink)" }}
                  />
                  Discrepancy
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: "var(--status-verified-ink)" }}
                  />
                  Verified
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: "var(--status-context-ink)" }}
                  />
                  Non-GAAP
                </span>
              </div>
            </div>
          </main>

          {/* Zone 3: Verification Inspector (440px-460px) */}
          <aside
            aria-label="Verification inspector"
            className="w-full shrink-0 overflow-x-hidden border-t border-[var(--border-hairline)] bg-[var(--bg-panel)] lg:w-[440px] xl:w-[460px] lg:overflow-y-auto lg:border-l lg:border-t-0"
          >
            {/* Section 1: Reported Figures Table */}
            <div className="border-b border-[var(--border-hairline)] p-4">
              <div className="mb-2.5 flex items-center justify-between">
                <h2 className="text-[12px] font-semibold uppercase tracking-[0.04em] text-[var(--text-secondary)]">
                  Reported Figures on Slide {effectiveSlideIndex}
                </h2>
                <span className="font-mono text-[11px] tabular-nums text-[var(--text-secondary)]">
                  {slideFilteredClaims.length} shown
                </span>
              </div>

              {slideFilteredClaims.length === 0 ? (
                <div className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-4 text-[12px] text-[var(--text-secondary)]">
                  {slideAllClaims.length === 0
                    ? "No auditable filing figures on this slide."
                    : "No figures on this slide match the active status filter."}
                </div>
              ) : (
                <div className="divide-y divide-[var(--border-hairline)] rounded-md border border-[var(--border-hairline)]">
                  {slideFilteredClaims.map((claim, idx) => {
                    const meta = getVerdictMeta(claim.verdict);
                    const isSelected = selectedClaim?.claim_id === claim.claim_id;
                    return (
                      <button
                        key={claim.claim_id}
                        type="button"
                        onClick={() => {
                          setSelectedClaimId(claim.claim_id);
                          setProofOpen(false);
                        }}
                        className={`flex w-full items-center justify-between gap-2.5 px-3 py-2 text-left transition-colors ${
                          isSelected
                            ? "bg-[var(--bg-subtle)]"
                            : "bg-[var(--bg-panel)] hover:bg-[var(--bg-subtle)]"
                        }`}
                      >
                        <div className="flex min-w-0 items-center gap-2.5">
                          <span
                            style={{
                              backgroundColor: isSelected
                                ? meta.cssColorVar
                                : "var(--bg-subtle)",
                              color: isSelected
                                ? "var(--bg-panel)"
                                : "var(--text-secondary)",
                              borderColor: meta.cssBorderVar,
                            }}
                            className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full border font-mono text-[10px] font-semibold tabular-nums"
                          >
                            {idx + 1}
                          </span>
                          <div className="min-w-0">
                            <div className="truncate text-[13px] font-medium text-[var(--text-primary)]">
                              {claim.metric_name}
                            </div>
                            {claim.period_label && (
                              <div className="truncate text-[11px] text-[var(--text-secondary)]">
                                {claim.period_label}
                              </div>
                            )}
                          </div>
                        </div>

                        <div className="flex shrink-0 items-center gap-2.5">
                          <span className="font-mono text-[13px] font-medium tabular-nums text-[var(--text-primary)]">
                            {formatSlideValue(claim)}
                          </span>
                          <span
                            className="inline-flex items-center gap-1 text-[11px] font-medium"
                            style={{ color: meta.cssColorVar }}
                          >
                            <span
                              className="h-1.5 w-1.5 rounded-full"
                              style={{ backgroundColor: meta.cssColorVar }}
                            />
                            <span className="hidden sm:inline">{meta.shortLabel}</span>
                          </span>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Section 2: Selected Figure Detail */}
            {selectedClaim && (
              <div className="min-w-0 p-4">
                {(() => {
                  const meta = getVerdictMeta(selectedClaim.verdict);
                  return (
                    <>
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span
                          style={{
                            color: meta.cssColorVar,
                            backgroundColor: meta.cssBgVar,
                            borderColor: meta.cssBorderVar,
                          }}
                          className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[12px] font-medium"
                        >
                          {meta.bucket === "discrepancy" ? (
                            <AlertTriangle className="h-3.5 w-3.5" />
                          ) : meta.bucket === "verified" ? (
                            <CheckCircle2 className="h-3.5 w-3.5" />
                          ) : (
                            <Info className="h-3.5 w-3.5" />
                          )}
                          <span>{meta.badgeLabel}</span>
                        </span>

                        {selectedClaim.severity === "HIGH" && (
                          <span
                            style={{ color: "var(--status-discrepancy-ink)" }}
                            className="text-[11px] font-semibold uppercase tracking-[0.04em]"
                          >
                            High Priority
                          </span>
                        )}
                      </div>

                      <h3 className="mt-3 min-w-0 break-words [overflow-wrap:anywhere] text-[15px] font-semibold tracking-[-0.01em] text-[var(--text-primary)]">
                        {selectedClaim.metric_name}
                        {selectedClaim.period_label ? ` · ${selectedClaim.period_label}` : ""}
                      </h3>

                      <p className="mt-1.5 min-w-0 break-words [overflow-wrap:anywhere] text-[13px] leading-[1.55] text-[var(--text-secondary)]">
                        {formatStakeholderSummary(selectedClaim)}
                      </p>

                      {selectedClaim.warnings.length > 0 && (
                        <div className="mt-2.5 flex flex-wrap gap-1.5">
                          {selectedClaim.warnings.map((w) => (
                            <span
                              key={w}
                              style={{
                                color: "var(--status-discrepancy-ink)",
                                backgroundColor: "var(--status-discrepancy-bg)",
                                borderColor: "var(--status-discrepancy-border)",
                              }}
                              className="inline-flex items-center rounded border px-2 py-0.5 text-[11px] font-medium"
                            >
                              {formatWarningLabel(w)}
                            </span>
                          ))}
                        </div>
                      )}

                      {/* Side-by-Side Comparison */}
                      <div className="mt-4 grid grid-cols-2 divide-x divide-[var(--border-hairline)] rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)]">
                        <div className="min-w-0 p-3">
                          <div className="text-[11px] font-medium text-[var(--text-secondary)]">
                            Slide Figure
                          </div>
                          <div className="mt-1 break-words [overflow-wrap:anywhere] font-mono text-[18px] font-semibold tabular-nums text-[var(--text-primary)]">
                            {formatSlideValue(selectedClaim)}
                          </div>
                          <div className="mt-0.5 break-words [overflow-wrap:anywhere] text-[11px] text-[var(--text-secondary)]">
                            {selectedClaim.raw_text}
                          </div>
                        </div>

                        <div className="min-w-0 p-3">
                          <div className="text-[11px] font-medium text-[var(--text-secondary)]">
                            SEC Filing
                          </div>
                          <div className="mt-1 break-words [overflow-wrap:anywhere] font-mono text-[18px] font-semibold tabular-nums text-[var(--text-primary)]">
                            {formatSecFilingValue(selectedClaim)}
                          </div>
                          <div className="mt-0.5 break-words [overflow-wrap:anywhere] text-[11px] text-[var(--text-secondary)]">
                            {selectedClaim.xbrl_accession_no
                              ? `Filing ${selectedClaim.xbrl_accession_no}`
                              : meta.verificationMethod}
                          </div>
                        </div>
                      </div>

                      {/* Variance Strip */}
                      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--border-hairline)] px-3 py-2 text-[12px]">
                        <span className="shrink-0 text-[var(--text-secondary)]">Variance / Basis</span>
                        <span
                          className="min-w-0 break-words [overflow-wrap:anywhere] text-right font-mono font-medium tabular-nums"
                          style={{ color: meta.cssColorVar }}
                        >
                          {formatVarianceSummary(selectedClaim)}
                        </span>
                      </div>

                      {/* Source Evidence */}
                      <div className="mt-4 min-w-0">
                        <h4 className="mb-2 text-[12px] font-semibold uppercase tracking-[0.04em] text-[var(--text-secondary)]">
                          Source Evidence
                        </h4>
                        <div className="space-y-1.5">
                          {selectedClaim.citations.map((cit, cidx) => (
                            <div
                              key={`${cit.source_type}-${cidx}`}
                              className="flex min-w-0 items-start gap-2.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-3 py-2"
                            >
                              <div className="mt-0.5 shrink-0">
                                <CitationIcon sourceType={cit.source_type} />
                              </div>
                              <div className="min-w-0 flex-1">
                                <div className="break-words [overflow-wrap:anywhere] text-[12px] font-medium text-[var(--text-primary)]">
                                  {humanizeCitationSource(cit)}
                                </div>
                                <div className="mt-0.5 break-words [overflow-wrap:anywhere] text-[11px] leading-[1.45] text-[var(--text-secondary)]">
                                  {humanizeCitationSnippet(cit, selectedClaim)}
                                </div>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Collapsible Technical Proof Drawer (stacked naturally mt-5) */}
                      <div className="mt-5 rounded-md border border-[var(--border-hairline)]">
                        <button
                          type="button"
                          onClick={() => setProofOpen((prev) => !prev)}
                          aria-expanded={proofOpen}
                          className="flex w-full items-center justify-between px-3 py-2 text-left text-[12px] font-medium text-[var(--text-secondary)] transition-colors hover:text-[var(--text-primary)]"
                        >
                          <span>Inspect calculation proof &amp; XBRL concept</span>
                          <ChevronDown
                            className={`h-4 w-4 shrink-0 transition-transform ${
                              proofOpen ? "rotate-180" : ""
                            }`}
                          />
                        </button>

                        {proofOpen && (
                          <div className="space-y-2.5 border-t border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3 font-mono text-[11px] text-[var(--text-secondary)]">
                            {selectedClaim.xbrl_concept && (
                              <div className="flex items-start justify-between gap-2">
                                <span className="shrink-0">XBRL Concept</span>
                                <span className="min-w-0 break-all text-right text-[var(--text-primary)]">
                                  {selectedClaim.xbrl_concept}
                                </span>
                              </div>
                            )}
                            {selectedClaim.xbrl_accession_no && (
                              <div className="flex items-start justify-between gap-2">
                                <span className="shrink-0">Accession No.</span>
                                <span className="min-w-0 break-all text-right text-[var(--text-primary)]">
                                  {selectedClaim.xbrl_accession_no}
                                </span>
                              </div>
                            )}
                            <div className="flex items-center justify-between gap-2">
                              <span>Verification Hops</span>
                              <span className="tabular-nums text-[var(--text-primary)]">
                                {selectedClaim.hops_used}
                              </span>
                            </div>
                            <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2">
                              <div className="text-[10px] uppercase tracking-[0.04em] text-[var(--text-secondary)]">
                                Engine Rationale
                              </div>
                              <div className="mt-1 break-words [overflow-wrap:anywhere] font-sans text-[11px] leading-[1.45] text-[var(--text-primary)]">
                                {selectedClaim.rationale}
                              </div>
                            </div>
                            {selectedClaim.python_proof && (
                              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] p-2">
                                <div className="text-[10px] uppercase tracking-[0.04em] text-[var(--text-secondary)]">
                                  AST Math Sandbox Proof (
                                  {selectedClaim.python_proof.passed ? "passed" : "failed"})
                                </div>
                                <div className="mt-1 break-words [overflow-wrap:anywhere] text-[var(--text-primary)]">
                                  expr: {selectedClaim.python_proof.expression}
                                </div>
                                <div className="mt-0.5 break-all">
                                  inputs: {JSON.stringify(selectedClaim.python_proof.inputs)}
                                </div>
                                {selectedClaim.python_proof.residual !== null && (
                                  <div className="mt-0.5">
                                    residual: {selectedClaim.python_proof.residual.toExponential(3)}
                                  </div>
                                )}
                              </div>
                            )}
                            {selectedClaim.bbox_xyxy && (
                              <div className="flex items-start justify-between gap-2">
                                <span className="shrink-0">bbox_xyxy</span>
                                <span className="min-w-0 break-all text-right text-[var(--text-primary)]">
                                  [{selectedClaim.bbox_xyxy.map((n) => n.toFixed(3)).join(", ")}]
                                </span>
                              </div>
                            )}
                            <div>
                              <div className="mb-1 text-[10px] uppercase tracking-[0.04em]">
                                Trace Events
                              </div>
                              <div className="flex flex-wrap gap-1">
                                {selectedClaim.trace_events.map((ev, tidx) => (
                                  <span
                                    key={`${ev}-${tidx}`}
                                    className="rounded border border-[var(--border-hairline)] bg-[var(--bg-panel)] px-1.5 py-0.5 text-[10px] text-[var(--text-primary)]"
                                  >
                                    {ev}
                                  </span>
                                ))}
                              </div>
                            </div>
                          </div>
                        )}
                      </div>
                    </>
                  );
                })()}
              </div>
            )}
          </aside>
        </div>
      )}

      <UploadCompareModal
        open={compareOpen}
        onClose={() => setCompareOpen(false)}
        onAuditComplete={handleLiveAuditComplete}
      />
    </div>
  );
}
