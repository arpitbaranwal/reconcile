import type { AuditedClaimItem, EvidenceCitation, VerdictClass } from "@/lib/types";

export type StatusBucket = "discrepancy" | "verified" | "context";

export const DISCREPANCY_VERDICTS = new Set<VerdictClass>([
  "ARITHMETIC_ERROR",
  "UNRECONCILED_NON_GAAP",
  "VISUAL_DISTORTION",
  "RESTATED_HISTORICAL",
  "PERIOD_OR_BASIS_MISMATCH",
]);

export const VERIFIED_VERDICTS = new Set<VerdictClass>([
  "VERIFIED_MATCH",
  "MDA_VERIFIED",
]);

export interface VerdictDisplayMeta {
  bucket: StatusBucket;
  shortLabel: string;
  badgeLabel: string;
  verificationMethod: string;
  cssColorVar: string;
  cssBgVar: string;
  cssBorderVar: string;
  cssOverlayBgVar: string;
  cssOverlayActiveBgVar: string;
}

const META_MAP: Record<VerdictClass, VerdictDisplayMeta> = {
  ARITHMETIC_ERROR: {
    bucket: "discrepancy",
    shortLabel: "Discrepancy",
    badgeLabel: "Discrepancy · Arithmetic Mismatch",
    verificationMethod: "Deterministic XBRL Check",
    cssColorVar: "var(--status-discrepancy-ink)",
    cssBgVar: "var(--status-discrepancy-bg)",
    cssBorderVar: "var(--status-discrepancy-border)",
    cssOverlayBgVar: "var(--overlay-discrepancy-bg)",
    cssOverlayActiveBgVar: "var(--overlay-discrepancy-bg-active)",
  },
  UNRECONCILED_NON_GAAP: {
    bucket: "discrepancy",
    shortLabel: "Discrepancy",
    badgeLabel: "Discrepancy · Unreconciled Non-GAAP",
    verificationMethod: "GAAP / 8-K Disclosure Check",
    cssColorVar: "var(--status-discrepancy-ink)",
    cssBgVar: "var(--status-discrepancy-bg)",
    cssBorderVar: "var(--status-discrepancy-border)",
    cssOverlayBgVar: "var(--overlay-discrepancy-bg)",
    cssOverlayActiveBgVar: "var(--overlay-discrepancy-bg-active)",
  },
  VISUAL_DISTORTION: {
    bucket: "discrepancy",
    shortLabel: "Discrepancy",
    badgeLabel: "Discrepancy · Distorted Chart Scale",
    verificationMethod: "Chart Baseline Geometry Check",
    cssColorVar: "var(--status-discrepancy-ink)",
    cssBgVar: "var(--status-discrepancy-bg)",
    cssBorderVar: "var(--status-discrepancy-border)",
    cssOverlayBgVar: "var(--overlay-discrepancy-bg)",
    cssOverlayActiveBgVar: "var(--overlay-discrepancy-bg-active)",
  },
  RESTATED_HISTORICAL: {
    bucket: "discrepancy",
    shortLabel: "Discrepancy",
    badgeLabel: "Discrepancy · Superseded Prior Figure",
    verificationMethod: "Cross-Filing Restatement Check",
    cssColorVar: "var(--status-discrepancy-ink)",
    cssBgVar: "var(--status-discrepancy-bg)",
    cssBorderVar: "var(--status-discrepancy-border)",
    cssOverlayBgVar: "var(--overlay-discrepancy-bg)",
    cssOverlayActiveBgVar: "var(--overlay-discrepancy-bg-active)",
  },
  PERIOD_OR_BASIS_MISMATCH: {
    bucket: "discrepancy",
    shortLabel: "Discrepancy",
    badgeLabel: "Discrepancy · Reporting Period Mismatch",
    verificationMethod: "Reporting Duration Isolation",
    cssColorVar: "var(--status-discrepancy-ink)",
    cssBgVar: "var(--status-discrepancy-bg)",
    cssBorderVar: "var(--status-discrepancy-border)",
    cssOverlayBgVar: "var(--overlay-discrepancy-bg)",
    cssOverlayActiveBgVar: "var(--overlay-discrepancy-bg-active)",
  },
  VERIFIED_MATCH: {
    bucket: "verified",
    shortLabel: "Verified",
    badgeLabel: "Verified · Direct Filing Match",
    verificationMethod: "Direct SEC Filing Match",
    cssColorVar: "var(--status-verified-ink)",
    cssBgVar: "var(--status-verified-bg)",
    cssBorderVar: "var(--status-verified-border)",
    cssOverlayBgVar: "var(--overlay-verified-bg)",
    cssOverlayActiveBgVar: "var(--overlay-verified-bg-active)",
  },
  MDA_VERIFIED: {
    bucket: "verified",
    shortLabel: "Verified",
    badgeLabel: "Verified · MD&A Disclosure",
    verificationMethod: "10-Q / 10-K MD&A Verification",
    cssColorVar: "var(--status-verified-ink)",
    cssBgVar: "var(--status-verified-bg)",
    cssBorderVar: "var(--status-verified-border)",
    cssOverlayBgVar: "var(--overlay-verified-bg)",
    cssOverlayActiveBgVar: "var(--overlay-verified-bg-active)",
  },
  RECONCILED_NON_GAAP: {
    bucket: "context",
    shortLabel: "Non-GAAP",
    badgeLabel: "Non-GAAP · Reconciled",
    verificationMethod: "Verified via 8-K / Appendix Bridge",
    cssColorVar: "var(--status-context-ink)",
    cssBgVar: "var(--status-context-bg)",
    cssBorderVar: "var(--status-context-border)",
    cssOverlayBgVar: "var(--overlay-context-bg)",
    cssOverlayActiveBgVar: "var(--overlay-context-bg-active)",
  },
  BENIGN_ROUNDING: {
    bucket: "context",
    shortLabel: "Rounded",
    badgeLabel: "Verified · Display Rounding",
    verificationMethod: "Direct Filing Match (Display Rounded)",
    cssColorVar: "var(--status-context-ink)",
    cssBgVar: "var(--status-context-bg)",
    cssBorderVar: "var(--status-context-border)",
    cssOverlayBgVar: "var(--overlay-context-bg)",
    cssOverlayActiveBgVar: "var(--overlay-context-bg-active)",
  },
  FORWARD_GUIDANCE_UNVERIFIABLE: {
    bucket: "context",
    shortLabel: "Guidance",
    badgeLabel: "Outlook · Forward Guidance",
    verificationMethod: "Forward Guidance Classification",
    cssColorVar: "var(--status-context-ink)",
    cssBgVar: "var(--status-context-bg)",
    cssBorderVar: "var(--status-context-border)",
    cssOverlayBgVar: "var(--overlay-context-bg)",
    cssOverlayActiveBgVar: "var(--overlay-context-bg-active)",
  },
  OUT_OF_FILING_SCOPE: {
    bucket: "context",
    shortLabel: "Supplemental",
    badgeLabel: "Supplemental · Outside Core Scope",
    verificationMethod: "Supplemental Slide Metric",
    cssColorVar: "var(--status-context-ink)",
    cssBgVar: "var(--status-context-bg)",
    cssBorderVar: "var(--status-context-border)",
    cssOverlayBgVar: "var(--overlay-context-bg)",
    cssOverlayActiveBgVar: "var(--overlay-context-bg-active)",
  },
};

export function getVerdictMeta(verdict: VerdictClass): VerdictDisplayMeta {
  return META_MAP[verdict];
}

export function getSlideStatusBucket(claims: AuditedClaimItem[]): StatusBucket | null {
  if (claims.length === 0) return null;
  if (claims.some((c) => getVerdictMeta(c.verdict).bucket === "discrepancy")) {
    return "discrepancy";
  }
  if (claims.some((c) => getVerdictMeta(c.verdict).bucket === "verified")) {
    return "verified";
  }
  return "context";
}

function formatUsdAmount(val: number, decimals: number, suffix = ""): string {
  const sign = val < 0 ? "-" : "";
  const absStr = Math.abs(val).toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  return `${sign}$${absStr}${suffix}`;
}

function formatSignedNumber(val: number, decimals: number, suffix = ""): string {
  const sign = val < 0 ? "-" : "";
  const absStr = Math.abs(val).toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  return `${sign}${absStr}${suffix}`;
}

export function formatSlideValue(claim: AuditedClaimItem): string {
  const v = claim.claimed_value;
  if (claim.claimed_unit === "PERCENT") {
    return `${v.toFixed(1)}%`;
  }
  if (claim.claimed_unit === "USD_PER_SHARE") {
    return formatUsdAmount(v, 2);
  }
  if (claim.claimed_unit === "USD") {
    if (claim.claimed_scale === "BILLION") {
      const hasHundredths = Math.abs(v * 10 - Math.round(v * 10)) > 0.01;
      return formatUsdAmount(v, hasHundredths ? 2 : 1, "B");
    }
    if (claim.claimed_scale === "MILLION") {
      const dec = Math.abs(v) >= 100 ? 0 : 1;
      return formatUsdAmount(v, dec, "M");
    }
    if (claim.claimed_scale === "THOUSAND") {
      return formatUsdAmount(v, 0, "K");
    }
    if (claim.claimed_scale === "ONE") {
      return formatUsdAmount(v, 2);
    }
  }
  if (claim.claimed_scale === "BILLION") {
    return formatSignedNumber(v, 2, "B");
  }
  if (claim.claimed_scale === "MILLION") {
    return formatSignedNumber(v, 0, "M");
  }
  return v.toLocaleString("en-US", { maximumFractionDigits: 2 });
}

export function formatSecFilingValue(claim: AuditedClaimItem): string {
  if (claim.xbrl_value === null) {
    if (claim.verdict === "RECONCILED_NON_GAAP") return "Reconciled in 8-K";
    if (claim.verdict === "MDA_VERIFIED") return "Matched in MD&A";
    if (claim.verdict === "FORWARD_GUIDANCE_UNVERIFIABLE") return "Not Yet Filed";
    return "No Direct Line Item";
  }
  const xv = claim.xbrl_value;
  if (claim.claimed_unit === "PERCENT") {
    const pct = Math.abs(xv) <= 1.5 ? xv * 100.0 : xv;
    return `${pct.toFixed(2)}%`;
  }
  if (claim.claimed_unit === "USD_PER_SHARE") {
    return formatUsdAmount(xv, 2);
  }
  if (claim.claimed_unit === "USD") {
    if (claim.claimed_scale === "BILLION") {
      return formatUsdAmount(xv / 1e9, 2, "B");
    }
    if (claim.claimed_scale === "MILLION") {
      const inM = xv / 1e6;
      const dec = Math.abs(inM) >= 100 ? 0 : 1;
      return formatUsdAmount(inM, dec, "M");
    }
    if (claim.claimed_scale === "THOUSAND") {
      return formatUsdAmount(xv / 1e3, 0, "K");
    }
    if (claim.claimed_scale === "ONE" && Math.abs(xv) > 10000) {
      return formatUsdAmount(xv / 1e6, 0, "M");
    }
    return formatUsdAmount(xv, 2);
  }
  return xv.toLocaleString("en-US", { maximumFractionDigits: 2 });
}

export function formatVarianceSummary(claim: AuditedClaimItem): string {
  const meta = getVerdictMeta(claim.verdict);
  if (claim.xbrl_value !== null && claim.claimed_unit === "USD") {
    const scaleFactor =
      claim.claimed_scale === "BILLION"
        ? 1e9
        : claim.claimed_scale === "MILLION"
          ? 1e6
          : claim.claimed_scale === "THOUSAND"
            ? 1e3
            : 1.0;
    const claimedBase = claim.claimed_value * scaleFactor;
    const diffBase = claimedBase - claim.xbrl_value;
    const signedRelPct =
      Math.abs(claim.xbrl_value) > 0
        ? (diffBase / Math.abs(claim.xbrl_value)) * 100.0
        : 0.0;
    if (Math.abs(diffBase) < 0.5e6 && scaleFactor >= 1e6) {
      return "Exact match ($0M variance · 0.00%)";
    }
    const relSign = signedRelPct > 0 ? "+" : signedRelPct < 0 ? "-" : "";
    const absRelStr = Math.abs(signedRelPct).toFixed(2);
    if (claim.claimed_scale === "BILLION" && Math.abs(diffBase) >= 1e8) {
      const diffB = diffBase / 1e9;
      const prefix = diffB >= 0 ? "+" : "";
      return `${prefix}${formatUsdAmount(diffB, 2, "B")} (${relSign}${absRelStr}% vs SEC filing)`;
    }
    const diffM = diffBase / 1e6;
    const prefix = diffM >= 0 ? "+" : "";
    return `${prefix}${formatUsdAmount(diffM, 0, "M")} (${relSign}${absRelStr}% vs SEC filing)`;
  }
  if (claim.xbrl_value !== null && claim.claimed_unit === "PERCENT") {
    const actualPct = Math.abs(claim.xbrl_value) <= 1.5 ? claim.xbrl_value * 100.0 : claim.xbrl_value;
    const diffPts = claim.claimed_value - actualPct;
    const prefix = diffPts >= 0 ? "+" : "-";
    return `${prefix}${Math.abs(diffPts).toFixed(2)} pts vs SEC filing`;
  }
  if (claim.python_proof && claim.python_proof.residual !== null) {
    if (claim.verdict === "VISUAL_DISTORTION") {
      return `Axis scale distortion ${claim.python_proof.computed_value.toFixed(2)}x (baseline truncated)`;
    }
    return `Proof residual ${claim.python_proof.residual.toFixed(3)} · ${meta.verificationMethod}`;
  }
  return meta.verificationMethod;
}

export function formatStakeholderSummary(claim: AuditedClaimItem): string {
  const slideVal = formatSlideValue(claim);
  const filingVal = formatSecFilingValue(claim);

  let signedVarPct: string | null = null;
  if (claim.xbrl_value !== null && claim.claimed_unit === "USD" && Math.abs(claim.xbrl_value) > 0) {
    const scaleFactor =
      claim.claimed_scale === "BILLION"
        ? 1e9
        : claim.claimed_scale === "MILLION"
          ? 1e6
          : claim.claimed_scale === "THOUSAND"
            ? 1e3
            : 1.0;
    const rel = ((claim.claimed_value * scaleFactor - claim.xbrl_value) / Math.abs(claim.xbrl_value)) * 100.0;
    const prefix = rel > 0 ? "+" : "";
    signedVarPct = `${prefix}${rel.toFixed(1)}%`;
  } else if (claim.xbrl_value !== null && claim.claimed_unit === "USD_PER_SHARE" && Math.abs(claim.xbrl_value) > 0) {
    const rel = ((claim.claimed_value - claim.xbrl_value) / Math.abs(claim.xbrl_value)) * 100.0;
    const prefix = rel > 0 ? "+" : "";
    signedVarPct = `${prefix}${rel.toFixed(1)}%`;
  }

  switch (claim.verdict) {
    case "VERIFIED_MATCH":
      return claim.xbrl_value !== null
        ? `Slide reports ${slideVal}, matching ${filingVal} in the official SEC filing.`
        : `Reported ${slideVal} matches the official SEC filing directly.`;
    case "BENIGN_ROUNDING":
      return claim.xbrl_value !== null
        ? `Slide reports ${slideVal} vs. ${filingVal} in the official SEC filing (${signedVarPct ?? "within rounding"} variance, within display rounding precision).`
        : `Reported ${slideVal} falls within display rounding precision of the official SEC filing.`;
    case "MDA_VERIFIED":
      return `Verified ${slideVal} against disclosures in the official Form 10-Q / 10-K MD&A or Form 8-K earnings release.`;
    case "RECONCILED_NON_GAAP":
      return `Non-GAAP metric (${slideVal}) reconciles to the corresponding GAAP baseline in the Form 8-K earnings release or presentation appendix.`;
    case "FORWARD_GUIDANCE_UNVERIFIABLE":
      return `Forward-looking management outlook (${slideVal}); future guidance periods cannot be verified against historical SEC filings.`;
    case "OUT_OF_FILING_SCOPE":
      return `Reported as ${slideVal}; this disaggregated segment or supplemental figure has no direct standalone line item in the ingested SEC filings.`;
    case "VISUAL_DISTORTION":
      return claim.python_proof
        ? `Bar chart proportions appear visually exaggerated (${claim.python_proof.computed_value.toFixed(1)}x height ratio vs. numeric values) due to a truncated Y-axis baseline.`
        : `Chart bar heights appear visually distorted relative to the underlying reported values.`;
    case "UNRECONCILED_NON_GAAP":
      if (claim.warnings.includes("MISSING_INLINE_NON_GAAP_LABEL")) {
        return claim.xbrl_value !== null
          ? `Presents ${slideVal} without an explicit Non-GAAP label (official SEC GAAP filing reports ${filingVal}), and no reconciling disclosure was found.`
          : `Presents ${slideVal} without an explicit Non-GAAP label or verifiable reconciliation schedule.`;
      }
      return claim.xbrl_value !== null
        ? `Non-GAAP figure (${slideVal}) differs from the GAAP filing (${filingVal}) without a verifiable reconciliation bridge in the Form 8-K or appendix.`
        : `Non-GAAP figure (${slideVal}) lacks a verifiable quantitative reconciliation in the Form 8-K or appendix.`;
    case "PERIOD_OR_BASIS_MISMATCH":
      return `Slide presents ${slideVal} under a current quarterly label, whereas the SEC filing figure reflects a different reporting period or YTD basis.`;
    case "RESTATED_HISTORICAL":
      return claim.xbrl_value !== null
        ? `Slide cites a historical figure (${slideVal}) that has been superseded by ${filingVal} in a subsequent SEC filing.`
        : `Slide cites a historical figure (${slideVal}) that was revised in a later SEC filing.`;
    case "ARITHMETIC_ERROR":
      return claim.xbrl_value !== null
        ? `Slide reports ${slideVal} vs. ${filingVal} in the official SEC filing (${signedVarPct ?? "material"} variance), exceeding rounding tolerance without a disclosed Non-GAAP adjustment.`
        : `Slide reports ${slideVal}, which diverges materially from the official SEC filing.`;
  }
}

export function formatWarningLabel(code: string): string {
  switch (code) {
    case "MISSING_INLINE_NON_GAAP_LABEL":
      return "Missing Non-GAAP Label";
    case "MATERIAL_GAAP_XBRL_MISMATCH":
      return "Material Mismatch vs. Filing";
    case "TRUNCATED_CHART_AXIS":
      return "Truncated Y-Axis";
    case "NO_VALID_8K_OR_APPENDIX_BRIDGE":
      return "No Valid Reconciliation Bridge";
    case "DURATION_OR_BASIS_MISMATCH":
      return "Period / Duration Mismatch";
    case "SUPERSEDED_RESTATED_VALUE":
      return "Restated Historical Value";
    default:
      return code.replaceAll("_", " ");
  }
}

export function humanizeCitationSource(cit: EvidenceCitation): string {
  switch (cit.source_type) {
    case "XBRL_FACT":
      return cit.accession_no
        ? `SEC Filing (10-Q / 10-K · ${cit.accession_no})`
        : "SEC Filing (Structured Statement)";
    case "SEC_8K_EX99":
      return cit.accession_no
        ? `Earnings Release (8-K Ex. 99.1 · ${cit.accession_no})`
        : "Earnings Release (8-K Ex. 99.1)";
    case "SEC_MDA":
      return cit.accession_no
        ? `SEC Filing MD&A (${cit.accession_no})`
        : "SEC Filing MD&A";
    case "APPENDIX_SLIDE":
      return `Deck Appendix (Slide ${cit.slide_index ?? "—"})`;
    case "CHART_GEOMETRY":
      return "Automated Chart Baseline Check";
    case "SLIDE_BBOX":
      return `Presentation Slide ${cit.slide_index ?? "—"}`;
    default:
      return cit.label;
  }
}

export function humanizeCitationSnippet(
  cit: EvidenceCitation,
  claim: AuditedClaimItem,
): string {
  if (cit.source_type === "XBRL_FACT") {
    const filingVal = formatSecFilingValue(claim);
    const durMatch = cit.snippet.match(/duration=(\d+d)/i);
    const formMatch = cit.snippet.match(/10-[KQ]|8-K/i);
    const formLabel = formMatch ? `Form ${formMatch[0].toUpperCase()}` : "Form 10-Q";
    const metaParts: string[] = [];
    if (claim.period_label) {
      metaParts.push(claim.period_label);
    }
    if (durMatch) {
      metaParts.push(durMatch[1]);
    }
    const suffix = metaParts.length > 0 ? ` (${metaParts.join(", ")})` : "";
    return `${formLabel} · Official Reported Value: ${filingVal}${suffix}`;
  }
  return cit.snippet;
}
