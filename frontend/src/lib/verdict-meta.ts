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
  },
  UNRECONCILED_NON_GAAP: {
    bucket: "discrepancy",
    shortLabel: "Discrepancy",
    badgeLabel: "Discrepancy · Unreconciled Non-GAAP",
    verificationMethod: "GAAP / 8-K Disclosure Check",
    cssColorVar: "var(--status-discrepancy-ink)",
    cssBgVar: "var(--status-discrepancy-bg)",
    cssBorderVar: "var(--status-discrepancy-border)",
  },
  VISUAL_DISTORTION: {
    bucket: "discrepancy",
    shortLabel: "Discrepancy",
    badgeLabel: "Discrepancy · Distorted Chart Scale",
    verificationMethod: "Chart Baseline Geometry Check",
    cssColorVar: "var(--status-discrepancy-ink)",
    cssBgVar: "var(--status-discrepancy-bg)",
    cssBorderVar: "var(--status-discrepancy-border)",
  },
  RESTATED_HISTORICAL: {
    bucket: "discrepancy",
    shortLabel: "Discrepancy",
    badgeLabel: "Discrepancy · Superseded Prior Figure",
    verificationMethod: "Cross-Filing Restatement Check",
    cssColorVar: "var(--status-discrepancy-ink)",
    cssBgVar: "var(--status-discrepancy-bg)",
    cssBorderVar: "var(--status-discrepancy-border)",
  },
  PERIOD_OR_BASIS_MISMATCH: {
    bucket: "discrepancy",
    shortLabel: "Discrepancy",
    badgeLabel: "Discrepancy · Reporting Period Mismatch",
    verificationMethod: "Reporting Duration Isolation",
    cssColorVar: "var(--status-discrepancy-ink)",
    cssBgVar: "var(--status-discrepancy-bg)",
    cssBorderVar: "var(--status-discrepancy-border)",
  },
  VERIFIED_MATCH: {
    bucket: "verified",
    shortLabel: "Verified",
    badgeLabel: "Verified · Direct Filing Match",
    verificationMethod: "Direct SEC Filing Match",
    cssColorVar: "var(--status-verified-ink)",
    cssBgVar: "var(--status-verified-bg)",
    cssBorderVar: "var(--status-verified-border)",
  },
  MDA_VERIFIED: {
    bucket: "verified",
    shortLabel: "Verified",
    badgeLabel: "Verified · MD&A Disclosure",
    verificationMethod: "10-Q / 10-K MD&A Verification",
    cssColorVar: "var(--status-verified-ink)",
    cssBgVar: "var(--status-verified-bg)",
    cssBorderVar: "var(--status-verified-border)",
  },
  RECONCILED_NON_GAAP: {
    bucket: "context",
    shortLabel: "Non-GAAP",
    badgeLabel: "Non-GAAP · Reconciled",
    verificationMethod: "Verified via 8-K / Appendix Bridge",
    cssColorVar: "var(--status-context-ink)",
    cssBgVar: "var(--status-context-bg)",
    cssBorderVar: "var(--status-context-border)",
  },
  BENIGN_ROUNDING: {
    bucket: "context",
    shortLabel: "Rounded",
    badgeLabel: "Verified · Display Rounding",
    verificationMethod: "Direct Filing Match (Display Rounded)",
    cssColorVar: "var(--status-context-ink)",
    cssBgVar: "var(--status-context-bg)",
    cssBorderVar: "var(--status-context-border)",
  },
  FORWARD_GUIDANCE_UNVERIFIABLE: {
    bucket: "context",
    shortLabel: "Guidance",
    badgeLabel: "Outlook · Forward Guidance",
    verificationMethod: "Forward Guidance Classification",
    cssColorVar: "var(--status-context-ink)",
    cssBgVar: "var(--status-context-bg)",
    cssBorderVar: "var(--status-context-border)",
  },
  OUT_OF_FILING_SCOPE: {
    bucket: "context",
    shortLabel: "Supplemental",
    badgeLabel: "Supplemental · Outside Core Scope",
    verificationMethod: "Supplemental Slide Metric",
    cssColorVar: "var(--status-context-ink)",
    cssBgVar: "var(--status-context-bg)",
    cssBorderVar: "var(--status-context-border)",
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

function fmtSigned(val: number, decimals: number): string {
  const absStr = Math.abs(val).toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  return val < 0 ? `(${absStr})` : absStr;
}

export function formatSlideValue(claim: AuditedClaimItem): string {
  const v = claim.claimed_value;
  if (claim.claimed_unit === "PERCENT") {
    return `${v.toFixed(1)}%`;
  }
  if (claim.claimed_unit === "USD_PER_SHARE") {
    return v < 0 ? `$(${Math.abs(v).toFixed(2)})` : `$${v.toFixed(2)}`;
  }
  if (claim.claimed_unit === "USD") {
    if (claim.claimed_scale === "BILLION") {
      return v < 0 ? `$(${Math.abs(v).toFixed(1)})B` : `$${v.toFixed(1)}B`;
    }
    if (claim.claimed_scale === "MILLION") {
      const dec = Math.abs(v) >= 100 ? 0 : 1;
      return `$${fmtSigned(v, dec)}M`;
    }
    if (claim.claimed_scale === "ONE") {
      return v < 0 ? `$(${Math.abs(v).toFixed(2)})` : `$${v.toFixed(2)}`;
    }
  }
  if (claim.claimed_scale === "BILLION") {
    return `${v.toFixed(2)}B`;
  }
  if (claim.claimed_scale === "MILLION") {
    return `${fmtSigned(v, 0)}M`;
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
    return xv < 0 ? `$(${Math.abs(xv).toFixed(2)})` : `$${xv.toFixed(2)}`;
  }
  if (claim.claimed_unit === "USD") {
    if (claim.claimed_scale === "BILLION") {
      const inM = xv / 1e6;
      return `$${fmtSigned(inM, 0)}M`;
    }
    if (claim.claimed_scale === "MILLION") {
      const inM = xv / 1e6;
      return `$${fmtSigned(inM, 0)}M`;
    }
    if (claim.claimed_scale === "ONE" && Math.abs(xv) > 10000) {
      return `$${fmtSigned(xv / 1e6, 0)}M`;
    }
    return `$${fmtSigned(xv, 2)}`;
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
          : 1.0;
    const claimedBase = claim.claimed_value * scaleFactor;
    const diffBase = claimedBase - claim.xbrl_value;
    const relPct =
      Math.abs(claim.xbrl_value) > 0
        ? (Math.abs(diffBase) / Math.abs(claim.xbrl_value)) * 100.0
        : 0.0;
    const diffM = diffBase / 1e6;
    const sign = diffM >= 0 ? "+" : "";
    if (Math.abs(diffM) < 0.5) {
      return `Exact match ($0M variance · 0.00%)`;
    }
    return `${sign}$${diffM.toFixed(0)}M (${relPct.toFixed(2)}% vs SEC filing)`;
  }
  if (claim.python_proof && claim.python_proof.residual !== null) {
    if (claim.verdict === "VISUAL_DISTORTION") {
      return `Axis scale distortion ${claim.python_proof.computed_value.toFixed(2)}x (baseline truncated)`;
    }
    return `Proof residual ${claim.python_proof.residual.toFixed(3)} · ${meta.verificationMethod}`;
  }
  return meta.verificationMethod;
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
