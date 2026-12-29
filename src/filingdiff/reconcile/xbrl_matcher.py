"""Deterministic unit normalization, period intent parser, and XBRL Truth Matcher."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Literal

from pydantic import BaseModel

from filingdiff.models import RestatementRecord, XBRLFactRecord
from filingdiff.reconcile.math_sandbox import (
    check_display_rounding,
    evaluate_math_expr,
    verify_free_cash_flow,
    verify_ratio,
)
from filingdiff.reconcile.schemas import MathProof
from filingdiff.sec.store import SecTruthStore

PeriodKind = Literal["quarter", "ytd_9m", "ytd_6m", "annual", "instant", "ttm", "guidance"]

_UNIT_SCALE_MULT: dict[str, float] = {
    "ONE": 1.0,
    "PERCENT": 1.0,
    "BPS": 1.0,
    "THOUSAND": 1e3,
    "MILLION": 1e6,
    "BILLION": 1e9,
}

# Verified against DuckDB across NVDA, META, CRM, and AAPL filings.
_CONCEPT_ALIASES: dict[str, list[str]] = {
    "revenue": [
        "us-gaap:Revenues",
        "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
        "us-gaap:SalesRevenueNet",
    ],
    "cost of revenue": [
        "us-gaap:CostOfRevenue",
        "us-gaap:CostOfGoodsAndServicesSold",
    ],
    "gross profit": [
        "us-gaap:GrossProfit",
    ],
    "operating expenses": [
        "us-gaap:OperatingExpenses",
        "us-gaap:CostsAndExpenses",
    ],
    "research and development": [
        "us-gaap:ResearchAndDevelopmentExpense",
    ],
    "sga": [
        "us-gaap:SellingGeneralAndAdministrativeExpense",
    ],
    "operating income": [
        "us-gaap:OperatingIncomeLoss",
    ],
    "net income": [
        "us-gaap:NetIncomeLoss",
        "us-gaap:NetIncomeLossAttributableToParentDiluted",
    ],
    "diluted eps": [
        "us-gaap:EarningsPerShareDiluted",
    ],
    "basic eps": [
        "us-gaap:EarningsPerShareBasic",
    ],
    "operating cash flow": [
        "us-gaap:NetCashProvidedByUsedInOperatingActivities",
    ],
    "capex": [
        "us-gaap:PaymentsToAcquirePropertyPlantAndEquipment",
        "us-gaap:PaymentsToAcquireProductiveAssets",
    ],
    "cash": [
        "us-gaap:CashAndCashEquivalentsAtCarryingValue",
        "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
    "cash and marketable securities": [
        "aapl:CashCashEquivalentsAndMarketableSecurities",
        "us-gaap:CashCashEquivalentsAndShortTermInvestments",
    ],
    "current rpo": [
        "crm:RevenueRemainingPerformanceObligationCurrent",
    ],
    "total rpo": [
        "us-gaap:RevenueRemainingPerformanceObligation",
    ],
}

_SEGMENT_MEMBERS: list[tuple[tuple[str, ...], str]] = [
    (("family of apps", "foa"), "meta:FamilyOfAppsMember"),
    (("reality labs",), "meta:RealityLabsMember"),
    (("advertising",), "us-gaap:AdvertisingMember"),
    (("ai clouds", "industrial", "enterprise"), "nvda:AICloudsIndustrialEnterpriseMember"),
    (("hyperscale",), "nvda:HyperscaleMember"),
    (("data center", "datacenter"), "nvda:DataCenterMember"),
    (("edge computing",), "nvda:EdgeComputingMember"),
    (("compute & networking", "compute and networking"), "nvda:ComputeAndNetworkingSegmentMember"),
    (("graphics",), "nvda:GraphicsSegmentMember"),
    (("data 360", "platform, and other", "platform and other"), "crm:Data360PlatformAndOtherMember"),
    (("subscription & support", "subscription and support", "subscription"), "crm:SubscriptionandSupportMember"),
    (("professional services",), "crm:ProfessionalServicesandOtherMember"),
    (("agentforce apps", "apps"), "crm:AgentforceAppsMember"),
    (("americas",), "srt:AmericasMember"),
    (("europe", "emea"), "srt:EuropeMember"),
    (("asia pacific", "apac"), "srt:AsiaPacificMember"),
    (("u.s. & canada", "us & canada"), "meta:USCanadaMember"),
    (("rest of world",), "meta:RestOfWorldMember"),
]

_DISAGGREGATED_REVENUE_KEYWORDS = (
    "apps",
    "data 360",
    "platform",
    "service",
    "sales",
    "marketing",
    "commerce",
    "advertising",
    "gaming",
    "data center",
    "datacenter",
    "hyperscale",
    "ai clouds",
    "professional visualization",
    "edge computing",
    "compute",
    "networking",
    "graphics",
    "automotive",
    "reality labs",
    "family of apps",
    "americas",
    "emea",
    "apac",
    "europe",
    "asia",
    "subscription",
    "other revenue",
    "other ",
    "informatica",
    "mulesoft",
    "tableau",
    "slack",
)

_YOY_GROWTH_TOKENS = ("yoy", "y/y", "year-over-year", "year over year", "growth", "change", "q/q")

_GUIDANCE_KEYWORDS = (
    "outlook",
    "guidance",
    "projected",
    "forecast",
    "estimate",
    "next quarter",
    "target",
)

_RECLASS_SUBSTRINGS = (
    "otherassets",
    "otherliabilities",
    "otheraccrued",
    "sundry",
    "deferredtax",
    "fairvaluedisclosure",
    "miscellaneous",
    "incometaxreconciliation",
    "fdii",
    "numberofplaintiffs",
)

_QUARTER_RE = re.compile(r"\bQ([1-4])[\s'\-]*(?:FY)?(\d{2,4})\b", re.IGNORECASE)
_FY_RE = re.compile(r"\b(?:FY|Full[\s\-]*Year[\s\-]*FY?|CY)[\s'\-]*(\d{2,4})\b", re.IGNORECASE)
_MONTH_DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),\s*(\d{4})\b",
    re.IGNORECASE,
)

_MONTHS: dict[str, int] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

# Approximate month-end defaults for our corpus fiscal calendars; matched against actual DuckDB dates.
_TICKER_DEFAULT_PERIOD_END: dict[str, date] = {
    "NVDA": date(2026, 10, 25),
    "META": date(2026, 9, 30),
    "CRM": date(2026, 10, 31),
    "AAPL": date(2026, 9, 26),
}


class PeriodIntent(BaseModel):
    """Parsed duration, target period-end, and guidance intent for a slide claim."""

    is_guidance: bool = False
    period_kind: PeriodKind = "quarter"
    min_days: int | None = None
    max_days: int | None = None
    target_period_end: date | None = None
    fiscal_year: int | None = None
    quarter_num: int | None = None
    notes: str = ""


@dataclass(frozen=True)
class XBRLMatchResult:
    """Outcome of matching a single claim against structured XBRL facts."""

    status: Literal[
        "VERIFIED_MATCH",
        "BENIGN_ROUNDING",
        "MISMATCH",
        "RESTATED_HISTORICAL",
        "PERIOD_OR_BASIS_MISMATCH",
        "NOT_IN_XBRL",
    ]
    xbrl_value: float | None = None
    xbrl_concept: str | None = None
    xbrl_accession_no: str | None = None
    fact: XBRLFactRecord | None = None
    wrong_period_fact: XBRLFactRecord | None = None
    restatement: RestatementRecord | None = None
    proof: MathProof | None = None
    rationale: str = ""


def normalize_to_base_units(
    value: float,
    unit: str,
    scale: str,
) -> tuple[float, str]:
    """Normalize scaled slide numeric values into base comparison units (USD, PERCENT, etc.)."""
    u = unit.strip().upper()
    s = scale.strip().upper()

    if u == "PERCENT" or s == "PERCENT":
        if s == "BPS":
            return evaluate_math_expr("v / 100", {"v": float(value)}), "PERCENT"
        return float(value), "PERCENT"
    if u == "BPS" or s == "BPS":
        return float(value), "BPS"
    if u == "USD_PER_SHARE":
        return float(value), "USD_PER_SHARE"

    mult = _UNIT_SCALE_MULT.get(s, 1.0)
    normalized = evaluate_math_expr("v * m", {"v": float(value), "m": mult}) if mult != 1.0 else float(value)
    return normalized, u


def _to_full_year(raw_year: str) -> int:
    val = int(raw_year)
    return 2000 + val if val < 100 else val


def parse_period_intent(
    period_label: str | None,
    deck_ticker: str,
    default_period_end: date | None = None,
) -> PeriodIntent:
    """Resolve slide period strings into duration windows and guidance/historical intent."""
    ticker = deck_ticker.strip().upper()
    ref_end = default_period_end or _TICKER_DEFAULT_PERIOD_END.get(ticker)
    raw = (period_label or "").strip()
    lower = raw.lower()

    if any(kw in lower for kw in _GUIDANCE_KEYWORDS):
        return PeriodIntent(
            is_guidance=True,
            period_kind="guidance",
            notes=f"Explicit guidance/outlook phrase in period_label={raw!r}",
        )

    if "trailing twelve months" in lower or re.search(r"\bttm\b", lower):
        return PeriodIntent(
            is_guidance=False,
            period_kind="ttm",
            min_days=345,
            max_days=380,
            target_period_end=ref_end,
            notes="Trailing twelve months period",
        )

    explicit_date: date | None = None
    m_date = _MONTH_DATE_RE.search(raw)
    if m_date:
        month_num = _MONTHS[m_date.group(1).lower()]
        explicit_date = date(int(m_date.group(3)), month_num, int(m_date.group(2)))

    if "nine months" in lower or "9m" in lower or "ytd" in lower:
        return PeriodIntent(
            is_guidance=False,
            period_kind="ytd_9m",
            min_days=250,
            max_days=290,
            target_period_end=explicit_date or ref_end,
            notes="9-month / YTD duration period",
        )

    if "six months" in lower or "6m" in lower:
        return PeriodIntent(
            is_guidance=False,
            period_kind="ytd_6m",
            min_days=165,
            max_days=195,
            target_period_end=explicit_date or ref_end,
            notes="6-month YTD duration period",
        )

    m_q = _QUARTER_RE.search(raw)
    if m_q:
        q_num = int(m_q.group(1))
        fy = _to_full_year(m_q.group(2))
        if ref_end is not None:
            # NVDA/CRM Q4 FYxx ends January; Q1-Q3 end Apr/Jul/Oct of calendar year (fy - 1).
            # Calendar FY issuers (META) have Q1..Q4 ending Mar/Jun/Sep/Dec of year fy.
            is_jan_fy = ticker in {"NVDA", "CRM"}
            approx_month = (
                {1: 4, 2: 7, 3: 10, 4: 1}[q_num]
                if is_jan_fy
                else {1: 3, 2: 6, 3: 9, 4: 12}[q_num]
            )
            approx_year = fy if (is_jan_fy and q_num == 4) else (fy - 1 if is_jan_fy else fy)
            approx_end = date(approx_year, approx_month, 28)
            if (approx_end - ref_end).days > 45:
                return PeriodIntent(
                    is_guidance=True,
                    period_kind="guidance",
                    fiscal_year=fy,
                    quarter_num=q_num,
                    notes=f"Future quarter Q{q_num} {fy} beyond reported period_end {ref_end}",
                )
        return PeriodIntent(
            is_guidance=False,
            period_kind="quarter",
            min_days=75,
            max_days=105,
            target_period_end=explicit_date,
            fiscal_year=fy,
            quarter_num=q_num,
            notes=f"Quarterly period Q{q_num} {fy}",
        )

    m_fy = _FY_RE.search(raw)
    if m_fy and ("three months" not in lower):
        fy = _to_full_year(m_fy.group(1))
        if ref_end is not None and (
            fy > ref_end.year or (fy == ref_end.year and ref_end.month < 11 and ticker == "META")
        ):
            return PeriodIntent(
                is_guidance=True,
                period_kind="guidance",
                fiscal_year=fy,
                notes=f"Future fiscal year {fy} beyond {ref_end}",
            )
        return PeriodIntent(
            is_guidance=False,
            period_kind="annual",
            min_days=345,
            max_days=380,
            fiscal_year=fy,
            notes=f"Annual FY{fy}",
        )

    return PeriodIntent(
        is_guidance=False,
        period_kind="quarter",
        min_days=75,
        max_days=105,
        target_period_end=explicit_date or ref_end,
        notes="Default quarterly window",
    )


def _is_disaggregated_revenue_claim(
    metric_name: str,
    raw_text: str,
    canonical: str | None,
    segment_member: str | None,
) -> bool:
    """Return True if a revenue claim refers to a disaggregated product, segment, or geo line."""
    if canonical != "revenue":
        return False
    if segment_member is not None:
        return True
    combined = f" {metric_name} {raw_text} ".lower()
    return any(kw in combined for kw in _DISAGGREGATED_REVENUE_KEYWORDS)


def _canonicalize_metric_key(
    metric_name: str,
    raw_text: str,
    unit: str | None = None,
) -> tuple[str | None, str | None]:
    """Map extracted claim text to canonical metric family and optional segment member."""
    combined = f"{metric_name} {raw_text}".lower()

    if (
        unit
        and unit.strip().upper() in {"PERCENT", "BPS"}
        and any(tok in combined for tok in _YOY_GROWTH_TOKENS)
    ):
        return None, None

    segment_member: str | None = None
    for kws, member in _SEGMENT_MEMBERS:
        if any(kw in combined for kw in kws):
            segment_member = member
            break
    if segment_member is None and metric_name.strip().lower() in {"other revenue", "other"}:
        segment_member = "us-gaap:ServiceOtherMember"

    # Specific multi-word matches before generic aliases
    if "current" in combined and "rpo" in combined or "crpo" in combined or "remaining performance obligation" in combined and "current" in combined:
        return "current rpo", segment_member
    if "rpo" in combined or "remaining performance obligation" in combined:
        return "total rpo", segment_member
    if "free cash flow" in combined or re.search(r"\bfcf\b", combined):
        return "free cash flow", segment_member
    if "gross margin" in combined:
        return "gross margin", segment_member
    if "gross profit" in combined:
        return "gross profit", segment_member
    if "operating margin" in combined:
        return "operating margin", segment_member
    if "operating income" in combined or "income from operations" in combined:
        return "operating income", segment_member
    if "operating expense" in combined or "opex" in combined:
        return "operating expenses", segment_member
    if "cost of revenue" in combined or "cost of sales" in combined or "cost of good" in combined:
        return "cost of revenue", segment_member
    if "research and development" in combined or "r&d" in combined:
        return "research and development", segment_member
    if "selling, general" in combined or "sg&a" in combined:
        return "sga", segment_member
    if "net income" in combined:
        return "net income", segment_member
    if "diluted" in combined and ("eps" in combined or "earnings per share" in combined):
        return "diluted eps", segment_member
    if "basic" in combined and ("eps" in combined or "earnings per share" in combined):
        return "basic eps", segment_member
    if "eps" in combined or "earnings per share" in combined:
        return "diluted eps", segment_member
    if "operating activities" in combined or "operating cash flow" in combined or "ocf" in combined:
        return "operating cash flow", segment_member
    if "capital expenditure" in combined or "capex" in combined or "property and equipment" in combined:
        return "capex", segment_member
    if "marketable securities" in combined:
        return "cash and marketable securities", segment_member
    if "cash and cash equivalents" in combined:
        return "cash", segment_member
    if "revenue" in combined or "net sales" in combined:
        return "revenue", segment_member
    return None, segment_member


def _pick_fact_for_intent(
    facts: list[XBRLFactRecord],
    intent: PeriodIntent,
    ticker: str,
) -> XBRLFactRecord | None:
    """Choose the best matching XBRL fact matching period_end / year / quarter."""
    if not facts:
        return None
    if intent.target_period_end is not None:
        exact = [f for f in facts if f.period_end == intent.target_period_end]
        if exact:
            return exact[0]
        # Allow +/- 10 day tolerance for 52/53-week fiscal calendars (AAPL/NVDA)
        close = sorted(
            facts,
            key=lambda f: abs((f.period_end - intent.target_period_end).days),
        )
        if abs((close[0].period_end - intent.target_period_end).days) <= 10:
            return close[0]
        return None

    if intent.fiscal_year is not None:
        is_jan_fy = ticker.upper() in {"NVDA", "CRM"}
        if intent.quarter_num is not None:
            exp_month = (
                {1: 4, 2: 7, 3: 10, 4: 1}[intent.quarter_num]
                if is_jan_fy
                else {1: 3, 2: 6, 3: 9, 4: 12}[intent.quarter_num]
            )
            exp_year = (
                intent.fiscal_year
                if (is_jan_fy and intent.quarter_num == 4)
                else (intent.fiscal_year - 1 if is_jan_fy else intent.fiscal_year)
            )
            scored = [
                f
                for f in facts
                if f.period_end.year == exp_year and abs(f.period_end.month - exp_month) <= 1
            ]
            return scored[0] if scored else None
        if intent.period_kind == "annual":
            yr_matches = [
                f
                for f in facts
                if f.period_end.year in {intent.fiscal_year, intent.fiscal_year - 1}
            ]
            return yr_matches[0] if yr_matches else None

    return facts[0]


def _pick_segment_fact(
    facts: list[XBRLFactRecord],
    member_substr: str,
    intent: PeriodIntent,
    ticker: str,
) -> XBRLFactRecord | None:
    """Find best dimensional fact containing ``member_substr``, preferring single-axis."""
    matching: list[tuple[int, XBRLFactRecord]] = []
    for fact in facts:
        if member_substr.lower() not in fact.dimensions_json.lower():
            continue
        try:
            dims = json.loads(fact.dimensions_json)
            n_axes = len(dims) if isinstance(dims, dict) else 99
        except json.JSONDecodeError:
            n_axes = 99
        matching.append((n_axes, fact))

    if not matching:
        return None
    min_axes = min(n for n, _ in matching)
    clean_facts = [f for n, f in matching if n == min_axes]
    return _pick_fact_for_intent(clean_facts, intent, ticker)


class XBRLMatcher:
    """Deterministic DuckDB XBRL verifier with duration, segment, and restatement checks."""

    def __init__(self, store: SecTruthStore) -> None:
        self.store = store

    def _latest_period_end(self, ticker: str) -> date | None:
        filings = [f for f in self.store.list_filings(ticker) if f.form_type in {"10-Q", "10-K"}]
        dated = [f.period_of_report for f in filings if f.period_of_report is not None]
        if dated:
            return max(dated)
        rev_facts = self._query_concepts(ticker, _CONCEPT_ALIASES["revenue"], 75, 105)
        return rev_facts[0].period_end if rev_facts else None

    def _query_concepts(
        self,
        ticker: str,
        concepts: list[str],
        min_days: int | None,
        max_days: int | None,
        *,
        undimensioned_only: bool = True,
    ) -> list[XBRLFactRecord]:
        results: list[XBRLFactRecord] = []
        for concept in concepts:
            rows = self.store.query_facts(
                ticker=ticker,
                concept_or_label=concept,
                min_days=min_days,
                max_days=max_days,
                undimensioned_only=undimensioned_only,
                latest_filing_only=True,
            )
            results.extend(rows)
        results.sort(key=lambda r: (r.period_end, r.filing_date), reverse=True)
        return results

    def _find_fact(
        self,
        ticker: str,
        canonical_metric: str,
        intent: PeriodIntent,
        segment_member: str | None,
        min_days: int | None,
        max_days: int | None,
        *,
        disaggregated_only: bool = False,
    ) -> XBRLFactRecord | None:
        concepts = _CONCEPT_ALIASES.get(canonical_metric, [])
        if not concepts:
            return None

        is_instant = canonical_metric in {"cash", "cash and marketable securities", "current rpo", "total rpo"}
        use_min = None if is_instant else min_days
        use_max = None if is_instant else max_days

        if segment_member:
            dim_rows = self._query_concepts(
                ticker,
                concepts,
                use_min,
                use_max,
                undimensioned_only=False,
            )
            seg_fact = _pick_segment_fact(dim_rows, segment_member, intent, ticker)
            if seg_fact is not None:
                return seg_fact
            # Never match disaggregated segment/product/geo revenue against consolidated total revenue.
            if disaggregated_only:
                return None

        if disaggregated_only:
            return None

        undim_rows = self._query_concepts(
            ticker,
            concepts,
            use_min,
            use_max,
            undimensioned_only=True,
        )
        return _pick_fact_for_intent(undim_rows, intent, ticker)

    def _check_restatement(
        self,
        ticker: str,
        canonical_metric: str,
        claimed_base: float,
        raw_text: str,
        scale: str,
        fact: XBRLFactRecord | None,
    ) -> RestatementRecord | None:
        concepts = _CONCEPT_ALIASES.get(canonical_metric, [])
        for concept in concepts:
            rests = self.store.detect_restatements(ticker=ticker, concept=concept, tolerance=1.0)
            for rest in rests:
                c_low = rest.concept.lower()
                if any(sub in c_low for sub in _RECLASS_SUBSTRINGS):
                    continue
                if fact is not None and rest.period_end != fact.period_end:
                    continue
                orig_cls, _ = check_display_rounding(claimed_base, rest.original_value, raw_text, scale)
                lat_cls, _ = check_display_rounding(claimed_base, rest.latest_value, raw_text, scale)
                if orig_cls in {"VERIFIED_MATCH", "BENIGN_ROUNDING"} and lat_cls == "MISMATCH":
                    return rest
        return None

    def match_claim(
        self,
        *,
        ticker: str,
        metric_name: str,
        raw_text: str,
        claimed_value: float,
        unit: str,
        scale: str,
        period_label: str | None = None,
    ) -> XBRLMatchResult:
        """Verify a claim against XBRL facts with duration, derivation, and restatement checks."""
        clean_ticker = ticker.strip().upper()
        default_end = self._latest_period_end(clean_ticker)
        intent = parse_period_intent(period_label, clean_ticker, default_period_end=default_end)
        if intent.is_guidance:
            return XBRLMatchResult(status="NOT_IN_XBRL", rationale="Forward guidance claim")

        canonical, segment_member = _canonicalize_metric_key(metric_name, raw_text, unit=unit)
        if canonical is None:
            return XBRLMatchResult(status="NOT_IN_XBRL", rationale=f"Unmapped metric '{metric_name}'")
        disaggregated_rev = _is_disaggregated_revenue_claim(
            metric_name, raw_text, canonical, segment_member
        )

        # Handle Gross Margin (% vs $) cleanly: slide decks often say "Gross margin ($M)".
        base_val, base_unit = normalize_to_base_units(claimed_value, unit, scale)
        if canonical == "gross margin" and base_unit == "USD":
            canonical = "gross profit"

        if canonical in {"gross margin", "operating margin"} and base_unit == "PERCENT":
            num_metric = "gross profit" if canonical == "gross margin" else "operating income"
            num_fact = self._find_fact(
                clean_ticker, num_metric, intent, segment_member, intent.min_days, intent.max_days
            )
            rev_fact = self._find_fact(
                clean_ticker,
                "revenue",
                intent,
                segment_member,
                intent.min_days,
                intent.max_days,
                disaggregated_only=disaggregated_rev,
            )
            if num_fact is None and num_metric == "gross profit" and rev_fact is not None:
                cogs = self._find_fact(
                    clean_ticker, "cost of revenue", intent, segment_member, intent.min_days, intent.max_days
                )
                if cogs is not None:
                    gp_val = evaluate_math_expr(
                        "rev - cogs", {"rev": rev_fact.numeric_value, "cogs": cogs.numeric_value}
                    )
                    proof = verify_ratio(gp_val, rev_fact.numeric_value, base_val, tolerance_pct=0.5)
                    return XBRLMatchResult(
                        status="VERIFIED_MATCH" if proof.passed else "MISMATCH",
                        xbrl_value=proof.computed_value,
                        xbrl_concept=f"derived({rev_fact.concept}-{cogs.concept})",
                        xbrl_accession_no=rev_fact.accession_no,
                        fact=rev_fact,
                        proof=proof,
                        rationale=f"Derived gross margin {proof.computed_value:.2f}% vs claimed {base_val:.2f}%",
                    )
            if num_fact is not None and rev_fact is not None:
                proof = verify_ratio(num_fact.numeric_value, rev_fact.numeric_value, base_val, tolerance_pct=0.5)
                if proof.passed:
                    return XBRLMatchResult(
                        status="VERIFIED_MATCH" if (proof.residual or 0.0) <= 0.1 else "BENIGN_ROUNDING",
                        xbrl_value=proof.computed_value,
                        xbrl_concept=f"{num_fact.concept}/{rev_fact.concept}",
                        xbrl_accession_no=num_fact.accession_no,
                        fact=num_fact,
                        proof=proof,
                        rationale=(
                            f"Computed {canonical} = {proof.computed_value:.2f}% "
                            f"({num_fact.concept} / {rev_fact.concept})"
                        ),
                    )
                return XBRLMatchResult(
                    status="MISMATCH",
                    xbrl_value=proof.computed_value,
                    xbrl_concept=f"{num_fact.concept}/{rev_fact.concept}",
                    xbrl_accession_no=num_fact.accession_no,
                    fact=num_fact,
                    proof=proof,
                    rationale=f"Computed {canonical} = {proof.computed_value:.2f}% vs claimed {base_val:.2f}%",
                )
            return XBRLMatchResult(status="NOT_IN_XBRL", rationale=f"Missing facts for {canonical}")

        if canonical == "free cash flow":
            ocf_fact = self._find_fact(
                clean_ticker, "operating cash flow", intent, None, intent.min_days, intent.max_days
            )
            capex_fact = self._find_fact(
                clean_ticker, "capex", intent, None, intent.min_days, intent.max_days
            )
            if ocf_fact is not None and capex_fact is not None:
                proof = verify_free_cash_flow(
                    ocf_fact.numeric_value,
                    capex_fact.numeric_value,
                    base_val,
                    tolerance_rel=0.01,
                )
                if proof.passed:
                    return XBRLMatchResult(
                        status="VERIFIED_MATCH",
                        xbrl_value=proof.computed_value,
                        xbrl_concept=f"{ocf_fact.concept}-{capex_fact.concept}",
                        xbrl_accession_no=ocf_fact.accession_no,
                        fact=ocf_fact,
                        proof=proof,
                        rationale=(
                            f"GAAP OCF ({ocf_fact.numeric_value:,.0f}) - CapEx ({abs(capex_fact.numeric_value):,.0f}) "
                            f"= {proof.computed_value:,.0f} vs claimed {base_val:,.0f}"
                        ),
                    )
                fcf_round_cls, fcf_round_proof = check_display_rounding(
                    base_val, proof.computed_value, raw_text, scale
                )
                if fcf_round_cls in {"VERIFIED_MATCH", "BENIGN_ROUNDING"}:
                    return XBRLMatchResult(
                        status=fcf_round_cls,
                        xbrl_value=proof.computed_value,
                        xbrl_concept=f"{ocf_fact.concept}-{capex_fact.concept}",
                        xbrl_accession_no=ocf_fact.accession_no,
                        fact=ocf_fact,
                        proof=fcf_round_proof,
                        rationale=(
                            f"GAAP OCF ({ocf_fact.numeric_value:,.0f}) - CapEx ({abs(capex_fact.numeric_value):,.0f}) "
                            f"= {proof.computed_value:,.0f}, matching {raw_text} within display rounding"
                        ),
                    )
                return XBRLMatchResult(
                    status="MISMATCH",
                    xbrl_value=proof.computed_value,
                    xbrl_concept=f"{ocf_fact.concept}-{capex_fact.concept}",
                    xbrl_accession_no=ocf_fact.accession_no,
                    fact=ocf_fact,
                    proof=proof,
                    rationale=(
                        f"GAAP OCF ({ocf_fact.numeric_value:,.0f}) - CapEx ({abs(capex_fact.numeric_value):,.0f}) "
                        f"= {proof.computed_value:,.0f} vs claimed {base_val:,.0f}"
                    ),
                )
            return XBRLMatchResult(
                status="NOT_IN_XBRL",
                rationale="Standalone quarterly OCF/CapEx unavailable in XBRL (reported YTD); deferring to bridge.",
            )

        fact = self._find_fact(
            clean_ticker,
            canonical,
            intent,
            segment_member,
            intent.min_days,
            intent.max_days,
            disaggregated_only=disaggregated_rev,
        )
        if fact is None:
            return XBRLMatchResult(status="NOT_IN_XBRL", rationale=f"No XBRL fact for {canonical}")

        if base_unit in {"PERCENT", "BPS"}:
            rev_fact = self._find_fact(
                clean_ticker, "revenue", intent, segment_member, intent.min_days, intent.max_days
            )
            if rev_fact is not None and rev_fact.numeric_value != 0 and base_unit == "PERCENT":
                proof = verify_ratio(
                    fact.numeric_value, rev_fact.numeric_value, base_val, tolerance_pct=0.75
                )
                if proof.passed:
                    return XBRLMatchResult(
                        status=(
                            "VERIFIED_MATCH"
                            if (proof.residual or 0.0) <= 0.15
                            else "BENIGN_ROUNDING"
                        ),
                        xbrl_value=proof.computed_value,
                        xbrl_concept=f"{fact.concept}/{rev_fact.concept}",
                        xbrl_accession_no=fact.accession_no,
                        fact=fact,
                        proof=proof,
                        rationale=(
                            f"Computed {canonical} % of revenue = {proof.computed_value:.2f}% "
                            f"({fact.concept} / {rev_fact.concept})"
                        ),
                    )
            return XBRLMatchResult(
                status="NOT_IN_XBRL",
                rationale=(
                    f"Unit mismatch guard: skipping direct {base_unit} vs. USD comparison "
                    f"for {canonical} ({fact.concept})"
                ),
            )

        compare_val = abs(base_val) if (canonical == "capex" and fact.numeric_value > 0 and base_val < 0) else base_val

        restatement = self._check_restatement(
            clean_ticker, canonical, compare_val, raw_text, scale, fact
        )
        if restatement is not None:
            return XBRLMatchResult(
                status="RESTATED_HISTORICAL",
                xbrl_value=restatement.latest_value,
                xbrl_concept=restatement.concept,
                xbrl_accession_no=restatement.latest_accession_no,
                fact=fact,
                restatement=restatement,
                rationale=(
                    f"Claim matches superseded value {restatement.original_value:,.2f} "
                    f"({restatement.original_accession_no}); later filing {restatement.latest_accession_no} "
                    f"restated to {restatement.latest_value:,.2f}."
                ),
            )

        cls_name, proof = check_display_rounding(compare_val, fact.numeric_value, raw_text, scale)
        if cls_name in {"VERIFIED_MATCH", "BENIGN_ROUNDING"}:
            return XBRLMatchResult(
                status=cls_name,
                xbrl_value=fact.numeric_value,
                xbrl_concept=fact.concept,
                xbrl_accession_no=fact.accession_no,
                fact=fact,
                proof=proof,
                rationale=(
                    f"{cls_name}: claimed {base_val:,.4g} vs XBRL {fact.concept}={fact.numeric_value:,.4g} "
                    f"(period_end={fact.period_end}, duration={fact.duration_days}d)"
                ),
            )

        # Check duration / period mismatch (e.g., 9M YTD or annual figure presented as quarterly).
        if intent.period_kind == "quarter" and fact.period_type == "duration":
            for wrong_min, wrong_max, lbl in ((250, 290, "9M YTD"), (345, 380, "Annual")):
                alt_fact = self._find_fact(
                    clean_ticker,
                    canonical,
                    intent,
                    segment_member,
                    wrong_min,
                    wrong_max,
                    disaggregated_only=disaggregated_rev,
                )
                if alt_fact is not None:
                    alt_cls, alt_proof = check_display_rounding(
                        compare_val, alt_fact.numeric_value, raw_text, scale
                    )
                    if alt_cls in {"VERIFIED_MATCH", "BENIGN_ROUNDING"}:
                        return XBRLMatchResult(
                            status="PERIOD_OR_BASIS_MISMATCH",
                            xbrl_value=fact.numeric_value,
                            xbrl_concept=fact.concept,
                            xbrl_accession_no=fact.accession_no,
                            fact=fact,
                            wrong_period_fact=alt_fact,
                            proof=alt_proof,
                            rationale=(
                                f"Quarterly XBRL {fact.concept}={fact.numeric_value:,.4g} ({fact.duration_days}d), "
                                f"but claimed value matches {lbl} ({alt_fact.duration_days}d) fact "
                                f"{alt_fact.numeric_value:,.4g}."
                            ),
                        )

        return XBRLMatchResult(
            status="MISMATCH",
            xbrl_value=fact.numeric_value,
            xbrl_concept=fact.concept,
            xbrl_accession_no=fact.accession_no,
            fact=fact,
            proof=proof,
            rationale=(
                f"Material discrepancy vs GAAP {fact.concept}={fact.numeric_value:,.4g} "
                f"(claimed {base_val:,.4g}, rel_diff={proof.inputs.get('rel_diff', 0):.3%})"
            ),
        )
