"""Offline unit tests for the Track A deterministic SEC truth store."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from filingdiff.models import FilingRecord, NarrativeChunk, XBRLFactRecord
from filingdiff.sec.ingest import chunk_text
from filingdiff.sec.store import SecTruthStore


@pytest.fixture
def store(tmp_path: Path):
    """Create an isolated temporary SecTruthStore for offline tests."""
    db_store = SecTruthStore(
        duckdb_path=tmp_path / "db" / "test_filingdiff.duckdb",
        sqlite_path=tmp_path / "db" / "test_filingdiff_text.sqlite",
    )
    try:
        yield db_store
    finally:
        db_store.close()


def _make_filing(
    *,
    accession_no: str,
    form_type: str = "10-Q",
    filing_date: date = date(2026, 7, 31),
    period_of_report: date = date(2026, 6, 27),
) -> FilingRecord:
    return FilingRecord(
        ticker="AAPL",
        cik="0000320193",
        company_name="Apple Inc.",
        form_type=form_type,  # type: ignore[arg-type]
        accession_no=accession_no,
        filing_date=filing_date,
        period_of_report=period_of_report,
    )


def _make_fact(
    *,
    accession_no: str,
    filing_date: date,
    concept: str = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
    standard_concept: str | None = "Revenue",
    label: str | None = "Net sales",
    numeric_value: float = 94_036_000_000.0,
    period_type: str = "duration",
    period_start: date | None = date(2026, 3, 29),
    period_end: date = date(2026, 6, 27),
    is_dimensional: bool = False,
    dimensions_json: str = "{}",
    form_type: str = "10-Q",
) -> XBRLFactRecord:
    duration_days = (period_end - period_start).days if period_start is not None else None
    return XBRLFactRecord(
        accession_no=accession_no,
        ticker="AAPL",
        form_type=form_type,  # type: ignore[arg-type]
        filing_date=filing_date,
        concept=concept,
        standard_concept=standard_concept,
        label=label,
        statement_type="IncomeStatement",
        numeric_value=numeric_value,
        unit="USD",
        decimals="-6",
        period_type=period_type,  # type: ignore[arg-type]
        period_start=period_start,
        period_end=period_end,
        duration_days=duration_days,
        is_dimensional=is_dimensional,
        dimensions_json=dimensions_json,
    )


def _make_chunk(
    *,
    accession_no: str,
    form_type: str = "10-Q",
    filing_date: date = date(2026, 7, 31),
    section: str = "MDA",
    chunk_index: int = 0,
    text: str,
) -> NarrativeChunk:
    return NarrativeChunk(
        chunk_id=NarrativeChunk.make_chunk_id(accession_no, section, chunk_index, text),
        accession_no=accession_no,
        ticker="AAPL",
        form_type=form_type,  # type: ignore[arg-type]
        filing_date=filing_date,
        section=section,
        chunk_index=chunk_index,
        text=text,
    )


def test_idempotent_upsert(store: SecTruthStore) -> None:
    """Re-ingesting the same accession_no replaces rows without duplicating facts or FTS."""
    acc = "0000320193-26-000020"
    filing = _make_filing(accession_no=acc)
    fact = _make_fact(accession_no=acc, filing_date=filing.filing_date)
    chunk_text_val = "Services gross margin expanded during Q3 due to favorable mix."
    chunk = _make_chunk(accession_no=acc, filing_date=filing.filing_date, text=chunk_text_val)

    assert not store.has_filing(acc)
    store.upsert_filing(filing, [fact], [chunk])
    assert store.has_filing(acc)
    assert store.get_stats("AAPL") == {"filings": 1, "xbrl_facts": 1, "narrative_chunks": 1}

    # Second identical upsert must not double-count facts or chunks.
    store.upsert_filing(filing, [fact], [chunk])
    assert store.get_stats("AAPL") == {"filings": 1, "xbrl_facts": 1, "narrative_chunks": 1}

    hits = store.search_narrative("AAPL", "Services gross margin")
    assert len(hits) == 1
    assert hits[0].chunk_id == chunk.chunk_id

    # Upserting replacement content for the same accession replaces prior facts & chunks cleanly.
    updated_fact = _make_fact(
        accession_no=acc,
        filing_date=filing.filing_date,
        numeric_value=109_417_000_000.0,
    )
    updated_chunk = _make_chunk(
        accession_no=acc,
        filing_date=filing.filing_date,
        text="Updated commentary focusing exclusively on Wearables demand.",
    )
    store.upsert_filing(filing, [updated_fact], [updated_chunk])
    assert store.get_stats("AAPL") == {"filings": 1, "xbrl_facts": 1, "narrative_chunks": 1}
    assert store.search_narrative("AAPL", "Services gross margin") == []
    assert len(store.search_narrative("AAPL", "Wearables demand")) == 1


def test_duration_isolation_quarterly_vs_ytd(store: SecTruthStore) -> None:
    """Querying 3-month revenue ignores 9-month YTD revenue sharing the same period_end."""
    acc = "0000320193-26-000020"
    filing = _make_filing(accession_no=acc)
    q3_period_end = date(2026, 6, 27)

    q3_3m = _make_fact(
        accession_no=acc,
        filing_date=filing.filing_date,
        numeric_value=109_417_000_000.0,
        period_start=date(2026, 3, 29),
        period_end=q3_period_end,
    )
    ytd_9m = _make_fact(
        accession_no=acc,
        filing_date=filing.filing_date,
        numeric_value=364_357_000_000.0,
        period_start=date(2025, 9, 28),
        period_end=q3_period_end,
    )
    assert q3_3m.duration_days == 90
    assert ytd_9m.duration_days == 272

    store.upsert_filing(filing, [q3_3m, ytd_9m], [])

    quarterly = store.query_facts(
        ticker="AAPL",
        concept_or_label="Revenue",
        period_end=q3_period_end,
        min_days=75,
        max_days=105,
    )
    assert len(quarterly) == 1
    assert quarterly[0].numeric_value == pytest.approx(109_417_000_000.0)
    assert quarterly[0].duration_days == 90

    ytd = store.query_facts(
        ticker="AAPL",
        concept_or_label="Revenue",
        period_end=q3_period_end,
        min_days=250,
        max_days=290,
    )
    assert len(ytd) == 1
    assert ytd[0].numeric_value == pytest.approx(364_357_000_000.0)


def test_dimensional_isolation(store: SecTruthStore) -> None:
    """undimensioned_only=True excludes segment breakdowns and retains consolidated totals."""
    acc = "0000320193-26-000020"
    filing = _make_filing(accession_no=acc)

    consolidated = _make_fact(
        accession_no=acc,
        filing_date=filing.filing_date,
        numeric_value=109_417_000_000.0,
        is_dimensional=False,
        dimensions_json="{}",
    )
    iphone_segment = _make_fact(
        accession_no=acc,
        filing_date=filing.filing_date,
        numeric_value=52_000_000_000.0,
        is_dimensional=True,
        dimensions_json='{"srt_ProductOrServiceAxis":"aapl:IPhoneMember"}',
    )
    services_segment = _make_fact(
        accession_no=acc,
        filing_date=filing.filing_date,
        numeric_value=30_739_000_000.0,
        is_dimensional=True,
        dimensions_json='{"srt_ProductOrServiceAxis":"aapl:ServicesMember"}',
    )

    store.upsert_filing(filing, [consolidated, iphone_segment, services_segment], [])

    undim = store.query_facts(
        ticker="AAPL",
        concept_or_label="Revenue",
        min_days=75,
        max_days=105,
        undimensioned_only=True,
    )
    assert len(undim) == 1
    assert undim[0].numeric_value == pytest.approx(109_417_000_000.0)
    assert undim[0].dimensions_json == "{}"

    all_facts = store.query_facts(
        ticker="AAPL",
        concept_or_label="Revenue",
        min_days=75,
        max_days=105,
        undimensioned_only=False,
    )
    assert len(all_facts) == 3


def test_restatement_detection(store: SecTruthStore) -> None:
    """Detect value changes across filings for identical (concept, period_start, period_end, dims)."""
    old_acc = "0000320193-25-000010"
    new_acc = "0000320193-26-000010"
    old_date = date(2025, 8, 1)
    new_date = date(2026, 7, 31)
    p_start = date(2025, 3, 30)
    p_end = date(2025, 6, 28)

    old_filing = _make_filing(accession_no=old_acc, filing_date=old_date, period_of_report=p_end)
    new_filing = _make_filing(
        accession_no=new_acc,
        filing_date=new_date,
        period_of_report=date(2026, 6, 27),
    )

    old_rev = _make_fact(
        accession_no=old_acc,
        filing_date=old_date,
        numeric_value=4_850_000_000.0,
        period_start=p_start,
        period_end=p_end,
    )
    new_rev = _make_fact(
        accession_no=new_acc,
        filing_date=new_date,
        numeric_value=4_610_000_000.0,
        period_start=p_start,
        period_end=p_end,
    )
    # Unchanged fact in both filings must NOT trigger a restatement.
    old_cash = _make_fact(
        accession_no=old_acc,
        filing_date=old_date,
        concept="us-gaap:CashAndCashEquivalentsAtCarryingValue",
        standard_concept="Cash and Equivalents",
        label="Cash and cash equivalents",
        numeric_value=30_000_000_000.0,
        period_type="instant",
        period_start=None,
        period_end=p_end,
    )
    new_cash = _make_fact(
        accession_no=new_acc,
        filing_date=new_date,
        concept="us-gaap:CashAndCashEquivalentsAtCarryingValue",
        standard_concept="Cash and Equivalents",
        label="Cash and cash equivalents",
        numeric_value=30_000_000_000.0,
        period_type="instant",
        period_start=None,
        period_end=p_end,
    )

    store.upsert_filing(old_filing, [old_rev, old_cash], [])
    store.upsert_filing(new_filing, [new_rev, new_cash], [])

    restatements = store.detect_restatements("AAPL")
    assert len(restatements) == 1
    rec = restatements[0]
    assert rec.concept == "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
    assert rec.period_start == p_start
    assert rec.period_end == p_end
    assert rec.original_accession_no == old_acc
    assert rec.original_filing_date == old_date
    assert rec.original_value == pytest.approx(4_850_000_000.0)
    assert rec.latest_accession_no == new_acc
    assert rec.latest_filing_date == new_date
    assert rec.latest_value == pytest.approx(4_610_000_000.0)
    assert rec.delta == pytest.approx(-240_000_000.0)
    assert rec.pct_change is not None
    assert rec.pct_change == pytest.approx((-240_000_000.0 / 4_850_000_000.0) * 100.0)

    # latest_filing_only=True should return the restated value from the newer filing.
    latest_vals = store.query_facts("AAPL", "Revenue", period_end=p_end, latest_filing_only=True)
    assert len(latest_vals) == 1
    assert latest_vals[0].numeric_value == pytest.approx(4_610_000_000.0)
    assert latest_vals[0].accession_no == new_acc


def test_fts5_search_sanitizes_punctuation_and_ranks_bm25(store: SecTruthStore) -> None:
    """FTS5 search safely handles punctuation/special characters and ranks best match first."""
    acc_10q = "0000320193-26-000020"
    acc_8k = "0000320193-26-000018"

    f_10q = _make_filing(accession_no=acc_10q, form_type="10-Q", filing_date=date(2026, 7, 31))
    f_8k = _make_filing(accession_no=acc_8k, form_type="8-K", filing_date=date(2026, 7, 30))

    target_text = (
        "Management reported Non-GAAP operating margin: 22.4% in the third quarter, "
        "reflecting Services mix shift and disciplined R&D investment."
    )
    decoy_text = (
        "Product gross margin was stable across Americas and Europe during the quarter."
    )

    store.upsert_filing(
        f_10q,
        [],
        [_make_chunk(accession_no=acc_10q, form_type="10-Q", section="MDA", text=decoy_text)],
    )
    store.upsert_filing(
        f_8k,
        [],
        [
            _make_chunk(
                accession_no=acc_8k,
                form_type="8-K",
                filing_date=date(2026, 7, 30),
                section="8K_EX99_1",
                text=target_text,
            )
        ],
    )

    hits = store.search_narrative("AAPL", "Non-GAAP operating margin: 22.4%")
    assert len(hits) >= 1
    assert hits[0].accession_no == acc_8k
    assert "22.4%" in hits[0].text

    # Form type filtering and punctuation-only inputs should work without syntax errors.
    filtered = store.search_narrative(
        "AAPL",
        'margin: (22.4%) "NOT" OR *?',
        form_types=["10-Q"],
    )
    assert len(filtered) == 1
    assert filtered[0].form_type == "10-Q"

    assert store.search_narrative("AAPL", "??? :--- %$!") == []


def test_chunk_text_overlap() -> None:
    """chunk_text splits long narratives into overlapping ~1,200-char segments."""
    para = "Apple Services revenue reached an all-time high with strong paid subscriptions. " * 25
    chunks = chunk_text(para, chunk_size=1200, overlap=150)
    assert len(chunks) >= 2
    assert all(len(c) <= 1200 for c in chunks)
    # Verify non-trivial overlap exists between consecutive chunks.
    tail_words = chunks[0][-100:].split()
    assert any(word in chunks[1][:200] for word in tail_words if len(word) > 4)
