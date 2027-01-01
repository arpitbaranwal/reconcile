"""Offline unit and integration tests for live SEC EDGAR fetcher and temporary PDF uploads."""

from __future__ import annotations

import json
import os
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import httpx
import pymupdf
from fastapi.testclient import TestClient

from filingdiff.api.app import create_app
from filingdiff.api.schemas import DeckAuditResponse, InspectPdfResponse, TickerSearchResponse
from filingdiff.api.service import ApiSettings, AuditService
from filingdiff.ingest.live_edgar import (
    LiveSecEdgarClient,
    extract_companyfacts_records,
)
from filingdiff.ingest.live_upload import (
    LiveUploadConfig,
    LiveUploadError,
    LiveUploadManager,
    validate_hex_id,
)


def _make_pdf_bytes(pages: int = 2) -> bytes:
    """Create a tiny valid multi-page PDF in memory with readable slide text."""
    doc = pymupdf.open()
    try:
        for i in range(1, pages + 1):
            page = doc.new_page(width=640, height=360)
            page.insert_text((40, 80), f"Slide {i}: Q3 FY26 Revenue $65.0B", fontsize=18)
        return doc.tobytes()
    finally:
        doc.close()


def _mock_edgar_transport() -> httpx.MockTransport:
    tickers_payload = {
        "0": {"cik_str": 789019, "ticker": "MSFT", "title": "MICROSOFT CORP"},
        "1": {"cik_str": 1652044, "ticker": "GOOGL", "title": "Alphabet Inc."},
    }
    submissions_payload = {
        "name": "MICROSOFT CORP",
        "filings": {
            "recent": {
                "form": ["10-Q"],
                "accessionNumber": ["0000789019-26-000010"],
                "filingDate": [date.today().isoformat()],
                "reportDate": [date.today().isoformat()],
            }
        },
    }
    today_iso = date.today().isoformat()
    start_iso = (date.today().replace(day=1)).isoformat()
    # Use a realistic ~91-day quarterly range anchored to today.
    end_d = date.today()
    start_d = date.fromordinal(end_d.toordinal() - 90)
    companyfacts_payload = {
        "entityName": "MICROSOFT CORP",
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "label": "Revenue",
                    "units": {
                        "USD": [
                            {
                                "start": start_d.isoformat(),
                                "end": end_d.isoformat(),
                                "val": 64000000000,
                                "accn": "0000789019-26-000001",
                                "form": "10-Q",
                                "filed": start_iso,
                            },
                            {
                                "start": start_d.isoformat(),
                                "end": end_d.isoformat(),
                                "val": 65000000000,
                                "accn": "0000789019-26-000010",
                                "form": "10-Q",
                                "filed": today_iso,
                            },
                        ]
                    },
                }
            }
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "company_tickers.json" in url:
            return httpx.Response(200, json=tickers_payload)
        if "submissions/CIK0000789019.json" in url:
            return httpx.Response(200, json=submissions_payload)
        if "companyfacts/CIK0000789019.json" in url:
            return httpx.Response(200, json=companyfacts_payload)
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


class _FakeCompletions:
    def create(self, **kwargs: object) -> SimpleNamespace:
        _ = kwargs
        payload = {
            "claims": [
                {
                    "raw_text": "Q3 FY26 Revenue $65.0B",
                    "metric_name": "Revenue",
                    "numeric_value": 65.0,
                    "unit": "USD",
                    "scale": "BILLION",
                    "period_label": f"Three Months Ended {date.today().strftime('%B %d, %Y')}",
                    "gaap_basis": "GAAP",
                    "is_explicitly_labeled_non_gaap": False,
                    "bbox_xyxy": [0.05, 0.15, 0.55, 0.30],
                    "footnote_markers": [],
                    "footnote_text": None,
                    "chart_series": [],
                    "confidence": 0.96,
                }
            ],
            "slide_footnotes": [],
        }
        msg = SimpleNamespace(content=json.dumps(payload))
        usage = SimpleNamespace(prompt_tokens=400, completion_tokens=120)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


class _FakeOpenAIClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions())


def test_companyfacts_dedup_keeps_latest_filed_date() -> None:
    """Restated/duplicate period rows must keep ONLY the latest ``filed`` date."""
    raw = {
        "entityName": "ACME CORP",
        "facts": {
            "us-gaap": {
                "SalesRevenueNet": {
                    "label": "Revenue",
                    "units": {
                        "USD": [
                            {
                                "start": "2026-07-01",
                                "end": "2026-09-30",
                                "val": 100.0,
                                "accn": "0000000001-26-000001",
                                "form": "10-Q",
                                "filed": "2026-10-20",
                            },
                            {
                                "start": "2026-07-01",
                                "end": "2026-09-30",
                                "val": 105.0,
                                "accn": "0000000001-26-000002",
                                "form": "10-Q/A",
                                "filed": "2026-11-15",
                            },
                            {
                                "start": "2020-07-01",
                                "end": "2020-09-30",
                                "val": 50.0,
                                "accn": "0000000001-20-000001",
                                "form": "10-Q",
                                "filed": "2020-10-25",
                            },
                        ]
                    },
                }
            }
        },
    }
    filings, facts = extract_companyfacts_records(
        raw,
        ticker="ACME",
        cik="1",
        cutoff_years=3,
        reference_date=date(2026, 12, 30),
    )
    assert len(filings) == 1
    assert filings[0].form_type == "10-Q"
    assert filings[0].accession_no == "0000000001-26-000002"
    assert len(facts) == 1
    assert facts[0].numeric_value == 105.0
    assert facts[0].concept == "us-gaap:SalesRevenueNet"
    assert facts[0].duration_days == 91


def test_live_upload_validation_disabled_gate_and_path_traversal(tmp_path: Path) -> None:
    """Disabled flag returns 403; non-PDF, oversized, and traversal IDs fail cleanly."""
    disabled_settings = ApiSettings(
        duckdb_path=tmp_path / "missing.duckdb",
        sqlite_path=tmp_path / "missing.sqlite",
        slides_dir=tmp_path / "slides",
        layout_dir=tmp_path / "layout",
        extractions_dir=tmp_path / "extractions",
        audits_dir=tmp_path / "audits",
        perturbed_dir=tmp_path / "perturbed",
        uploads_dir=tmp_path / "uploads",
        telemetry_path=tmp_path / "ops" / "telemetry.jsonl",
        enable_live_upload=False,
        live_uploads_root=tmp_path / "live_uploads",
    )
    with TestClient(create_app(disabled_settings)) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["live_upload_enabled"] is False

        r_ins = client.post(
            "/api/uploads/inspect",
            files={"file": ("deck.pdf", _make_pdf_bytes(1), "application/pdf")},
        )
        assert r_ins.status_code == 403

        r_ana = client.get("/api/uploads/0123456789abcdef/analyze?ticker=MSFT&slides=1")
        assert r_ana.status_code == 403

    enabled_settings = ApiSettings(
        duckdb_path=tmp_path / "missing.duckdb",
        sqlite_path=tmp_path / "missing.sqlite",
        slides_dir=tmp_path / "slides",
        layout_dir=tmp_path / "layout",
        extractions_dir=tmp_path / "extractions",
        audits_dir=tmp_path / "audits",
        perturbed_dir=tmp_path / "perturbed",
        uploads_dir=tmp_path / "uploads",
        telemetry_path=tmp_path / "ops" / "telemetry.jsonl",
        enable_live_upload=True,
        live_uploads_root=tmp_path / "live_uploads",
        max_upload_mb=1,
    )
    with TestClient(create_app(enabled_settings)) as client:
        # Non-PDF magic bytes -> 400
        r_bad = client.post(
            "/api/uploads/inspect",
            files={"file": ("fake.pdf", b"not-a-pdf-content", "application/pdf")},
        )
        assert r_bad.status_code == 400

        # Oversized PDF -> 413
        big_bytes = b"%PDF-1.7\n" + (b"0" * (1024 * 1024 + 128))
        r_big = client.post(
            "/api/uploads/inspect",
            files={"file": ("huge.pdf", big_bytes, "application/pdf")},
        )
        assert r_big.status_code == 413

        # Traversal ID rejected -> 400
        r_trav = client.delete("/api/sessions/../../.env")
        assert r_trav.status_code in {400, 404}
        try:
            validate_hex_id("../../.env")
            raise AssertionError("Expected LiveUploadError on traversal ID")
        except LiveUploadError as exc:
            assert exc.status_code == 400


def test_end_to_end_live_session_stream_audit_and_delete(tmp_path: Path) -> None:
    """Full mocked lifecycle: search -> inspect -> SSE analyze -> read deck/slide -> delete."""
    settings = ApiSettings(
        duckdb_path=tmp_path / "missing.duckdb",
        sqlite_path=tmp_path / "missing.sqlite",
        slides_dir=tmp_path / "slides",
        layout_dir=tmp_path / "layout",
        extractions_dir=tmp_path / "extractions",
        audits_dir=tmp_path / "audits",
        perturbed_dir=tmp_path / "perturbed",
        uploads_dir=tmp_path / "uploads",
        telemetry_path=tmp_path / "ops" / "telemetry.jsonl",
        enable_live_upload=True,
        live_uploads_root=tmp_path / "live_uploads",
        max_upload_mb=15,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        mock_edgar = LiveSecEdgarClient(
            user_agent="ReconcileApp test@example.com",
            cache_dir=tmp_path / "sec_cache",
            max_rps=100.0,
            transport=_mock_edgar_transport(),
        )
        svc = AuditService(
            settings,
            edgar_client=mock_edgar,
            openai_client_factory=lambda _key: _FakeOpenAIClient(),
        )
        svc.live_uploads.config = LiveUploadConfig(
            enable_live_upload=True,
            max_upload_mb=15,
            max_live_slides_per_run=5,
            session_ttl_seconds=3600,
            max_active_sessions=5,
            rate_limit_per_hour=10,
            uploads_root=tmp_path / "live_uploads",
            gemini_model="gemini-3.5-flash-lite",
            pace_interval_s=0.0,
        )
        app.state.audit_service = svc

        # 1. Ticker search
        r_search = client.get("/api/tickers/search?q=msf")
        assert r_search.status_code == 200
        search_obj = TickerSearchResponse.model_validate(r_search.json())
        assert search_obj.results[0].ticker == "MSFT"
        assert search_obj.results[0].cik_str == "0000789019"

        # 2. Stage 1 inspect PDF
        r_ins = client.post(
            "/api/uploads/inspect",
            files={"file": ("msft_deck.pdf", _make_pdf_bytes(2), "application/pdf")},
        )
        assert r_ins.status_code == 200
        inspected = InspectPdfResponse.model_validate(r_ins.json())
        assert inspected.page_count == 2
        assert len(inspected.thumbnails) == 2
        assert inspected.thumbnails[0].data_url.startswith("data:image/jpeg;base64,")

        # 3. Stage 2 SSE analyze with BYOK header
        r_sse = client.get(
            f"/api/uploads/{inspected.draft_id}/analyze?ticker=MSFT&slides=2",
            headers={"X-Gemini-Api-Key": "test-byok-key-never-logged"},
        )
        assert r_sse.status_code == 200
        events: list[tuple[str, dict[str, object]]] = []
        for frame in r_sse.text.strip().split("\n\n"):
            ev_name = ""
            data_str = ""
            for line in frame.splitlines():
                if line.startswith("event:"):
                    ev_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data_str = line.split(":", 1)[1].strip()
            if ev_name and data_str:
                events.append((ev_name, json.loads(data_str)))

        ev_names = [e[0] for e in events]
        assert "status" in ev_names
        assert "slide_ready" in ev_names
        assert "verdict_ready" in ev_names
        assert ev_names[-1] == "audit_complete"

        complete_payload = events[-1][1]
        session_id = str(complete_payload["session_id"])
        deck_id = str(complete_payload["deck_id"])
        assert deck_id == f"session_{session_id}"
        assert complete_payload["total_claims"] == 1

        # 4. Read session audit via existing /api/decks/{deck_id}/audit route
        r_audit = client.get(f"/api/decks/{deck_id}/audit")
        assert r_audit.status_code == 200
        audit_obj = DeckAuditResponse.model_validate(r_audit.json())
        assert audit_obj.ticker == "MSFT"
        assert audit_obj.total_claims == 1
        assert audit_obj.verdicts[0].verdict == "VERIFIED_MATCH"
        assert audit_obj.verdicts[0].image_url == f"/api/decks/{deck_id}/slides/2"

        # 5. Serve rendered PNG slide
        r_img = client.get(f"/api/decks/{deck_id}/slides/2")
        assert r_img.status_code == 200
        assert r_img.headers["content-type"] == "image/png"

        # 6. Delete session removes temp directory immediately
        session_dir = tmp_path / "live_uploads" / "sessions" / session_id
        assert session_dir.is_dir()
        r_del = client.delete(f"/api/sessions/{session_id}")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True
        assert not session_dir.exists()


def test_session_ttl_and_max_active_eviction(tmp_path: Path) -> None:
    """Expired directories and oldest sessions beyond max_active_sessions are evicted."""
    cfg = LiveUploadConfig(
        enable_live_upload=True,
        uploads_root=tmp_path / "live",
        session_ttl_seconds=60,
        max_active_sessions=2,
    )
    mgr = LiveUploadManager(cfg)
    s_old = cfg.sessions_dir / ("a" * 32)
    s_mid = cfg.sessions_dir / ("b" * 32)
    s_exp = cfg.sessions_dir / ("c" * 32)
    for d in (s_old, s_mid, s_exp):
        d.mkdir(parents=True, exist_ok=True)

    now = time.time()
    os.utime(s_exp, (now - 120, now - 120))
    os.utime(s_old, (now - 20, now - 20))
    os.utime(s_mid, (now - 5, now - 5))

    removed = mgr.cleanup_expired_sessions(reserve_for_new_session=True)
    assert removed == 2
    assert not s_exp.exists()
    assert not s_old.exists()
    assert s_mid.exists()
