"""Offline FastAPI and LLMOps integration tests using tmp_path fixtures."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from filingdiff.api.app import create_app
from filingdiff.api.schemas import (
    DeckAuditResponse,
    DecksResponse,
    FilingsCoverageResponse,
    HealthResponse,
    OpsMetricsResponse,
)
from filingdiff.api.service import ApiSettings
from filingdiff.deck.render import DeckManifest, SlideManifestEntry
from filingdiff.models import FilingRecord, NarrativeChunk, XBRLFactRecord
from filingdiff.ops.tracing import AuditTracer
from filingdiff.reconcile.schemas import AuditVerdict
from filingdiff.sec.store import SecTruthStore
from filingdiff.vision.extraction_schemas import ExtractedClaim, SlideExtractionResult


def _seed_api_workspace(tmp_path: Path) -> ApiSettings:
    duck_path = tmp_path / "filingdiff.duckdb"
    sqlite_path = tmp_path / "filingdiff_text.sqlite"
    slides_dir = tmp_path / "slides"
    layout_dir = tmp_path / "layout"
    extractions_dir = tmp_path / "extractions"
    audits_dir = tmp_path / "audits"
    perturbed_dir = tmp_path / "eval_perturbed"
    uploads_dir = tmp_path / "uploads"
    benchmarks_path = tmp_path / "ablation_results.json"
    telemetry_path = tmp_path / "ops" / "telemetry.jsonl"

    for d in (
        slides_dir / "NVDA_Q3_FY27",
        layout_dir / "NVDA_Q3_FY27",
        extractions_dir,
        audits_dir,
        perturbed_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    with SecTruthStore(duck_path, sqlite_path) as store:
        filing = FilingRecord(
            ticker="NVDA",
            cik="0001045810",
            company_name="NVIDIA CORP",
            form_type="10-Q",
            accession_no="0001045810-26-000101",
            filing_date=date(2026, 12, 9),
            period_of_report=date(2026, 10, 25),
        )
        facts = [
            XBRLFactRecord(
                accession_no="0001045810-26-000101",
                ticker="NVDA",
                form_type="10-Q",
                filing_date=date(2026, 12, 9),
                concept="us-gaap:Revenues",
                standard_concept="Revenue",
                label="Revenue",
                statement_type="IncomeStatement",
                numeric_value=115844000000.0,
                unit="USD",
                decimals="-6",
                period_type="duration",
                period_start=date(2026, 7, 27),
                period_end=date(2026, 10, 25),
                duration_days=90,
                is_dimensional=False,
                dimensions_json="{}",
            )
        ]
        chunks = [
            NarrativeChunk(
                chunk_id="nvda_ex99_01",
                accession_no="0001045810-26-000101",
                ticker="NVDA",
                form_type="8-K",
                filing_date=date(2026, 12, 9),
                section="8K_EX99_1",
                chunk_index=0,
                text="Q3 FY27 Revenue was $115,844 million.",
            )
        ]
        store.upsert_filing(filing, facts, chunks)

    Image.new("RGB", (320, 180), color=(15, 25, 40)).save(slides_dir / "NVDA_Q3_FY27" / "slide_003.png")
    Image.new("RGB", (320, 180), color=(240, 240, 240)).save(perturbed_dir / "pert_digit_nvda_01.png")

    manifest = DeckManifest(
        deck_id="NVDA_Q3_FY27",
        ticker="NVDA",
        source_pdf="NVDA_Q3_FY27.pdf",
        deck_sha256="deadbeef1234",
        dpi=150,
        page_count=1,
        slides=[
            SlideManifestEntry(
                slide_index=3,
                image_filename="slide_003.png",
                width=320,
                height=180,
                text="Revenue $115.8B Q3 FY27",
            )
        ],
    )
    (slides_dir / "NVDA_Q3_FY27" / "manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )

    nvda_verdicts = [
        AuditVerdict(
            claim_id="nvda_c1",
            deck_id="NVDA_Q3_FY27",
            ticker="NVDA",
            slide_index=3,
            bbox_xyxy=[0.8, 0.25, 0.86, 0.28],
            metric_name="Revenue",
            raw_text="$115.8B",
            claimed_value=115.8,
            claimed_unit="USD",
            claimed_scale="BILLION",
            period_label="Q3 FY27",
            xbrl_value=115844000000.0,
            xbrl_concept="us-gaap:Revenues",
            xbrl_accession_no="0001045810-26-000101",
            verdict="BENIGN_ROUNDING",
            severity="INFO",
            rationale="Matches 10-Q revenue within 1-decimal rounding",
            hops_used=0,
            trace_events=["route_claim", "xbrl_verify", "finalize"],
        ),
        AuditVerdict(
            claim_id="nvda_c2",
            deck_id="NVDA_Q3_FY27",
            ticker="NVDA",
            slide_index=4,
            bbox_xyxy=[0.1, 0.2, 0.3, 0.4],
            metric_name="Revenue",
            raw_text="$128.8B",
            claimed_value=128.8,
            claimed_unit="USD",
            claimed_scale="BILLION",
            period_label="Q3 FY27",
            verdict="ARITHMETIC_ERROR",
            severity="HIGH",
            rationale="Material mismatch vs XBRL",
            hops_used=2,
            trace_events=["route_claim", "xbrl_verify", "reconcile_hop", "reconcile_hop", "finalize"],
        ),
    ]
    (audits_dir / "NVDA_Q3_FY27_audit.json").write_text(
        json.dumps({"total_claims": 2, "verdicts": [v.model_dump() for v in nvda_verdicts]}),
        encoding="utf-8",
    )

    pert_verdicts = [
        AuditVerdict(
            claim_id="pert_v1",
            deck_id="NVDA_Q3_FY27_PERTURBED_pert_digit_nvda_01",
            ticker="NVDA",
            slide_index=1,
            bbox_xyxy=[0.5, 0.3, 0.6, 0.4],
            metric_name="Revenue",
            raw_text="$128.8B",
            claimed_value=128.8,
            claimed_unit="USD",
            claimed_scale="BILLION",
            period_label="Q3 FY27",
            verdict="ARITHMETIC_ERROR",
            severity="HIGH",
            rationale="Mutated revenue figure",
            hops_used=2,
            trace_events=["route_claim", "xbrl_verify", "reconcile_hop", "finalize"],
        )
    ]
    (audits_dir / "PERTURBED_audit.json").write_text(
        json.dumps({"total_claims": 1, "verdicts": [v.model_dump() for v in pert_verdicts]}),
        encoding="utf-8",
    )

    slide3_claims = SlideExtractionResult(
        deck_id="NVDA_Q3_FY27",
        slide_index=3,
        model_id="gemini-3.5-flash-lite",
        prompt_version="v2",
        prompt_tokens=1200,
        completion_tokens=200,
        cached=True,
        claims=[
            ExtractedClaim(
                claim_id="nvda_c1",
                deck_id="NVDA_Q3_FY27",
                ticker="NVDA",
                slide_index=3,
                source_region_id="reg_1",
                bbox_xyxy=[0.8, 0.25, 0.86, 0.28],
                raw_text="Q3 FY27 Revenue $115.8B",
                metric_name="Revenue",
                numeric_value=115.8,
                unit="USD",
                scale="BILLION",
                period_label="Q3 FY27",
                gaap_basis="GAAP",
                is_explicitly_labeled_non_gaap=False,
                confidence=0.98,
            )
        ],
    )
    (extractions_dir / "NVDA_Q3_FY27_claims.json").write_text(
        json.dumps({"model_id": "gemini-3.5-flash-lite", "slides": [slide3_claims.model_dump()]}),
        encoding="utf-8",
    )

    benchmarks_path.write_text(
        json.dumps(
            {
                "dataset": {"companies": 4, "real_claims": 27, "combined_claims": 42},
                "retrieval": {"num_queries": 18, "retrievers": []},
                "real_27": {},
                "combined_42": {},
                "perturbation_breakdown": {},
                "systems": {},
            }
        ),
        encoding="utf-8",
    )

    return ApiSettings(
        duckdb_path=duck_path,
        sqlite_path=sqlite_path,
        slides_dir=slides_dir,
        layout_dir=layout_dir,
        extractions_dir=extractions_dir,
        audits_dir=audits_dir,
        perturbed_dir=perturbed_dir,
        uploads_dir=uploads_dir,
        benchmarks_path=benchmarks_path,
        telemetry_path=telemetry_path,
        qdrant_url="http://127.0.0.1:59999",
        enable_live_upload=False,
    )


def _parse_sse_blocks(text: str) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def test_api_health_decks_audit_filters_and_lazy_onnx(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    settings = _seed_api_workspace(tmp_path)
    app = create_app(settings)

    with TestClient(app) as client:
        # ONNX detector must stay unloaded at boot for lean memory
        assert app.state.audit_service._layout_detector is None

        health_r = client.get("/api/health")
        assert health_r.status_code == 200
        health = HealthResponse.model_validate(health_r.json())
        assert health.status == "ok"
        assert health.duckdb_ready is True
        assert health.sqlite_ready is True
        assert health.qdrant_reachable is False
        assert health.langfuse_enabled is False
        assert health.available_decks == 2
        assert health.live_upload_enabled is False

        decks_r = client.get("/api/decks")
        assert decks_r.status_code == 200
        decks = DecksResponse.model_validate(decks_r.json())
        assert [d.deck_id for d in decks.decks] == ["NVDA_Q3_FY27", "PERTURBED"]
        assert decks.decks[0].high_severity_count == 1
        assert decks.decks[1].source_kind == "PERTURBED"

        audit_full = client.get("/api/decks/NVDA_Q3_FY27/audit")
        assert audit_full.status_code == 200
        parsed_full = DeckAuditResponse.model_validate(audit_full.json())
        assert parsed_full.total_claims == 2
        assert parsed_full.filtered_claims == 2
        assert parsed_full.verdicts[0].image_url == "/api/decks/NVDA_Q3_FY27/slides/3"

        pert_full = client.get("/api/decks/PERTURBED/audit")
        assert pert_full.status_code == 200
        parsed_pert = DeckAuditResponse.model_validate(pert_full.json())
        assert parsed_pert.verdicts[0].image_url == "/api/perturbed/pert_digit_nvda_01.png"
        assert parsed_pert.verdicts[0].perturbation_category == "digit_mutation"

        cov_r = client.get("/api/filings/coverage")
        assert cov_r.status_code == 200
        cov = FilingsCoverageResponse.model_validate(cov_r.json())
        assert cov.total_companies == 1
        assert cov.issuers[0].ticker == "NVDA"
        assert cov.issuers[0].xbrl_facts_count == 1
        assert cov.issuers[0].deck_id == "NVDA_Q3_FY27"

        audit_high = client.get("/api/decks/NVDA_Q3_FY27/audit", params={"severity": "HIGH"})
        assert audit_high.status_code == 200
        parsed_high = DeckAuditResponse.model_validate(audit_high.json())
        assert parsed_high.filtered_claims == 1
        assert parsed_high.verdicts[0].verdict == "ARITHMETIC_ERROR"

        audit_slide = client.get("/api/decks/NVDA_Q3_FY27/audit", params={"slide_index": 3})
        assert audit_slide.status_code == 200
        parsed_slide = DeckAuditResponse.model_validate(audit_slide.json())
        assert parsed_slide.filtered_claims == 1
        assert parsed_slide.verdicts[0].verdict == "BENIGN_ROUNDING"


def test_slide_image_serving_and_path_traversal_protection(tmp_path: Path) -> None:
    settings = _seed_api_workspace(tmp_path)
    app = create_app(settings)

    with TestClient(app) as client:
        ok_slide = client.get("/api/decks/NVDA_Q3_FY27/slides/3")
        assert ok_slide.status_code == 200
        assert ok_slide.headers["content-type"] == "image/png"
        assert "max-age=86400" in ok_slide.headers["cache-control"]

        ok_pert = client.get("/api/perturbed/pert_digit_nvda_01.png")
        assert ok_pert.status_code == 200
        assert ok_pert.headers["content-type"] == "image/png"

        # Path traversal & invalid identifiers must return 400 or 404
        assert client.get("/api/perturbed/../../.env").status_code in {400, 404}
        assert client.get("/api/perturbed/..%2F..%2F.env").status_code == 400
        assert client.get("/api/decks/bad..deck/slides/1").status_code == 400
        assert client.get("/api/decks/NVDA_Q3_FY27/slides/999").status_code == 404


def test_sse_stream_telemetry_and_benchmarks(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    settings = _seed_api_workspace(tmp_path)
    app = create_app(settings)

    with TestClient(app) as client:
        bench_r = client.get("/api/benchmarks")
        assert bench_r.status_code == 200
        assert bench_r.json()["dataset"]["real_claims"] == 27

        sse_r = client.get("/api/audits/NVDA_Q3_FY27/stream", params={"slide_index": 3})
        assert sse_r.status_code == 200
        assert "text/event-stream" in sse_r.headers["content-type"]
        events = _parse_sse_blocks(sse_r.text)
        assert [name for name, _ in events] == [
            "audit_started",
            "verdict_ready",
            "audit_complete",
        ]
        assert events[1][1]["verdict"]["verdict"] == "BENIGN_ROUNDING"  # type: ignore[index]

        ops_r = client.get("/api/ops/metrics")
        assert ops_r.status_code == 200
        ops = OpsMetricsResponse.model_validate(ops_r.json())
        assert ops.total_runs == 1
        assert ops.total_claims_audited == 1
        assert ops.verdict_breakdown == {"BENIGN_ROUNDING": 1}
        assert ops.langfuse_enabled is False
        assert settings.telemetry_path.is_file()


def test_upload_endpoint_validation_and_disabled_gate(tmp_path: Path) -> None:
    disabled_settings = _seed_api_workspace(tmp_path / "disabled")
    with TestClient(create_app(disabled_settings)) as client_disabled:
        resp_503 = client_disabled.post(
            "/api/audits/upload",
            data={"ticker": "NVDA", "max_slides": "2"},
            files={"file": ("deck.pdf", b"%PDF-1.4 dummy", "application/pdf")},
        )
        assert resp_503.status_code == 503

    base_enabled = _seed_api_workspace(tmp_path / "enabled")
    enabled_settings = ApiSettings(
        duckdb_path=base_enabled.duckdb_path,
        sqlite_path=base_enabled.sqlite_path,
        slides_dir=base_enabled.slides_dir,
        layout_dir=base_enabled.layout_dir,
        extractions_dir=base_enabled.extractions_dir,
        audits_dir=base_enabled.audits_dir,
        perturbed_dir=base_enabled.perturbed_dir,
        uploads_dir=base_enabled.uploads_dir,
        benchmarks_path=base_enabled.benchmarks_path,
        telemetry_path=base_enabled.telemetry_path,
        enable_live_upload=True,
    )
    with TestClient(create_app(enabled_settings)) as client_enabled:
        bad_ext = client_enabled.post(
            "/api/audits/upload",
            data={"ticker": "NVDA"},
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_ext.status_code == 400

        bad_hdr = client_enabled.post(
            "/api/audits/upload",
            data={"ticker": "NVDA"},
            files={"file": ("fake.pdf", b"NOT_A_PDF", "application/pdf")},
        )
        assert bad_hdr.status_code == 400

        too_big = client_enabled.post(
            "/api/audits/upload",
            data={"ticker": "NVDA"},
            files={"file": ("huge.pdf", b"%PDF-" + (b"x" * (16 * 1024 * 1024)), "application/pdf")},
        )
        assert too_big.status_code == 413


def test_audit_tracer_noop_fallback_and_jsonl_summary(tmp_path: Path) -> None:
    tpath = tmp_path / "ops" / "telemetry.jsonl"
    tracer = AuditTracer(telemetry_path=tpath, env={})
    assert tracer.langfuse_enabled is False

    with tracer.trace_audit_run(deck_id="META_Q3_2026", ticker="META", mode="audit") as run:
        run.add_tokens(prompt_tokens=300, completion_tokens=80)
        with tracer.trace_span(name="xbrl_lookup", metadata={"concept": "Revenues"}) as sp:
            sp.update(output={"matched": True})
        with tracer.trace_claim(
            deck_id="META_Q3_2026",
            ticker="META",
            claim_id="m1",
            cached=True,
        ) as c1:
            c1.record(verdict="VERIFIED_MATCH", severity="INFO", hops_used=0)
        with tracer.trace_claim(
            deck_id="META_Q3_2026",
            ticker="META",
            claim_id="m2",
            cached=False,
        ) as c2:
            c2.record(verdict="ARITHMETIC_ERROR", severity="HIGH", hops_used=2)

    summary = tracer.get_ops_summary()
    assert summary["total_runs"] == 1
    assert summary["total_claims_audited"] == 2
    assert summary["verdict_breakdown"] == {"ARITHMETIC_ERROR": 1, "VERIFIED_MATCH": 1}
    assert summary["hop_distribution"] == {"0": 1, "2": 1}
    assert summary["cache_hit_rate"] == 0.5
    assert summary["cumulative_tokens"] == {
        "prompt_tokens": 300,
        "completion_tokens": 80,
        "total_tokens": 380,
    }
    assert summary["langfuse_enabled"] is False
