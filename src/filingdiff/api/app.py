"""FastAPI application factory and REST + SSE route definitions for FilingDiff."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from filingdiff.api.schemas import (
    DeckAuditResponse,
    DecksResponse,
    FilingsCoverageResponse,
    HealthResponse,
    OpsMetricsResponse,
    UploadAuditResponse,
)
from filingdiff.api.service import MAX_UPLOAD_BYTES, ApiSettings, AuditService


def _get_service(request: Request) -> AuditService:
    svc: AuditService | None = getattr(request.app.state, "audit_service", None)
    if svc is None:
        raise HTTPException(status_code=503, detail="Audit service not initialized")
    return svc


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    """Construct a configured FastAPI application instance."""
    load_dotenv()
    resolved = settings or ApiSettings.from_env()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        service = AuditService(resolved)
        service.startup()
        app_instance.state.audit_service = service
        try:
            yield
        finally:
            service.shutdown()

    application = FastAPI(
        title="FilingDiff API",
        version=resolved.version,
        description="Visual-numerical SEC presentation reconciliation & LLMOps API.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        """Report database, Qdrant, Langfuse, and upload readiness."""
        return _get_service(request).get_health()

    @application.get("/api/decks", response_model=DecksResponse)
    def list_decks(request: Request) -> DecksResponse:
        """List all audited investor decks and perturbed showcases."""
        return _get_service(request).list_decks()

    @application.get("/api/decks/{deck_id}/audit", response_model=DeckAuditResponse)
    def deck_audit(
        request: Request,
        deck_id: str,
        verdict: str | None = Query(default=None),
        severity: str | None = Query(default=None),
        slide_index: int | None = Query(default=None, ge=1),
    ) -> DeckAuditResponse:
        """Return pre-computed reconciliation verdicts and slide metadata for ``deck_id``."""
        return _get_service(request).get_deck_audit(
            deck_id,
            verdict=verdict,
            severity=severity,
            slide_index=slide_index,
        )

    @application.get("/api/decks/{deck_id}/slides/{slide_index}")
    def get_deck_slide_image(
        request: Request,
        deck_id: str,
        slide_index: int,
    ) -> FileResponse:
        """Serve rendered slide PNG safely with path-traversal protection."""
        target = _get_service(request).resolve_slide_image(deck_id, slide_index)
        return FileResponse(
            target,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @application.get("/api/perturbed/{filename:path}")
    def get_perturbed_slide_image(
        request: Request,
        filename: str,
    ) -> FileResponse:
        """Serve a synthetic or perturbed fixture PNG safely."""
        target = _get_service(request).resolve_perturbed_image(filename)
        return FileResponse(
            target,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @application.get("/api/audits/{deck_id}/stream")
    def stream_audit(
        request: Request,
        deck_id: str,
        slide_index: int | None = Query(default=None, ge=1),
    ) -> StreamingResponse:
        """Stream live LangGraph reconciliation verdicts over Server-Sent Events."""
        svc = _get_service(request)
        stream_ctx = svc.prepare_stream_inputs(deck_id, slide_index=slide_index)
        return StreamingResponse(
            svc.stream_reconciliation(stream_ctx),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get("/api/benchmarks")
    def benchmarks(request: Request) -> JSONResponse:
        """Return end-to-end 3-way ablation and Step 4 retrieval benchmarks."""
        data: dict[str, Any] = _get_service(request).get_benchmarks()
        return JSONResponse(content=data)

    @application.get("/api/ops/metrics", response_model=OpsMetricsResponse)
    def ops_metrics(request: Request) -> OpsMetricsResponse:
        """Return aggregated LLMOps run telemetry and Langfuse configuration state."""
        return _get_service(request).get_ops_metrics()

    @application.get("/api/filings/coverage", response_model=FilingsCoverageResponse)
    def filings_coverage(request: Request) -> FilingsCoverageResponse:
        """Return live DuckDB & SQLite SEC filing coverage stats across indexed issuers."""
        return _get_service(request).get_filings_coverage()

    @application.post("/api/audits/upload", response_model=UploadAuditResponse)
    async def upload_audit(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        ticker: Annotated[str, Form(...)],
        max_slides: Annotated[int, Form()] = 3,
    ) -> UploadAuditResponse:
        """Audit an uploaded presentation PDF up to ``max_slides`` when live upload is enabled."""
        svc = _get_service(request)
        if not svc.settings.enable_live_upload:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Live PDF upload is disabled on this deployment "
                    "(set ENABLE_LIVE_UPLOAD=true to enable)."
                ),
            )

        filename = (file.filename or "").strip()
        content_type = (file.content_type or "").lower()
        is_pdf_name = filename.lower().endswith(".pdf")
        is_pdf_mime = content_type in {"", "application/pdf", "application/octet-stream"}
        if not is_pdf_name or not is_pdf_mime:
            raise HTTPException(
                status_code=400,
                detail="Only .pdf files with application/pdf content type are accepted.",
            )

        chunks: list[bytes] = []
        total_read = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Uploaded PDF exceeds 15 MB limit.",
                )
            chunks.append(chunk)

        pdf_bytes = b"".join(chunks)
        if not pdf_bytes.startswith(b"%PDF"):
            raise HTTPException(status_code=400, detail="File is not a valid PDF header.")

        return svc.audit_uploaded_pdf(
            pdf_bytes=pdf_bytes,
            filename=filename,
            ticker=ticker,
            max_slides=max_slides,
        )

    return application


app = create_app()
