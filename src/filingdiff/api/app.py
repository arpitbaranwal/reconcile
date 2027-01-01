"""FastAPI application factory and REST + SSE route definitions for Reconcile."""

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
    InspectPdfResponse,
    OpsMetricsResponse,
    SessionDeleteResponse,
    TickerMatchItem,
    TickerSearchResponse,
    UploadAuditResponse,
)
from filingdiff.api.service import MAX_UPLOAD_BYTES, ApiSettings, AuditService
from filingdiff.ingest.live_edgar import SecEdgarError
from filingdiff.ingest.live_upload import LiveUploadError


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
        title="Reconcile API",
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

    @application.get("/api/tickers/search", response_model=TickerSearchResponse)
    async def search_tickers(
        request: Request,
        q: str = Query(default="", min_length=1, max_length=64),
    ) -> TickerSearchResponse:
        """Return top 8 matching US public company tickers from cached SEC company_tickers.json."""
        svc = _get_service(request)
        try:
            matches = await svc.live_uploads.edgar_client.search_tickers(q, limit=8)
        except SecEdgarError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        return TickerSearchResponse(
            query=q.strip(),
            results=[TickerMatchItem(**m.model_dump()) for m in matches],
        )

    @application.post("/api/uploads/inspect", response_model=InspectPdfResponse)
    async def inspect_upload_pdf(
        request: Request,
        file: Annotated[UploadFile, File(...)],
    ) -> InspectPdfResponse:
        """Stage 1: validate uploaded PDF and return low-res preview thumbnails."""
        svc = _get_service(request)
        if not svc.settings.enable_live_upload:
            raise HTTPException(
                status_code=403,
                detail="Live uploads are disabled on this deployment.",
            )

        client_ip = request.client.host if request.client else "unknown"
        try:
            svc.live_uploads.rate_limiter.check_and_record(client_ip)
        except LiveUploadError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        max_bytes = svc.live_uploads.config.max_upload_bytes
        chunks: list[bytes] = []
        total_read = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded PDF exceeds {svc.live_uploads.config.max_upload_mb} MB limit.",
                )
            chunks.append(chunk)

        pdf_bytes = b"".join(chunks)
        try:
            return svc.live_uploads.inspect_pdf(
                pdf_bytes,
                filename=(file.filename or "upload.pdf").strip(),
            )
        except LiveUploadError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @application.get("/api/uploads/{draft_id}/analyze")
    async def analyze_upload_stream(
        request: Request,
        draft_id: str,
        ticker: str = Query(..., min_length=1, max_length=12),
        slides: str = Query(..., min_length=1, max_length=64),
    ) -> StreamingResponse:
        """Stage 2: SSE live SEC fetch, slide rendering, Gemini extraction, and Track C audit."""
        svc = _get_service(request)
        if not svc.settings.enable_live_upload:
            raise HTTPException(
                status_code=403,
                detail="Live uploads are disabled on this deployment.",
            )

        client_ip = request.client.host if request.client else "unknown"
        try:
            svc.live_uploads.rate_limiter.check_and_record(client_ip)
        except LiveUploadError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        # Strictly read BYOK key from request header; never log or persist it.
        byok_key = request.headers.get("X-Gemini-Api-Key")

        return StreamingResponse(
            svc.live_uploads.stream_live_audit(
                draft_id=draft_id,
                ticker=ticker,
                raw_slides=slides,
                byok_gemini_key=byok_key,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.delete("/api/sessions/{session_id}", response_model=SessionDeleteResponse)
    def delete_session(request: Request, session_id: str) -> SessionDeleteResponse:
        """Delete a temporary upload audit session immediately."""
        svc = _get_service(request)
        try:
            deleted = svc.live_uploads.delete_session(session_id)
        except LiveUploadError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return SessionDeleteResponse(deleted=True, session_id=session_id.lower())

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
