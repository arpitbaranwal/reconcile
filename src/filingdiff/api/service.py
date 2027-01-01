"""Lean service layer managing FilingDiff stores, SSE reconciliation, and safe image serving."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import os
import re
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pymupdf
from fastapi import HTTPException
from PIL import Image

from filingdiff.api.schemas import (
    AuditedClaimItem,
    DeckAuditResponse,
    DecksResponse,
    DeckSummary,
    FilingsCoverageResponse,
    HealthResponse,
    IssuerCoverageItem,
    OpsMetricsResponse,
    SlideMetadataItem,
    UploadAuditResponse,
)
from filingdiff.deck.render import DeckManifest, SlideManifestEntry
from filingdiff.ingest.live_edgar import LiveSecEdgarClient
from filingdiff.ingest.live_upload import (
    LiveUploadConfig,
    LiveUploadError,
    LiveUploadManager,
    default_uploads_dir,
    parse_session_deck_id,
)
from filingdiff.ops.tracing import DEFAULT_TELEMETRY_PATH, AuditTracer
from filingdiff.reconcile.graph import ReconciliationEngine
from filingdiff.reconcile.hybrid_retrieval import HybridRetriever
from filingdiff.reconcile.schemas import AuditVerdict
from filingdiff.reconcile.xbrl_matcher import XBRLMatcher
from filingdiff.sec.store import SecTruthStore
from filingdiff.vision.extraction_schemas import ExtractedClaim, SlideExtractionResult

if TYPE_CHECKING:
    from filingdiff.vision.layout import HeronLayoutDetector

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_SAFE_PNG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}\.png$")
_SAFE_TICKER_RE = re.compile(r"^[A-Za-z0-9.-]{1,10}$")

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
DEFAULT_CORS_ORIGINS = ("http://localhost:3000", "http://127.0.0.1:3000")


def _parse_bool_env(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_cors_origins(value: str | None) -> tuple[str, ...]:
    if not value or not value.strip():
        return DEFAULT_CORS_ORIGINS
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return tuple(parts) if parts else DEFAULT_CORS_ORIGINS


def _get_package_version() -> str:
    try:
        return importlib.metadata.version("filingdiff")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"


@dataclass(frozen=True)
class ApiSettings:
    """Configuration for FilingDiff FastAPI runtime paths and feature flags."""

    duckdb_path: Path = Path("data/filingdiff.duckdb")
    sqlite_path: Path = Path("data/filingdiff_text.sqlite")
    slides_dir: Path = Path("data/slides")
    layout_dir: Path = Path("data/layout")
    extractions_dir: Path = Path("data/extractions")
    audits_dir: Path = Path("data/audits")
    perturbed_dir: Path = Path("data/eval_perturbed")
    uploads_dir: Path = Path("data/uploads")
    benchmarks_path: Path = Path("evals/ablation_results.json")
    model_dir: Path = Path("data/models/docling-layout-heron-onnx")
    extraction_cache_dir: Path = Path("data/extraction_cache")
    reconcile_cache_dir: Path = Path("data/reconcile_cache")
    telemetry_path: Path = DEFAULT_TELEMETRY_PATH
    qdrant_url: str = "http://localhost:6333"
    enable_live_upload: bool = False
    cors_origins: tuple[str, ...] = field(default=DEFAULT_CORS_ORIGINS)
    version: str = field(default_factory=_get_package_version)
    live_uploads_root: Path = field(default_factory=default_uploads_dir)
    max_upload_mb: int = 15
    max_live_slides_per_run: int = 5
    session_ttl_seconds: int = 3600
    max_active_sessions: int = 5
    live_rate_limit_per_hour: int = 5

    @classmethod
    def from_env(cls) -> ApiSettings:
        """Build ``ApiSettings`` cleanly from process environment variables."""
        live_cfg = LiveUploadConfig.from_env()
        return cls(
            qdrant_url=os.environ.get("QDRANT_URL", "http://localhost:6333").strip(),
            enable_live_upload=live_cfg.enable_live_upload,
            cors_origins=_parse_cors_origins(os.environ.get("CORS_ORIGINS")),
            live_uploads_root=live_cfg.uploads_root,
            max_upload_mb=live_cfg.max_upload_mb,
            max_live_slides_per_run=live_cfg.max_live_slides_per_run,
            session_ttl_seconds=live_cfg.session_ttl_seconds,
            max_active_sessions=live_cfg.max_active_sessions,
            live_rate_limit_per_hour=live_cfg.rate_limit_per_hour,
        )


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    """Serialize one Server-Sent Events frame."""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


class AuditService:
    """Stateful application service coordinating Track A/B/C and LLMOps tracing."""

    def __init__(
        self,
        settings: ApiSettings,
        *,
        edgar_client: LiveSecEdgarClient | None = None,
        openai_client_factory: Any | None = None,
    ) -> None:
        self.settings = settings
        self.tracer = AuditTracer(settings.telemetry_path)
        self.store: SecTruthStore | None = None
        self.matcher: XBRLMatcher | None = None
        self.retriever: HybridRetriever | None = None
        self.engine: ReconciliationEngine | None = None
        self._layout_detector: HeronLayoutDetector | None = None
        self._audit_file_cache: dict[str, tuple[int, list[AuditVerdict]]] = {}
        self._manifest_cache: dict[str, tuple[int, DeckManifest]] = {}
        live_cfg = LiveUploadConfig(
            enable_live_upload=settings.enable_live_upload,
            max_upload_mb=settings.max_upload_mb,
            max_live_slides_per_run=settings.max_live_slides_per_run,
            session_ttl_seconds=settings.session_ttl_seconds,
            max_active_sessions=settings.max_active_sessions,
            rate_limit_per_hour=settings.live_rate_limit_per_hour,
            uploads_root=settings.live_uploads_root,
            gemini_model=(os.environ.get("VLM_MODEL") or "gemini-3.5-flash-lite").strip(),
        )
        self.live_uploads = LiveUploadManager(
            live_cfg,
            edgar_client=edgar_client,
            openai_client_factory=openai_client_factory,
        )

    def startup(self) -> None:
        """Initialize lean SEC stores and deterministic graph without loading ONNX."""
        self.tracer = AuditTracer(self.settings.telemetry_path)
        duck_exists = self.settings.duckdb_path.is_file()
        sqlite_exists = self.settings.sqlite_path.is_file()
        if duck_exists and sqlite_exists:
            self.store = SecTruthStore(
                self.settings.duckdb_path,
                self.settings.sqlite_path,
                read_only=True,
            )
            self.matcher = XBRLMatcher(self.store)
            self.retriever = HybridRetriever(
                self.store,
                slides_dir=self.settings.slides_dir,
                extractions_dir=self.settings.extractions_dir,
                enable_visual=False,
            )
            self.engine = ReconciliationEngine(
                matcher=self.matcher,
                retriever=self.retriever,
                max_hops=2,
                enable_llm_hop2=False,
                reconcile_cache_dir=self.settings.reconcile_cache_dir,
            )

    def shutdown(self) -> None:
        """Close database handles and flush buffered observability spans."""
        if self.store is not None:
            self.store.close()
            self.store = None
        self.engine = None
        self._layout_detector = None
        self.tracer.shutdown()

    def _validate_deck_id(self, deck_id: str) -> str:
        clean = deck_id.strip()
        if not _SAFE_ID_RE.match(clean) or ".." in clean:
            raise HTTPException(status_code=400, detail="Invalid deck identifier")
        return clean

    def _validate_png_filename(self, filename: str) -> str:
        clean = filename.strip()
        if ".." in clean or "/" in clean or "\\" in clean or not _SAFE_PNG_RE.match(clean):
            raise HTTPException(status_code=400, detail="Invalid image filename")
        return clean

    def _load_manifest(self, deck_id: str) -> DeckManifest | None:
        mpath = self.settings.slides_dir / deck_id / "manifest.json"
        if not mpath.is_file():
            return None
        mtime = mpath.stat().st_mtime_ns
        cached = self._manifest_cache.get(deck_id)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        manifest = DeckManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
        self._manifest_cache[deck_id] = (mtime, manifest)
        return manifest

    def _load_audit_verdicts(self, deck_id: str) -> list[AuditVerdict]:
        clean_id = self._validate_deck_id(deck_id)
        apath = (self.settings.audits_dir / f"{clean_id}_audit.json").resolve()
        base_audits = self.settings.audits_dir.resolve()
        if not apath.is_relative_to(base_audits):
            raise HTTPException(status_code=400, detail="Invalid deck identifier")
        if not apath.is_file():
            raise HTTPException(status_code=404, detail=f"Audit report not found for {clean_id}")

        mtime = apath.stat().st_mtime_ns
        cached = self._audit_file_cache.get(clean_id)
        if cached is not None and cached[0] == mtime:
            return cached[1]

        payload = json.loads(apath.read_text(encoding="utf-8"))
        verdicts = [AuditVerdict.model_validate(item) for item in payload.get("verdicts", [])]
        self._audit_file_cache[clean_id] = (mtime, verdicts)
        return verdicts

    def _load_layout_meta(
        self,
        deck_id: str,
    ) -> tuple[dict[int, dict[str, str]], dict[int, dict[str, str]]]:
        lpath = self.settings.layout_dir / deck_id / "layout.json"
        if not lpath.is_file():
            return {}, {}
        data = json.loads(lpath.read_text(encoding="utf-8"))
        crops_by_slide: dict[int, dict[str, str]] = {}
        labels_by_slide: dict[int, dict[str, str]] = {}
        for s_obj in data.get("slides", []):
            s_idx = int(s_obj["slide_index"])
            c_map: dict[str, str] = {}
            l_map: dict[str, str] = {}
            for reg in s_obj.get("regions", []):
                rid = str(reg["region_id"])
                l_map[rid] = str(reg["label"])
                if reg.get("crop_path"):
                    c_map[rid] = str(reg["crop_path"])
            crops_by_slide[s_idx] = c_map
            labels_by_slide[s_idx] = l_map
        return crops_by_slide, labels_by_slide

    def _perturbed_artifact_stem(self, sub_deck_id: str) -> str | None:
        if not self.settings.perturbed_dir.is_dir():
            return None
        for png in sorted(self.settings.perturbed_dir.glob("*.png")):
            if sub_deck_id.endswith(png.stem):
                return png.stem
        return None

    def _perturbed_deck_index_map(self, verdicts: list[AuditVerdict]) -> dict[str, int]:
        """Assign stable 1-based gallery indices to distinct perturbed sub-decks."""
        ordered_sub_decks: list[str] = []
        seen: set[str] = set()
        for v in verdicts:
            if v.deck_id not in seen:
                seen.add(v.deck_id)
                ordered_sub_decks.append(v.deck_id)
        return {sub_id: idx for idx, sub_id in enumerate(ordered_sub_decks, start=1)}

    @staticmethod
    def _infer_perturbation_category(sub_deck_id: str) -> str | None:
        low = sub_deck_id.lower()
        if "pert_digit_" in low:
            return "digit_mutation"
        if "pert_strip_" in low:
            return "strip_non_gaap_label"
        if "pert_chart_" in low and "truncated" in low:
            return "synthetic_truncated_chart"
        if "pert_chart_" in low and "clean" in low:
            return "synthetic_clean_chart"
        return None

    def check_qdrant_reachable(self) -> bool:
        """Perform a quick non-blocking HTTP health probe against Qdrant."""
        url = f"{self.settings.qdrant_url.rstrip('/')}/readyz"
        try:
            resp = httpx.get(url, timeout=0.35)
            return resp.status_code == 200
        except (httpx.HTTPError, OSError):
            return False

    def _discover_deck_ids(self) -> list[str]:
        if not self.settings.audits_dir.is_dir():
            return []
        ids = [
            p.name.removesuffix("_audit.json")
            for p in sorted(self.settings.audits_dir.glob("*_audit.json"))
        ]
        real = [d for d in ids if d != "PERTURBED"]
        pert = [d for d in ids if d == "PERTURBED"]
        return [*real, *pert]

    def get_health(self) -> HealthResponse:
        """Build overall readiness and dependency status."""
        duck_ready = False
        sqlite_ready = False
        if self.store is not None:
            try:
                stats = self.store.get_stats()
                duck_ready = stats["filings"] >= 0
                sqlite_ready = stats["narrative_chunks"] >= 0
            except (OSError, RuntimeError, ValueError):
                duck_ready = False
                sqlite_ready = False

        available_decks = len(self._discover_deck_ids())
        overall_ok = duck_ready and sqlite_ready
        return HealthResponse(
            status="ok" if overall_ok else "degraded",
            duckdb_ready=duck_ready,
            sqlite_ready=sqlite_ready,
            qdrant_reachable=self.check_qdrant_reachable(),
            langfuse_enabled=self.tracer.langfuse_enabled,
            available_decks=available_decks,
            version=self.settings.version,
            live_upload_enabled=self.settings.enable_live_upload,
        )

    def list_decks(self) -> DecksResponse:
        """Return summary metrics for every available audited deck."""
        summaries: list[DeckSummary] = []
        for deck_id in self._discover_deck_ids():
            verdicts = self._load_audit_verdicts(deck_id)
            v_counts = dict(sorted(Counter(v.verdict for v in verdicts).items()))
            high_count = sum(1 for v in verdicts if v.severity == "HIGH")
            manifest = self._load_manifest(deck_id)
            is_pert = deck_id == "PERTURBED"

            if manifest is not None:
                ticker = manifest.ticker
                slide_count = manifest.page_count
                sha = manifest.deck_sha256
                slide_indices = [s.slide_index for s in manifest.slides]
            elif is_pert:
                idx_map = self._perturbed_deck_index_map(verdicts)
                tickers = {v.ticker for v in verdicts}
                ticker = next(iter(tickers)) if len(tickers) == 1 else "MULTI"
                slide_count = len(idx_map)
                sha = None
                slide_indices = list(range(1, slide_count + 1))
            else:
                tickers = {v.ticker for v in verdicts}
                ticker = next(iter(tickers)) if len(tickers) == 1 else "UNKNOWN"
                uniq_slides = sorted({v.slide_index for v in verdicts})
                slide_count = len(uniq_slides)
                sha = None
                slide_indices = uniq_slides

            summaries.append(
                DeckSummary(
                    deck_id=deck_id,
                    ticker=ticker,
                    slide_count=slide_count,
                    deck_sha256=sha,
                    source_kind="PERTURBED" if is_pert else "REAL",
                    total_claims=len(verdicts),
                    verdict_counts=v_counts,
                    high_severity_count=high_count,
                    slide_indices=slide_indices,
                )
            )
        return DecksResponse(decks=summaries, total_decks=len(summaries))

    def get_deck_audit(
        self,
        deck_id: str,
        *,
        verdict: str | None = None,
        severity: str | None = None,
        slide_index: int | None = None,
    ) -> DeckAuditResponse:
        """Load and optionally filter a deck's pre-computed or temporary session audit report."""
        clean_id = self._validate_deck_id(deck_id)
        try:
            session_id = parse_session_deck_id(clean_id)
        except LiveUploadError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        if session_id is not None:
            return self._get_session_deck_audit(
                session_id,
                verdict=verdict,
                severity=severity,
                slide_index=slide_index,
            )

        all_verdicts = self._load_audit_verdicts(clean_id)
        is_pert = clean_id == "PERTURBED"
        manifest = self._load_manifest(clean_id)

        verdict_filter = verdict.strip().upper() if verdict and verdict.strip() else None
        sev_filter = severity.strip().upper() if severity and severity.strip() else None

        pert_map = self._perturbed_deck_index_map(all_verdicts) if is_pert else {}
        sub_deck_image_urls: dict[str, str] = {}
        sub_deck_cats: dict[str, str | None] = {}
        if is_pert:
            for sub_id, idx in pert_map.items():
                stem = self._perturbed_artifact_stem(sub_id)
                sub_deck_image_urls[sub_id] = (
                    f"/api/perturbed/{stem}.png"
                    if stem
                    else f"/api/decks/{clean_id}/slides/{idx}"
                )
                sub_deck_cats[sub_id] = self._infer_perturbation_category(sub_id)

        filtered: list[AuditedClaimItem] = []
        for item in all_verdicts:
            if verdict_filter and item.verdict.upper() != verdict_filter:
                continue
            if sev_filter and item.severity.upper() != sev_filter:
                continue
            effective_slide = (
                pert_map.get(item.deck_id, item.slide_index) if is_pert else item.slide_index
            )
            if slide_index is not None and effective_slide != slide_index:
                continue
            item_img = (
                sub_deck_image_urls.get(item.deck_id, f"/api/decks/{clean_id}/slides/{effective_slide}")
                if is_pert
                else f"/api/decks/{clean_id}/slides/{effective_slide}"
            )
            filtered.append(
                AuditedClaimItem(
                    **item.model_dump(),
                    image_url=item_img,
                    display_slide_index=effective_slide,
                    perturbation_category=sub_deck_cats.get(item.deck_id) if is_pert else None,
                )
            )

        slides: list[SlideMetadataItem] = []
        if manifest is not None:
            per_slide_counts = Counter(v.slide_index for v in all_verdicts)
            for s in manifest.slides:
                slides.append(
                    SlideMetadataItem(
                        slide_index=s.slide_index,
                        width=s.width,
                        height=s.height,
                        image_url=f"/api/decks/{clean_id}/slides/{s.slide_index}",
                        claims_count=per_slide_counts.get(s.slide_index, 0),
                        source_deck_id=clean_id,
                    )
                )
            ticker = manifest.ticker
        elif is_pert:
            per_sub_counts = Counter(v.deck_id for v in all_verdicts)
            for sub_id, idx in pert_map.items():
                stem = self._perturbed_artifact_stem(sub_id)
                img_url = sub_deck_image_urls[sub_id]
                dims = self._read_png_dimensions(
                    self.settings.perturbed_dir / f"{stem}.png" if stem else None
                )
                slides.append(
                    SlideMetadataItem(
                        slide_index=idx,
                        width=dims[0] if dims else None,
                        height=dims[1] if dims else None,
                        image_url=img_url,
                        claims_count=per_sub_counts.get(sub_id, 0),
                        source_deck_id=sub_id,
                        label=stem or sub_id,
                        perturbation_category=sub_deck_cats.get(sub_id),
                    )
                )
            ticker = "MULTI"
        else:
            per_slide_counts = Counter(v.slide_index for v in all_verdicts)
            for idx in sorted(per_slide_counts):
                slides.append(
                    SlideMetadataItem(
                        slide_index=idx,
                        image_url=f"/api/decks/{clean_id}/slides/{idx}",
                        claims_count=per_slide_counts[idx],
                        source_deck_id=clean_id,
                    )
                )
            tickers = {v.ticker for v in all_verdicts}
            ticker = next(iter(tickers)) if len(tickers) == 1 else "UNKNOWN"

        return DeckAuditResponse(
            deck_id=clean_id,
            ticker=ticker,
            source_kind="PERTURBED" if is_pert else "REAL",
            total_claims=len(all_verdicts),
            filtered_claims=len(filtered),
            verdict_counts=dict(sorted(Counter(v.verdict for v in filtered).items())),
            severity_counts=dict(sorted(Counter(v.severity for v in filtered).items())),
            slides=slides,
            verdicts=filtered,
        )

    @staticmethod
    def _read_png_dimensions(png_path: Path | None) -> tuple[int, int] | None:
        if png_path is None or not png_path.is_file():
            return None
        with Image.open(png_path) as im:
            return im.size

    def _get_session_deck_audit(
        self,
        session_id: str,
        *,
        verdict: str | None = None,
        severity: str | None = None,
        slide_index: int | None = None,
    ) -> DeckAuditResponse:
        try:
            sdir = self.live_uploads.get_session_dir(session_id)
        except LiveUploadError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        apath = sdir / "audit.json"
        if not apath.is_file():
            raise HTTPException(status_code=404, detail=f"Audit not found for session {session_id}")

        payload = json.loads(apath.read_text(encoding="utf-8"))
        deck_id = f"session_{session_id}"
        all_verdicts = [AuditVerdict.model_validate(item) for item in payload.get("verdicts", [])]
        verdict_filter = verdict.strip().upper() if verdict and verdict.strip() else None
        sev_filter = severity.strip().upper() if severity and severity.strip() else None

        filtered: list[AuditedClaimItem] = []
        for item in all_verdicts:
            if verdict_filter and item.verdict.upper() != verdict_filter:
                continue
            if sev_filter and item.severity.upper() != sev_filter:
                continue
            if slide_index is not None and item.slide_index != slide_index:
                continue
            filtered.append(
                AuditedClaimItem(
                    **item.model_dump(),
                    image_url=f"/api/decks/{deck_id}/slides/{item.slide_index}",
                    display_slide_index=item.slide_index,
                    perturbation_category=None,
                )
            )

        slides: list[SlideMetadataItem] = []
        for s_meta in payload.get("slides", []):
            sidx = int(s_meta["slide_index"])
            slides.append(
                SlideMetadataItem(
                    slide_index=sidx,
                    width=s_meta.get("width"),
                    height=s_meta.get("height"),
                    image_url=f"/api/decks/{deck_id}/slides/{sidx}",
                    claims_count=int(s_meta.get("claims_count", 0)),
                    source_deck_id=deck_id,
                )
            )

        return DeckAuditResponse(
            deck_id=deck_id,
            ticker=str(payload.get("ticker") or "UNKNOWN"),
            source_kind="REAL",
            total_claims=len(all_verdicts),
            filtered_claims=len(filtered),
            verdict_counts=dict(sorted(Counter(v.verdict for v in filtered).items())),
            severity_counts=dict(sorted(Counter(v.severity for v in filtered).items())),
            slides=slides,
            verdicts=filtered,
        )

    def resolve_slide_image(self, deck_id: str, slide_index: int) -> Path:
        """Safely resolve a slide PNG path for a real deck, perturbed fixture, or session."""
        clean_id = self._validate_deck_id(deck_id)
        if slide_index < 1:
            raise HTTPException(status_code=400, detail="slide_index must be >= 1")

        try:
            session_id = parse_session_deck_id(clean_id)
        except LiveUploadError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        if session_id is not None:
            try:
                sdir = self.live_uploads.get_session_dir(session_id)
            except LiveUploadError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            slides_base = (sdir / "slides").resolve()
            candidate = (slides_base / f"slide_{slide_index:03d}.png").resolve()
            if not candidate.is_relative_to(slides_base):
                raise HTTPException(status_code=400, detail="Invalid slide path")
            if not candidate.is_file():
                raise HTTPException(
                    status_code=404,
                    detail=f"Slide {slide_index} not found for session {session_id}",
                )
            return candidate

        base_slides = self.settings.slides_dir.resolve()
        deck_dir = (self.settings.slides_dir / clean_id).resolve()
        if not deck_dir.is_relative_to(base_slides):
            raise HTTPException(status_code=400, detail="Invalid deck identifier")

        candidate = (deck_dir / f"slide_{slide_index:03d}.png").resolve()
        if candidate.is_relative_to(deck_dir) and candidate.is_file():
            return candidate

        if clean_id == "PERTURBED":
            verdicts = self._load_audit_verdicts("PERTURBED")
            idx_map = self._perturbed_deck_index_map(verdicts)
            match_sub = next((sid for sid, i in idx_map.items() if i == slide_index), None)
            if match_sub is not None:
                stem = self._perturbed_artifact_stem(match_sub)
                if stem is not None:
                    return self.resolve_perturbed_image(f"{stem}.png")

        if slide_index == 1:
            stem = self._perturbed_artifact_stem(clean_id)
            if stem is not None:
                return self.resolve_perturbed_image(f"{stem}.png")

        raise HTTPException(
            status_code=404,
            detail=f"Slide {slide_index} not found for deck {clean_id}",
        )

    def resolve_perturbed_image(self, filename: str) -> Path:
        """Safely resolve a perturbed fixture PNG filename under ``perturbed_dir``."""
        clean_name = self._validate_png_filename(filename)
        base_dir = self.settings.perturbed_dir.resolve()
        target = (self.settings.perturbed_dir / clean_name).resolve()
        if not target.is_relative_to(base_dir):
            raise HTTPException(status_code=400, detail="Path traversal rejected")
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Perturbed image not found: {clean_name}")
        return target

    def prepare_stream_inputs(
        self,
        deck_id: str,
        *,
        slide_index: int | None = None,
    ) -> dict[str, Any]:
        """Validate deck and load cached slide extractions prior to starting SSE."""
        clean_id = self._validate_deck_id(deck_id)
        if self.engine is None:
            raise HTTPException(
                status_code=503,
                detail="ReconciliationEngine unavailable: SEC databases not found",
            )

        ext_base = self.settings.extractions_dir.resolve()
        epath = (self.settings.extractions_dir / f"{clean_id}_claims.json").resolve()
        if not epath.is_relative_to(ext_base):
            raise HTTPException(status_code=400, detail="Invalid deck identifier")
        if not epath.is_file():
            raise HTTPException(status_code=404, detail=f"Extractions not found for {clean_id}")

        payload = json.loads(epath.read_text(encoding="utf-8"))
        slides_raw = payload.get("slides", [])
        is_pert = clean_id == "PERTURBED"
        crops_by_slide, labels_by_slide = self._load_layout_meta(clean_id)

        claim_jobs: list[dict[str, Any]] = []
        slide_tokens: dict[tuple[str, int], tuple[int, int, bool]] = {}

        for logical_idx, raw_s in enumerate(slides_raw, start=1):
            sres = SlideExtractionResult.model_validate(raw_s)
            if not sres.claims:
                continue
            effective_slide_idx = logical_idx if is_pert else sres.slide_index
            if slide_index is not None and effective_slide_idx != slide_index:
                continue

            sub_deck_id = sres.claims[0].deck_id
            pert_stem: str | None = None
            pert_cat: str | None = None
            if is_pert:
                pert_stem = self._perturbed_artifact_stem(sub_deck_id)
                pert_cat = self._infer_perturbation_category(sub_deck_id)
                img_path: Path | None = (
                    self.settings.perturbed_dir / f"{pert_stem}.png" if pert_stem else None
                )
            else:
                img_path = self.settings.slides_dir / sub_deck_id / f"slide_{sres.slide_index:03d}.png"

            slide_tokens[(sres.deck_id, sres.slide_index)] = (
                sres.prompt_tokens,
                sres.completion_tokens,
                bool(sres.cached),
            )
            reg_crops = crops_by_slide.get(sres.slide_index, {})
            reg_labels = labels_by_slide.get(sres.slide_index, {})
            for claim in sres.claims:
                claim_jobs.append(
                    {
                        "claim": claim,
                        "slide_claims": sres.claims,
                        "slide_image_path": img_path,
                        "region_crops": reg_crops,
                        "region_labels": reg_labels,
                        "cached_extraction": bool(sres.cached),
                        "perturbed_stem": pert_stem,
                        "display_slide_index": effective_slide_idx,
                        "perturbation_category": pert_cat,
                    }
                )

        if not claim_jobs:
            raise HTTPException(
                status_code=404,
                detail=f"No claims found for deck={clean_id} slide_index={slide_index}",
            )

        tickers = {job["claim"].ticker for job in claim_jobs}
        run_ticker = next(iter(tickers)) if len(tickers) == 1 else "MULTI"
        return {
            "deck_id": clean_id,
            "ticker": run_ticker,
            "slide_index": slide_index,
            "jobs": claim_jobs,
            "slide_tokens": slide_tokens,
        }

    async def stream_reconciliation(self, stream_ctx: dict[str, Any]) -> AsyncIterator[str]:
        """Yield SSE frames as LangGraph verifies each claim sequentially."""
        assert self.engine is not None
        deck_id: str = stream_ctx["deck_id"]
        ticker: str = stream_ctx["ticker"]
        slide_index: int | None = stream_ctx["slide_index"]
        jobs: list[dict[str, Any]] = stream_ctx["jobs"]
        slide_tokens: dict[tuple[str, int], tuple[int, int, bool]] = stream_ctx["slide_tokens"]
        total_claims = len(jobs)

        with self.tracer.trace_audit_run(
            deck_id=deck_id,
            ticker=ticker,
            mode="stream",
            cached=True,
            metadata={"slide_index": slide_index, "total_claims": total_claims},
        ) as run:
            for pt, ct, _ in slide_tokens.values():
                run.add_tokens(prompt_tokens=pt, completion_tokens=ct)

            yield _format_sse(
                "audit_started",
                {
                    "deck_id": deck_id,
                    "ticker": ticker,
                    "slide_index": slide_index,
                    "total_claims": total_claims,
                    "trace_id": run.trace_id,
                },
            )
            await asyncio.sleep(0)

            for seq_idx, job in enumerate(jobs, start=1):
                claim: ExtractedClaim = job["claim"]
                with self.tracer.trace_claim(
                    deck_id=claim.deck_id,
                    ticker=claim.ticker,
                    claim_id=claim.claim_id,
                    cached=bool(job["cached_extraction"]),
                    metadata={
                        "metric_name": claim.metric_name,
                        "slide_index": claim.slide_index,
                    },
                ) as cl_span:
                    verdict_obj = await asyncio.to_thread(
                        self.engine.reconcile_claim,
                        claim,
                        slide_claims=job["slide_claims"],
                        slide_image_path=job["slide_image_path"],
                        region_crops=job["region_crops"],
                        region_labels=job["region_labels"],
                    )
                    cl_span.record(
                        verdict=verdict_obj.verdict,
                        severity=verdict_obj.severity,
                        hops_used=verdict_obj.hops_used,
                        cached=bool(job["cached_extraction"]),
                    )

                yield _format_sse(
                    "verdict_ready",
                    {
                        "index": seq_idx,
                        "total": total_claims,
                        "trace_id": run.trace_id,
                        "claim_latency_ms": round(cl_span.latency_ms, 3),
                        "verdict": {
                            **verdict_obj.model_dump(),
                            "image_url": (
                                f"/api/perturbed/{job['perturbed_stem']}.png"
                                if job.get("perturbed_stem")
                                else f"/api/decks/{deck_id}/slides/{verdict_obj.slide_index}"
                            ),
                            "display_slide_index": job.get(
                                "display_slide_index", verdict_obj.slide_index
                            ),
                            "perturbation_category": job.get("perturbation_category"),
                        },
                    },
                )
                await asyncio.sleep(0)

            yield _format_sse(
                "audit_complete",
                {
                    "deck_id": deck_id,
                    "ticker": ticker,
                    "slide_index": slide_index,
                    "trace_id": run.trace_id,
                    "total_claims": run.claims_audited,
                    "verdict_counts": dict(sorted(run.verdict_counts.items())),
                    "hop_counts": dict(sorted(run.hop_counts.items())),
                    "total_latency_ms": round(sum(run.claim_latencies_ms), 3),
                },
            )

    def get_benchmarks(self) -> dict[str, Any]:
        """Serve ablation and retrieval benchmark report JSON."""
        bpath = self.settings.benchmarks_path
        if not bpath.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Benchmarks artifact not found at {bpath.as_posix()}",
            )
        return dict(json.loads(bpath.read_text(encoding="utf-8")))

    def get_ops_metrics(self) -> OpsMetricsResponse:
        """Return aggregated LLMOps metrics from local telemetry + Langfuse status."""
        return OpsMetricsResponse.model_validate(self.tracer.get_ops_summary())

    def get_filings_coverage(self) -> FilingsCoverageResponse:
        """Return live per-issuer SEC filings, XBRL fact, and deck audit coverage."""
        if self.store is None:
            raise HTTPException(status_code=503, detail="SEC Truth Store not initialized")

        decks_by_ticker = {
            d.ticker.upper(): d for d in self.list_decks().decks if d.source_kind == "REAL"
        }
        rows = self.store.get_issuer_coverage()
        issuers: list[IssuerCoverageItem] = []
        for row in rows:
            deck = decks_by_ticker.get(str(row["ticker"]).upper())
            issuers.append(
                IssuerCoverageItem(
                    **row,
                    deck_id=deck.deck_id if deck is not None else None,
                    deck_slide_count=deck.slide_count if deck is not None else 0,
                )
            )
        stats = self.store.get_stats()
        return FilingsCoverageResponse(
            total_companies=len(issuers),
            total_filings=stats["filings"],
            total_xbrl_facts=stats["xbrl_facts"],
            total_narrative_chunks=stats["narrative_chunks"],
            issuers=issuers,
        )

    def _get_or_load_layout_detector(self) -> HeronLayoutDetector:
        """Lazily load ONNX Heron weights only when live PDF upload runs."""
        if self._layout_detector is None:
            from filingdiff.vision.layout import HeronLayoutDetector

            self._layout_detector = HeronLayoutDetector(self.settings.model_dir)
        return self._layout_detector

    def audit_uploaded_pdf(
        self,
        *,
        pdf_bytes: bytes,
        filename: str,
        ticker: str,
        max_slides: int = 3,
    ) -> UploadAuditResponse:
        """Render up to ``max_slides`` pages from an uploaded PDF and run the full pipeline."""
        clean_ticker = ticker.strip().upper()
        if not _SAFE_TICKER_RE.match(clean_ticker):
            raise HTTPException(status_code=400, detail="Invalid ticker symbol")
        if self.engine is None:
            raise HTTPException(status_code=503, detail="SEC Truth Store not initialized")

        from filingdiff.vision.layout import (
            compute_padded_crop_bbox,
            crop_region,
            filter_financial_regions,
            is_extraction_crop_candidate,
            is_financial_slide,
        )
        from filingdiff.vision.vlm_extractor import (
            ExtractionCache,
            VLMClaimExtractor,
            resolve_provider_config,
        )

        try:
            vlm_cfg = resolve_provider_config()
        except ValueError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Live VLM extraction unavailable: {exc}",
            ) from exc

        clamped_max = max(1, min(int(max_slides), 5))
        file_hash = hashlib.sha256(pdf_bytes).hexdigest()[:12]
        deck_id = f"UPLOAD_{clean_ticker}_{file_hash}"
        deck_dir = self.settings.uploads_dir / deck_id
        crops_dir = deck_dir / "crops"
        deck_dir.mkdir(parents=True, exist_ok=True)
        crops_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = deck_dir / f"{file_hash}.pdf"
        pdf_path.write_bytes(pdf_bytes)

        detector = self._get_or_load_layout_detector()
        extractor = VLMClaimExtractor(
            vlm_cfg,
            cache=ExtractionCache(self.settings.extraction_cache_dir),
        )

        all_verdicts: list[AuditVerdict] = []
        slides_processed = 0

        with self.tracer.trace_audit_run(
            deck_id=deck_id,
            ticker=clean_ticker,
            mode="upload",
            cached=False,
            metadata={"filename": Path(filename).name, "max_slides": clamped_max},
        ) as run:
            slide_entries: list[tuple[SlideManifestEntry, Path]] = []
            with pymupdf.open(pdf_path) as doc:
                limit = min(len(doc), clamped_max)
                for idx in range(limit):
                    page = doc[idx]
                    pix = page.get_pixmap(dpi=150, alpha=False)
                    slide_idx = idx + 1
                    png_name = f"slide_{slide_idx:03d}.png"
                    png_path = deck_dir / png_name
                    pix.save(png_path)
                    slide_entries.append(
                        (
                            SlideManifestEntry(
                                slide_index=slide_idx,
                                image_filename=png_name,
                                width=int(pix.width),
                                height=int(pix.height),
                                text=page.get_text("text"),
                            ),
                            png_path,
                        )
                    )

            for meta, png_path in slide_entries:
                slides_processed += 1
                with (
                    Image.open(png_path).convert("RGB") as im,
                    self.tracer.trace_span(
                        name="layout_detect",
                        metadata={"deck_id": deck_id, "slide_index": meta.slide_index},
                    ),
                ):
                        raw_regs = detector.detect(
                            png_path,
                            deck_id=deck_id,
                            slide_index=meta.slide_index,
                            image=im,
                        )
                        filt_regs = filter_financial_regions(raw_regs, im.size)
                        if not is_financial_slide(filt_regs):
                            continue
                        reg_crops: dict[str, str] = {}
                        reg_labels: dict[str, str] = {}
                        for reg in filt_regs:
                            reg_labels[reg.region_id] = reg.label
                            if is_extraction_crop_candidate(reg):
                                pad = 0.025 if reg.is_kpi_callout else 0.015
                                _, crop_norm = compute_padded_crop_bbox(
                                    reg.bbox_px,
                                    im.size,
                                    padding_ratio=pad,
                                )
                                crop_out = crops_dir / f"{reg.region_id}.png"
                                cw, ch = crop_region(
                                    png_path,
                                    reg,
                                    crop_out,
                                    padding_ratio=pad,
                                    image=im,
                                )
                                reg.crop_path = crop_out.as_posix()
                                reg.crop_size = [cw, ch]
                                reg.crop_bbox_xyxy = crop_norm
                                reg_crops[reg.region_id] = crop_out.as_posix()

                ext_res = extractor.extract_slide(
                    deck_id=deck_id,
                    ticker=clean_ticker,
                    slide_index=meta.slide_index,
                    slide_image_path=png_path,
                    regions=filt_regs,
                )
                run.add_tokens(
                    prompt_tokens=ext_res.prompt_tokens,
                    completion_tokens=ext_res.completion_tokens,
                )
                for claim in ext_res.claims:
                    with self.tracer.trace_claim(
                        deck_id=deck_id,
                        ticker=clean_ticker,
                        claim_id=claim.claim_id,
                        cached=ext_res.cached,
                    ) as cl_span:
                        v_obj = self.engine.reconcile_claim(
                            claim,
                            slide_claims=ext_res.claims,
                            slide_image_path=png_path,
                            region_crops=reg_crops,
                            region_labels=reg_labels,
                        )
                        cl_span.record(
                            verdict=v_obj.verdict,
                            severity=v_obj.severity,
                            hops_used=v_obj.hops_used,
                            cached=ext_res.cached,
                        )
                    all_verdicts.append(v_obj)

            trace_id = run.trace_id

        verdict_counts = dict(sorted(Counter(v.verdict for v in all_verdicts).items()))
        return UploadAuditResponse(
            deck_id=deck_id,
            ticker=clean_ticker,
            slides_processed=slides_processed,
            total_claims=len(all_verdicts),
            verdict_counts=verdict_counts,
            trace_id=trace_id,
            verdicts=all_verdicts,
            metadata={"max_slides": clamped_max, "filename": Path(filename).name},
        )
