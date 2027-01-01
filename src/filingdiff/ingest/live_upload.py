"""Lightweight temporary PDF inspect, Gemini extraction, and Track C live audit pipeline."""

from __future__ import annotations

import base64
import gc
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import openai
import pymupdf
from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from filingdiff.api.schemas import (
    AuditedClaimItem,
    InspectPdfResponse,
    ThumbnailPreviewItem,
)
from filingdiff.ingest.live_edgar import LiveSecEdgarClient, SecEdgarError
from filingdiff.reconcile.graph import ReconciliationEngine
from filingdiff.reconcile.hybrid_retrieval import HybridRetriever
from filingdiff.reconcile.schemas import AuditVerdict
from filingdiff.reconcile.xbrl_matcher import XBRLMatcher
from filingdiff.sec.store import SecTruthStore
from filingdiff.vision.extraction_schemas import (
    ChartBarItem,
    ExtractedClaim,
    SlideExtractionResult,
    make_extracted_claim_id,
)

_HEX_ID_RE = re.compile(r"^[0-9a-f]{16,32}$")
_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)

LIVE_PROMPT_VERSION = "live-v1"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

LIVE_EXTRACTION_SYSTEM_PROMPT = """\
You are a strict financial Vision-Language extractor auditing one investor presentation slide.
You receive ONE rendered slide image and a compact native PDF text snippet for grounding only.

RULES:
1. Extract EVERY visible numerical financial metric, GAAP/Non-GAAP figure, operational KPI,
   and guidance figure on the slide (do NOT invent values or use outside knowledge).
2. Preserve exact printed scalar magnitude and `scale`:
   - `$115.8B` -> `numeric_value: 115.8`, `unit: "USD"`, `scale: "BILLION"`
   - `($ in millions)` table showing `$86,676` -> `numeric_value: 86676.0`, `unit: "USD"`, `scale: "MILLION"`
   - `$2.70` EPS -> `numeric_value: 2.7`, `unit: "USD_PER_SHARE"`, `scale: "ONE"`
   - `74.8%` -> `numeric_value: 74.8`, `unit: "PERCENT"`, `scale: "PERCENT"`
   - Parenthetical negatives like `$(4,129)` or `(14%)` MUST be negative floats.
3. Provide a tight normalized `bbox_xyxy` `[x1, y1, x2, y2]` in 0.0..1.0 coordinates around each
   printed figure/cell/label on the slide (where [0,0] is top-left and [1,1] is bottom-right).
4. Set `is_explicitly_labeled_non_gaap` to `true` ONLY when `"Non-GAAP"`, `"Adjusted"`, `"Adj."`,
   `"Free Cash Flow"`, or `"constant currency"` is literally visible on the slide for that figure.
5. Keep `raw_text` concise (< 60 chars). Return ONLY valid JSON matching this schema:
{
  "claims": [
    {
      "raw_text": "Q3 FY26 Revenue $65.0B",
      "metric_name": "Revenue",
      "numeric_value": 65.0,
      "unit": "USD | PERCENT | USD_PER_SHARE | COUNT | BPS | RATIO | OTHER",
      "scale": "ONE | THOUSAND | MILLION | BILLION | PERCENT | BPS",
      "period_label": "e.g. Q3 FY26, FY25, Q4 FY26 Outlook, or null",
      "gaap_basis": "GAAP | NON_GAAP | OPERATIONAL_KPI | GUIDANCE | UNSPECIFIED",
      "is_explicitly_labeled_non_gaap": false,
      "bbox_xyxy": [0.1, 0.2, 0.3, 0.28],
      "footnote_markers": [],
      "footnote_text": null,
      "chart_series": [],
      "confidence": 0.95
    }
  ],
  "slide_footnotes": []
}"""


def default_uploads_dir() -> Path:
    """Return cross-platform temporary uploads root (/tmp/reconcile_uploads on Linux/Docker)."""
    override = os.environ.get("RECONCILE_UPLOADS_DIR", "").strip()
    if override:
        return Path(override)
    if os.name != "nt":
        return Path("/tmp/reconcile_uploads")
    return Path(tempfile.gettempdir()) / "reconcile_uploads"


def _int_env(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key, "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def _bool_env(env: Mapping[str, str], key: str, default: bool = False) -> bool:
    raw = env.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class LiveUploadConfig:
    """Environment-configurable guardrails for temporary live PDF audits."""

    enable_live_upload: bool = False
    max_upload_mb: int = 15
    max_live_slides_per_run: int = 5
    session_ttl_seconds: int = 3600
    max_active_sessions: int = 5
    rate_limit_per_hour: int = 5
    uploads_root: Path = Path("/tmp/reconcile_uploads")
    gemini_model: str = "gemini-3.5-flash-lite"
    pace_interval_s: float = 4.5

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def drafts_dir(self) -> Path:
        return self.uploads_root / "drafts"

    @property
    def sessions_dir(self) -> Path:
        return self.uploads_root / "sessions"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LiveUploadConfig:
        src = os.environ if env is None else env
        return cls(
            enable_live_upload=_bool_env(src, "ENABLE_LIVE_UPLOAD", default=False),
            max_upload_mb=_int_env(src, "MAX_UPLOAD_MB", 15),
            max_live_slides_per_run=_int_env(src, "MAX_LIVE_SLIDES_PER_RUN", 5),
            session_ttl_seconds=_int_env(src, "SESSION_TTL_SECONDS", 3600),
            max_active_sessions=_int_env(src, "MAX_ACTIVE_SESSIONS", 5),
            rate_limit_per_hour=_int_env(src, "LIVE_UPLOAD_RATE_LIMIT_PER_HOUR", 5),
            uploads_root=default_uploads_dir(),
            gemini_model=(src.get("VLM_MODEL") or "gemini-3.5-flash-lite").strip(),
        )


class LiveUploadError(RuntimeError):
    """Structured error carrying an HTTP status code and optional BYOK hint."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        code: str = "LIVE_UPLOAD_ERROR",
        retry_with_byok: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.retry_with_byok = retry_with_byok


class _LiveClaimPayload(BaseModel):
    raw_text: str = Field(min_length=1)
    metric_name: str = Field(min_length=1)
    numeric_value: float
    unit: str = "USD"
    scale: str = "MILLION"
    period_label: str | None = None
    gaap_basis: str = "UNSPECIFIED"
    is_explicitly_labeled_non_gaap: bool = False
    bbox_xyxy: list[float] | None = None
    footnote_markers: list[str] = Field(default_factory=list)
    footnote_text: str | None = None
    chart_series: list[ChartBarItem] = Field(default_factory=list)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class _LiveSlidePayload(BaseModel):
    claims: list[_LiveClaimPayload] = Field(default_factory=list)
    slide_footnotes: list[str] = Field(default_factory=list)


def validate_hex_id(raw_id: str, label: str = "session_id") -> str:
    """Strictly validate a hex UUID token to block path-traversal attacks."""
    clean = raw_id.strip().lower()
    if not _HEX_ID_RE.match(clean):
        raise LiveUploadError(
            f"Invalid {label}: expected lowercase hex UUID.",
            status_code=400,
            code="INVALID_ID",
        )
    return clean


def parse_session_deck_id(deck_id: str) -> str | None:
    """Return hex session_id if ``deck_id`` has the form ``session_<hex>``, else None."""
    if not deck_id.startswith("session_"):
        return None
    suffix = deck_id.removeprefix("session_")
    return validate_hex_id(suffix, label="session_id")


def validate_pdf_bytes(pdf_bytes: bytes, *, max_bytes: int) -> None:
    """Enforce upload byte limit and ``%PDF-`` magic bytes."""
    if len(pdf_bytes) > max_bytes:
        mb = max_bytes // (1024 * 1024)
        raise LiveUploadError(
            f"Uploaded PDF exceeds the {mb} MB size limit.",
            status_code=413,
            code="PAYLOAD_TOO_LARGE",
        )
    if not pdf_bytes.startswith(b"%PDF-"):
        raise LiveUploadError(
            "Invalid file: uploaded content must start with the %PDF- header.",
            status_code=400,
            code="INVALID_PDF_MAGIC",
        )


def parse_slide_selection(
    raw_slides: str,
    *,
    page_count: int,
    max_slides: int,
) -> list[int]:
    """Parse and validate a comma-separated 1-based slide selection string."""
    parts = [p.strip() for p in raw_slides.split(",") if p.strip()]
    if not parts:
        raise LiveUploadError("Select at least 1 slide to audit.", status_code=400)
    selected: list[int] = []
    seen: set[int] = set()
    for part in parts:
        if not part.isdigit():
            raise LiveUploadError(f"Invalid slide number: {part!r}.", status_code=400)
        num = int(part)
        if num < 1 or num > page_count:
            raise LiveUploadError(
                f"Slide {num} is out of range (PDF has {page_count} pages).",
                status_code=400,
            )
        if num not in seen:
            seen.add(num)
            selected.append(num)
    if len(selected) > max_slides:
        raise LiveUploadError(
            f"Too many slides selected ({len(selected)}). Maximum is {max_slides} per run.",
            status_code=400,
        )
    return selected


def _clamp_bbox(raw: list[float] | None) -> list[float] | None:
    if not raw or len(raw) != 4:
        return None
    try:
        x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in raw)
    except (TypeError, ValueError):
        return None
    if x2 <= x1:
        x2 = min(1.0, x1 + 0.04)
    if y2 <= y1:
        y2 = min(1.0, y1 + 0.03)
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def _norm_unit(raw: str) -> Any:
    u = raw.strip().upper()
    if u in {"USD", "PERCENT", "USD_PER_SHARE", "COUNT", "BPS", "RATIO", "OTHER"}:
        return u
    if u in {"$", "DOLLARS"}:
        return "USD"
    if u in {"%", "PCT"}:
        return "PERCENT"
    if u in {"EPS", "PER_SHARE"}:
        return "USD_PER_SHARE"
    return "OTHER"


def _norm_scale(raw: str, unit: str) -> Any:
    s = raw.strip().upper()
    if s in {"ONE", "THOUSAND", "MILLION", "BILLION", "PERCENT", "BPS"}:
        return s
    if unit == "PERCENT":
        return "PERCENT"
    if unit == "BPS":
        return "BPS"
    if s in {"B", "BN", "BILLIONS"}:
        return "BILLION"
    if s in {"M", "MM", "MILLIONS"}:
        return "MILLION"
    if s in {"K", "THOUSANDS"}:
        return "THOUSAND"
    return "ONE"


def _norm_basis(raw: str) -> Any:
    b = raw.strip().upper().replace("-", "_")
    if b in {"GAAP", "NON_GAAP", "OPERATIONAL_KPI", "GUIDANCE", "UNSPECIFIED"}:
        return b
    return "UNSPECIFIED"


def _strip_json_fences(raw_text: str) -> str:
    txt = raw_text.strip()
    m = _FENCE_RE.match(txt)
    if m:
        return m.group(1).strip()
    return txt


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


class IpRateLimiter:
    """In-memory sliding-window per-IP rate limiter for live upload endpoints."""

    def __init__(self, max_requests: int = 5, window_seconds: int = 3600) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: dict[str, list[float]] = defaultdict(list)

    def check_and_record(self, client_ip: str) -> None:
        """Record a request for ``client_ip`` or raise HTTP 429 if limit exceeded."""
        key = client_ip.strip() or "unknown"
        now = time.time()
        cutoff = now - self.window_seconds
        with self._lock:
            recent = [ts for ts in self._hits[key] if ts > cutoff]
            if len(recent) >= self.max_requests:
                self._hits[key] = recent
                raise LiveUploadError(
                    f"Rate limit exceeded ({self.max_requests} live runs per hour per IP). "
                    "Please try again later.",
                    status_code=429,
                    code="RATE_LIMIT_EXCEEDED",
                )
            recent.append(now)
            self._hits[key] = recent


def _render_page_png_bytes(
    page: pymupdf.Page,
    *,
    max_edge: int,
) -> tuple[bytes, int, int]:
    """Render one PyMuPDF page to PNG bytes within ``max_edge`` and free pixmap immediately."""
    rect = page.rect
    longest = max(rect.width, rect.height, 1.0)
    scale = min(max_edge / longest, 2.5)
    matrix = pymupdf.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    try:
        png_bytes = pix.tobytes("png")
        width, height = int(pix.width), int(pix.height)
    finally:
        del pix
    return png_bytes, width, height


def _render_page_thumbnail_b64(
    page: pymupdf.Page,
    *,
    max_edge: int = 320,
    quality: int = 65,
) -> tuple[str, int, int]:
    """Render a tiny JPEG preview thumbnail one page at a time, releasing pixmap immediately."""
    rect = page.rect
    longest = max(rect.width, rect.height, 1.0)
    scale = max_edge / longest
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    try:
        width, height = int(pix.width), int(pix.height)
        im = Image.frombytes("RGB", (width, height), pix.samples)
    finally:
        del pix
    buf = io.BytesIO()
    try:
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    finally:
        im.close()
        del buf
    return f"data:image/jpeg;base64,{b64}", width, height


class LiveUploadManager:
    """Manages draft PDFs, TTL/LRU session eviction, Gemini extraction, and live Track C audits."""

    def __init__(
        self,
        config: LiveUploadConfig,
        *,
        edgar_client: LiveSecEdgarClient | None = None,
        openai_client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.config = config
        self.edgar_client = edgar_client or LiveSecEdgarClient()
        self._openai_client_factory = openai_client_factory or (
            lambda api_key: OpenAI(base_url=GEMINI_OPENAI_BASE_URL, api_key=api_key)
        )
        self.rate_limiter = IpRateLimiter(
            max_requests=config.rate_limit_per_hour,
            window_seconds=3600,
        )
        self._last_llm_ts = 0.0

    def _safe_subdir(self, parent: Path, hex_id: str, label: str) -> Path:
        clean = validate_hex_id(hex_id, label=label)
        base = parent.resolve()
        target = (parent / clean).resolve()
        if not target.is_relative_to(base):
            raise LiveUploadError("Path traversal rejected.", status_code=400, code="INVALID_ID")
        return target

    def cleanup_expired_sessions(self, *, reserve_for_new_session: bool = False) -> int:
        """Evict expired draft/session dirs and enforce ``max_active_sessions`` cap."""
        now = time.time()
        removed = 0
        for root in (self.config.drafts_dir, self.config.sessions_dir):
            if not root.is_dir():
                continue
            for child in list(root.iterdir()):
                if not child.is_dir():
                    continue
                try:
                    age = now - child.stat().st_mtime
                    if age > self.config.session_ttl_seconds:
                        shutil.rmtree(child, ignore_errors=True)
                        removed += 1
                except OSError:
                    continue

        if reserve_for_new_session and self.config.sessions_dir.is_dir():
            active = [
                p for p in self.config.sessions_dir.iterdir() if p.is_dir()
            ]
            active.sort(key=lambda p: p.stat().st_mtime)
            while len(active) >= self.config.max_active_sessions:
                oldest = active.pop(0)
                shutil.rmtree(oldest, ignore_errors=True)
                removed += 1
        return removed

    def inspect_pdf(self, pdf_bytes: bytes, *, filename: str = "upload.pdf") -> InspectPdfResponse:
        """Stage 1: validate PDF, render 320px JPEG thumbnails page-by-page, save draft PDF."""
        validate_pdf_bytes(pdf_bytes, max_bytes=self.config.max_upload_bytes)
        self.cleanup_expired_sessions()

        draft_id = uuid.uuid4().hex
        draft_dir = self._safe_subdir(self.config.drafts_dir, draft_id, label="draft_id")
        draft_dir.mkdir(parents=True, exist_ok=True)
        draft_pdf = draft_dir / "draft.pdf"
        draft_pdf.write_bytes(pdf_bytes)

        thumbnails: list[ThumbnailPreviewItem] = []
        try:
            with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
                page_count = int(doc.page_count)
                if page_count < 1:
                    raise LiveUploadError("PDF contains zero pages.", status_code=400)
                for idx in range(page_count):
                    page = doc[idx]
                    data_uri, w, h = _render_page_thumbnail_b64(page, max_edge=320, quality=65)
                    thumbnails.append(
                        ThumbnailPreviewItem(
                            slide_index=idx + 1,
                            width=w,
                            height=h,
                            data_url=data_uri,
                        )
                    )
        except LiveUploadError:
            shutil.rmtree(draft_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(draft_dir, ignore_errors=True)
            raise LiveUploadError(
                f"Unable to parse uploaded PDF ({filename}): {exc}",
                status_code=400,
                code="INVALID_PDF",
            ) from exc
        finally:
            gc.collect()

        return InspectPdfResponse(
            draft_id=draft_id,
            page_count=len(thumbnails),
            thumbnails=thumbnails,
        )

    def delete_session(self, session_id: str) -> bool:
        """Delete a temporary session directory immediately if it exists."""
        target = self._safe_subdir(self.config.sessions_dir, session_id, label="session_id")
        if not target.is_dir():
            return False
        shutil.rmtree(target, ignore_errors=True)
        return True

    def get_session_dir(self, session_id: str) -> Path:
        """Validate and return an existing session directory path."""
        self.cleanup_expired_sessions()
        target = self._safe_subdir(self.config.sessions_dir, session_id, label="session_id")
        if not target.is_dir():
            raise LiveUploadError(
                f"Temporary session '{session_id}' not found or expired.",
                status_code=404,
                code="SESSION_NOT_FOUND",
            )
        return target

    def _resolve_gemini_key(self, byok_key: str | None) -> str:
        # Never log or persist BYOK keys.
        if byok_key and byok_key.strip():
            return byok_key.strip()
        env_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if env_key:
            return env_key
        raise LiveUploadError(
            "No Gemini API key configured. Expand 'Advanced' to enter your own key "
            "or set GEMINI_API_KEY on the server.",
            status_code=401,
            code="MISSING_GEMINI_KEY",
            retry_with_byok=True,
        )

    def _extract_single_slide(
        self,
        *,
        client: Any,
        deck_id: str,
        ticker: str,
        slide_index: int,
        png_bytes: bytes,
        native_text: str,
    ) -> SlideExtractionResult:
        wait = self.config.pace_interval_s - (time.monotonic() - self._last_llm_ts)
        if wait > 0 and self._last_llm_ts > 0:
            time.sleep(wait)

        b64 = base64.b64encode(png_bytes).decode("ascii")
        compact_text = " ".join(native_text.split())[:1800]
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Company ticker: {ticker}\n"
                    f"Slide index: {slide_index}\n"
                    f"Native PDF text snippet (for grounding only): {compact_text or '(none)'}"
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            },
        ]

        last_exc: Exception | None = None
        response = None
        t0 = time.perf_counter()
        for attempt in range(2):
            try:
                self._last_llm_ts = time.monotonic()
                response = client.chat.completions.create(
                    model=self.config.gemini_model,
                    messages=[
                        {"role": "system", "content": LIVE_EXTRACTION_SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                break
            except (openai.RateLimitError, openai.APIConnectionError, openai.APIStatusError) as exc:
                last_exc = exc
                status = getattr(exc, "status_code", None)
                if attempt == 0 and (isinstance(exc, openai.RateLimitError) or status in {429, 503}):
                    time.sleep(2.5)
                    continue
                if isinstance(exc, openai.RateLimitError) or status == 429:
                    raise LiveUploadError(
                        "Gemini API quota/rate limit reached (HTTP 429). "
                        "Retry with your own Gemini API key in Advanced settings.",
                        status_code=429,
                        code="GEMINI_RATE_LIMIT",
                        retry_with_byok=True,
                    ) from exc
                raise LiveUploadError(
                    f"Gemini extraction request failed: {exc}",
                    status_code=502,
                    code="GEMINI_ERROR",
                ) from exc

        if response is None:
            raise LiveUploadError(
                f"Gemini extraction failed after retry: {last_exc}",
                status_code=502,
                code="GEMINI_ERROR",
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raw_content = response.choices[0].message.content or "{}"
        cleaned = _strip_json_fences(raw_content)
        try:
            payload = _LiveSlidePayload.model_validate_json(cleaned)
        except ValidationError as exc:
            raise LiveUploadError(
                f"Gemini returned invalid structured JSON for slide {slide_index}: {exc}",
                status_code=502,
                code="GEMINI_BAD_JSON",
            ) from exc

        claims: list[ExtractedClaim] = []
        for idx, item in enumerate(payload.claims):
            unit = _norm_unit(item.unit)
            scale = _norm_scale(item.scale, unit)
            basis = _norm_basis(item.gaap_basis)
            bbox = _clamp_bbox(item.bbox_xyxy)
            claim_id = make_extracted_claim_id(
                deck_id=deck_id,
                slide_index=slide_index,
                source_region_id=f"live_s{slide_index:03d}_{idx}",
                metric_name=item.metric_name,
                numeric_value=item.numeric_value,
                period_label=item.period_label,
                occurrence=idx,
            )
            claims.append(
                ExtractedClaim(
                    claim_id=claim_id,
                    deck_id=deck_id,
                    ticker=ticker,
                    slide_index=slide_index,
                    source_region_id=f"live_s{slide_index:03d}_{idx}",
                    bbox_xyxy=bbox,
                    raw_text=item.raw_text[:120],
                    metric_name=item.metric_name,
                    numeric_value=float(item.numeric_value),
                    unit=unit,
                    scale=scale,
                    period_label=item.period_label,
                    gaap_basis=basis,
                    is_explicitly_labeled_non_gaap=item.is_explicitly_labeled_non_gaap,
                    footnote_markers=item.footnote_markers,
                    footnote_text=item.footnote_text,
                    chart_series=item.chart_series,
                    confidence=item.confidence,
                )
            )

        usage = getattr(response, "usage", None)
        return SlideExtractionResult(
            deck_id=deck_id,
            slide_index=slide_index,
            model_id=self.config.gemini_model,
            prompt_version=LIVE_PROMPT_VERSION,
            claims=claims,
            slide_footnotes=payload.slide_footnotes,
            latency_ms=latency_ms,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            cached=False,
        )

    async def stream_live_audit(
        self,
        *,
        draft_id: str,
        ticker: str,
        raw_slides: str,
        byok_gemini_key: str | None = None,
    ) -> AsyncIterator[str]:
        """Stage 2 SSE generator: EDGAR fetch -> render -> Gemini extract -> Track C verify."""
        session_dir: Path | None = None
        try:
            clean_draft_id = validate_hex_id(draft_id, label="draft_id")
            draft_dir = self._safe_subdir(self.config.drafts_dir, clean_draft_id, label="draft_id")
            draft_pdf = draft_dir / "draft.pdf"
            if not draft_pdf.is_file():
                raise LiveUploadError(
                    "Draft PDF not found or expired. Please upload the PDF again.",
                    status_code=404,
                    code="DRAFT_NOT_FOUND",
                )

            gemini_key = self._resolve_gemini_key(byok_gemini_key)

            with pymupdf.open(str(draft_pdf)) as doc:
                page_count = int(doc.page_count)
            selected_slides = parse_slide_selection(
                raw_slides,
                page_count=page_count,
                max_slides=self.config.max_live_slides_per_run,
            )

            yield _format_sse(
                "status",
                {
                    "step": "resolve_ticker",
                    "message": f"Resolving {ticker.strip().upper()} with SEC EDGAR...",
                    "progress": 10,
                },
            )
            match = await self.edgar_client.resolve_ticker(ticker)

            self.cleanup_expired_sessions(reserve_for_new_session=True)
            session_id = uuid.uuid4().hex
            deck_id = f"session_{session_id}"
            session_dir = self._safe_subdir(
                self.config.sessions_dir, session_id, label="session_id"
            )
            slides_dir = session_dir / "slides"
            slides_dir.mkdir(parents=True, exist_ok=True)

            yield _format_sse(
                "status",
                {
                    "step": "fetch_edgar",
                    "message": (
                        f"Fetching recent 10-K/10-Q XBRL facts for "
                        f"{match.ticker} ({match.title})..."
                    ),
                    "progress": 25,
                },
            )
            summary = await self.edgar_client.build_session_truth_store(
                cik=match.cik_str,
                ticker=match.ticker,
                session_dir=session_dir,
            )

            gemini_client = self._openai_client_factory(gemini_key)
            slide_results: list[SlideExtractionResult] = []
            slide_dims: list[dict[str, Any]] = []

            for i, sidx in enumerate(selected_slides, start=1):
                pct = 35 + int((i - 1) / max(len(selected_slides), 1) * 35)
                yield _format_sse(
                    "status",
                    {
                        "step": "render_slides",
                        "message": f"Rendering slide {i}/{len(selected_slides)} (page {sidx})...",
                        "progress": pct,
                    },
                )
                with pymupdf.open(str(draft_pdf)) as doc:
                    page = doc[sidx - 1]
                    png_bytes, width, height = _render_page_png_bytes(page, max_edge=1280)
                    native_text = page.get_text("text") or ""

                out_png = slides_dir / f"slide_{sidx:03d}.png"
                out_png.write_bytes(png_bytes)

                yield _format_sse(
                    "status",
                    {
                        "step": "extract_claims",
                        "message": f"Extracting figures from slide {sidx} ({i}/{len(selected_slides)})...",
                        "progress": pct + 5,
                    },
                )
                sres = self._extract_single_slide(
                    client=gemini_client,
                    deck_id=deck_id,
                    ticker=match.ticker,
                    slide_index=sidx,
                    png_bytes=png_bytes,
                    native_text=native_text,
                )
                del png_bytes
                gc.collect()

                slide_results.append(sres)
                slide_dims.append(
                    {
                        "slide_index": sidx,
                        "width": width,
                        "height": height,
                        "claims_count": len(sres.claims),
                    }
                )
                yield _format_sse(
                    "slide_ready",
                    {
                        "slide_index": sidx,
                        "image_url": f"/api/decks/{deck_id}/slides/{sidx}",
                        "width": width,
                        "height": height,
                        "claims_extracted": len(sres.claims),
                    },
                )

            all_claims = [c for sr in slide_results for c in sr.claims]
            total_claims = len(all_claims)
            yield _format_sse(
                "status",
                {
                    "step": "verify_claims",
                    "message": (
                        f"Verifying {total_claims} figures against {summary.ticker} "
                        f"SEC XBRL statements..."
                    ),
                    "progress": 80,
                },
            )

            verdicts: list[AuditVerdict] = []
            with SecTruthStore(
                summary.facts_duckdb_path,
                summary.text_sqlite_path,
                read_only=True,
            ) as store:
                matcher = XBRLMatcher(store)
                retriever = HybridRetriever(
                    store,
                    slides_dir=session_dir / "slides_empty",
                    extractions_dir=session_dir / "extractions_empty",
                    enable_visual=False,
                )
                engine = ReconciliationEngine(
                    matcher=matcher,
                    retriever=retriever,
                    max_hops=2,
                    enable_llm_hop2=False,
                    reconcile_cache_dir=session_dir / "reconcile_cache",
                )

                idx_counter = 0
                for sres in slide_results:
                    img_path = slides_dir / f"slide_{sres.slide_index:03d}.png"
                    for claim in sres.claims:
                        idx_counter += 1
                        v = engine.reconcile_claim(
                            claim,
                            slide_image_path=img_path if img_path.is_file() else None,
                            slide_claims=sres.claims,
                        )
                        verdicts.append(v)
                        enriched = AuditedClaimItem(
                            **v.model_dump(),
                            image_url=f"/api/decks/{deck_id}/slides/{sres.slide_index}",
                            display_slide_index=sres.slide_index,
                            perturbation_category=None,
                        )
                        yield _format_sse(
                            "verdict_ready",
                            {
                                "index": idx_counter,
                                "total": total_claims,
                                "verdict": enriched.model_dump(),
                            },
                        )

            v_counts = dict(sorted(Counter(v.verdict for v in verdicts).items()))
            high_count = sum(1 for v in verdicts if v.severity == "HIGH")
            audit_payload = {
                "deck_id": deck_id,
                "session_id": session_id,
                "ticker": match.ticker,
                "company_name": summary.company_name,
                "cik": match.cik_str,
                "filings_count": summary.filings_count,
                "facts_count": summary.facts_count,
                "latest_period_end": summary.latest_period_end,
                "created_at": datetime.now(UTC).isoformat(),
                "total_claims": len(verdicts),
                "slides": slide_dims,
                "verdicts": [v.model_dump() for v in verdicts],
            }
            (session_dir / "audit.json").write_text(
                json.dumps(audit_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            # Remove draft PDF after successful session build to minimize /tmp footprint.
            shutil.rmtree(draft_dir, ignore_errors=True)
            gc.collect()

            yield _format_sse(
                "audit_complete",
                {
                    "session_id": session_id,
                    "deck_id": deck_id,
                    "ticker": match.ticker,
                    "company_name": summary.company_name,
                    "total_claims": len(verdicts),
                    "verdict_counts": v_counts,
                    "high_severity_count": high_count,
                    "slides_processed": len(selected_slides),
                },
            )
        except (LiveUploadError, SecEdgarError) as exc:
            if session_dir is not None and session_dir.is_dir():
                shutil.rmtree(session_dir, ignore_errors=True)
            code = getattr(exc, "code", "SEC_EDGAR_ERROR")
            retry_byok = bool(getattr(exc, "retry_with_byok", False))
            yield _format_sse(
                "error",
                {
                    "code": code,
                    "status_code": exc.status_code,
                    "message": str(exc),
                    "retry_with_byok": retry_byok,
                },
            )
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            if session_dir is not None and session_dir.is_dir():
                shutil.rmtree(session_dir, ignore_errors=True)
            yield _format_sse(
                "error",
                {
                    "code": "INTERNAL_ERROR",
                    "status_code": 500,
                    "message": f"Unexpected live audit error: {exc}",
                    "retry_with_byok": False,
                },
            )
