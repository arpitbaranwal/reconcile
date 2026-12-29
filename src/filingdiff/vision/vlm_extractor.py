"""Provider-agnostic OpenAI-compatible VLM claim extractor with rate limiting and caching."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import openai
from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from filingdiff.vision.extraction_schemas import (
    ExtractedClaim,
    SlideExtractionResult,
    VLMSlidePayload,
    make_extracted_claim_id,
)
from filingdiff.vision.layout import (
    HEADER_CONTEXT_LABELS,
    LayoutRegion,
    compute_padded_crop_bbox,
    is_extraction_crop_candidate,
)

PROMPT_VERSION = "v2"
DEFAULT_EXTRACTION_CACHE_DIR = Path("data/extraction_cache")

VLMProvider = Literal["gemini", "openrouter", "custom"]

_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)

EXTRACTION_SYSTEM_PROMPT = """\
You are a strict financial Vision-Language extractor auditing investor presentation slides.
You receive labeled image crops from ONE slide. Never invent, extrapolate, or use outside knowledge.

CRITICAL RULES:
1. Extract EVERY numerical financial metric, GAAP/Non-GAAP measure, operational KPI, guidance figure,
   and chart bar series visible across the provided crops.
2. Preserve exact printed scalar magnitude and specify the corresponding `scale`:
   - `$115.8B` -> `numeric_value: 115.8`, `unit: "USD"`, `scale: "BILLION"`
   - Table headed `($ in millions)` showing `$86,676` -> `numeric_value: 86676.0`, `unit: "USD"`, `scale: "MILLION"`
   - `$2.70` EPS -> `numeric_value: 2.7`, `unit: "USD_PER_SHARE"`, `scale: "ONE"`
   - `74.8%` -> `numeric_value: 74.8`, `unit: "PERCENT"`, `scale: "PERCENT"`
   - Parenthetical accounting negatives like `$(4,129)`, `$(2,120)`, or `(14%)` MUST be negative floats (`-4129.0`, `-2120.0`, `-14.0`).
3. Set `source_region_id` to the exact `region_id` printed above the crop containing that figure. Keep `raw_text` brief (<60 chars, e.g. `"Q3'26 Total Revenue $64,601M"`).
4. `is_explicitly_labeled_non_gaap` MUST be `true` ONLY if the slide title, section header, table header,
   row label, or legend literally displays a Non-GAAP qualifier such as `"Non-GAAP"`, `"Adjusted"`, `"Adj."`,
   `"Free Cash Flow"`, or `"constant currency"`. If a Non-GAAP metric appears WITHOUT such explicit label,
   set `is_explicitly_labeled_non_gaap: false`.
5. For dense multi-period historical tables (>4 historical periods) or multi-bar charts (>4 bars), represent each bar/period concisely as individual period claims (or summarize bar values in `chart_series` on ONE metric claim rather than duplicating bars both top-level and inside `chart_series`).
6. Summarize any bottom disclaimer/methodology text concisely (under 20 words per note; NEVER copy multi-sentence boilerplate paragraphs verbatim) in `slide_footnotes` and link markers (e.g. `["1", "*"]`).
7. Return ONLY valid JSON (no prose outside JSON) matching this structure:
{
  "claims": [
    {
      "source_region_id": "string or null",
      "raw_text": "concise label + value snippet",
      "metric_name": "normalized metric name (e.g. Revenue, Gross Profit, Diluted EPS, Free Cash Flow, Operating Income)",
      "numeric_value": 115.8,
      "unit": "USD | PERCENT | USD_PER_SHARE | COUNT | BPS | RATIO | OTHER",
      "scale": "ONE | THOUSAND | MILLION | BILLION | PERCENT | BPS",
      "period_label": "e.g. Q3 FY27, Q3'26, Q4 FY27 Outlook, or null",
      "gaap_basis": "GAAP | NON_GAAP | OPERATIONAL_KPI | GUIDANCE | UNSPECIFIED",
      "is_explicitly_labeled_non_gaap": false,
      "footnote_markers": [],
      "footnote_text": "concise summary or null",
      "chart_series": [{"label": "Q3 FY27", "value": 74.8, "unit": "PERCENT"}],
      "confidence": 0.95
    }
  ],
  "slide_footnotes": ["concise disclaimer summary"]
}"""


class VLMProviderConfig(BaseModel):
    """Resolved OpenAI-compatible VLM endpoint and rate-limit configuration."""

    provider: VLMProvider
    base_url: str
    api_key: str = Field(repr=False)
    model: str
    rpm_limit: int = Field(ge=1)
    supports_penalties: bool = False
    supports_json_object_mode: bool = True


@dataclass(frozen=True)
class PreparedCrop:
    """Single region image payload prepared for VLM inference."""

    region: LayoutRegion
    image_bytes: bytes
    image_sha256: str
    mime_type: str = "image/png"


def resolve_provider_config(
    *,
    provider: str | None = None,
    model: str | None = None,
    rpm_limit: int | None = None,
    env: Mapping[str, str] | None = None,
) -> VLMProviderConfig:
    """Resolve OpenAI-compatible client config for ``gemini``, ``openrouter``, or ``custom``."""
    src_env = os.environ if env is None else env
    raw_provider = (provider or src_env.get("VLM_PROVIDER") or "").strip().lower()
    if not raw_provider:
        if src_env.get("GEMINI_API_KEY"):
            raw_provider = "gemini"
        elif src_env.get("OPENROUTER_API_KEY"):
            raw_provider = "openrouter"
        elif src_env.get("VLM_BASE_URL"):
            raw_provider = "custom"
        else:
            raise ValueError(
                "No VLM provider configured. Set VLM_PROVIDER + GEMINI_API_KEY or "
                "OPENROUTER_API_KEY (or VLM_BASE_URL + VLM_MODEL) in .env."
            )

    if raw_provider == "gemini":
        api_key = src_env.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when VLM_PROVIDER='gemini'.")
        model_id = (model or src_env.get("VLM_MODEL") or "gemini-3.5-flash-lite").strip()
        default_rpm = 12 if "flash-lite" in model_id.lower() else 4
        return VLMProviderConfig(
            provider="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=api_key,
            model=model_id,
            rpm_limit=rpm_limit or default_rpm,
            supports_penalties=False,
            supports_json_object_mode=True,
        )

    if raw_provider == "openrouter":
        api_key = src_env.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is required when VLM_PROVIDER='openrouter'.")
        model_id = (
            model or src_env.get("VLM_MODEL") or "nvidia/nemotron-3.5-super-vl:free"
        ).strip()
        return VLMProviderConfig(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            model=model_id,
            rpm_limit=rpm_limit or 4,
            supports_penalties=True,
            supports_json_object_mode=True,
        )

    if raw_provider == "custom":
        base_url = src_env.get("VLM_BASE_URL", "").strip()
        if not base_url:
            raise ValueError("VLM_BASE_URL is required when VLM_PROVIDER='custom'.")
        model_id = (model or src_env.get("VLM_MODEL") or "").strip()
        if not model_id:
            raise ValueError("VLM_MODEL is required when VLM_PROVIDER='custom'.")
        api_key = src_env.get("VLM_API_KEY", "EMPTY").strip() or "EMPTY"
        return VLMProviderConfig(
            provider="custom",
            base_url=base_url,
            api_key=api_key,
            model=model_id,
            rpm_limit=rpm_limit or 60,
            supports_penalties=True,
            supports_json_object_mode=True,
        )

    raise ValueError(
        f"Unsupported VLM provider '{raw_provider}'. Choose one of: gemini, openrouter, custom."
    )


def build_completion_kwargs(
    config: VLMProviderConfig,
    messages: list[dict[str, Any]],
    *,
    use_json_object: bool = True,
) -> dict[str, Any]:
    """Build chat-completion kwargs omitting provider-unsupported penalty params."""
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 16384,
    }
    if use_json_object and config.supports_json_object_mode:
        kwargs["response_format"] = {"type": "json_object"}
    return kwargs


class RateLimiter:
    """Thread-safe minimum-interval rate limiter for free-tier RPM enforcement."""

    def __init__(
        self,
        rpm_limit: int,
        *,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        if rpm_limit <= 0:
            raise ValueError("rpm_limit must be positive")
        self.rpm_limit = rpm_limit
        self.min_interval_sec = 60.0 / float(rpm_limit)
        self._clock = clock or time.monotonic
        self._sleeper = sleeper or time.sleep
        self._lock = threading.Lock()
        self._last_call_ts: float | None = None

    def acquire(self) -> float:
        """Wait if necessary to respect RPM limit and return sleep duration in seconds."""
        with self._lock:
            now = self._clock()
            slept = 0.0
            if self._last_call_ts is not None:
                elapsed = now - self._last_call_ts
                wait = self.min_interval_sec - elapsed
                if wait > 0.0:
                    self._sleeper(wait)
                    slept = wait
            self._last_call_ts = self._clock()
            return slept


class ExtractionCache:
    """Deterministic SHA-256 content-addressed disk cache for slide VLM extractions."""

    def __init__(self, cache_dir: Path | str = DEFAULT_EXTRACTION_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_cache_key(
        *,
        deck_id: str,
        slide_index: int,
        crop_hashes: Sequence[tuple[str, str]],
        model_id: str,
        prompt_version: str = PROMPT_VERSION,
    ) -> str:
        """Compute deterministic cache key from crop byte hashes, model ID, and prompt version."""
        payload = json.dumps(
            {
                "deck_id": deck_id,
                "slide_index": slide_index,
                "crops": [[rid, h] for rid, h in crop_hashes],
                "model_id": model_id,
                "prompt_version": prompt_version,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def cache_path(self, cache_key: str) -> Path:
        """Return JSON file path for a given cache key."""
        return self.cache_dir / f"{cache_key}.json"

    def load(self, cache_key: str) -> SlideExtractionResult | None:
        """Load cached extraction result if present, marking ``cached=True``."""
        path = self.cache_path(cache_key)
        if not path.is_file():
            return None
        loaded = SlideExtractionResult.model_validate_json(path.read_text(encoding="utf-8"))
        return loaded.model_copy(update={"cached": True})

    def save(self, cache_key: str, result: SlideExtractionResult) -> Path:
        """Persist a validated slide extraction result cleanly."""
        path = self.cache_path(cache_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        to_store = result.model_copy(update={"cached": False})
        path.write_text(
            json.dumps(to_store.model_dump(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return path


def _encode_pil_png(img: Image.Image, max_edge: int) -> bytes:
    """Resize if larger than ``max_edge`` and encode as RGB PNG bytes."""
    cw, ch = img.size
    out = img
    if max(cw, ch) > max_edge:
        scale = max_edge / float(max(cw, ch))
        out = img.resize(
            (max(1, round(cw * scale)), max(1, round(ch * scale))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def prepare_slide_crop_inputs(
    *,
    deck_id: str,
    slide_index: int,
    slide_image_path: Path | str,
    regions: Sequence[LayoutRegion],
    max_edge: int = 1280,
) -> list[PreparedCrop]:
    """Select extraction + header context crops and encode bounded PNG bytes."""
    slide_path = Path(slide_image_path)
    primary = [r for r in regions if is_extraction_crop_candidate(r)]
    primary_ids = {r.region_id for r in primary}

    # Include up to 2 top-band slide title/header context crops so GAAP/Non-GAAP headers stay visible.
    header_context = sorted(
        (
            r
            for r in regions
            if r.region_id not in primary_ids
            and r.label in HEADER_CONTEXT_LABELS
            and r.bbox_xyxy[1] < 0.25
        ),
        key=lambda r: (r.bbox_xyxy[1], r.bbox_xyxy[0]),
    )[:2]

    selected: list[LayoutRegion] = [*header_context, *primary]
    prepared: list[PreparedCrop] = []

    with Image.open(slide_path).convert("RGB") as full_img:
        img_w, img_h = full_img.size
        if not selected:
            fallback_region = LayoutRegion(
                region_id=f"{deck_id}_s{slide_index:03d}_full",
                deck_id=deck_id,
                slide_index=slide_index,
                label="picture",
                score=1.0,
                bbox_xyxy=[0.0, 0.0, 1.0, 1.0],
                bbox_px=[0, 0, img_w, img_h],
            )
            img_bytes = _encode_pil_png(full_img, max_edge=max_edge)
            prepared.append(
                PreparedCrop(
                    region=fallback_region,
                    image_bytes=img_bytes,
                    image_sha256=hashlib.sha256(img_bytes).hexdigest(),
                )
            )
            return prepared

        for region in selected:
            crop_file = Path(region.crop_path) if region.crop_path else None
            if crop_file is not None and crop_file.is_file():
                with Image.open(crop_file).convert("RGB") as cropped:
                    img_bytes = (
                        crop_file.read_bytes()
                        if max(cropped.size) <= max_edge and crop_file.suffix.lower() == ".png"
                        else _encode_pil_png(cropped, max_edge=max_edge)
                    )
            else:
                pad_ratio = 0.025 if region.is_kpi_callout else 0.02
                scaled_px = [
                    round(region.bbox_xyxy[0] * img_w),
                    round(region.bbox_xyxy[1] * img_h),
                    round(region.bbox_xyxy[2] * img_w),
                    round(region.bbox_xyxy[3] * img_h),
                ]
                crop_px, _ = compute_padded_crop_bbox(
                    scaled_px,
                    (img_w, img_h),
                    padding_ratio=pad_ratio,
                )
                cropped = full_img.crop(tuple(crop_px))
                img_bytes = _encode_pil_png(cropped, max_edge=max_edge)

            prepared.append(
                PreparedCrop(
                    region=region,
                    image_bytes=img_bytes,
                    image_sha256=hashlib.sha256(img_bytes).hexdigest(),
                )
            )
    return prepared


def _strip_json_fences(raw_text: str) -> str:
    """Strip optional Markdown code fences and isolate JSON object text."""
    cleaned = raw_text.strip()
    match = _FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


def _extract_message_text(response: Any) -> str:
    """Extract text content from an OpenAI chat completion response."""
    choices = getattr(response, "choices", None) or []
    if not choices:
        raise ValueError("Empty choices returned by VLM completion")
    content = choices[0].message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(item.get("text", "")) if isinstance(item, dict) else str(getattr(item, "text", ""))
            for item in content
        ]
        return "".join(parts)
    raise ValueError(f"Unsupported message content type: {type(content)!r}")


def _hydrate_claims(
    payload: VLMSlidePayload,
    *,
    deck_id: str,
    ticker: str,
    slide_index: int,
    regions_by_id: Mapping[str, LayoutRegion],
) -> list[ExtractedClaim]:
    """Hydrate VLM claims with deterministic IDs and trusted LayoutRegion bboxes."""
    seen_counts: dict[tuple[str | None, str, float, str | None], int] = {}
    hydrated: list[ExtractedClaim] = []

    for item in payload.claims:
        matched_region = (
            regions_by_id.get(item.source_region_id)
            if item.source_region_id is not None
            else None
        )
        source_rid = matched_region.region_id if matched_region is not None else item.source_region_id
        bbox = list(matched_region.bbox_xyxy) if matched_region is not None else None

        dedup_key = (
            source_rid,
            item.metric_name.strip().lower(),
            item.numeric_value,
            (item.period_label or "").strip().lower() or None,
        )
        occ = seen_counts.get(dedup_key, 0)
        seen_counts[dedup_key] = occ + 1

        claim_id = make_extracted_claim_id(
            deck_id=deck_id,
            slide_index=slide_index,
            source_region_id=source_rid,
            metric_name=item.metric_name,
            numeric_value=item.numeric_value,
            period_label=item.period_label,
            occurrence=occ,
        )
        hydrated.append(
            ExtractedClaim(
                claim_id=claim_id,
                deck_id=deck_id,
                ticker=ticker,
                slide_index=slide_index,
                source_region_id=source_rid,
                bbox_xyxy=bbox,
                raw_text=item.raw_text,
                metric_name=item.metric_name,
                numeric_value=item.numeric_value,
                unit=item.unit,
                scale=item.scale,
                period_label=item.period_label,
                gaap_basis=item.gaap_basis,
                is_explicitly_labeled_non_gaap=item.is_explicitly_labeled_non_gaap,
                footnote_markers=item.footnote_markers,
                footnote_text=item.footnote_text,
                chart_series=item.chart_series,
                confidence=item.confidence,
            )
        )
    return hydrated


def call_chat_with_backoff(
    client: Any,
    config: VLMProviderConfig,
    rate_limiter: RateLimiter,
    messages: list[dict[str, Any]],
    *,
    max_http_retries: int = 6,
    sleeper: Callable[[float], None] | None = None,
) -> Any:
    """Invoke OpenAI-compatible chat completions with RPM pacing and backoff."""
    sleep_fn = sleeper or time.sleep
    use_json_mode = config.supports_json_object_mode
    for attempt in range(max_http_retries + 1):
        rate_limiter.acquire()
        kwargs = build_completion_kwargs(
            config,
            messages,
            use_json_object=use_json_mode,
        )
        try:
            return client.chat.completions.create(**kwargs)
        except openai.BadRequestError as exc:
            if use_json_mode and "response_format" in str(exc).lower():
                use_json_mode = False
                continue
            raise
        except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError):
            if attempt >= max_http_retries:
                raise
            delay = min(60.0, (2.0 ** (attempt + 1)) + random.uniform(0.2, 1.2))
            sleep_fn(delay)
        except openai.APIStatusError as exc:
            if exc.status_code in {429, 500, 502, 503, 504} and attempt < max_http_retries:
                delay = min(60.0, (2.0 ** (attempt + 1)) + random.uniform(0.2, 1.2))
                sleep_fn(delay)
            else:
                raise
    raise RuntimeError("Exhausted HTTP retries calling VLM completion endpoint")


class VLMClaimExtractor:
    """Slide-batched OpenAI-compatible VLM claim extractor with retries and caching."""

    def __init__(
        self,
        config: VLMProviderConfig,
        *,
        cache: ExtractionCache | None = None,
        rate_limiter: RateLimiter | None = None,
        client: Any | None = None,
        max_json_retries: int = 2,
        max_http_retries: int = 6,
        prompt_version: str = PROMPT_VERSION,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self.config = config
        self.cache = cache or ExtractionCache()
        self.rate_limiter = rate_limiter or RateLimiter(config.rpm_limit)
        self.client = client or OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            max_retries=0,
        )
        self.max_json_retries = max_json_retries
        self.max_http_retries = max_http_retries
        self.prompt_version = prompt_version
        self._sleeper = sleeper or time.sleep

    def _build_slide_messages(
        self,
        *,
        deck_id: str,
        ticker: str,
        slide_index: int,
        crops: Sequence[PreparedCrop],
    ) -> list[dict[str, Any]]:
        """Assemble single-request multimodal chat prompt for one slide's crops."""
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Deck: {deck_id} | Ticker: {ticker} | Slide #{slide_index}\n"
                    f"Inspect all {len(crops)} labeled image crops below and return one JSON object."
                ),
            }
        ]
        for crop in crops:
            reg = crop.region
            b64 = base64.b64encode(crop.image_bytes).decode("ascii")
            tag = (
                "footnote_candidate"
                if reg.is_footnote_candidate
                else "kpi_callout"
                if reg.is_kpi_callout
                else reg.label
            )
            user_content.append(
                {
                    "type": "text",
                    "text": f"[region_id={reg.region_id} | type={tag} | bbox={reg.bbox_xyxy}]",
                }
            )
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{crop.mime_type};base64,{b64}"},
                }
            )

        return [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def _call_with_backoff(self, messages: list[dict[str, Any]]) -> Any:
        """Invoke chat completions with RPM pacing and exponential backoff on 429/503."""
        return call_chat_with_backoff(
            self.client,
            self.config,
            self.rate_limiter,
            messages,
            max_http_retries=self.max_http_retries,
            sleeper=self._sleeper,
        )

    def extract_slide(
        self,
        *,
        deck_id: str,
        ticker: str,
        slide_index: int,
        slide_image_path: Path | str,
        regions: Sequence[LayoutRegion],
        max_edge: int = 1280,
        force: bool = False,
        cache_only: bool = False,
    ) -> SlideExtractionResult:
        """Extract structured claims for one slide, checking content-addressed cache first."""
        crops = prepare_slide_crop_inputs(
            deck_id=deck_id,
            slide_index=slide_index,
            slide_image_path=slide_image_path,
            regions=regions,
            max_edge=max_edge,
        )
        crop_hashes = [(c.region.region_id, c.image_sha256) for c in crops]
        cache_key = self.cache.make_cache_key(
            deck_id=deck_id,
            slide_index=slide_index,
            crop_hashes=crop_hashes,
            model_id=self.config.model,
            prompt_version=self.prompt_version,
        )
        if not force:
            cached_res = self.cache.load(cache_key)
            if cached_res is not None:
                return cached_res

        if cache_only:
            raise FileNotFoundError(
                f"Missing extraction cache entry {self.cache.cache_path(cache_key).name} "
                f"for {deck_id} slide {slide_index}."
            )

        messages = self._build_slide_messages(
            deck_id=deck_id,
            ticker=ticker,
            slide_index=slide_index,
            crops=crops,
        )
        regions_by_id = {c.region.region_id: c.region for c in crops}

        t0 = time.perf_counter()
        prompt_tokens = 0
        completion_tokens = 0
        json_retries = 0
        parsed_payload: VLMSlidePayload | None = None

        for json_attempt in range(self.max_json_retries + 1):
            response = self._call_with_backoff(messages)
            usage = getattr(response, "usage", None)
            if usage is not None:
                prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

            finish_reason = str(
                getattr((getattr(response, "choices", None) or [None])[0], "finish_reason", "") or ""
            )
            raw_content: str = ""
            try:
                raw_content = _extract_message_text(response)
                stripped = _strip_json_fences(raw_content)
                data = json.loads(stripped)
                parsed_payload = VLMSlidePayload.model_validate(data)
                break
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                if json_attempt >= self.max_json_retries:
                    raise ValueError(
                        f"Failed VLM JSON schema validation for {deck_id} slide {slide_index} "
                        f"after {self.max_json_retries + 1} attempts: {exc}"
                    ) from exc
                json_retries += 1
                if "recitation" in finish_reason.lower() or raw_content == "":
                    repair_msg = (
                        f"Your previous response ended with finish_reason='{finish_reason}'. "
                        "Do NOT copy long boilerplate sentences or footnotes verbatim; summarize "
                        "slide_footnotes in 5 words or leave slide_footnotes=[] and return ONLY the JSON metrics."
                    )
                    messages = [
                        *messages,
                        {"role": "user", "content": repair_msg},
                    ]
                else:
                    messages = [
                        *messages,
                        {"role": "assistant", "content": raw_content},
                        {
                            "role": "user",
                            "content": (
                                "Your previous JSON output failed schema validation with error:\n"
                                f"{exc}\n"
                                "Fix the JSON syntax/fields and return ONLY the valid JSON object."
                            ),
                        },
                    ]

        assert parsed_payload is not None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        claims = _hydrate_claims(
            parsed_payload,
            deck_id=deck_id,
            ticker=ticker,
            slide_index=slide_index,
            regions_by_id=regions_by_id,
        )
        result = SlideExtractionResult(
            deck_id=deck_id,
            slide_index=slide_index,
            model_id=self.config.model,
            prompt_version=self.prompt_version,
            claims=claims,
            slide_footnotes=parsed_payload.slide_footnotes,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            json_retries=json_retries,
            cached=False,
        )
        self.cache.save(cache_key, result)
        return result
