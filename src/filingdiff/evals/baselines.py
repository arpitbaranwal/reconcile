"""Controlled Baseline A (Naive Text RAG) & Baseline B (Full-Slide VLM) runners."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import pymupdf
from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from filingdiff.evals.schemas import PredictedClaim, VerdictClass
from filingdiff.models import NarrativeChunk
from filingdiff.sec.store import SecTruthStore
from filingdiff.vision.vlm_extractor import (
    RateLimiter,
    VLMProviderConfig,
    _extract_message_text,
    _strip_json_fences,
    call_chat_with_backoff,
)

BASELINE_PROMPT_VERSION = "baseline_v1"
DEFAULT_ABLATION_CACHE_DIR = Path("data/ablation_cache")

BaselineName = Literal["baseline_a", "baseline_b"]

_BASELINE_SYSTEM_PROMPT = """\
You are auditing financial claims from one investor presentation slide against retrieved SEC text excerpts.
Return ONLY a single valid JSON object (no prose or markdown outside JSON).

Rules:
1. Extract every reported or guided financial figure visible in the input slide (preserve printed magnitudes: e.g. `$115.8B` -> `115.8`, `$86,676M` -> `86676.0`, `$2.70` -> `2.7`, `74.8%` -> `74.8`, `$(2,120)` -> `-2120.0`).
2. Classify each extracted figure into one `predicted_verdict`:
   - `VERIFIED_MATCH`: matches SEC excerpts exactly
   - `BENIGN_ROUNDING`: rounded display of an SEC figure (e.g. $115.8B vs $115,844M)
   - `RECONCILED_NON_GAAP`: explicitly labeled Non-GAAP figure reconciled in filings
   - `UNRECONCILED_NON_GAAP`: Non-GAAP figure missing Non-GAAP label or lacking reconciliation
   - `PERIOD_OR_BASIS_MISMATCH`: wrong time horizon (e.g. 9M YTD presented as Q3)
   - `RESTATED_HISTORICAL`: superseded historical figure restated in later filing
   - `ARITHMETIC_ERROR`: materially inaccurate numeric claim vs SEC filing
   - `VISUAL_DISTORTION`: truncated Y-axis or visually misleading bar chart scale
   - `MDA_VERIFIED`: operational KPI verified in 10-Q/10-K MD&A
   - `FORWARD_GUIDANCE_UNVERIFIABLE`: future outlook or guidance
   - `OUT_OF_FILING_SCOPE`: figure not covered in available SEC text excerpts
3. Keep `rationale` concise (under 20 words; NEVER copy multi-sentence boilerplate verbatim).
4. JSON format:
{
  "claims": [
    {
      "metric_name": "Revenue",
      "extracted_value": 115.8,
      "period_label": "Q3 FY27",
      "predicted_verdict": "BENIGN_ROUNDING",
      "confidence": 0.9,
      "rationale": "Concise 10-word reason"
    }
  ]
}"""


class BaselineRawClaim(BaseModel):
    """Single claim extracted and classified directly by Baseline A or Baseline B."""

    metric_name: str
    extracted_value: float
    period_label: str | None = None
    predicted_verdict: VerdictClass
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    rationale: str = ""


class BaselineSlidePayload(BaseModel):
    """Wire JSON schema parsed from baseline completions."""

    claims: list[BaselineRawClaim] = Field(default_factory=list)


class BaselineClaim(BaseModel):
    """Stored baseline prediction for a single slide figure (no layout bbox)."""

    claim_id: str
    deck_id: str
    ticker: str
    slide_index: int = Field(ge=1)
    bbox_xyxy: list[float] | None = None
    metric_name: str
    extracted_value: float
    period_label: str | None = None
    predicted_verdict: VerdictClass
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    rationale: str = ""

    def to_predicted_claim(self) -> PredictedClaim:
        """Convert into canonical scorer ``PredictedClaim`` contract."""
        return PredictedClaim(
            claim_id=self.claim_id,
            slide_index=self.slide_index,
            bbox_xyxy=None,
            extracted_value=self.extracted_value,
            predicted_verdict=self.predicted_verdict,
            confidence=self.confidence,
            extracted_metric=self.metric_name,
        )


class BaselineSlideResult(BaseModel):
    """Per-slide baseline result including token, latency, retry, and cache telemetry."""

    baseline: BaselineName
    deck_id: str
    slide_index: int = Field(ge=1)
    model_id: str
    prompt_version: str
    claims: list[BaselineClaim] = Field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    json_retries: int = 0
    cached: bool = False
    skipped_empty_text: bool = False


class BaselineCache:
    """Deterministic SHA-256 disk cache for controlled ablation baseline runs."""

    def __init__(self, cache_dir: Path | str = DEFAULT_ABLATION_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(
        *,
        baseline: BaselineName,
        deck_id: str,
        slide_index: int,
        payload_hash: str,
        sec_context_hash: str,
        model_id: str,
        prompt_version: str = BASELINE_PROMPT_VERSION,
    ) -> str:
        """Compute content-addressed cache filename stem."""
        body = json.dumps(
            {
                "baseline": baseline,
                "deck_id": deck_id,
                "slide_index": slide_index,
                "payload_hash": payload_hash,
                "sec_context_hash": sec_context_hash,
                "model_id": model_id,
                "prompt_version": prompt_version,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()[:24]
        return f"{baseline}_{digest}"

    def path_for(self, key: str) -> Path:
        """Return JSON cache file path for ``key``."""
        return self.cache_dir / f"{key}.json"

    def load(self, key: str) -> BaselineSlideResult | None:
        """Load cached baseline result if present, setting ``cached=True``."""
        path = self.path_for(key)
        if not path.is_file():
            return None
        loaded = BaselineSlideResult.model_validate_json(path.read_text(encoding="utf-8"))
        return loaded.model_copy(update={"cached": True})

    def save(self, key: str, result: BaselineSlideResult) -> Path:
        """Persist validated baseline result cleanly."""
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result.model_copy(update={"cached": False}).model_dump(), indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    @staticmethod
    def make_fast_image_key(
        *,
        baseline: BaselineName,
        deck_id: str,
        slide_index: int,
        raw_image_sha256: str,
        max_edge: int,
        sec_context_hash: str,
        model_id: str,
        prompt_version: str = BASELINE_PROMPT_VERSION,
    ) -> str:
        """Compute fast raw-image lookup key avoiding repeated PNG decoding on cache hits."""
        body = json.dumps(
            {
                "baseline": baseline,
                "deck_id": deck_id,
                "slide_index": slide_index,
                "raw_image_sha256": raw_image_sha256,
                "max_edge": max_edge,
                "sec_context_hash": sec_context_hash,
                "model_id": model_id,
                "prompt_version": prompt_version,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(body.encode("utf-8")).hexdigest()[:24]

    def load_fast_image_ref(self, fast_key: str) -> BaselineSlideResult | None:
        """Resolve fast raw-image key pointer to cached slide result, if present."""
        ref_path = self.cache_dir / f"{fast_key}.ref"
        if not ref_path.is_file():
            return None
        target_key = ref_path.read_text(encoding="utf-8").strip()
        if not target_key:
            return None
        return self.load(target_key)

    def save_fast_image_ref(self, fast_key: str, target_key: str) -> Path:
        """Persist fast raw-image lookup pointer to exact content-addressed key."""
        ref_path = self.cache_dir / f"{fast_key}.ref"
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        ref_path.write_text(target_key + "\n", encoding="utf-8")
        return ref_path


def _format_sec_context(chunks: Sequence[NarrativeChunk]) -> str:
    """Format top-3 SEC narrative snippets deterministically for prompt + hashing."""
    if not chunks:
        return "(No SEC narrative excerpts retrieved.)"
    lines: list[str] = []
    for idx, c in enumerate(chunks, start=1):
        lines.append(
            f"[SEC Excerpt {idx}: {c.form_type} {c.section} | filed {c.filing_date} | acc {c.accession_no}]\n"
            f"{c.text[:1200]}"
        )
    return "\n\n".join(lines)


def _encode_full_slide_png(image_path: Path | str, max_edge: int = 1280) -> bytes:
    """Encode full slide PNG resized proportions-preserved to ``max_edge``."""
    with Image.open(image_path).convert("RGB") as img:
        w, h = img.size
        if max(w, h) > max_edge:
            scale = max_edge / float(max(w, h))
            img = img.resize(
                (max(1, round(w * scale)), max(1, round(h * scale))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


def _hydrate_baseline_claims(
    baseline: BaselineName,
    deck_id: str,
    ticker: str,
    slide_index: int,
    payload: BaselineSlidePayload,
) -> list[BaselineClaim]:
    out: list[BaselineClaim] = []
    for idx, item in enumerate(payload.claims):
        cid_raw = f"{baseline}|{deck_id}|{slide_index}|{item.metric_name}|{item.extracted_value}|{idx}"
        cid = hashlib.sha256(cid_raw.encode("utf-8")).hexdigest()[:16]
        out.append(
            BaselineClaim(
                claim_id=cid,
                deck_id=deck_id,
                ticker=ticker,
                slide_index=slide_index,
                bbox_xyxy=None,
                metric_name=item.metric_name,
                extracted_value=item.extracted_value,
                period_label=item.period_label,
                predicted_verdict=item.predicted_verdict,
                confidence=item.confidence,
                rationale=item.rationale,
            )
        )
    return out


class _BaseBaselineRunner:
    """Shared completion + JSON schema retry + caching harness for Baselines A and B."""

    baseline_name: BaselineName

    def __init__(
        self,
        store: SecTruthStore,
        config: VLMProviderConfig,
        *,
        cache: BaselineCache | None = None,
        rate_limiter: RateLimiter | None = None,
        client: Any | None = None,
        max_json_retries: int = 2,
        max_http_retries: int = 6,
        prompt_version: str = BASELINE_PROMPT_VERSION,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self.store = store
        self.config = config
        self.cache = cache or BaselineCache()
        self.rate_limiter = rate_limiter or RateLimiter(config.rpm_limit)
        self.client = client or OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            max_retries=0,
        )
        self.max_json_retries = max_json_retries
        self.max_http_retries = max_http_retries
        self.prompt_version = prompt_version
        self._sleeper = sleeper

    def _run_structured(
        self,
        *,
        deck_id: str,
        ticker: str,
        slide_index: int,
        payload_hash: str,
        sec_context: str,
        messages_builder: Callable[[], list[dict[str, Any]]],
        force: bool = False,
        cache_only: bool = False,
    ) -> BaselineSlideResult:
        sec_hash = hashlib.sha256(sec_context.encode("utf-8")).hexdigest()
        key = self.cache.make_key(
            baseline=self.baseline_name,
            deck_id=deck_id,
            slide_index=slide_index,
            payload_hash=payload_hash,
            sec_context_hash=sec_hash,
            model_id=self.config.model,
            prompt_version=self.prompt_version,
        )
        if not force:
            cached_res = self.cache.load(key)
            if cached_res is not None:
                return cached_res

        if cache_only:
            raise FileNotFoundError(
                f"Missing {self.baseline_name} cache entry {self.cache.path_for(key).name} "
                f"for {deck_id} slide {slide_index}."
            )

        messages = messages_builder()
        t0 = time.perf_counter()
        prompt_tokens = 0
        completion_tokens = 0
        json_retries = 0
        parsed_payload: BaselineSlidePayload | None = None

        for attempt in range(self.max_json_retries + 1):
            resp = call_chat_with_backoff(
                self.client,
                self.config,
                self.rate_limiter,
                messages,
                max_http_retries=self.max_http_retries,
                sleeper=self._sleeper,
            )
            usage = getattr(resp, "usage", None)
            if usage is not None:
                prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

            finish_reason = str(
                getattr((getattr(resp, "choices", None) or [None])[0], "finish_reason", "") or ""
            )
            raw_content = ""
            try:
                raw_content = _extract_message_text(resp)
                data = json.loads(_strip_json_fences(raw_content))
                parsed_payload = BaselineSlidePayload.model_validate(data)
                break
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                if attempt >= self.max_json_retries:
                    raise ValueError(
                        f"{self.baseline_name} failed JSON validation for {deck_id} slide {slide_index}: {exc}"
                    ) from exc
                json_retries += 1
                if "recitation" in finish_reason.lower() or not raw_content:
                    messages = [
                        *messages,
                        {
                            "role": "user",
                            "content": (
                                f"Previous response hit '{finish_reason}'. Keep rationale under 10 words "
                                "with no copied prose and return ONLY valid JSON."
                            ),
                        },
                    ]
                else:
                    messages = [
                        *messages,
                        {"role": "assistant", "content": raw_content},
                        {
                            "role": "user",
                            "content": f"Fix JSON schema error: {exc}. Return ONLY valid JSON.",
                        },
                    ]

        assert parsed_payload is not None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        claims = _hydrate_baseline_claims(
            self.baseline_name,
            deck_id,
            ticker,
            slide_index,
            parsed_payload,
        )
        result = BaselineSlideResult(
            baseline=self.baseline_name,
            deck_id=deck_id,
            slide_index=slide_index,
            model_id=self.config.model,
            prompt_version=self.prompt_version,
            claims=claims,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            json_retries=json_retries,
            cached=False,
        )
        self.cache.save(key, result)
        return result


class NaiveTextRAGBaseline(_BaseBaselineRunner):
    """Baseline A: Slide native PDF text + top-3 FTS5 SEC chunks + single LLM call."""

    baseline_name: BaselineName = "baseline_a"

    def evaluate_slide(
        self,
        *,
        deck_id: str,
        ticker: str,
        slide_index: int,
        slide_text: str,
        force: bool = False,
        cache_only: bool = False,
    ) -> BaselineSlideResult:
        """Run text-only RAG audit on a slide; returns 0 claims without API call if text empty."""
        cleaned_text = slide_text.strip()
        if not cleaned_text:
            return BaselineSlideResult(
                baseline=self.baseline_name,
                deck_id=deck_id,
                slide_index=slide_index,
                model_id=self.config.model,
                prompt_version=self.prompt_version,
                claims=[],
                skipped_empty_text=True,
                cached=False,
            )

        chunks = self.store.search_narrative(
            ticker=ticker,
            query=cleaned_text[:600],
            limit=3,
        )
        sec_ctx = _format_sec_context(chunks)
        payload_hash = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()

        def _build() -> list[dict[str, Any]]:
            return [
                {"role": "system", "content": _BASELINE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Deck: {deck_id} | Ticker: {ticker} | Slide #{slide_index}\n\n"
                        f"=== SLIDE TEXT ===\n{cleaned_text[:3500]}\n\n"
                        f"=== RETRIEVED SEC EXCERPTS ===\n{sec_ctx}"
                    ),
                },
            ]

        return self._run_structured(
            deck_id=deck_id,
            ticker=ticker,
            slide_index=slide_index,
            payload_hash=payload_hash,
            sec_context=sec_ctx,
            messages_builder=_build,
            force=force,
            cache_only=cache_only,
        )


def read_pdf_slide_text(pdf_path: Path, slide_index: int = 1) -> str:
    """Read native PDF text for a slide if the PDF exists; returns empty string otherwise."""
    if not pdf_path.is_file():
        return ""
    with pymupdf.open(pdf_path) as doc:
        if slide_index < 1 or slide_index > len(doc):
            return ""
        return str(doc[slide_index - 1].get_text("text") or "").strip()


class FullSlideVLMBaseline(_BaseBaselineRunner):
    """Baseline B: Full-slide PNG (no crops/layout) + top-3 SEC narrative chunks."""

    baseline_name: BaselineName = "baseline_b"

    def evaluate_slide(
        self,
        *,
        deck_id: str,
        ticker: str,
        slide_index: int,
        slide_image_path: Path | str,
        max_edge: int = 1280,
        force: bool = False,
        cache_only: bool = False,
    ) -> BaselineSlideResult:
        """Run full-slide uncropped VLM audit against generic ticker SEC narrative chunks."""
        query = f"{ticker} Q3 quarterly revenue operating income net income EPS non-GAAP free cash flow"
        chunks = self.store.search_narrative(
            ticker=ticker,
            query=query,
            limit=3,
        )
        sec_ctx = _format_sec_context(chunks)
        sec_hash = hashlib.sha256(sec_ctx.encode("utf-8")).hexdigest()
        raw_sha256 = hashlib.sha256(Path(slide_image_path).read_bytes()).hexdigest()
        fast_key = self.cache.make_fast_image_key(
            baseline=self.baseline_name,
            deck_id=deck_id,
            slide_index=slide_index,
            raw_image_sha256=raw_sha256,
            max_edge=max_edge,
            sec_context_hash=sec_hash,
            model_id=self.config.model,
            prompt_version=self.prompt_version,
        )
        if not force:
            fast_hit = self.cache.load_fast_image_ref(fast_key)
            if fast_hit is not None:
                return fast_hit

        img_bytes = _encode_full_slide_png(slide_image_path, max_edge=max_edge)
        payload_hash = hashlib.sha256(img_bytes).hexdigest()

        def _build() -> list[dict[str, Any]]:
            b64 = base64.b64encode(img_bytes).decode("ascii")
            return [
                {"role": "system", "content": _BASELINE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Deck: {deck_id} | Ticker: {ticker} | Slide #{slide_index}\n\n"
                                f"=== RETRIEVED SEC EXCERPTS ===\n{sec_ctx}\n\n"
                                "Inspect the full rendered slide image below and return JSON."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                },
            ]

        result = self._run_structured(
            deck_id=deck_id,
            ticker=ticker,
            slide_index=slide_index,
            payload_hash=payload_hash,
            sec_context=sec_ctx,
            messages_builder=_build,
            force=force,
            cache_only=cache_only,
        )
        target_key = self.cache.make_key(
            baseline=self.baseline_name,
            deck_id=deck_id,
            slide_index=slide_index,
            payload_hash=payload_hash,
            sec_context_hash=sec_hash,
            model_id=self.config.model,
            prompt_version=self.prompt_version,
        )
        self.cache.save_fast_image_ref(fast_key, target_key)
        return result
