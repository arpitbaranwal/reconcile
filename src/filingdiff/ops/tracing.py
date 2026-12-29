"""Langfuse v5 OpenTelemetry + local JSONL LLMOps tracing for FilingDiff audits."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import langfuse

DEFAULT_TELEMETRY_PATH = Path("data/ops/telemetry.jsonl")
DEFAULT_LANGFUSE_BASE_URL = "https://cloud.langfuse.com"

ObservationType = Literal[
    "span",
    "generation",
    "agent",
    "tool",
    "chain",
    "retriever",
    "evaluator",
    "guardrail",
    "embedding",
]

_ACTIVE_RUN: ContextVar[AuditRunContext | None] = ContextVar(
    "filingdiff_active_audit_run",
    default=None,
)


def _percentile(values: list[float], pct: float) -> float:
    """Compute nearest-rank percentile on sorted non-negative latencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(pct * (len(ordered) - 1))))
    return ordered[idx]


class SpanHandle:
    """Thin wrapper over either a Langfuse v5 observation or a local no-op span."""

    def __init__(self, trace_id: str, lf_span: Any | None = None) -> None:
        self.trace_id = trace_id
        self._lf_span = lf_span

    def update(
        self,
        *,
        output: Any | None = None,
        metadata: dict[str, Any] | None = None,
        level: Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"] | None = None,
        status_message: str | None = None,
        usage_details: dict[str, int] | None = None,
        model: str | None = None,
    ) -> None:
        """Update wrapped observation when Langfuse export is active."""
        if self._lf_span is None:
            return
        kwargs: dict[str, Any] = {}
        if output is not None:
            kwargs["output"] = output
        if metadata is not None:
            kwargs["metadata"] = metadata
        if level is not None:
            kwargs["level"] = level
        if status_message is not None:
            kwargs["status_message"] = status_message
        if usage_details is not None:
            kwargs["usage_details"] = usage_details
        if model is not None:
            kwargs["model"] = model
        if kwargs:
            self._lf_span.update(**kwargs)


@dataclass
class ClaimTraceContext:
    """Mutable claim execution record populated during a ``trace_claim`` block."""

    trace_id: str
    deck_id: str
    ticker: str
    claim_id: str
    hops_used: int = 0
    verdict: str | None = None
    severity: str | None = None
    cached: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    _span: SpanHandle = field(default_factory=lambda: SpanHandle("noop"))

    def record(
        self,
        *,
        verdict: str,
        severity: str,
        hops_used: int | None = None,
        cached: bool | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Record verdict outcomes and optional token metrics onto this claim trace."""
        self.verdict = verdict
        self.severity = severity
        if hops_used is not None:
            self.hops_used = hops_used
        if cached is not None:
            self.cached = cached
        if prompt_tokens is not None:
            self.prompt_tokens = prompt_tokens
        if completion_tokens is not None:
            self.completion_tokens = completion_tokens
        if metadata:
            self.metadata.update(metadata)
        self._span.update(
            output={
                "verdict": self.verdict,
                "severity": self.severity,
                "hops_used": self.hops_used,
            },
            metadata={
                "deck_id": self.deck_id,
                "ticker": self.ticker,
                "claim_id": self.claim_id,
                "cached": self.cached,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                **self.metadata,
            },
            level="WARNING" if severity == "HIGH" else "DEFAULT",
        )


@dataclass
class AuditRunContext:
    """Mutable audit-run accumulator flushed to JSONL telemetry on context exit."""

    run_id: str
    trace_id: str
    deck_id: str
    ticker: str
    mode: str = "stream"
    cached: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    claims_audited: int = 0
    cache_hits: int = 0
    cache_total: int = 0
    verdict_counts: Counter[str] = field(default_factory=Counter)
    hop_counts: Counter[str] = field(default_factory=Counter)
    claim_latencies_ms: list[float] = field(default_factory=list)
    total_latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    _span: SpanHandle = field(default_factory=lambda: SpanHandle("noop"))

    def record_claim_outcome(self, claim_ctx: ClaimTraceContext) -> None:
        """Fold a completed claim trace into run-level telemetry counts."""
        self.claims_audited += 1
        if claim_ctx.verdict:
            self.verdict_counts[claim_ctx.verdict] += 1
        self.hop_counts[str(claim_ctx.hops_used)] += 1
        self.claim_latencies_ms.append(round(claim_ctx.latency_ms, 3))
        self.cache_total += 1
        if claim_ctx.cached:
            self.cache_hits += 1
        self.prompt_tokens += claim_ctx.prompt_tokens
        self.completion_tokens += claim_ctx.completion_tokens

    def add_tokens(self, *, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        """Accumulate run-level tokens (e.g. extraction step outside individual claim spans)."""
        self.prompt_tokens += max(0, int(prompt_tokens))
        self.completion_tokens += max(0, int(completion_tokens))


class AuditTracer:
    """Telemetry facade combining optional Langfuse v5 OTel export with local JSONL metrics."""

    def __init__(
        self,
        telemetry_path: Path | str = DEFAULT_TELEMETRY_PATH,
        *,
        public_key: str | None = None,
        secret_key: str | None = None,
        base_url: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        src_env = os.environ if env is None else env
        self.telemetry_path = Path(telemetry_path)
        self._file_lock = threading.Lock()

        resolved_pk = (public_key if public_key is not None else src_env.get("LANGFUSE_PUBLIC_KEY", "")).strip()
        resolved_sk = (secret_key if secret_key is not None else src_env.get("LANGFUSE_SECRET_KEY", "")).strip()
        resolved_url = (
            base_url
            if base_url is not None
            else src_env.get("LANGFUSE_BASE_URL", DEFAULT_LANGFUSE_BASE_URL)
        ).strip() or DEFAULT_LANGFUSE_BASE_URL

        self.langfuse_enabled = bool(resolved_pk and resolved_sk)
        self.langfuse_base_url: str | None = resolved_url if self.langfuse_enabled else None
        self._client: langfuse.Langfuse | None = None

        if self.langfuse_enabled:
            try:
                self._client = langfuse.Langfuse(
                    public_key=resolved_pk,
                    secret_key=resolved_sk,
                    base_url=resolved_url,
                )
            except (OSError, RuntimeError, ValueError):
                self._client = None
                self.langfuse_enabled = False
                self.langfuse_base_url = None

    def flush(self) -> None:
        """Flush buffered OTel spans when Langfuse export is active."""
        if self._client is not None:
            try:
                self._client.flush()
            except (OSError, RuntimeError, ValueError):
                pass

    def shutdown(self) -> None:
        """Gracefully shutdown Langfuse OTel exporter on app teardown."""
        if self._client is not None:
            try:
                self._client.shutdown()
            except (OSError, RuntimeError, ValueError):
                pass

    def _append_run_record(self, run: AuditRunContext) -> None:
        record = {
            "run_id": run.run_id,
            "trace_id": run.trace_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "deck_id": run.deck_id,
            "ticker": run.ticker,
            "mode": run.mode,
            "cached": run.cached,
            "claims_audited": run.claims_audited,
            "verdict_counts": dict(sorted(run.verdict_counts.items())),
            "hop_counts": dict(sorted(run.hop_counts.items())),
            "claim_latencies_ms": run.claim_latencies_ms,
            "p50_claim_latency_ms": round(_percentile(run.claim_latencies_ms, 0.5), 3),
            "p95_claim_latency_ms": round(_percentile(run.claim_latencies_ms, 0.95), 3),
            "total_latency_ms": round(run.total_latency_ms, 3),
            "cache_hits": run.cache_hits,
            "cache_total": run.cache_total,
            "prompt_tokens": run.prompt_tokens,
            "completion_tokens": run.completion_tokens,
            "langfuse_enabled": self.langfuse_enabled,
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._file_lock:
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            with self.telemetry_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    @contextmanager
    def trace_audit_run(
        self,
        *,
        deck_id: str,
        ticker: str,
        mode: str = "stream",
        cached: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[AuditRunContext]:
        """Trace a complete deck audit run and write one JSONL telemetry summary on exit."""
        run_id = uuid.uuid4().hex[:16]
        local_trace_id = uuid.uuid4().hex
        meta = {"deck_id": deck_id, "ticker": ticker, "mode": mode, **(metadata or {})}
        run_ctx = AuditRunContext(
            run_id=run_id,
            trace_id=local_trace_id,
            deck_id=deck_id,
            ticker=ticker,
            mode=mode,
            cached=cached,
            metadata=meta,
        )
        t0 = time.perf_counter()
        token = _ACTIVE_RUN.set(run_ctx)

        if self._client is not None:
            attr_meta = {k: str(v) for k, v in meta.items()}
            with (
                langfuse.propagate_attributes(
                    trace_name=f"audit:{deck_id}",
                    metadata=attr_meta,
                    tags=["filingdiff", ticker.upper(), mode],
                ),
                self._client.start_as_current_observation(
                    name="audit_run",
                    as_type="span",
                    input={"deck_id": deck_id, "ticker": ticker, "mode": mode},
                    metadata=meta,
                ) as lf_span,
            ):
                lf_tid = self._client.get_current_trace_id()
                if lf_tid:
                    run_ctx.trace_id = lf_tid
                run_ctx._span = SpanHandle(run_ctx.trace_id, lf_span)
                try:
                    yield run_ctx
                finally:
                    run_ctx.total_latency_ms = (time.perf_counter() - t0) * 1000.0
                    run_ctx._span.update(
                        output={
                            "claims_audited": run_ctx.claims_audited,
                            "verdict_counts": dict(run_ctx.verdict_counts),
                            "hop_counts": dict(run_ctx.hop_counts),
                        },
                        metadata={
                            "total_latency_ms": round(run_ctx.total_latency_ms, 3),
                            "cache_hits": run_ctx.cache_hits,
                            "prompt_tokens": run_ctx.prompt_tokens,
                            "completion_tokens": run_ctx.completion_tokens,
                        },
                    )
                    _ACTIVE_RUN.reset(token)
                    self._append_run_record(run_ctx)
                    self.flush()
            return

        try:
            yield run_ctx
        finally:
            run_ctx.total_latency_ms = (time.perf_counter() - t0) * 1000.0
            _ACTIVE_RUN.reset(token)
            self._append_run_record(run_ctx)

    @contextmanager
    def trace_claim(
        self,
        *,
        deck_id: str,
        ticker: str,
        claim_id: str,
        hops_used: int = 0,
        cached: bool = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[ClaimTraceContext]:
        """Trace a single claim verification step inside or outside an active audit run."""
        active = _ACTIVE_RUN.get()
        trace_id = active.trace_id if active is not None else uuid.uuid4().hex
        claim_ctx = ClaimTraceContext(
            trace_id=trace_id,
            deck_id=deck_id,
            ticker=ticker,
            claim_id=claim_id,
            hops_used=hops_used,
            cached=cached,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            metadata=dict(metadata or {}),
        )
        t0 = time.perf_counter()

        if self._client is not None:
            with self._client.start_as_current_observation(
                name="reconcile_claim",
                as_type="span",
                input={"claim_id": claim_id, "deck_id": deck_id, "ticker": ticker},
                metadata=claim_ctx.metadata,
            ) as lf_span:
                lf_tid = self._client.get_current_trace_id()
                if lf_tid:
                    claim_ctx.trace_id = lf_tid
                claim_ctx._span = SpanHandle(claim_ctx.trace_id, lf_span)
                try:
                    yield claim_ctx
                finally:
                    claim_ctx.latency_ms = (time.perf_counter() - t0) * 1000.0
                    if active is not None:
                        active.record_claim_outcome(claim_ctx)
            return

        try:
            yield claim_ctx
        finally:
            claim_ctx.latency_ms = (time.perf_counter() - t0) * 1000.0
            if active is not None:
                active.record_claim_outcome(claim_ctx)

    @contextmanager
    def trace_span(
        self,
        *,
        name: str,
        as_type: ObservationType = "span",
        metadata: dict[str, Any] | None = None,
        input_data: Any | None = None,
    ) -> Iterator[SpanHandle]:
        """Generic child span context manager for pipeline sub-operations."""
        active = _ACTIVE_RUN.get()
        trace_id = active.trace_id if active is not None else uuid.uuid4().hex

        if self._client is not None:
            with self._client.start_as_current_observation(
                name=name,
                as_type=as_type,
                input=input_data,
                metadata=metadata,
            ) as lf_span:
                lf_tid = self._client.get_current_trace_id()
                yield SpanHandle(lf_tid or trace_id, lf_span)
            return

        yield SpanHandle(trace_id)

    def get_ops_summary(self, *, recent_limit: int = 20) -> dict[str, Any]:
        """Aggregate local JSONL audit runs into structured LLMOps metrics."""
        with self._file_lock:
            lines = (
                self.telemetry_path.read_text(encoding="utf-8").splitlines()
                if self.telemetry_path.is_file()
                else []
            )

        runs: list[dict[str, Any]] = []
        for raw in lines:
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                runs.append(json.loads(stripped))
            except json.JSONDecodeError:
                continue

        verdict_breakdown: Counter[str] = Counter()
        hop_distribution: Counter[str] = Counter()
        all_claim_latencies: list[float] = []
        total_claims = 0
        total_cache_hits = 0
        total_cache_items = 0
        prompt_tokens = 0
        completion_tokens = 0

        for run in runs:
            total_claims += int(run.get("claims_audited", 0))
            verdict_breakdown.update(run.get("verdict_counts", {}))
            hop_distribution.update(run.get("hop_counts", {}))
            all_claim_latencies.extend(float(x) for x in run.get("claim_latencies_ms", []))
            total_cache_hits += int(run.get("cache_hits", 0))
            total_cache_items += int(run.get("cache_total", 0))
            prompt_tokens += int(run.get("prompt_tokens", 0))
            completion_tokens += int(run.get("completion_tokens", 0))

        recent_runs = [
            {
                "run_id": r.get("run_id"),
                "trace_id": r.get("trace_id"),
                "timestamp": r.get("timestamp"),
                "deck_id": r.get("deck_id"),
                "ticker": r.get("ticker"),
                "mode": r.get("mode", "stream"),
                "claims_audited": int(r.get("claims_audited", 0)),
                "p50_claim_latency_ms": float(r.get("p50_claim_latency_ms", 0.0)),
                "p95_claim_latency_ms": float(r.get("p95_claim_latency_ms", 0.0)),
                "total_latency_ms": float(r.get("total_latency_ms", 0.0)),
                "cache_hits": int(r.get("cache_hits", 0)),
                "verdict_counts": dict(r.get("verdict_counts", {})),
                "hop_counts": dict(r.get("hop_counts", {})),
            }
            for r in reversed(runs[-recent_limit:])
        ]

        cache_hit_rate = (
            round(total_cache_hits / total_cache_items, 4) if total_cache_items > 0 else 0.0
        )

        return {
            "total_runs": len(runs),
            "total_claims_audited": total_claims,
            "verdict_breakdown": dict(sorted(verdict_breakdown.items())),
            "hop_distribution": dict(sorted(hop_distribution.items())),
            "p50_claim_latency_ms": round(_percentile(all_claim_latencies, 0.5), 3),
            "p95_claim_latency_ms": round(_percentile(all_claim_latencies, 0.95), 3),
            "cache_hit_rate": cache_hit_rate,
            "cumulative_tokens": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "langfuse_enabled": self.langfuse_enabled,
            "langfuse_base_url": self.langfuse_base_url,
            "recent_runs": recent_runs,
        }
