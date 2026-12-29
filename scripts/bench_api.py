"""Async concurrency & endpoint verification benchmark for the FilingDiff FastAPI app."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from statistics import median
from typing import Any

import httpx
from rich.console import Console
from rich.table import Table

from filingdiff.api.app import create_app


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(0.95 * (len(ordered) - 1))))
    return ordered[idx]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ASGI FastAPI verification and concurrency benchmarking."""
    parser = argparse.ArgumentParser(description="Benchmark FilingDiff FastAPI ASGI endpoints.")
    parser.add_argument("--concurrency", type=int, default=100)
    parser.add_argument("--deck", default="NVDA_Q3_FY27")
    parser.add_argument("--slide-index", type=int, default=3)
    return parser.parse_args(argv)


def _parse_sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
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


async def _run_benchmark(concurrency: int, deck_id: str, slide_index: int) -> dict[str, Any]:
    app = create_app()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health_resp = await client.get("/api/health")
            health_resp.raise_for_status()
            health_json = health_resp.json()

            decks_resp = await client.get("/api/decks")
            decks_resp.raise_for_status()
            decks_json = decks_resp.json()

            nvda_audit = await client.get(f"/api/decks/{deck_id}/audit")
            nvda_audit.raise_for_status()
            nvda_audit_json = nvda_audit.json()

            pert_audit = await client.get("/api/decks/PERTURBED/audit")
            pert_audit.raise_for_status()
            pert_audit_json = pert_audit.json()

            slide_img = await client.get(f"/api/decks/{deck_id}/slides/{slide_index}")
            slide_img.raise_for_status()

            bench_resp = await client.get("/api/benchmarks")
            bench_resp.raise_for_status()
            bench_json = bench_resp.json()

            sse_events: list[tuple[str, dict[str, Any]]] = []
            async with client.stream(
                "GET",
                f"/api/audits/{deck_id}/stream",
                params={"slide_index": slide_index},
            ) as stream_resp:
                stream_resp.raise_for_status()
                raw_sse = (await stream_resp.aread()).decode("utf-8")
                sse_events = _parse_sse_events(raw_sse)

            ops_resp = await client.get("/api/ops/metrics")
            ops_resp.raise_for_status()
            ops_json = ops_resp.json()

            async def _one_cached_audit(idx: int) -> tuple[int, float]:
                t0 = time.perf_counter()
                r = await client.get(f"/api/decks/{deck_id}/audit")
                lat_ms = (time.perf_counter() - t0) * 1000.0
                return r.status_code, lat_ms

            t_start = time.perf_counter()
            results = await asyncio.gather(*[_one_cached_audit(i) for i in range(concurrency)])
            total_wall_ms = (time.perf_counter() - t_start) * 1000.0

    latencies = [lat for _, lat in results]
    errors = sum(1 for code, _ in results if code != 200)
    throughput = (concurrency / (total_wall_ms / 1000.0)) if total_wall_ms > 0 else 0.0

    return {
        "health": health_json,
        "total_decks": decks_json["total_decks"],
        "deck_claims": nvda_audit_json["total_claims"],
        "perturbed_claims": pert_audit_json["total_claims"],
        "slide_png_bytes": len(slide_img.content),
        "benchmark_real_claims": bench_json["dataset"]["real_claims"],
        "sse_event_count": len(sse_events),
        "sse_event_types": [e[0] for e in sse_events],
        "ops_metrics": ops_json,
        "concurrency": {
            "requests": concurrency,
            "errors": errors,
            "p50_ms": round(median(latencies), 3),
            "p95_ms": round(_p95(latencies), 3),
            "total_wall_ms": round(total_wall_ms, 2),
            "req_per_sec": round(throughput, 1),
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Run live endpoint verification + 100-request concurrency benchmark."""
    _configure_utf8_stdio()
    args = parse_args(argv)
    console = Console(width=140 if not sys.stdout.isatty() else None)

    summary = asyncio.run(_run_benchmark(args.concurrency, args.deck, args.slide_index))
    h = summary["health"]
    c = summary["concurrency"]
    ops = summary["ops_metrics"]

    ep_tbl = Table(title="FastAPI Endpoint Verification")
    ep_tbl.add_column("Check", style="cyan")
    ep_tbl.add_column("Result", style="green")
    ep_tbl.add_row(
        "Health",
        f"status={h['status']}, duckdb={h['duckdb_ready']}, sqlite={h['sqlite_ready']}, "
        f"qdrant={h['qdrant_reachable']}, langfuse={h['langfuse_enabled']}, "
        f"decks={h['available_decks']}, upload={h['live_upload_enabled']}",
    )
    ep_tbl.add_row("Decks Listed", str(summary["total_decks"]))
    ep_tbl.add_row(f"{args.deck} Audited Claims", str(summary["deck_claims"]))
    ep_tbl.add_row("PERTURBED Claims", str(summary["perturbed_claims"]))
    ep_tbl.add_row(
        f"Slide {args.slide_index} PNG",
        f"{summary['slide_png_bytes']:,} bytes (image/png)",
    )
    ep_tbl.add_row(
        "Benchmarks Payload",
        f"real_claims={summary['benchmark_real_claims']}",
    )
    ep_tbl.add_row(
        f"SSE Stream ({args.deck} slide {args.slide_index})",
        f"{summary['sse_event_count']} events -> {summary['sse_event_types']}",
    )
    console.print(ep_tbl)

    bench_tbl = Table(
        title=f"Concurrent Cached Audit Benchmark ({c['requests']} concurrent HTTPX ASGI requests)"
    )
    bench_tbl.add_column("Metric", style="cyan")
    bench_tbl.add_column("Value", justify="right", style="magenta")
    bench_tbl.add_row("Total Requests", str(c["requests"]))
    bench_tbl.add_row("Errors", str(c["errors"]))
    bench_tbl.add_row("p50 Latency", f"{c['p50_ms']:.3f} ms")
    bench_tbl.add_row("p95 Latency", f"{c['p95_ms']:.3f} ms")
    bench_tbl.add_row("Total Wall Time", f"{c['total_wall_ms']:.2f} ms")
    bench_tbl.add_row("Throughput", f"{c['req_per_sec']:.1f} req/s")
    console.print(bench_tbl)

    ops_tbl = Table(title="LLMOps Telemetry Snapshot (/api/ops/metrics)")
    ops_tbl.add_column("Metric", style="cyan")
    ops_tbl.add_column("Value", justify="right", style="green")
    ops_tbl.add_row("Total Runs", str(ops["total_runs"]))
    ops_tbl.add_row("Total Claims Audited", str(ops["total_claims_audited"]))
    ops_tbl.add_row("p50 Claim Latency", f"{ops['p50_claim_latency_ms']:.3f} ms")
    ops_tbl.add_row("p95 Claim Latency", f"{ops['p95_claim_latency_ms']:.3f} ms")
    ops_tbl.add_row("Cache Hit Rate", f"{ops['cache_hit_rate']:.3f}")
    ops_tbl.add_row(
        "Cumulative Tokens",
        f"{ops['cumulative_tokens']['prompt_tokens']:,} in / "
        f"{ops['cumulative_tokens']['completion_tokens']:,} out",
    )
    ops_tbl.add_row("Langfuse Enabled", str(ops["langfuse_enabled"]))
    ops_tbl.add_row("Verdict Breakdown", json.dumps(ops["verdict_breakdown"]))
    ops_tbl.add_row("Hop Distribution", json.dumps(ops["hop_distribution"]))
    console.print(ops_tbl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
