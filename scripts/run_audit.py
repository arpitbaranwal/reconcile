"""End-to-end Track C reconciliation audit runner over cached VLM slide extractions."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from filingdiff.evals.schemas import GoldenClaim, PredictedClaim
from filingdiff.evals.scorer import (
    evaluate_golden_predictions_by_deck,
    load_golden_jsonl,
)
from filingdiff.reconcile.graph import ReconciliationEngine
from filingdiff.reconcile.hybrid_retrieval import HybridRetriever
from filingdiff.reconcile.schemas import AuditVerdict
from filingdiff.reconcile.xbrl_matcher import XBRLMatcher
from filingdiff.sec.store import SecTruthStore
from filingdiff.vision.extraction_schemas import ExtractedClaim
from filingdiff.vision.vlm_extractor import VLMClaimExtractor, resolve_provider_config


def _configure_utf8_stdio() -> None:
    """Ensure UTF-8 console output on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for end-to-end Track C audit."""
    parser = argparse.ArgumentParser(
        description="Run bounded LangGraph audit on cached slide claim extractions."
    )
    parser.add_argument("--duckdb", type=Path, default=Path("data/filingdiff.duckdb"))
    parser.add_argument("--sqlite", type=Path, default=Path("data/filingdiff_text.sqlite"))
    parser.add_argument("--extractions-dir", type=Path, default=Path("data/extractions"))
    parser.add_argument("--layout-dir", type=Path, default=Path("data/layout"))
    parser.add_argument("--slides-dir", type=Path, default=Path("data/slides"))
    parser.add_argument("--perturbed-dir", type=Path, default=Path("data/eval_perturbed"))
    parser.add_argument("--audits-dir", type=Path, default=Path("data/audits"))
    parser.add_argument("--golden", type=Path, default=Path("evals/golden_v1.jsonl"))
    parser.add_argument(
        "--golden-perturb",
        type=Path,
        default=Path("evals/golden_v1_with_perturb.jsonl"),
    )
    parser.add_argument(
        "--deterministic-only",
        action="store_true",
        help="Disable optional Hop-2 LLM bridge calls (0 API calls)",
    )
    parser.add_argument("--disable-visual-retrieval", action="store_true")
    parser.add_argument("--max-hops", type=int, default=2)
    return parser.parse_args(argv)


def _load_layout_meta(
    layout_dir: Path,
) -> tuple[dict[tuple[str, int], dict[str, str]], dict[tuple[str, int], dict[str, str]]]:
    """Load region_id -> crop_path and region_id -> label maps per (deck_id, slide)."""
    crops_map: dict[tuple[str, int], dict[str, str]] = {}
    labels_map: dict[tuple[str, int], dict[str, str]] = {}
    for lpath in sorted(layout_dir.glob("*/layout.json")):
        data = json.loads(lpath.read_text(encoding="utf-8"))
        deck_id = str(data["deck_id"])
        for s_obj in data.get("slides", []):
            s_idx = int(s_obj["slide_index"])
            c_dict: dict[str, str] = {}
            l_dict: dict[str, str] = {}
            for r in s_obj.get("regions", []):
                rid = str(r["region_id"])
                l_dict[rid] = str(r["label"])
                if r.get("crop_path"):
                    c_dict[rid] = str(r["crop_path"])
            crops_map[(deck_id, s_idx)] = c_dict
            labels_map[(deck_id, s_idx)] = l_dict
    return crops_map, labels_map


def _match_golden_to_verdicts(
    golden: list[GoldenClaim],
    verdicts_by_deck_slide: dict[tuple[str, int], list[AuditVerdict]],
) -> dict[str, Any]:
    """Match golden claims against audit verdicts via unified scorer logic."""
    preds_by_ds: dict[tuple[str, int], list[PredictedClaim]] = {}
    verdict_lookup: dict[str, AuditVerdict] = {}
    for ds, v_list in verdicts_by_deck_slide.items():
        preds_by_ds[ds] = []
        for v in v_list:
            verdict_lookup[v.claim_id] = v
            preds_by_ds[ds].append(
                PredictedClaim(
                    claim_id=v.claim_id,
                    slide_index=v.slide_index,
                    bbox_xyxy=v.bbox_xyxy,
                    extracted_value=v.claimed_value,
                    predicted_verdict=v.verdict,
                    confidence=v.confidence,
                    extracted_metric=v.metric_name,
                )
            )

    rep, _, mis_raw = evaluate_golden_predictions_by_deck(golden, preds_by_ds)
    misclassified = [
        (g, verdict_lookup[p.claim_id] if p is not None else None)
        for g, p in mis_raw
    ]
    return {
        "total_golden": rep.total_golden,
        "matched": rep.matched_claims,
        "golden_recall": rep.golden_recall,
        "numeric_exact_match": rep.numeric_exact_match,
        "verdict_accuracy": rep.verdict_accuracy,
        "discrepancy_precision": rep.discrepancy_precision,
        "discrepancy_recall": rep.discrepancy_recall,
        "benign_fpr": rep.benign_false_positive_rate,
        "mean_bbox_iou": rep.mean_bbox_iou,
        "mean_box_containment": rep.mean_box_containment,
        "misclassified": misclassified,
    }


def _render_eval_block(console: Console, title: str, res: dict[str, Any]) -> None:
    """Render evaluation metrics and misclassified item breakdown with Rich."""
    tbl = Table(title=title)
    tbl.add_column("Metric", style="cyan")
    tbl.add_column("Score", justify="right", style="magenta")
    tbl.add_row("Matched Golden Claims", f"{res['matched']}/{res['total_golden']}")
    tbl.add_row("Golden Recall", f"{res['golden_recall']:.3f}")
    tbl.add_row("Numeric Exact Match", f"{res['numeric_exact_match']:.3f}")
    tbl.add_row("Verdict Accuracy", f"{res['verdict_accuracy']:.3f}")
    tbl.add_row("Discrepancy Precision", f"{res['discrepancy_precision']:.3f}")
    tbl.add_row("Discrepancy Recall", f"{res['discrepancy_recall']:.3f}")
    tbl.add_row("Benign False-Positive Rate", f"{res['benign_fpr']:.3f}")
    tbl.add_row(
        "Mean BBox IoU",
        f"{res['mean_bbox_iou']:.3f}" if res["mean_bbox_iou"] is not None else "N/A",
    )
    tbl.add_row(
        "Mean Box Containment",
        f"{res['mean_box_containment']:.3f}" if res["mean_box_containment"] is not None else "N/A",
    )
    console.print(tbl)

    mis = res["misclassified"]
    if mis:
        mtbl = Table(title=f"Misclassified Items — {title}")
        mtbl.add_column("Claim ID", style="cyan")
        mtbl.add_column("Expected Verdict", style="green")
        mtbl.add_column("Predicted Verdict", style="red")
        mtbl.add_column("Hops", justify="right")
        mtbl.add_column("Rationale", style="white")
        for g, v in mis:
            if v is None:
                mtbl.add_row(g.claim_id, g.expected_verdict, "UNMATCHED", "-", "Claim not extracted")
            else:
                mtbl.add_row(g.claim_id, g.expected_verdict, v.verdict, str(v.hops_used), v.rationale[:110])
        console.print(mtbl)


def main(argv: list[str] | None = None) -> int:
    """Run full Track C audit over cached slide extractions and score benchmarks."""
    _configure_utf8_stdio()
    load_dotenv()
    args = parse_args(argv)
    console = Console(width=140 if not sys.stdout.isatty() else None)

    ext_files = sorted(args.extractions_dir.glob("*_claims.json"))
    if not ext_files:
        console.print(f"[red]No *_claims.json files found in {args.extractions_dir}[/red]")
        return 1

    crops_map, labels_map = _load_layout_meta(args.layout_dir)

    llm_extractor: VLMClaimExtractor | None = None
    if not args.deterministic_only:
        try:
            cfg = resolve_provider_config()
            llm_extractor = VLMClaimExtractor(cfg)
        except ValueError:
            llm_extractor = None

    args.audits_dir.mkdir(parents=True, exist_ok=True)
    verdict_counts: Counter[str] = Counter()
    hop_counts: Counter[int] = Counter()
    verdicts_by_deck_slide: dict[tuple[str, int], list[AuditVerdict]] = {}
    total_audited = 0

    with SecTruthStore(args.duckdb, args.sqlite, read_only=True) as store:
        matcher = XBRLMatcher(store)
        retriever = HybridRetriever(
            store,
            slides_dir=args.slides_dir,
            extractions_dir=args.extractions_dir,
            enable_visual=not args.disable_visual_retrieval,
        )
        engine = ReconciliationEngine(
            matcher=matcher,
            retriever=retriever,
            max_hops=args.max_hops,
            enable_llm_hop2=(not args.deterministic_only and llm_extractor is not None),
            llm_extractor=llm_extractor,
        )

        for epath in ext_files:
            payload = json.loads(epath.read_text(encoding="utf-8"))
            is_pert_file = epath.name == "PERTURBED_claims.json"
            out_verdicts: list[AuditVerdict] = []

            for s_obj in payload.get("slides", []):
                slide_claims = [ExtractedClaim.model_validate(c) for c in s_obj.get("claims", [])]
                if not slide_claims:
                    continue
                deck_id = slide_claims[0].deck_id
                slide_idx = slide_claims[0].slide_index

                if is_pert_file:
                    # deck_id in PERTURBED_claims ends with _<claim_id>, e.g. ..._pert_digit_nvda_01
                    matched_png = next(
                        (
                            p
                            for p in args.perturbed_dir.glob("*.png")
                            if deck_id.endswith(p.stem)
                        ),
                        None,
                    )
                    slide_img_path: Path | None = matched_png
                else:
                    slide_img_path = args.slides_dir / deck_id / f"slide_{slide_idx:03d}.png"

                reg_crops = crops_map.get((deck_id, slide_idx), {})
                reg_labels = labels_map.get((deck_id, slide_idx), {})

                for claim in slide_claims:
                    verdict_obj = engine.reconcile_claim(
                        claim,
                        slide_claims=slide_claims,
                        slide_image_path=slide_img_path,
                        region_crops=reg_crops,
                        region_labels=reg_labels,
                    )
                    out_verdicts.append(verdict_obj)
                    verdicts_by_deck_slide.setdefault((claim.deck_id, claim.slide_index), []).append(
                        verdict_obj
                    )
                    verdict_counts[verdict_obj.verdict] += 1
                    hop_counts[verdict_obj.hops_used] += 1
                    total_audited += 1

            out_name = (
                "PERTURBED_audit.json"
                if is_pert_file
                else f"{payload.get('deck_id', epath.stem)}_audit.json"
            )
            (args.audits_dir / out_name).write_text(
                json.dumps(
                    {
                        "total_claims": len(out_verdicts),
                        "verdicts": [v.model_dump() for v in out_verdicts],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

    summary_tbl = Table(title=f"Track C Audit Summary ({total_audited} claims audited)")
    summary_tbl.add_column("Verdict Class", style="cyan")
    summary_tbl.add_column("Count", justify="right", style="green")
    for v_name, cnt in sorted(verdict_counts.items()):
        summary_tbl.add_row(v_name, str(cnt))
    console.print(summary_tbl)

    hop_str = ", ".join(f"hops={k}: {hop_counts[k]}" for k in sorted(hop_counts))
    console.print(f"[bold]Hop Distribution:[/bold] {hop_str}\n")

    if args.golden.is_file():
        real_golden = load_golden_jsonl(args.golden)
        real_eval = _match_golden_to_verdicts(real_golden, verdicts_by_deck_slide)
        _render_eval_block(console, f"Real Golden Audit ({len(real_golden)} claims)", real_eval)

    if args.golden_perturb.is_file():
        pert_golden = load_golden_jsonl(args.golden_perturb)
        pert_eval = _match_golden_to_verdicts(pert_golden, verdicts_by_deck_slide)
        _render_eval_block(
            console,
            f"Combined Real + Perturbed Audit ({len(pert_golden)} claims)",
            pert_eval,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
