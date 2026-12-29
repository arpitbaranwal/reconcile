"""Offline unit tests for Step 5 layout hygiene, dark-mode charts, and VLM extraction."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image, ImageDraw

from filingdiff.vision.chart_geometry import analyze_bar_chart
from filingdiff.vision.layout import (
    LayoutRegion,
    filter_financial_regions,
    is_extraction_crop_candidate,
    is_financial_slide,
)
from filingdiff.vision.vlm_extractor import (
    PROMPT_VERSION,
    ExtractionCache,
    RateLimiter,
    VLMClaimExtractor,
    build_completion_kwargs,
    resolve_provider_config,
)


def _region(
    rid: str,
    label: str,
    bbox: list[float],
    *,
    score: float = 0.9,
    native_text: str | None = None,
    size: tuple[int, int] = (1920, 1080),
) -> LayoutRegion:
    w, h = size
    return LayoutRegion(
        region_id=rid,
        deck_id="TEST",
        slide_index=5,
        label=label,
        score=score,
        bbox_xyxy=bbox,
        bbox_px=[
            round(bbox[0] * w),
            round(bbox[1] * h),
            round(bbox[2] * w),
            round(bbox[3] * h),
        ],
        contained_native_text=native_text,
    )


def test_filter_financial_regions_hygiene_and_divider_detection() -> None:
    """Filters corner logos and overlapped headers while promoting disclaimers and KPIs."""
    regions = [
        _region("r_logo", "picture", [0.934, 0.955, 0.983, 0.974], score=0.84),
        _region("r_hdr", "section_header", [0.421, 0.075, 0.579, 0.118], score=0.67, native_text="Gross Margin"),
        _region("r_hdr_pic", "picture", [0.421, 0.075, 0.579, 0.118], score=0.38),
        _region("r_chart", "picture", [0.095, 0.238, 0.897, 0.804], score=0.87),
        _region("r_disc", "text", [0.058, 0.902, 0.932, 0.932], score=0.87),
        _region("r_kpi", "section_header", [0.809, 0.254, 0.858, 0.273], score=0.68, native_text="$115.8B"),
    ]

    filtered = filter_financial_regions(regions, (1920, 1080))
    ids = {r.region_id: r for r in filtered}

    assert "r_logo" not in ids
    assert "r_hdr_pic" not in ids
    assert "r_chart" in ids
    assert ids["r_disc"].is_footnote_candidate is True
    assert is_extraction_crop_candidate(ids["r_disc"]) is True
    assert ids["r_kpi"].is_kpi_callout is True
    assert is_extraction_crop_candidate(ids["r_kpi"]) is True
    assert is_financial_slide(filtered) is True

    # Divider/cover-only slide should be flagged non-financial.
    divider = filter_financial_regions(
        [
            _region("bg", "picture", [0.0, 0.0, 1.0, 1.0], score=0.36),
            _region("logo", "picture", [0.04, 0.07, 0.23, 0.14], score=0.94),
            _region("ttl", "title", [0.04, 0.27, 0.36, 0.38], score=0.76, native_text="Q3 FY27"),
            _region("dt", "text", [0.04, 0.39, 0.16, 0.41], score=0.70),
        ],
        (1920, 1080),
    )
    assert is_financial_slide(divider) is False


def test_dark_mode_and_multipanel_bar_chart_geometry(tmp_path: Path) -> None:
    """Detects dark-mode background and clusters side-by-side multi-panel bar charts."""
    # 1. Dark-mode zero-baseline 2-panel chart (left GAAP, right Non-GAAP)
    img_path = tmp_path / "dark_multipanel.png"
    img = Image.new("RGB", (1200, 600), (8, 12, 18))
    draw = ImageDraw.Draw(img)
    baseline_y = 520
    # Thin horizontal X-axis lines cleanly below the bar bottoms
    draw.line([(40, baseline_y + 2), (500, baseline_y + 2)], fill=(120, 120, 120), width=2)
    draw.line([(700, baseline_y + 2), (1160, baseline_y + 2)], fill=(120, 120, 120), width=2)
    # Left panel: 73.4% (367px) and 74.8% (374px)
    draw.rectangle([90, baseline_y - 366, 210, baseline_y], fill=(120, 120, 120))
    draw.rectangle([290, baseline_y - 373, 410, baseline_y], fill=(118, 185, 0))
    # Right panel: 73.5% (368px) and 74.9% (375px) separated by wide center gap
    draw.rectangle([750, baseline_y - 367, 870, baseline_y], fill=(120, 120, 120))
    draw.rectangle([950, baseline_y - 374, 1070, baseline_y], fill=(118, 185, 0))
    img.save(img_path)

    full_res = analyze_bar_chart(img_path, expected_values=[73.4, 74.8, 73.5, 74.9])
    assert full_res.background_theme == "dark"
    assert full_res.bar_count == 4
    assert len(full_res.panels) == 2
    assert full_res.panels[0].bar_heights_px == [367, 374]
    assert full_res.panels[1].bar_heights_px == [368, 375]
    assert full_res.verdict == "VERIFIED_MATCH"

    # Also supports evaluating a single panel's expected values when len(bars) > len(values)
    panel_res = analyze_bar_chart(img_path, expected_values=[73.5, 74.9], panel_index=1)
    assert panel_res.bar_count == 2
    assert panel_res.bar_heights_px == [368, 375]
    assert panel_res.verdict == "VERIFIED_MATCH"

    # 2. Dark-mode truncated-axis chart -> VISUAL_DISTORTION
    trunc_path = tmp_path / "dark_truncated.png"
    timg = Image.new("RGB", (800, 500), (15, 23, 42))
    tdraw = ImageDraw.Draw(timg)
    tdraw.line([(80, 440), (720, 440)], fill=(180, 180, 180), width=2)
    tdraw.rectangle([180, 440 - 110, 300, 440], fill=(71, 85, 105))
    tdraw.rectangle([480, 440 - 340, 600, 440], fill=(56, 189, 248))
    timg.save(trunc_path)

    trunc_res = analyze_bar_chart(trunc_path, expected_values=[20.1, 22.4])
    assert trunc_res.background_theme == "dark"
    assert trunc_res.distortion_factor is not None and trunc_res.distortion_factor > 2.5
    assert trunc_res.verdict == "VISUAL_DISTORTION"


class _FakeCompletions:
    """Mock OpenAI chat.completions resource returning scripted responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        text = self._responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=150, completion_tokens=60),
        )


def test_vlm_json_retry_and_content_addressed_cache(tmp_path: Path) -> None:
    """Recovers from malformed JSON via bounded retry and serves cached repeats cleanly."""
    slide_path = tmp_path / "slide_003.png"
    Image.new("RGB", (800, 450), (12, 12, 12)).save(slide_path)

    regions = [
        _region(
            "NVDA_s003_r01_kpi",
            "section_header",
            [0.80, 0.25, 0.86, 0.28],
            native_text="$115.8B",
            size=(800, 450),
        )
    ]
    # Set is_kpi_callout explicitly or run filter_financial_regions
    filtered = filter_financial_regions(regions, (800, 450))

    bad_json = '{"claims": [{"metric_name": "Revenue", "numeric_value": "bad_float"}]}'
    valid_json = json.dumps(
        {
            "claims": [
                {
                    "source_region_id": "NVDA_s003_r01_kpi",
                    "raw_text": "Q3 FY27 Revenue $115.8B",
                    "metric_name": "Revenue",
                    "numeric_value": 115.8,
                    "unit": "USD",
                    "scale": "BILLION",
                    "period_label": "Q3 FY27",
                    "gaap_basis": "GAAP",
                    "is_explicitly_labeled_non_gaap": False,
                    "footnote_markers": [],
                    "footnote_text": None,
                    "chart_series": [],
                    "confidence": 0.98,
                }
            ],
            "slide_footnotes": ["In billions"],
        }
    )

    fake_completions = _FakeCompletions([bad_json, valid_json])
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=fake_completions))
    cfg = resolve_provider_config(
        provider="gemini",
        env={"VLM_PROVIDER": "gemini", "GEMINI_API_KEY": "fake-key"},
    )
    cache = ExtractionCache(tmp_path / "cache")
    extractor = VLMClaimExtractor(
        cfg,
        cache=cache,
        rate_limiter=RateLimiter(600, sleeper=lambda _: None),
        client=fake_client,
        sleeper=lambda _: None,
    )

    res1 = extractor.extract_slide(
        deck_id="NVDA_Q3_FY27",
        ticker="NVDA",
        slide_index=3,
        slide_image_path=slide_path,
        regions=filtered,
    )
    assert res1.cached is False
    assert res1.json_retries == 1
    assert len(fake_completions.calls) == 2
    assert len(res1.claims) == 1
    assert res1.claims[0].bbox_xyxy == [0.8, 0.25, 0.86, 0.28]
    assert res1.claims[0].numeric_value == 115.8

    # Second call with unchanged image + model + prompt hits disk cache (0 API calls)
    res2 = extractor.extract_slide(
        deck_id="NVDA_Q3_FY27",
        ticker="NVDA",
        slide_index=3,
        slide_image_path=slide_path,
        regions=filtered,
    )
    assert res2.cached is True
    assert len(fake_completions.calls) == 2

    # Changing prompt_version invalidates cache cleanly
    extractor_v2 = VLMClaimExtractor(
        cfg,
        cache=cache,
        rate_limiter=RateLimiter(600, sleeper=lambda _: None),
        client=SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions([valid_json]))),
        prompt_version=f"{PROMPT_VERSION}-test",
    )
    res3 = extractor_v2.extract_slide(
        deck_id="NVDA_Q3_FY27",
        ticker="NVDA",
        slide_index=3,
        slide_image_path=slide_path,
        regions=filtered,
    )
    assert res3.cached is False


def test_provider_config_resolver_and_no_gemini_penalties() -> None:
    """Resolves gemini/openrouter/custom endpoints and omits penalty parameters."""
    gem_cfg = resolve_provider_config(
        env={"VLM_PROVIDER": "gemini", "GEMINI_API_KEY": "g-key"},
    )
    assert gem_cfg.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert gem_cfg.model == "gemini-3.5-flash-lite"
    assert gem_cfg.rpm_limit == 12
    assert gem_cfg.supports_penalties is False

    kwargs = build_completion_kwargs(gem_cfg, [{"role": "user", "content": "hi"}])
    assert "frequency_penalty" not in kwargs
    assert "presence_penalty" not in kwargs

    or_cfg = resolve_provider_config(
        env={"VLM_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "or-key"},
    )
    assert or_cfg.base_url == "https://openrouter.ai/api/v1"
    assert or_cfg.model == "nvidia/nemotron-3.5-super-vl:free"
    assert or_cfg.rpm_limit == 4

    custom_cfg = resolve_provider_config(
        env={
            "VLM_PROVIDER": "custom",
            "VLM_BASE_URL": "https://my-vllm.modal.run/v1",
            "VLM_MODEL": "Qwen/Qwen2.5-VL-7B-Instruct",
        },
    )
    assert custom_cfg.base_url == "https://my-vllm.modal.run/v1"
    assert custom_cfg.api_key == "EMPTY"
    assert custom_cfg.model == "Qwen/Qwen2.5-VL-7B-Instruct"
