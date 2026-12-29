"""Serverless Modal GPU app for ColQwen2 visual slide and query embeddings."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import modal
import numpy as np
from PIL import Image

MODEL_NAME = "vidore/colqwen2-v1.0-hf"
IMAGE_PAD_TOKEN = "<|image_pad|>"

logger = logging.getLogger(__name__)

app = modal.App("filingdiff-colqwen2")
hf_volume = modal.Volume.from_name("filingdiff-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "pillow",
        "numpy",
        "huggingface_hub",
    )
    .env({"HF_HOME": "/models/hf_cache"})
)


def _resize_if_needed(img: Image.Image, max_edge: int) -> Image.Image:
    """Proportionally downscale an RGB PIL image only if ``max(w, h) > max_edge``."""
    if max_edge <= 0:
        raise ValueError("max_edge must be positive")
    w, h = img.size
    if max(w, h) <= max_edge:
        return img
    scale = max_edge / float(max(w, h))
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _serialize_float16(arr: np.ndarray) -> bytes:
    """Serialize a 2D float array to compact little-endian float16 bytes."""
    return np.ascontiguousarray(arr, dtype=np.float16).tobytes()


def deserialize_embeddings(payload: dict[str, Any]) -> np.ndarray:
    """Reconstruct a float32 ``(n_tokens, dim)`` matrix from a Modal response dict."""
    n_tokens = int(payload["n_tokens"])
    dim = int(payload["dim"])
    raw_bytes = payload["embeddings"]
    arr_f16 = np.frombuffer(raw_bytes, dtype=np.float16).reshape(n_tokens, dim)
    return arr_f16.astype(np.float32)


@app.cls(
    image=image,
    gpu="L4",
    scaledown_window=180,
    timeout=600,
    volumes={"/models": hf_volume},
)
class ColQwen2Embedder:
    """Remote L4 GPU embedder running ``vidore/colqwen2-v1.0-hf`` in bfloat16."""

    @modal.enter()
    def load_model(self) -> None:
        """Load ColQwen2 processor and model once per Modal container lifecycle."""
        import torch
        from transformers import ColQwen2ForRetrieval, ColQwen2Processor

        self.processor = ColQwen2Processor.from_pretrained(MODEL_NAME)
        self.model = ColQwen2ForRetrieval.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        ).eval()

        tok_pad_id = self.processor.tokenizer.convert_tokens_to_ids(IMAGE_PAD_TOKEN)
        cfg_pad_id = getattr(self.model.config, "image_token_id", None)
        self.image_pad_token_id = (
            int(tok_pad_id)
            if isinstance(tok_pad_id, int) and tok_pad_id >= 0
            else int(cfg_pad_id if cfg_pad_id is not None else 151655)
        )
        print(
            f"[ColQwen2] loaded {MODEL_NAME} on {self.model.device}; "
            f"image_pad_token_id={self.image_pad_token_id} (config={cfg_pad_id})"
        )

    @modal.method()
    def embed_images(
        self,
        images_png_bytes: list[bytes],
        max_edge: int = 1280,
        image_tokens_only: bool = True,
    ) -> list[dict[str, Any]]:
        """Embed slide PNG bytes into filtered multi-vector patch embeddings."""
        import torch

        if not images_png_bytes:
            return []

        pil_images: list[Image.Image] = []
        for raw_png in images_png_bytes:
            with Image.open(io.BytesIO(raw_png)) as opened:
                rgb = opened.convert("RGB")
                pil_images.append(_resize_if_needed(rgb, max_edge=max_edge))

        inputs = self.processor(images=pil_images, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            batch_emb = outputs.embeddings

        input_ids = inputs.get("input_ids")
        attention_mask = inputs.get("attention_mask")
        results: list[dict[str, Any]] = []

        for idx, pil_img in enumerate(pil_images):
            emb = batch_emb[idx]
            raw_tokens = int(emb.shape[0])
            filter_mode = "unfiltered"

            if (
                image_tokens_only
                and input_ids is not None
                and input_ids.shape[:2] == batch_emb.shape[:2]
            ):
                patch_mask = input_ids[idx] == self.image_pad_token_id
                if bool(patch_mask.any()):
                    emb = emb[patch_mask]
                    filter_mode = f"image_pad_id={self.image_pad_token_id}"
                elif (
                    attention_mask is not None
                    and attention_mask.shape[:2] == batch_emb.shape[:2]
                ):
                    emb = emb[attention_mask[idx].bool()]
                    filter_mode = "attention_mask_fallback"
            elif (
                attention_mask is not None
                and attention_mask.shape[:2] == batch_emb.shape[:2]
            ):
                emb = emb[attention_mask[idx].bool()]
                filter_mode = "attention_mask"

            emb_f32 = emb.detach().float()
            norms = torch.linalg.vector_norm(emb_f32, dim=-1)
            mean_norm = float(norms.mean().item()) if norms.numel() > 0 else 0.0
            normalized = bool(abs(mean_norm - 1.0) < 0.02)

            arr_np = emb_f32.cpu().numpy()
            n_tokens, dim = int(arr_np.shape[0]), int(arr_np.shape[1])
            print(
                f"[embed_images] idx={idx} size={pil_img.size} raw_tokens={raw_tokens} "
                f"kept_tokens={n_tokens} dim={dim} mode={filter_mode} mean_norm={mean_norm:.4f}"
            )
            results.append(
                {
                    "embeddings": _serialize_float16(arr_np),
                    "n_tokens": n_tokens,
                    "dim": dim,
                    "raw_tokens": raw_tokens,
                    "normalized": normalized,
                    "mean_norm": mean_norm,
                    "image_size": [pil_img.width, pil_img.height],
                    "image_pad_token_id": self.image_pad_token_id,
                    "filter_mode": filter_mode,
                }
            )
        return results

    @modal.method()
    def embed_queries(self, queries: list[str]) -> list[dict[str, Any]]:
        """Embed text search queries into trimmed multi-vector token embeddings."""
        import torch

        if not queries:
            return []

        inputs = self.processor(
            text=queries,
            return_tensors="pt",
            padding=True,
        ).to(self.model.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            batch_emb = outputs.embeddings

        attention_mask = inputs.get("attention_mask")
        results: list[dict[str, Any]] = []

        for idx, query_text in enumerate(queries):
            emb = batch_emb[idx]
            raw_tokens = int(emb.shape[0])
            if (
                attention_mask is not None
                and attention_mask.shape[:2] == batch_emb.shape[:2]
            ):
                emb = emb[attention_mask[idx].bool()]

            emb_f32 = emb.detach().float()
            norms = torch.linalg.vector_norm(emb_f32, dim=-1)
            mean_norm = float(norms.mean().item()) if norms.numel() > 0 else 0.0
            normalized = bool(abs(mean_norm - 1.0) < 0.02)

            arr_np = emb_f32.cpu().numpy()
            n_tokens, dim = int(arr_np.shape[0]), int(arr_np.shape[1])
            print(
                f"[embed_queries] idx={idx} q={query_text[:48]!r} raw_tokens={raw_tokens} "
                f"kept_tokens={n_tokens} dim={dim} mean_norm={mean_norm:.4f}"
            )
            results.append(
                {
                    "embeddings": _serialize_float16(arr_np),
                    "n_tokens": n_tokens,
                    "dim": dim,
                    "raw_tokens": raw_tokens,
                    "normalized": normalized,
                    "mean_norm": mean_norm,
                }
            )
        return results


@app.local_entrypoint()
def smoke_test() -> None:
    """Smoke-test ColQwen2 on 2 slides and 2 queries via Modal."""
    slide_paths = [
        Path("data/slides/NVDA_Q3_FY27/slide_009.png"),
        Path("data/slides/CRM_Q3_FY27/slide_026.png"),
    ]
    queries = [
        "GAAP P&L Financial Measures table revenue operating income diluted EPS",
        "GAAP to Non-GAAP Financial Reconciliation operating income free cash flow",
    ]
    png_bytes = [p.read_bytes() for p in slide_paths]

    embedder = ColQwen2Embedder()
    img_res = embedder.embed_images.remote(png_bytes, max_edge=1280, image_tokens_only=True)
    q_res = embedder.embed_queries.remote(queries)

    for path, res in zip(slide_paths, img_res, strict=True):
        mat = deserialize_embeddings(res)
        print(
            f"Slide {path}: shape={mat.shape}, raw_tokens={res['raw_tokens']}, "
            f"normalized={res['normalized']} (mean_norm={res['mean_norm']:.4f}), "
            f"pad_id={res['image_pad_token_id']}"
        )

    for q_txt, q_out in zip(queries, q_res, strict=True):
        q_mat = deserialize_embeddings(q_out)
        scores = [
            float((q_mat @ deserialize_embeddings(d_out).T).max(axis=1).sum())
            for d_out in img_res
        ]
        print(
            f"Query {q_txt[:45]!r} shape={q_mat.shape} "
            f"mean_norm={q_out['mean_norm']:.4f} MaxSim={scores}"
        )
