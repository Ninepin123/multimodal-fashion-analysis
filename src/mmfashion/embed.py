"""CLIP / SigLIP embedding extraction for every product (image + title).

Batched half-precision inference on CUDA (bf16 when the GPU supports it, else
fp16; float32 on CPU), L2-normalized float16 outputs aligned with the metadata
``row_idx`` order. Works through the shared ``get_image_features`` /
``get_text_features`` interface so CLIP and SigLIP are interchangeable.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np

from mmfashion.config import Config
from mmfashion.utils import get_logger, save_json

LOGGER = get_logger(__name__)


def pick_device(device: str = "auto") -> str:
    """Resolve the configured device string ('auto' -> cuda if available)."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_dtype(device: str):
    """bf16 on supporting CUDA GPUs, fp16 otherwise, float32 on CPU."""
    import torch

    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_vision_text_model(model_name: str, device: str = "auto"):
    """Load a CLIP/SigLIP-style model + processor on ``device`` in half precision."""
    import torch
    from transformers import AutoModel, AutoProcessor

    device = pick_device(device)
    dtype = pick_dtype(device)
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype)
    model = model.to(device).eval()
    processor = AutoProcessor.from_pretrained(model_name)
    LOGGER.info("loaded %s on %s in %s", model_name, device, str(dtype).removeprefix("torch."))
    if device.startswith("cuda"):
        LOGGER.info("peak GPU memory after load: %.0f MB", torch.cuda.max_memory_allocated() / 1e6)
    return model, processor, device, dtype


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization (zero rows pass through unchanged)."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _batched(items: Sequence, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def _n_batches(n_items: int, size: int) -> int:
    return (n_items + size - 1) // size


def features_tensor(output):
    """Return the projected embedding tensor from ``get_*_features``.

    transformers < 5 returns the tensor directly; transformers 5 returns a
    ``BaseModelOutputWithPooling`` whose ``pooler_output`` holds the projected
    features.
    """
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    return output


def embed_images(
    model, processor, image_batches: Iterable[Sequence], n_items: int,
    device: str, dtype,
) -> np.ndarray:
    """Embed pre-batched PIL images with ``model.get_image_features``.

    ``image_batches`` yields lists of PIL images; ``n_items`` is the total
    count (only used for sanity logging).
    """
    import torch

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for images in image_batches:
            pixel_values = processor(images=list(images), return_tensors="pt")["pixel_values"]
            feats = features_tensor(
                model.get_image_features(pixel_values=pixel_values.to(device=device, dtype=dtype))
            )
            chunks.append(feats.float().cpu().numpy())
    out = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 1), np.float32)
    if len(out) != n_items:
        msg = f"embedded {len(out)} images but expected {n_items}"
        raise RuntimeError(msg)
    return l2_normalize(out)


def embed_texts(
    model, processor, texts: Sequence[str], device: str, dtype, batch_size: int,
    max_length: int | None = None,
) -> np.ndarray:
    """Embed strings with ``model.get_text_features`` (truncated to max_length)."""
    import torch

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in _batched(texts, batch_size):
            tokenized = processor.tokenizer(
                list(batch), padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            )
            tokenized = {k: v.to(device) for k, v in tokenized.items()}
            feats = features_tensor(model.get_text_features(**tokenized))
            chunks.append(feats.float().cpu().numpy())
    out = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 1), np.float32)
    return l2_normalize(out)


def run_embed_step(cfg: Config, force: bool = False) -> dict[str, Path]:
    """Embed every metadata row; skip when outputs already exist and align."""
    out_dir = cfg.embeddings_dir
    image_path = out_dir / "image.npy"
    text_path = out_dir / "text.npy"
    ids_path = out_dir / "ids.npy"

    from mmfashion.data import read_metadata

    meta = read_metadata()
    row_indices = [int(i) for i in meta["row_idx"]]
    titles = [str(t) for t in meta["productDisplayName"]]

    if all(p.exists() for p in (image_path, text_path, ids_path)) and not force:
        existing_ids = np.load(ids_path)
        if list(existing_ids) == row_indices:
            LOGGER.info("embeddings already exist in %s (use --force to rebuild)", out_dir)
            return {"image": image_path, "text": text_path, "ids": ids_path}
        LOGGER.info("saved embeddings cover %d rows but metadata has %d -> re-embedding",
                    len(existing_ids), len(row_indices))

    from datasets import load_dataset
    from tqdm import tqdm

    batch_size = cfg.embed.batch_size

    model, processor, device, dtype = load_vision_text_model(cfg.embed.model, cfg.embed.device)
    ds = load_dataset(cfg.data.dataset, split=cfg.data.split)

    def image_batches() -> Iterator[list]:
        for batch in _batched(row_indices, batch_size):
            yield ds[batch]["image"]

    LOGGER.info("embedding %d images (batch %d) ...", len(row_indices), batch_size)
    image_emb = embed_images(
        model, processor,
        tqdm(image_batches(), desc="image", total=_n_batches(len(row_indices), batch_size)),
        len(row_indices), device, dtype,
    )

    LOGGER.info("embedding %d titles (batch %d) ...", len(titles), batch_size)
    text_emb = embed_texts(
        model, processor, titles, device, dtype, batch_size,
        max_length=cfg.embed.max_text_length,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(image_path, image_emb.astype(np.float16))
    np.save(text_path, text_emb.astype(np.float16))
    np.save(ids_path, np.asarray(row_indices, dtype=np.int64))
    save_json(
        out_dir / "embeddings_meta.json",
        {
            "model": cfg.embed.model,
            "dim": int(image_emb.shape[1]),
            "n_items": int(image_emb.shape[0]),
            "text_source": "productDisplayName",
            "normalized": True,
            "storage_dtype": "float16",
        },
    )
    if device.startswith("cuda"):
        import torch

        LOGGER.info("peak GPU memory during embedding: %.0f MB",
                    torch.cuda.max_memory_allocated() / 1e6)
    LOGGER.info("wrote %s, %s, %s", image_path, text_path, ids_path)
    return {"image": image_path, "text": text_path, "ids": ids_path}


def load_embeddings(cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (image, text, ids) embeddings as float32 for the current model slug."""
    out_dir = cfg.embeddings_dir
    image_emb = np.load(out_dir / "image.npy").astype(np.float32)
    text_emb = np.load(out_dir / "text.npy").astype(np.float32)
    ids = np.load(out_dir / "ids.npy")
    return image_emb, text_emb, ids


def encode_query_text(cfg: Config, queries: list[str]) -> np.ndarray:
    """Encode free-text queries with the configured model (L2-normalized).

    Used by zero-shot classification, retrieval and the dashboard search box.
    """
    model, processor, device, dtype = load_vision_text_model(cfg.embed.model, cfg.embed.device)
    return embed_texts(model, processor, queries, device, dtype, len(queries))


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m mmfashion.embed --config configs/smoke.yaml``."""
    import argparse

    parser = argparse.ArgumentParser(description="Extract CLIP embeddings")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    from mmfashion.config import load_config

    cfg = load_config(args.config)
    run_embed_step(cfg, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
