"""Load the fashion catalogue metadata, clean it, split it, save parquet.

Images are NOT stored in the parquet file; every row keeps ``row_idx`` (its
index into the Hugging Face dataset) so any step that needs pixels can fetch
the image on demand.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from mmfashion.config import Config
from mmfashion.utils import get_logger, seed_everything

LOGGER = get_logger(__name__)

METADATA_PATH = Path("data") / "processed" / "metadata.parquet"
TASKS = ("articleType", "usage")
SPLITS = ("train", "val", "test")


def load_raw(cfg: Config, keep_images: bool = False) -> pd.DataFrame:
    """Load the raw Hugging Face table (optionally with the image column)."""
    from datasets import load_dataset  # heavy import, kept local

    cols = cfg.data.key_columns + ["year"] + (["image"] if keep_images else [])
    ds = load_dataset(cfg.data.dataset, split=cfg.data.split)
    table = ds.select_columns([c for c in cols if c in ds.column_names])
    frame = table.to_pandas()
    if "year" in frame.columns:
        frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    return frame


def stratify_key(labels: pd.Series, min_count: int = 10) -> pd.Series:
    """Stratification labels that are safe for ``train_test_split``.

    Classes with fewer than ``min_count`` rows (e.g. masterCategory ``Home``
    has a single product) cannot be stratified, so they are folded into the
    most frequent class: their rows are then assigned to splits at random.
    """
    counts = labels.value_counts()
    rare = counts[counts < min_count].index
    if len(rare) == 0:
        return labels
    return labels.where(~labels.isin(rare), counts.index[0])


def assign_split(frame: pd.DataFrame, test_size: float, val_size: float,
                 seed: int) -> pd.DataFrame:
    """Add a stratified ``split`` column (train/val/test) on ``masterCategory``.

    ``val_size`` is interpreted as a fraction of the FULL frame; the second
    split therefore takes ``val_size / (1 - test_size)`` of the remainder.
    """
    val_frac_of_rest = val_size / (1.0 - test_size)
    train_val, test = train_test_split(
        frame, test_size=test_size, stratify=stratify_key(frame["masterCategory"]),
        random_state=seed,
    )
    train, val = train_test_split(
        train_val, test_size=val_frac_of_rest,
        stratify=stratify_key(train_val["masterCategory"]),
        random_state=seed,
    )
    frame = frame.copy()
    frame.loc[train.index, "split"] = "train"
    frame.loc[val.index, "split"] = "val"
    frame.loc[test.index, "split"] = "test"
    return frame


def build_metadata(cfg: Config) -> pd.DataFrame:
    """Clean the raw table, add ``row_idx`` + the global ``split`` column.

    Steps
    -----
    1. Load the raw table (no images).
    2. Drop rows with missing values in the key columns (year included).
    3. Cast ``year`` to int.
    4. Keep ``row_idx`` = the position in the HF dataset so images can be
       fetched later.
    5. Optionally take a seeded stratified sub-sample (``max_samples``).
    6. One global stratified split on ``masterCategory``:
       train 0.7 / val 0.1 / test 0.2.
    """
    seed_everything(cfg.seed)
    raw = load_raw(cfg)
    raw = raw.reset_index(drop=True)
    raw["row_idx"] = raw.index

    needed = [c for c in cfg.data.key_columns + ["year"] if c in raw.columns]
    before = len(raw)
    raw = raw.dropna(subset=needed).reset_index(drop=True)
    LOGGER.info("dropped %d rows with missing key values (%d kept)", before - len(raw), len(raw))

    raw["year"] = raw["year"].astype(int)

    if cfg.data.max_samples is not None and cfg.data.max_samples < len(raw):
        raw, _ = train_test_split(
            raw,
            train_size=cfg.data.max_samples,
            stratify=stratify_key(raw["masterCategory"]),
            random_state=cfg.seed,
        )
        raw = raw.reset_index(drop=True)
        LOGGER.info("stratified sub-sample: %d rows", len(raw))

    raw = assign_split(raw, cfg.data.test_size, cfg.data.val_size, cfg.seed)
    for name in SPLITS:
        LOGGER.info("split %-5s %6d rows", name, int((raw["split"] == name).sum()))
    return raw.sort_values("row_idx").reset_index(drop=True)


def run_data_step(cfg: Config, force: bool = False) -> Path:
    """CLI entry: build and save ``data/processed/metadata.parquet``.

    A small sidecar JSON records which dataset/sampling produced the parquet;
    if the current config differs (e.g. smoke -> local with a different
    ``max_samples``), the metadata is rebuilt instead of silently reused.
    """
    sidecar = METADATA_PATH.with_suffix(".meta.json")
    fingerprint = {
        "dataset": cfg.data.dataset,
        "split": cfg.data.split,
        "max_samples": cfg.data.max_samples,
        "seed": cfg.seed,
    }
    if METADATA_PATH.exists() and sidecar.exists() and not force:
        import json

        with open(sidecar, encoding="utf-8") as fh:
            existing = json.load(fh)
        if existing == fingerprint:
            LOGGER.info("metadata already exists at %s (use --force to rebuild)", METADATA_PATH)
            return METADATA_PATH
        LOGGER.info("metadata fingerprint changed (%s != %s) -> rebuilding",
                    existing, fingerprint)
    meta = build_metadata(cfg)
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(METADATA_PATH, index=False)
    from mmfashion.utils import save_json

    save_json(sidecar, fingerprint)
    LOGGER.info("wrote %d rows to %s", len(meta), METADATA_PATH)
    return METADATA_PATH


def read_metadata(path: str | Path = METADATA_PATH) -> pd.DataFrame:
    """Read the processed metadata parquet."""
    frame = pd.read_parquet(path)
    frame["split"] = frame["split"].astype(str)
    frame["year"] = frame["year"].astype(int)
    return frame


def task_labels(meta: pd.DataFrame, task: str, top_k: int, min_count: int) -> list[str]:
    """Return the kept label strings for a task.

    ``articleType`` keeps the ``top_k`` most frequent classes; ``usage`` keeps
    every class with at least ``min_count`` samples. The order (descending
    frequency) is the canonical label order used everywhere downstream.
    """
    if task not in TASKS:
        msg = f"unknown task {task!r}; expected one of {list(TASKS)}"
        raise ValueError(msg)
    counts = meta[task].value_counts()
    if task == "articleType":
        return list(counts.head(top_k).index)
    return list(counts[counts >= min_count].index)


def task_frame(meta: pd.DataFrame, task: str, top_k: int, min_count: int) -> pd.DataFrame:
    """Rows of ``meta`` whose ``task`` label is kept, with a ``label`` column.

    The label is cast to string so every downstream consumer (sklearn heads,
    CLIP prompts, reports) sees plain strings.
    """
    kept = task_labels(meta, task, top_k, min_count)
    sub = meta[meta[task].isin(kept)].copy()
    sub["label"] = sub[task].astype(str)
    sub["label"] = pd.Categorical(sub["label"], categories=kept)
    return sub.reset_index(drop=True)


def fetch_images(cfg: Config, row_indices: list[int]):
    """Return the PIL images at the given HF-dataset positions (in order)."""
    from datasets import load_dataset  # heavy import, kept local

    ds = load_dataset(cfg.data.dataset, split=cfg.data.split)
    return [ds[int(i)]["image"] for i in row_indices]


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m mmfashion.data --config configs/smoke.yaml``."""
    import argparse

    parser = argparse.ArgumentParser(description="Build the metadata parquet")
    parser.add_argument("--config", required=True, help="path to a YAML config")
    parser.add_argument("--force", action="store_true", help="rebuild even if outputs exist")
    args = parser.parse_args(argv)
    from mmfashion.config import load_config

    cfg = load_config(args.config)
    path = run_data_step(cfg, force=args.force)
    LOGGER.info("done; metadata: %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
