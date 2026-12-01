"""Exploratory data analysis: category bars, histograms, heatmap, image grid.

All figures land in ``reports/<run_name>/figures/``; a compact
``eda_summary.json`` (row counts, class counts, missing values) sits next to
them.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mmfashion.config import Config
from mmfashion.data import read_metadata
from mmfashion.plotting import (
    INK,
    INK_2,
    SURFACE,
    heatmap,
    histogram,
    horizontal_bars,
    savefig,
)
from mmfashion.utils import get_logger, save_json

LOGGER = get_logger(__name__)

BAR_COLUMNS: list[tuple[str, int]] = [
    # (column, top-N to show)
    ("masterCategory", 20),
    ("articleType", 20),
    ("gender", 10),
    ("season", 10),
    ("usage", 10),
    ("baseColour", 15),
]


def _bar_figure(meta: pd.DataFrame, column: str, top_n: int, out_dir: Path) -> Path:
    counts = meta[column].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(counts) + 1.4))
    horizontal_bars(ax, list(counts.index), [int(v) for v in counts.values])
    ax.set_xlabel("number of products")
    n_total = int(meta[column].nunique())
    title = f"{column} — top {len(counts)} of {n_total} classes"
    return savefig(fig, out_dir / f"{column}.png", title=title)


def run_eda_step(cfg: Config, force: bool = False) -> dict:
    """Generate every EDA figure + ``eda_summary.json``. Returns the summary."""
    fig_dir = cfg.figures_dir
    summary_path = cfg.reports_dir / "eda_summary.json"
    if summary_path.exists() and not force:
        LOGGER.info("EDA summary already exists at %s (use --force to rebuild)", summary_path)
        import json

        with open(summary_path, encoding="utf-8") as fh:
            return json.load(fh)

    meta = read_metadata()
    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for column, top_n in BAR_COLUMNS:
        written.append(_bar_figure(meta, column, top_n, fig_dir))

    # year histogram
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    histogram(ax, meta["year"], bins=range(int(meta["year"].min()), int(meta["year"].max()) + 2))
    ax.set_xlabel("year")
    ax.set_ylabel("number of products")
    written.append(savefig(fig, fig_dir / "year_hist.png", title="Products per year"))

    # title length in words
    lengths = meta["productDisplayName"].str.split().str.len()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    histogram(ax, lengths, bins=range(0, int(lengths.max()) + 2))
    ax.set_xlabel("title length (words)")
    ax.set_ylabel("number of products")
    written.append(savefig(fig, fig_dir / "title_length_hist.png",
                           title="productDisplayName length"))

    # gender x masterCategory count heatmap
    pivot = pd.crosstab(meta["gender"], meta["masterCategory"])
    fig, ax = plt.subplots(figsize=(1.1 * len(pivot.columns) + 2.2, 0.55 * len(pivot.index) + 1.8))
    heatmap(ax, pivot.to_numpy(), list(pivot.columns), list(pivot.index))
    written.append(savefig(fig, fig_dir / "gender_mastercategory_heatmap.png",
                           title="Gender × masterCategory"))

    # sample image grid: 6 categories x 4 images
    written.append(_image_grid(cfg, meta, fig_dir))

    # ---- summary json -------------------------------------------------------
    from mmfashion.data import load_raw

    raw = load_raw(cfg)
    summary = {
        "dataset": cfg.data.dataset,
        "split": cfg.data.split,
        "n_rows_raw": int(len(raw)),
        "n_rows": int(len(meta)),
        "rows_per_split": {k: int(v) for k, v in meta["split"].value_counts().items()},
        "n_classes": {
            c: int(meta[c].nunique())
            for c in ["masterCategory", "subCategory", "articleType", "baseColour",
                      "season", "usage", "gender"]
        },
        "missing_values_raw": {c: int(raw[c].isna().sum()) for c in cfg.data.key_columns},
        "missing_values_after_cleaning": {
            c: int(meta[c].isna().sum()) for c in cfg.data.key_columns
        },
        "year_range": [int(meta["year"].min()), int(meta["year"].max())],
        "title_length_words": {
            "mean": float(lengths.mean()),
            "median": float(lengths.median()),
            "max": int(lengths.max()),
        },
    }
    save_json(summary_path, summary)
    LOGGER.info("wrote %d figures + summary to %s", len(written), fig_dir)
    for p in written:
        LOGGER.info("figure -> %s", p)
    LOGGER.info("summary -> %s", summary_path)
    return summary


def _image_grid(cfg: Config, meta: pd.DataFrame, fig_dir: Path) -> Path:
    """One row per category (6), up to four sample images each, titled by articleType."""
    categories = list(meta["masterCategory"].value_counts().head(6).index)
    picked: list[tuple[str, list[int], list[str]]] = []
    for cat in categories:
        sub = meta[meta["masterCategory"] == cat]
        sub = sub.sample(n=min(4, len(sub)), random_state=cfg.seed)
        picked.append((cat, list(sub["row_idx"]), list(sub["articleType"])))

    from mmfashion.data import fetch_images

    flat_idx = [i for _, idxs, _ in picked for i in idxs]
    images = fetch_images(cfg, flat_idx)

    fig, axes = plt.subplots(
        len(picked), 4, figsize=(7.6, 1.55 * len(picked)),
        gridspec_kw={"wspace": 0.06, "left": 0.16, "right": 0.99, "top": 0.93, "bottom": 0.01},
    )
    axes = np.atleast_2d(axes)
    pos = 0
    for row, (cat, _idxs, types) in enumerate(picked):
        for col in range(4):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if col < len(types):
                ax.imshow(images[pos].convert("RGB"))
                if col == 0:
                    ax.text(
                        -0.06, 0.5, cat, transform=ax.transAxes, rotation=90,
                        va="center", ha="right", fontsize=9, color=INK, fontweight="600",
                    )
                ax.set_xlabel(types[col], fontsize=7, color=INK_2, labelpad=2)
                pos += 1
            else:
                ax.axis("off")
    fig.suptitle("Sample images by masterCategory", fontsize=12, fontweight="600", color=INK)
    fig.patch.set_facecolor(SURFACE)
    return savefig(fig, fig_dir / "image_grid.png")


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m mmfashion.eda --config configs/smoke.yaml``."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate EDA figures and summary")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    from mmfashion.config import load_config

    cfg = load_config(args.config)
    run_eda_step(cfg, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
