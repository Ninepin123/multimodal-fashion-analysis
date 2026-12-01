"""Clustering and 2-D embedding maps of the CLIP embedding spaces.

UMAP (cosine, seeded) projects a subsample of the image embeddings to 2-D for
a static scatter (``embedding_map.png``), an interactive plotly map
(``embedding_map.html``) and ``umap_2d.csv`` for the dashboard. KMeans and
sklearn's HDBSCAN (on a 10-D UMAP projection) are then scored against
masterCategory and articleType with NMI / ARI for the image, text and
image+text embeddings -> ``cluster_metrics.json``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mmfashion.config import Config
from mmfashion.utils import get_logger, save_json

LOGGER = get_logger(__name__)


def _umap_reducer(cfg: Config, n_components: int, n_points: int):
    """Seeded UMAP reducer with the configured neighbours / min_dist / cosine."""
    import umap

    return umap.UMAP(
        n_components=n_components,
        n_neighbors=min(cfg.umap.n_neighbors, n_points - 1),
        min_dist=cfg.umap.min_dist,
        metric="cosine",
        random_state=cfg.seed,
        n_jobs=1,  # required for reproducibility with random_state
    )


def run_cluster_step(cfg: Config, force: bool = False) -> dict:
    """2-D maps + cluster metrics -> figures, html, csv and ``cluster_metrics.json``."""
    out_path = cfg.reports_dir / "cluster_metrics.json"
    if out_path.exists() and not force:
        LOGGER.info("cluster metrics already exist at %s (use --force to rebuild)", out_path)
        import json

        with open(out_path, encoding="utf-8") as fh:
            return json.load(fh)

    from mmfashion.data import read_metadata
    from mmfashion.embed import load_embeddings

    meta = read_metadata()
    image_emb, text_emb, ids = load_embeddings(cfg)
    pos = {int(row_idx): i for i, row_idx in enumerate(ids)}
    n_points = min(cfg.umap.max_points, len(meta))
    sub = meta.sample(n=n_points, random_state=cfg.seed).sort_values("row_idx")
    rows = np.array([pos[int(r)] for r in sub["row_idx"]], dtype=np.int64)
    sub = sub.reset_index(drop=True)

    embeddings = {
        "image": image_emb[rows],
        "text": text_emb[rows],
        "image+text": np.hstack([image_emb[rows], text_emb[rows]]),
    }

    # ---- 2-D UMAP map on image embeddings ----------------------------------
    LOGGER.info("UMAP 2-D projection of %d image embeddings ...", n_points)
    reducer = _umap_reducer(cfg, 2, n_points)
    xy = reducer.fit_transform(embeddings["image"])
    umap_table = pd.DataFrame(
        {
            "row_idx": sub["row_idx"].astype(int),
            "x": xy[:, 0],
            "y": xy[:, 1],
            "masterCategory": sub["masterCategory"].astype(str),
            "articleType": sub["articleType"].astype(str),
            "productDisplayName": sub["productDisplayName"].astype(str),
        }
    )
    _embedding_map_png(cfg, umap_table)
    _embedding_map_html(cfg, umap_table)
    csv_path = cfg.reports_dir / "umap_2d.csv"
    umap_table.to_csv(csv_path, index=False, encoding="utf-8")
    LOGGER.info("umap table -> %s", csv_path)

    # ---- KMeans + HDBSCAN on each embedding --------------------------------
    from sklearn.cluster import HDBSCAN, KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    y_master = sub["masterCategory"].astype(str).to_numpy()
    y_article = sub["articleType"].astype(str).to_numpy()
    k = int(meta["masterCategory"].nunique())
    results: dict = {}
    for name, emb in embeddings.items():
        km = KMeans(n_clusters=k, random_state=cfg.seed, n_init=10).fit(emb)
        km_labels = km.labels_
        reducer10 = _umap_reducer(cfg, 10, n_points)
        emb10 = reducer10.fit_transform(emb)
        hdb = HDBSCAN(min_cluster_size=cfg.umap.hdbscan_min_cluster_size).fit(emb10)
        hdb_labels = hdb.labels_
        results[name] = {
            "kmeans": {
                "k": k,
                "nmi_masterCategory": float(normalized_mutual_info_score(y_master, km_labels)),
                "ari_masterCategory": float(adjusted_rand_score(y_master, km_labels)),
                "nmi_articleType": float(normalized_mutual_info_score(y_article, km_labels)),
                "ari_articleType": float(adjusted_rand_score(y_article, km_labels)),
            },
            "hdbscan": {
                "min_cluster_size": cfg.umap.hdbscan_min_cluster_size,
                "n_clusters": int(len(set(hdb_labels)) - (1 if -1 in hdb_labels else 0)),
                "noise_fraction": float(np.mean(hdb_labels == -1)),
                "nmi_masterCategory": float(normalized_mutual_info_score(y_master, hdb_labels)),
                "ari_masterCategory": float(adjusted_rand_score(y_master, hdb_labels)),
                "nmi_articleType": float(normalized_mutual_info_score(y_article, hdb_labels)),
                "ari_articleType": float(adjusted_rand_score(y_article, hdb_labels)),
            },
        }
        LOGGER.info("[%s] kmeans NMI(master) %.4f | hdbscan NMI(master) %.4f", name,
                    results[name]["kmeans"]["nmi_masterCategory"],
                    results[name]["hdbscan"]["nmi_masterCategory"])

    payload = {
        "n_points": int(n_points),
        "umap": {
            "n_neighbors": cfg.umap.n_neighbors,
            "min_dist": cfg.umap.min_dist,
            "metric": "cosine",
            "seed": cfg.seed,
            "note": "metrics computed on the same seeded subsample as the 2-D map",
        },
        "embeddings": results,
    }
    save_json(out_path, payload)
    LOGGER.info("cluster metrics -> %s", out_path)
    return payload


def _embedding_map_png(cfg: Config, table: pd.DataFrame) -> None:
    """Static scatter coloured by masterCategory (tail folded into 'Other')."""
    import matplotlib.pyplot as plt

    from mmfashion.plotting import savefig, scatter_series

    counts = table["masterCategory"].value_counts()
    groups: dict[str, np.ndarray] = {}
    other: list[np.ndarray] = []
    for name in counts.index:
        pts = table.loc[table["masterCategory"] == name, ["x", "y"]].to_numpy()
        if len(groups) < 7:
            groups[name] = pts
        else:
            other.append(pts)
    other_pts = np.vstack(other) if other else None

    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    scatter_series(ax, groups, other=other_pts)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    savefig(fig, cfg.figures_dir / "embedding_map.png",
            title=f"Image embedding space — UMAP 2-D, {len(table)} products")


def _embedding_map_html(cfg: Config, table: pd.DataFrame) -> None:
    """Interactive plotly scatter; hover shows title + articleType."""
    import plotly.express as px

    fig = px.scatter(
        table,
        x="x",
        y="y",
        color="masterCategory",
        hover_name="productDisplayName",
        hover_data={"articleType": True, "row_idx": True, "x": False, "y": False},
        labels={"x": "UMAP 1", "y": "UMAP 2"},
        category_orders={"masterCategory": list(table["masterCategory"].value_counts().index)},
        render_mode="webgl",
    )
    fig.update_traces(marker={"size": 4, "opacity": 0.6}, selector=None)
    fig.update_layout(
        title=f"Image embedding space — UMAP 2-D, {len(table)} products",
        template="plotly_white",
        font={"family": "system-ui, -apple-system, Segoe UI, sans-serif", "size": 11},
        legend={"itemsizing": "constant"},
        margin={"l": 50, "r": 20, "t": 50, "b": 40},
        width=880,
        height=640,
    )
    out = cfg.reports_dir / "embedding_map.html"
    fig.write_html(out, include_plotlyjs="cdn")
    LOGGER.info("interactive map -> %s", out)


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m mmfashion.cluster --config configs/smoke.yaml``."""
    import argparse

    parser = argparse.ArgumentParser(description="UMAP maps + clustering metrics")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    from mmfashion.config import load_config

    cfg = load_config(args.config)
    run_cluster_step(cfg, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
