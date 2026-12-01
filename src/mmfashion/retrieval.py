"""Cross-modal retrieval: text->image and image->text on the test split.

Every metric uses the same-item convention: query ``i`` (a test row) should
retrieve the test item ``i`` itself from the gallery. A FAISS ``IndexFlatIP``
over ALL image embeddings (id-mapped to ``row_idx``) is saved for the
dashboard's free-text search, and a qualitative figure shows the top-5 images
for a few hand-written queries.
"""

from __future__ import annotations

import numpy as np

from mmfashion.config import Config
from mmfashion.metrics import mean_reciprocal_rank, median_rank, ranks_from_similarity, recall_at_k
from mmfashion.utils import get_logger, save_json

LOGGER = get_logger(__name__)

QUERY_BLOCK = 512  # queries per similarity block (keeps memory bounded)


def _summarize_ranks(all_ranks: np.ndarray, ks: list[int]) -> dict:
    """Aggregate rank arrays into the reported metric dict."""
    out: dict = {}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(all_ranks, k)
    out["mrr"] = mean_reciprocal_rank(all_ranks)
    out["median_rank"] = median_rank(all_ranks)
    return out


def crossmodal_ranks(query: np.ndarray, gallery: np.ndarray, ks: list[int],
                     block: int = QUERY_BLOCK) -> tuple[np.ndarray, dict]:
    """Ranks + metric summary when query ``i``'s ground truth is gallery ``i``.

    Similarity blocks are computed in chunks so the full (n x n) matrix is
    never materialized.
    """
    ranks_parts: list[np.ndarray] = []
    for start in range(0, len(query), block):
        stop = min(start + block, len(query))
        sim = query[start:stop] @ gallery.T
        ranks_parts.append(ranks_from_similarity(sim, np.arange(start, stop)))
    ranks = np.concatenate(ranks_parts) if ranks_parts else np.zeros(0, dtype=np.int64)
    return ranks, _summarize_ranks(ranks, ks)


def build_faiss_index(cfg: Config, image_emb: np.ndarray, ids: np.ndarray):
    """Build (and save) an id-mapped flat inner-product index over all images."""
    import faiss

    dim = image_emb.shape[1]
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
    index.add_with_ids(np.ascontiguousarray(image_emb.astype(np.float32)),
                       np.asarray(ids, dtype=np.int64))
    cfg.index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(cfg.index_path))
    np.save(cfg.index_path.with_name(cfg.index_path.stem + "_ids.npy"),
            np.asarray(ids, dtype=np.int64))
    LOGGER.info("faiss index (%d vectors, dim %d) -> %s", index.ntotal, dim, cfg.index_path)
    return index


def run_retrieval_step(cfg: Config, force: bool = False) -> dict:
    """Text<->image retrieval on the test split -> ``retrieval.json`` + figures + index."""
    out_path = cfg.reports_dir / "retrieval.json"
    if out_path.exists() and not force:
        LOGGER.info("retrieval results already exist at %s (use --force to rebuild)", out_path)
        import json

        with open(out_path, encoding="utf-8") as fh:
            return json.load(fh)

    from mmfashion.data import read_metadata
    from mmfashion.embed import load_embeddings

    meta = read_metadata()
    image_emb, text_emb, ids = load_embeddings(cfg)
    pos = {int(row_idx): i for i, row_idx in enumerate(ids)}
    test = meta[meta["split"] == "test"]
    rows = np.array([pos[int(r)] for r in test["row_idx"]], dtype=np.int64)
    image_test = image_emb[rows]
    text_test = text_emb[rows]
    ks = cfg.retrieval.recall_ks

    LOGGER.info("text -> image retrieval over %d test items", len(test))
    _, t2i = crossmodal_ranks(text_test, image_test, ks)
    LOGGER.info("image -> text retrieval over %d test items", len(test))
    _, i2t = crossmodal_ranks(image_test, text_test, ks)
    LOGGER.info("text->image R@10 %.4f | image->text R@10 %.4f",
                t2i["recall@10"], i2t["recall@10"])

    index = build_faiss_index(cfg, image_emb, ids)

    queries = cfg.retrieval.free_text_queries
    if queries:
        _free_text_figure(cfg, queries, meta, index)

    payload = {
        "model": cfg.embed.model,
        "n_test": int(len(test)),
        "convention": "ground truth for query i is test item i (same product)",
        "text_to_image": t2i,
        "image_to_text": i2t,
        "faiss_index": {
            "path": str(cfg.index_path),
            "n_vectors": int(index.ntotal),
            "dim": int(image_emb.shape[1]),
        },
        "free_text_queries": queries,
    }
    save_json(out_path, payload)
    LOGGER.info("retrieval metrics -> %s", out_path)
    return payload


def search_index(index, query_emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k (ids, scores) for L2-normalized query embeddings."""
    scores, ids = index.search(np.ascontiguousarray(query_emb.astype(np.float32)), k)
    return ids, scores


def _free_text_figure(cfg: Config, queries: list[str], meta, index) -> None:
    """Grid of top-5 retrieved images per free-text query -> ``free_text_queries.png``."""
    import matplotlib.pyplot as plt

    from mmfashion.embed import encode_query_text
    from mmfashion.plotting import INK, INK_2, SURFACE, savefig

    query_emb = encode_query_text(cfg, queries)
    ids, _ = search_index(index, query_emb, 5)

    from mmfashion.data import fetch_images

    flat = [int(i) for row in ids for i in row if i != -1]
    images = {row_idx: img for row_idx, img in zip(flat, fetch_images(cfg, flat), strict=True)}
    titles = meta.set_index("row_idx")["productDisplayName"].to_dict()

    n_cols = 5
    fig, axes = plt.subplots(
        len(queries), n_cols, figsize=(9.2, 1.9 * len(queries)),
        gridspec_kw={"wspace": 0.08, "left": 0.17, "right": 0.99, "top": 0.94, "bottom": 0.02},
    )
    for r, query in enumerate(queries):
        for c in range(n_cols):
            ax = axes[r, c] if len(queries) > 1 else axes[c]
            row_idx = int(ids[r][c])
            ax.imshow(images[row_idx].convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            title = str(titles.get(row_idx, ""))[:28]
            ax.set_xlabel(title, fontsize=6.5, color=INK_2, labelpad=2)
            if c == 0:
                ax.text(-0.08, 0.5, query, transform=ax.transAxes, rotation=90,
                        va="center", ha="right", fontsize=8, color=INK, fontweight="600")
    fig.suptitle("Free-text queries — top-5 retrieved products",
                 fontsize=12, fontweight="600", color=INK)
    fig.patch.set_facecolor(SURFACE)
    savefig(fig, cfg.figures_dir / "free_text_queries.png")


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m mmfashion.retrieval --config configs/smoke.yaml``."""
    import argparse

    parser = argparse.ArgumentParser(description="Cross-modal retrieval")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    from mmfashion.config import load_config

    cfg = load_config(args.config)
    run_retrieval_step(cfg, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
