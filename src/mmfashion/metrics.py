"""Pure-numpy retrieval metrics.

The ground truth convention throughout the project: for query ``i`` the
correct gallery item is item ``i`` itself, so the rank of the diagonal entry
of the similarity matrix is all we need.
"""

from __future__ import annotations

import numpy as np


def ranks_from_similarity(sim: np.ndarray, targets: np.ndarray | None = None) -> np.ndarray:
    """Rank (1-based) of the ground-truth item for each query row.

    Parameters
    ----------
    sim:
        ``(n_queries, n_gallery)`` similarity matrix. Higher similarity =
        better.
    targets:
        Optional ``(n_queries,)`` gallery column indices — the ground truth
        for query ``i``. Defaults to the diagonal (item ``i`` for query
        ``i``), which lets callers process a query block against the full
        gallery without materializing the whole matrix.

    Returns
    -------
    ``(n_queries,)`` int64 array; entry ``i`` is the 1-based rank of the
    ground-truth column within row ``i`` (1 = retrieved first). Ties are
    broken by column index, matching ``argsort``'s stable ordering of
    ``-sim``.
    """
    sim = np.asarray(sim)
    if sim.ndim != 2:
        msg = f"sim must be 2-D, got shape {sim.shape}"
        raise ValueError(msg)
    if targets is None:
        if sim.shape[0] > sim.shape[1]:
            msg = f"more queries ({sim.shape[0]}) than gallery items ({sim.shape[1]})"
            raise ValueError(msg)
        targets = np.arange(sim.shape[0])
    targets = np.asarray(targets, dtype=np.int64)
    if targets.shape != (sim.shape[0],):
        msg = f"targets must have one column index per query, got {targets.shape}"
        raise ValueError(msg)
    if len(targets) and (targets.min() < 0 or targets.max() >= sim.shape[1]):
        msg = f"targets out of range for {sim.shape[1]} gallery items"
        raise ValueError(msg)
    # descending order per row; position of the target column in that ordering + 1
    order = np.argsort(-sim, axis=1, kind="stable")
    hit = order == targets[:, None]
    if not hit.any(axis=1).all():  # pragma: no cover - defensive
        msg = "a target column was not found in its row's ordering"
        raise ValueError(msg)
    return (np.nonzero(hit)[1] + 1).astype(np.int64)


def recall_at_k(ranks: np.ndarray, k: int) -> float:
    """Fraction of queries whose ground-truth item ranked within the top ``k``."""
    ranks = np.asarray(ranks)
    if k < 1:
        msg = f"k must be >= 1, got {k}"
        raise ValueError(msg)
    if ranks.size == 0:
        return float("nan")
    return float(np.mean(ranks <= k))


def mean_reciprocal_rank(ranks: np.ndarray) -> float:
    """Mean of ``1 / rank`` over all queries."""
    ranks = np.asarray(ranks)
    if ranks.size == 0:
        return float("nan")
    return float(np.mean(1.0 / ranks))


def median_rank(ranks: np.ndarray) -> float:
    """Median ground-truth rank (a robust central-tendency retrieval metric)."""
    ranks = np.asarray(ranks)
    if ranks.size == 0:
        return float("nan")
    return float(np.median(ranks))
