"""Chunked cross-modal rank computation on toy matrices."""

import numpy as np

from mmfashion.retrieval import QUERY_BLOCK, crossmodal_ranks


def test_perfect_alignment():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(30, 16)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    ranks, metrics = crossmodal_ranks(base, base.copy(), ks=[1, 5, 10])
    assert ranks.tolist() == [1] * 30
    assert metrics["recall@1"] == 1.0
    assert metrics["recall@10"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["median_rank"] == 1.0


def test_chunking_matches_full_matrix():
    rng = np.random.default_rng(1)
    query = rng.normal(size=(40, 8)).astype(np.float32)
    gallery = rng.normal(size=(40, 8)).astype(np.float32)
    small_block = crossmodal_ranks(query, gallery, ks=[1, 5], block=7)
    big_block = crossmodal_ranks(query, gallery, ks=[1, 5], block=1000)
    assert small_block[0].tolist() == big_block[0].tolist()
    assert small_block[1] == big_block[1]


def test_default_block_is_bounded():
    assert QUERY_BLOCK >= 64  # sanity: production blocks are reasonably sized
