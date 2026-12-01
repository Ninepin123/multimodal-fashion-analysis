"""Toy-matrix tests for the pure-numpy retrieval metrics."""

import numpy as np
import pytest

from mmfashion.metrics import (
    mean_reciprocal_rank,
    median_rank,
    ranks_from_similarity,
    recall_at_k,
)


class TestRanksFromSimilarity:
    def test_perfect_diagonal(self):
        # ground truth is the top match for every query -> all ranks 1
        sim = np.eye(4) * 10.0
        assert ranks_from_similarity(sim).tolist() == [1, 1, 1, 1]

    def test_ground_truth_last(self):
        # query i matches gallery i with the *lowest* similarity -> rank n
        sim = np.full((3, 3), 5.0)
        np.fill_diagonal(sim, 1.0)
        assert ranks_from_similarity(sim).tolist() == [3, 3, 3]

    def test_explicit_ranks(self):
        sim = np.array(
            [
                [0.1, 0.9, 0.5],  # target col 0 = 0.1 -> 3rd of 3
                [0.2, 0.1, 0.7],  # target col 1 = 0.1 -> 3rd of 3
            ]
        )
        assert ranks_from_similarity(sim).tolist() == [3, 3]
        sim2 = np.array(
            [
                [0.5, 0.9, 0.1],  # target col 0 = 0.5 -> rank 2
                [0.2, 0.1, 0.7],  # target col 1 = 0.1 -> rank 3
            ]
        )
        assert ranks_from_similarity(sim2).tolist() == [2, 3]

    def test_targets_override(self):
        # ground truth given explicitly (block computation use-case)
        sim = np.array(
            [
                [0.9, 0.1, 0.2, 0.3],
                [0.4, 0.8, 0.5, 0.1],
            ]
        )
        ranks = ranks_from_similarity(sim, targets=np.array([2, 3]))
        # row 0: 0.2 is 3rd of 4; row 1: 0.1 is 4th of 4
        assert ranks.tolist() == [3, 4]

    def test_ties_broken_by_column_index(self):
        sim = np.zeros((2, 3))
        ranks = ranks_from_similarity(sim)  # all equal; stable argsort -> col order
        assert ranks.tolist() == [1, 2]

    def test_rejects_1d(self):
        with pytest.raises(ValueError, match="2-D"):
            ranks_from_similarity(np.zeros(4))

    def test_rejects_more_queries_than_gallery(self):
        with pytest.raises(ValueError, match="more queries"):
            ranks_from_similarity(np.zeros((3, 2)))

    def test_rejects_bad_targets(self):
        with pytest.raises(ValueError, match="one column index per query"):
            ranks_from_similarity(np.zeros((2, 2)), targets=np.array([0]))
        with pytest.raises(ValueError, match="out of range"):
            ranks_from_similarity(np.zeros((2, 2)), targets=np.array([0, 5]))


class TestRecallAndMrr:
    def test_recall_at_k(self):
        ranks = np.array([1, 2, 3, 10])
        assert recall_at_k(ranks, 1) == pytest.approx(0.25)
        assert recall_at_k(ranks, 2) == pytest.approx(0.5)
        assert recall_at_k(ranks, 3) == pytest.approx(0.75)
        assert recall_at_k(ranks, 10) == pytest.approx(1.0)

    def test_recall_k_must_be_positive(self):
        with pytest.raises(ValueError, match="k must be"):
            recall_at_k(np.array([1, 2]), 0)

    def test_mrr(self):
        assert mean_reciprocal_rank(np.array([1, 2, 4, 8])) == pytest.approx(
            (1 + 0.5 + 0.25 + 0.125) / 4
        )

    def test_median_rank(self):
        assert median_rank(np.array([1, 2, 100])) == pytest.approx(2.0)

    def test_roundtrip_via_similarity(self):
        rng = np.random.default_rng(0)
        sim = rng.normal(size=(20, 20))
        ranks = ranks_from_similarity(sim)
        for k in (1, 5, 10):
            # recall@k equals the share of rows whose target is in the top-k
            hits = sum(1 for i in range(20) if i in np.argsort(-sim[i])[:k])
            assert recall_at_k(ranks, k) == pytest.approx(hits / 20)
