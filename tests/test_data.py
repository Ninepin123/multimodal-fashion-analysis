"""Class filtering + split stratification/disjointness on fake DataFrames."""

import numpy as np
import pandas as pd
import pytest

from mmfashion.data import assign_split, stratify_key, task_frame, task_labels

ARTICLES = ["Tshirts", "Shirts", "Casual Shoes", "Watches", "Kurtas",
            "Handbags", "Tops", "Belts", "Shorts", "Dresses"] * 30
USAGES = ["Casual"] * 155 + ["Formal"] * 95 + ["Sports"] * 42 + ["Ethnic"] * 8
MASTERS = ["Apparel"] * 120 + ["Accessories"] * 100 + ["Footwear"] * 80


def make_frame(n: int = 300, seed: int = 0) -> pd.DataFrame:
    n = min(n, len(ARTICLES), len(USAGES))
    return pd.DataFrame(
        {
            "row_idx": np.arange(n),
            "masterCategory": MASTERS[:n],
            "articleType": ARTICLES[:n],
            "usage": USAGES[:n],
            "productDisplayName": [f"Item {i}" for i in range(n)],
        }
    )


class TestTaskFiltering:
    def test_article_type_keeps_top_k(self):
        frame = make_frame()
        labels = task_labels(frame, "articleType", top_k=3, min_count=0)
        assert len(labels) == 3
        # most frequent first
        assert labels == ["Tshirts", "Shirts", "Casual Shoes"]

    def test_usage_keeps_min_count(self):
        frame = make_frame()
        labels = task_labels(frame, "usage", top_k=20, min_count=50)
        assert labels == ["Casual", "Formal"]  # Sports (42) and Ethnic (8) dropped

    def test_task_frame_has_label_column(self):
        frame = make_frame()
        sub = task_frame(frame, "usage", top_k=20, min_count=50)
        assert set(sub["label"].unique()) <= {"Casual", "Formal"}
        assert len(sub) == 250

    def test_task_frame_preserves_all_rows_for_kept_labels(self):
        frame = make_frame()
        sub = task_frame(frame, "articleType", top_k=2, min_count=0)
        assert len(sub) == 60  # Tshirts + Shirts appear 30 times each

    def test_unknown_task_raises(self):
        with pytest.raises(ValueError, match="unknown task"):
            task_labels(make_frame(), "colour", top_k=3, min_count=0)


class TestSplit:
    def test_fractions_and_disjointness(self):
        frame = make_frame(300)
        out = assign_split(frame, test_size=0.2, val_size=0.1, seed=42)
        counts = out["split"].value_counts(normalize=True).to_dict()
        assert counts["train"] == pytest.approx(0.7, abs=0.02)
        assert counts["val"] == pytest.approx(0.1, abs=0.02)
        assert counts["test"] == pytest.approx(0.2, abs=0.02)
        # every row got exactly one split label
        assert out["split"].notna().all()
        assert set(out["split"].unique()) == {"train", "val", "test"}
        # row_idx unchanged and no duplicates introduced
        assert out["row_idx"].tolist() == sorted(out["row_idx"].tolist())

    def test_deterministic(self):
        frame = make_frame(300)
        a = assign_split(frame, 0.2, 0.1, seed=42)
        b = assign_split(frame, 0.2, 0.1, seed=42)
        assert a["split"].tolist() == b["split"].tolist()

    def test_stratified_by_master_category(self):
        frame = make_frame(300)
        out = assign_split(frame, 0.2, 0.1, seed=42)
        overall = frame["masterCategory"].value_counts(normalize=True)
        for split_name in ("train", "val", "test"):
            part = out[out["split"] == split_name]["masterCategory"].value_counts(normalize=True)
            for cat, share in overall.items():
                # stratification keeps per-split class shares close to global
                assert part.get(cat, 0.0) == pytest.approx(share, abs=0.08), (split_name, cat)

    def test_input_frame_not_mutated(self):
        frame = make_frame(300)
        assign_split(frame, 0.2, 0.1, seed=1)
        assert "split" not in frame.columns


def test_assign_split_survives_singleton_class():
    """A class with one row (masterCategory 'Home' in the real data) must not crash."""
    rng = np.random.default_rng(0)
    cats = ["Apparel"] * 120 + ["Footwear"] * 60 + ["Home"]
    frame = pd.DataFrame({"masterCategory": cats, "x": rng.normal(size=len(cats))})
    out = assign_split(frame, test_size=0.2, val_size=0.1, seed=42)
    assert set(out["split"]) == {"train", "val", "test"}
    assert out["split"].notna().all()


def test_stratify_key_folds_rare_classes_into_majority():
    labels = pd.Series(["a"] * 20 + ["b"] * 15 + ["c"] * 2)
    key = stratify_key(labels, min_count=10)
    assert set(key) == {"a", "b"}
    assert (key[labels == "c"] == "a").all()
