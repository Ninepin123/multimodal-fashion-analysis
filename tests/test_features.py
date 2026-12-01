"""Tabular pipeline + FeatureBuilder shape tests (tiny in-memory fixtures)."""

import numpy as np
import pandas as pd
import pytest

from mmfashion.config import Config
from mmfashion.features import (
    FEATURE_SETS,
    MODALITIES,
    FeatureBuilder,
    build_tabular_pipeline,
)

GENDERS = ["Men", "Women", "Boys", "Girls", "Unisex"]
COLOURS = ["Black", "Blue", "White", "Navy Blue", "Red", "Green", "Grey", "Pink"]
SEASONS = ["Summer", "Winter", "Fall", "Spring"]


def make_metadata(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "row_idx": np.arange(n),
            "split": rng.choice(["train", "val", "test"], size=n, p=[0.7, 0.1, 0.2]),
            "gender": rng.choice(GENDERS, size=n),
            "baseColour": rng.choice(COLOURS, size=n),
            "season": rng.choice(SEASONS, size=n),
            "year": rng.integers(2007, 2017, size=n),
        }
    )


def make_builder(n: int = 60) -> tuple[FeatureBuilder, pd.DataFrame]:
    meta = make_metadata(n)
    rng = np.random.default_rng(1)
    image = rng.normal(size=(n, 8)).astype(np.float32)
    text = rng.normal(size=(n, 6)).astype(np.float32)
    ids = meta["row_idx"].to_numpy()
    cfg = Config(run_name="unit-test")
    return FeatureBuilder(cfg, meta, image, text, ids), meta


class TestTabularPipeline:
    def test_shape_is_onehot_plus_year(self):
        pipe = build_tabular_pipeline().fit(make_metadata(50))
        out = pipe.transform(make_metadata(10, seed=3))
        # 5 genders + 8 colours + 4 seasons + 1 standardized year
        assert out.shape == (10, 18)
        assert out.dtype == np.float64

    def test_year_is_standardized(self):
        train = make_metadata(50)
        pipe = build_tabular_pipeline().fit(train)
        out = pipe.transform(train)
        assert out[:, -1].mean() == pytest.approx(0.0, abs=1e-9)
        assert out[:, -1].std() == pytest.approx(1.0, abs=1e-6)

    def test_unknown_category_ignored(self):
        train = make_metadata(50)
        pipe = build_tabular_pipeline().fit(train)
        odd = make_metadata(4, seed=9)
        odd["season"] = "Monsoon"  # unseen in train
        out = pipe.transform(odd)
        assert out.shape == (4, 18)
        # column layout: 5 gender + 8 colours + 4 seasons + 1 year
        season_block = out[:, 13:17]
        assert np.all(season_block == 0)


class TestFeatureBuilder:
    def test_single_modalities(self):
        builder, meta = make_builder()
        assert builder.view(meta, "image").shape == (60, 8)
        assert builder.view(meta, "text").shape == (60, 6)
        assert builder.view(meta, "tabular").shape == (60, 18)

    def test_concat_sets(self):
        builder, meta = make_builder()
        assert builder.matrix(meta, "image+text").shape == (60, 14)
        assert builder.matrix(meta, "all").shape == (60, 32)  # 8 + 6 + 18

    def test_all_equals_concat_of_views(self):
        builder, meta = make_builder()
        stacked = np.hstack([builder.view(meta, m) for m in MODALITIES])
        np.testing.assert_allclose(builder.matrix(meta, "all"), stacked)

    def test_every_feature_set_has_matrix(self):
        builder, meta = make_builder()
        for fs in FEATURE_SETS:
            assert builder.matrix(meta, fs).ndim == 2

    def test_unknown_names_raise(self):
        builder, meta = make_builder()
        with pytest.raises(ValueError, match="unknown feature set"):
            builder.matrix(meta, "vibes")
        with pytest.raises(ValueError, match="unknown modality"):
            builder.view(meta, "vibes")

    def test_missing_embedding_raises(self):
        builder, meta = make_builder()
        bad = meta.iloc[5:].copy()
        bad["row_idx"] = bad["row_idx"] + 1000
        with pytest.raises(KeyError, match="no embedding"):
            builder.view(bad, "image")

    def test_tabular_columns_stable_across_calls(self):
        builder, meta = make_builder()
        a = builder.view(meta.iloc[:10], "tabular")
        b = builder.view(meta.iloc[10:20], "tabular")
        assert a.shape[1] == b.shape[1]
