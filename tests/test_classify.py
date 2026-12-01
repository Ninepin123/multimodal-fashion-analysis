"""Fusion MLP forward shapes + leakage indicator tests (tiny CPU tensors)."""

import numpy as np
import pandas as pd
import pytest

from mmfashion.classify import (
    LateFusionMLP,
    evaluate_classifier,
    macro_f1_from_codes,
    title_contains_label,
    title_label_leakage,
    train_logreg,
)


class TestLateFusionMLP:
    def test_forward_shapes(self):
        torch = pytest.importorskip("torch")
        model = LateFusionMLP(
            {"image": 8, "text": 6, "tabular": 5}, n_classes=4,
            hidden=16, proj_dim=12, modality_dropout=0.1,
        )
        views = {
            "image": torch.randn(7, 8),
            "text": torch.randn(7, 6),
            "tabular": torch.randn(7, 5),
        }
        model.eval()
        with torch.inference_mode():
            logits = model.forward(views)
        assert logits.shape == (7, 4)

    def test_predict_gives_codes(self):
        pytest.importorskip("torch")
        model = LateFusionMLP({"image": 8, "text": 6, "tabular": 5}, n_classes=4,
                              hidden=16, proj_dim=12)
        views = {
            "image": np.random.default_rng(0).normal(size=(11, 8)).astype(np.float32),
            "text": np.random.default_rng(1).normal(size=(11, 6)).astype(np.float32),
            "tabular": np.random.default_rng(2).normal(size=(11, 5)).astype(np.float32),
        }
        preds = model.predict(views)
        assert preds.shape == (11,)
        assert preds.min() >= 0 and preds.max() < 4

    def test_parameter_count(self):
        pytest.importorskip("torch")
        model = LateFusionMLP({"image": 8, "text": 6, "tabular": 5}, n_classes=4,
                              hidden=16, proj_dim=12)
        # proj: (8+1)*12 + (6+1)*12 + (5+1)*12 = 264
        # mlp: (36*16 + 16) + (16*4 + 4) = 660
        assert model.n_parameters() == 264 + 660

    def test_two_modalities_work_too(self):
        torch = pytest.importorskip("torch")
        model = LateFusionMLP({"image": 4, "text": 3}, n_classes=2, hidden=8, proj_dim=5)
        model.eval()
        with torch.inference_mode():
            out = model({"image": torch.randn(3, 4), "text": torch.randn(3, 3)})
        assert out.shape == (3, 2)


class TestLogreg:
    def test_train_and_evaluate(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(120, 5)).astype(np.float32)
        y = (X[:, 0] > 0).astype(int)
        model = train_logreg(X[:80], y[:80], C=1.0, max_iter=200, seed=42)
        metrics = evaluate_classifier(model, X[80:], y[80:], n_classes=2)
        assert metrics["accuracy"] > 0.9
        assert 0.0 <= metrics["macro_f1"] <= 1.0

    def test_macro_f1_counts_all_classes(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 0, 0])  # class 2 never predicted
        f1 = macro_f1_from_codes(y_true, y_pred, n_classes=3)
        # class 0: P=.5 R=1 -> F1=2/3; class 1: F1=1; class 2: F1=0
        assert f1 == pytest.approx((2 / 3 + 1.0 + 0.0) / 3)


class TestLeakage:
    def test_contains(self):
        assert title_contains_label("Casual Shoes", "Nike Casual Shoes for Men")
        assert title_contains_label("Tshirts", "turtle neck tshirts pack of 3")
        assert title_contains_label("Watches", "sports watches black")
        assert not title_contains_label("Watches", "Leather Belt For Men")
        assert not title_contains_label("Casual Shoes", "Formal Leather Shoes")

    def test_substring_must_match_exactly(self):
        # literal substring: "watches" is not contained in "sports watch black"
        assert not title_contains_label("Watches", "sports watch black")

    def test_multi_word_needs_all_words(self):
        assert title_contains_label("Sports Shoes", "men sports running shoes")
        assert not title_contains_label("Sports Shoes", "sports shirt for men")

    def test_leakage_fraction(self):
        frame = pd.DataFrame(
            {
                "label": ["Tshirts", "Tshirts", "Watches", "Watches"],
                "productDisplayName": [
                    "cotton tshirts for men",
                    "linen shirt",
                    "sports watches black",
                    "leather belt",
                ],
            }
        )
        out = title_label_leakage(frame)
        assert out["fraction"] == pytest.approx(0.5)
        assert out["n"] == 4
