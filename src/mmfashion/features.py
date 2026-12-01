"""Feature matrices per feature set for the modality-ablation study.

Feature sets
------------
- ``image``        CLIP image embedding
- ``text``         CLIP text embedding of the product title
- ``tabular``      one-hot (gender, baseColour, season) + standardized year
- ``image+text``   concatenation of the two CLIP embeddings
- ``all``          image + text + tabular

The tabular pipeline is fit once on the *global* train split (not per task),
so both tasks see exactly the same tabular features and the ablation is
clean.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mmfashion.config import Config

FEATURE_SETS = ("image", "text", "tabular", "image+text", "all")
MODALITIES = ("image", "text", "tabular")
TABULAR_ONEHOT = ["gender", "baseColour", "season"]
TABULAR_NUMERIC = ["year"]
TABULAR_COLUMNS = TABULAR_ONEHOT + TABULAR_NUMERIC


def build_tabular_pipeline() -> ColumnTransformer:
    """One-hot the categorical attributes, standardize the year.

    ``handle_unknown="ignore"`` keeps rows whose category only appears in
    val/test (all-zero one-hot) instead of crashing.
    """
    return ColumnTransformer(
        [
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                TABULAR_ONEHOT,
            ),
            ("year", StandardScaler(), TABULAR_NUMERIC),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


class FeatureBuilder:
    """Assemble per-modality matrices for any subset of the metadata.

    Parameters
    ----------
    cfg:
        Run configuration (used only for the embeddings path when the
        embeddings are not injected).
    meta:
        The processed metadata; the tabular pipeline is fit on its ``train``
        rows.
    image_emb, text_emb, ids:
        Optional pre-loaded embeddings aligned with ``ids`` (= metadata
        ``row_idx`` order). Loaded from disk when omitted.
    """

    def __init__(
        self,
        cfg: Config,
        meta: pd.DataFrame,
        image_emb: np.ndarray | None = None,
        text_emb: np.ndarray | None = None,
        ids: np.ndarray | None = None,
    ) -> None:
        if image_emb is None or text_emb is None or ids is None:
            from mmfashion.embed import load_embeddings

            image_emb, text_emb, ids = load_embeddings(cfg)
        self.image_emb = np.asarray(image_emb, dtype=np.float32)
        self.text_emb = np.asarray(text_emb, dtype=np.float32)
        self.ids = [int(i) for i in np.asarray(ids)]
        self.pos = {row_idx: i for i, row_idx in enumerate(self.ids)}
        self.tabular = build_tabular_pipeline().fit(
            meta.loc[meta["split"] == "train", TABULAR_COLUMNS]
        )

    def _rows(self, frame: pd.DataFrame) -> np.ndarray:
        missing = [int(r) for r in frame["row_idx"] if int(r) not in self.pos]
        if missing:
            msg = f"{len(missing)} rows have no embedding (first missing row_idx={missing[0]})"
            raise KeyError(msg)
        return np.array([self.pos[int(r)] for r in frame["row_idx"]], dtype=np.int64)

    def view(self, frame: pd.DataFrame, modality: str) -> np.ndarray:
        """Return the matrix of a single modality for ``frame``'s rows."""
        if modality == "image":
            return self.image_emb[self._rows(frame)]
        if modality == "text":
            return self.text_emb[self._rows(frame)]
        if modality == "tabular":
            out = self.tabular.transform(frame[TABULAR_COLUMNS])
            return np.asarray(out, dtype=np.float32)
        msg = f"unknown modality {modality!r}; expected one of {MODALITIES}"
        raise ValueError(msg)

    def matrix(self, frame: pd.DataFrame, feature_set: str) -> np.ndarray:
        """Return the matrix for a named feature set (see :data:`FEATURE_SETS`)."""
        if feature_set == "image":
            return self.view(frame, "image")
        if feature_set == "text":
            return self.view(frame, "text")
        if feature_set == "tabular":
            return self.view(frame, "tabular")
        if feature_set == "image+text":
            return np.hstack([self.view(frame, "image"), self.view(frame, "text")])
        if feature_set == "all":
            return np.hstack([self.view(frame, m) for m in MODALITIES])
        msg = f"unknown feature set {feature_set!r}; expected one of {FEATURE_SETS}"
        raise ValueError(msg)

    def modality_views(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        """Per-modality matrices (input of the fusion MLP)."""
        return {m: self.view(frame, m) for m in MODALITIES}


def feature_dim_notes(builder: FeatureBuilder, frame: pd.DataFrame) -> dict[str, int]:
    """Dimensionality of every feature set on ``frame`` (for the report)."""
    return {fs: int(builder.matrix(frame, fs).shape[1]) for fs in FEATURE_SETS}
