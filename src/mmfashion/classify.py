"""Modality-ablation classification study.

For each task (``articleType``, ``usage``) x feature set (image / text /
tabular / image+text / all) a scikit-learn LogisticRegression is trained on
the train split; additionally a PyTorch late-fusion MLP is trained on ``all``
(per-modality linear projections -> concat -> MLP, with modality dropout and
early stopping on val macro-F1). Nothing is ever selected on the test split:
the reported "best" model of each task is chosen by *validation* macro-F1.

Test metrics (accuracy, macro-F1) land in ``classification.json`` together
with a title-label leakage indicator for articleType (the fraction of titles
that literally contain the label words - why the text modality looks
suspiciously strong on that task).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from mmfashion.config import Config
from mmfashion.utils import get_logger, save_json

if TYPE_CHECKING:  # torch is imported lazily at runtime (tests stay GPU-free)
    import torch

LOGGER = get_logger(__name__)

FUSION_LABEL = "all+fusion_mlp"


# --------------------------------------------------------------------------- #
# logistic regression baseline
# --------------------------------------------------------------------------- #
def train_logreg(X: np.ndarray, y: np.ndarray, C: float, max_iter: int, seed: int):
    """Fit the ablation baseline: multinomial logistic regression."""
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=C, max_iter=max_iter, random_state=seed).fit(X, y)


def evaluate_classifier(model, X: np.ndarray, y: np.ndarray, n_classes: int) -> dict:
    """Accuracy + macro-F1 of any fitted classifier with ``predict``.

    Labels are integer codes ``0..n_classes-1``; classes absent from ``y``
    still count (as zero) toward the macro average.
    """
    from sklearn.metrics import accuracy_score, f1_score

    y_pred = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "macro_f1": float(f1_score(y, y_pred, labels=list(range(n_classes)),
                                   average="macro", zero_division=0)),
    }


# --------------------------------------------------------------------------- #
# late-fusion MLP (torch)
# --------------------------------------------------------------------------- #
class LateFusionMLP:
    """Per-modality linear projections -> concat -> MLP, with modality dropout.

    The torch module is wrapped in a plain class so tests can import this
    module without a GPU and drive a tiny forward pass on CPU tensors.
    """

    def __init__(self, modality_dims: dict[str, int], n_classes: int,
                 hidden: int = 256, proj_dim: int = 128, modality_dropout: float = 0.1,
                 mlp_dropout: float = 0.1) -> None:
        import torch
        import torch.nn as nn

        self.torch = torch
        self.modality_dropout = modality_dropout
        self.modalities = list(modality_dims)
        net = nn.ModuleDict(
            {m: nn.Linear(int(d), proj_dim) for m, d in modality_dims.items()}
        )
        mlp = nn.Sequential(
            nn.Linear(proj_dim * len(self.modalities), hidden),
            nn.GELU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(hidden, n_classes),
        )
        self.net = nn.Module()  # container holding everything under .modules
        self.net.proj = net
        self.net.mlp = mlp

    # -- torch niceties -------------------------------------------------------
    def parameters(self):
        return self.net.parameters()

    def to(self, device):
        self.net.to(device)
        return self

    def eval(self):
        self.net.eval()
        return self

    def train(self, mode: bool = True):
        self.net.train(mode)
        return self

    def state_dict(self):
        return self.net.state_dict()

    def load_state_dict(self, state):
        self.net.load_state_dict(state)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def forward(self, views: dict[str, torch.Tensor]) -> torch.Tensor:
        """Project each modality, drop whole modalities (p=modality_dropout,
        training only), concat, then classify."""
        torch = self.torch
        parts = []
        for m in self.modalities:
            z = self.net.proj[m](views[m])
            if self.training_flag and self.modality_dropout > 0.0:
                keep = (
                    torch.rand(z.shape[0], 1, device=z.device, dtype=z.dtype)
                    >= self.modality_dropout
                )
                z = z * keep / (1.0 - self.modality_dropout)
            parts.append(z)
        return self.net.mlp(torch.cat(parts, dim=1))

    def __call__(self, views: dict[str, torch.Tensor]) -> torch.Tensor:
        """Make the wrapper callable like an ``nn.Module``."""
        return self.forward(views)

    @property
    def training_flag(self) -> bool:
        return self.net.training

    def predict(self, views: dict[str, np.ndarray], batch_size: int = 4096) -> np.ndarray:
        """Argmax class indices for numpy modality matrices."""
        torch = self.torch
        was_training = self.net.training
        self.net.eval()
        device = next(self.net.parameters()).device
        preds: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(next(iter(views.values()))), batch_size):
                batch = {
                    m: torch.as_tensor(v[start : start + batch_size], dtype=torch.float32,
                                       device=device)
                    for m, v in views.items()
                }
                preds.append(self.forward(batch).argmax(dim=1).cpu().numpy())
        if was_training:
            self.net.train()
        return np.concatenate(preds) if preds else np.zeros(0, dtype=np.int64)


def macro_f1_from_codes(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Macro-F1 over the label codes (unseen classes count as zero)."""
    from sklearn.metrics import f1_score

    return float(f1_score(y_true, y_pred, labels=list(range(n_classes)),
                          average="macro", zero_division=0))


def train_fusion_mlp(
    views_train: dict[str, np.ndarray],
    y_train: np.ndarray,
    views_val: dict[str, np.ndarray],
    y_val: np.ndarray,
    n_classes: int,
    cfg: Config,
    task_name: str = "",
) -> tuple[LateFusionMLP, dict]:
    """Train the fusion MLP with early stopping on val macro-F1.

    Returns the model (best-val weights restored) and its ``log_history``.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LateFusionMLP(
        {m: v.shape[1] for m, v in views_train.items()},
        n_classes,
        hidden=cfg.classify.fusion_hidden,
        modality_dropout=cfg.classify.fusion_dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.classify.fusion_lr)
    loss_fn = nn.CrossEntropyLoss()

    def to_device_batch(views: dict[str, np.ndarray], rows: np.ndarray) -> dict:
        return {
            m: torch.as_tensor(v[rows], dtype=torch.float32, device=device)
            for m, v in views.items()
        }

    n = len(y_train)
    y_train_t = torch.as_tensor(y_train, dtype=torch.long, device=device)
    log_history: list[dict] = []
    best_f1, best_state, epochs_without_improve = -1.0, None, 0
    start = time.time()
    for epoch in range(cfg.classify.fusion_epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        losses: list[float] = []
        for start_row in range(0, n, cfg.classify.fusion_batch_size):
            rows = perm[start_row : start_row + cfg.classify.fusion_batch_size]
            logits = model(to_device_batch(views_train, rows))
            loss = loss_fn(logits, y_train_t[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            val_logits = model(
                {m: torch.as_tensor(v, dtype=torch.float32, device=device)
                 for m, v in views_val.items()}
            )
            val_pred = val_logits.argmax(dim=1).cpu().numpy()
        val_f1 = macro_f1_from_codes(y_val, val_pred, n_classes)
        log_history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                            "val_macro_f1": val_f1})
        if val_f1 > best_f1:
            best_f1, epochs_without_improve = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_improve += 1
        if epochs_without_improve >= cfg.classify.fusion_patience:
            LOGGER.info("early stop at epoch %d (best val macro-F1 %.4f)", epoch, best_f1)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    runtime = time.time() - start
    if cfg.report.report_to == "tensorboard":
        _log_history_to_tensorboard(cfg, task_name, log_history)
    summary = {
        "model": "LateFusionMLP",
        "device": device,
        "runtime_seconds": round(runtime, 2),
        "trainable_parameters": model.n_parameters(),
        "trainable_parameters_pct": 100.0,
        "epochs_trained": len(log_history),
        "best_val_macro_f1": best_f1,
        "hyperparameters": {
            "hidden": cfg.classify.fusion_hidden,
            "modality_dropout": cfg.classify.fusion_dropout,
            "lr": cfg.classify.fusion_lr,
            "batch_size": cfg.classify.fusion_batch_size,
            "max_epochs": cfg.classify.fusion_epochs,
            "patience": cfg.classify.fusion_patience,
            "optimizer": "AdamW",
        },
    }
    if device == "cuda":
        summary["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    return model, {"log_history": log_history, "summary": summary}


# --------------------------------------------------------------------------- #
# leakage indicator
# --------------------------------------------------------------------------- #
def _log_history_to_tensorboard(cfg: Config, task_name: str, log_history: list[dict]) -> None:
    """Write the fusion training curves to tensorboard (optional; no login)."""
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(log_dir=str(Path("runs") / cfg.run_name / task_name))
    for entry in log_history:
        writer.add_scalar("train/loss", entry["train_loss"], entry["epoch"])
        writer.add_scalar("val/macro_f1", entry["val_macro_f1"], entry["epoch"])
    writer.close()


def title_contains_label(label: str, title: str) -> bool:
    """True when every word of the (formatted) label appears in the title."""
    from mmfashion.zero_shot import format_label_for_prompt

    words = format_label_for_prompt(label).split()
    if not words:
        return False
    title_lower = str(title).lower()
    return all(word in title_lower for word in words)


def title_label_leakage(frame: pd.DataFrame) -> dict:
    """Fraction of titles that literally contain their label word(s)."""
    hits = [title_contains_label(str(label), str(title))
            for label, title in zip(frame["label"], frame["productDisplayName"], strict=True)]
    return {
        "fraction": float(np.mean(hits)),
        "n": int(len(hits)),
        "definition": "share of rows whose productDisplayName contains every word of "
                      "the label (case-insensitive substring)",
    }


# --------------------------------------------------------------------------- #
# step
# --------------------------------------------------------------------------- #
def run_classify_step(cfg: Config, force: bool = False) -> dict:
    """Run the full ablation for both tasks; write ``classification.json`` + figures."""
    out_path = cfg.reports_dir / "classification.json"
    if out_path.exists() and not force:
        LOGGER.info("classification results already exist at %s (use --force to rebuild)",
                    out_path)
        import json

        with open(out_path, encoding="utf-8") as fh:
            return json.load(fh)

    import matplotlib.pyplot as plt

    from mmfashion.data import read_metadata, task_frame
    from mmfashion.features import FEATURE_SETS, FeatureBuilder
    from mmfashion.plotting import ACCENT, grouped_bars, savefig

    meta = read_metadata()
    builder = FeatureBuilder(cfg, meta)

    payload: dict = {"model_slug": cfg.model_slug, "tasks": {}}
    train_summaries: dict = {}

    for task in ("articleType", "usage"):
        frame = task_frame(meta, task, cfg.tasks.top_k, cfg.tasks.min_count)
        labels = [str(c) for c in frame["label"].cat.categories]
        y_all = frame["label"].cat.codes.to_numpy()
        train_mask = (frame["split"] == "train").to_numpy()
        val_mask = (frame["split"] == "val").to_numpy()
        test_mask = (frame["split"] == "test").to_numpy()

        results: dict[str, dict] = {}
        fitted: dict[str, object] = {}
        for feature_set in FEATURE_SETS:
            X = builder.matrix(frame, feature_set)
            model = train_logreg(X[train_mask], y_all[train_mask],
                                 cfg.classify.C, cfg.classify.max_iter, cfg.seed)
            fitted[feature_set] = (model, X)
            results[feature_set] = {
                "model": "logistic_regression",
                "val": evaluate_classifier(model, X[val_mask], y_all[val_mask], len(labels)),
                "test": evaluate_classifier(model, X[test_mask], y_all[test_mask], len(labels)),
            }
            LOGGER.info("[%s | %-10s] test acc %.4f  macro-F1 %.4f", task, feature_set,
                        results[feature_set]["test"]["accuracy"],
                        results[feature_set]["test"]["macro_f1"])

        # late-fusion MLP on `all`
        views = builder.modality_views(frame)
        views_train = {m: v[train_mask] for m, v in views.items()}
        views_val = {m: v[val_mask] for m, v in views.items()}
        views_test = {m: v[test_mask] for m, v in views.items()}
        fusion, history = train_fusion_mlp(
            views_train, y_all[train_mask], views_val, y_all[val_mask],
            len(labels), cfg, task_name=task,
        )
        y_val_pred = fusion.predict(views_val)
        y_test_pred = fusion.predict(views_test)
        results[FUSION_LABEL] = {
            "model": "late_fusion_mlp",
            "val": {
                "accuracy": float(np.mean(y_val_pred == y_all[val_mask])),
                "macro_f1": macro_f1_from_codes(y_all[val_mask], y_val_pred, len(labels)),
            },
            "test": {
                "accuracy": float(np.mean(y_test_pred == y_all[test_mask])),
                "macro_f1": macro_f1_from_codes(y_all[test_mask], y_test_pred, len(labels)),
            },
        }
        train_summaries[task] = history
        LOGGER.info("[%s | %-10s] test acc %.4f  macro-F1 %.4f", task, FUSION_LABEL,
                    results[FUSION_LABEL]["test"]["accuracy"],
                    results[FUSION_LABEL]["test"]["macro_f1"])

        task_payload: dict = {
            "n_classes": len(labels),
            "classes": labels,
            "n_train": int(train_mask.sum()),
            "n_val": int(val_mask.sum()),
            "n_test": int(test_mask.sum()),
            "results": results,
        }
        if task == "articleType":
            task_payload["title_label_leakage"] = {
                "all_rows": title_label_leakage(frame),
                "test_rows": title_label_leakage(frame[test_mask]),
            }
            leak = task_payload["title_label_leakage"]["all_rows"]["fraction"]
            LOGGER.info("[articleType] %.1f%% of titles literally contain the label words",
                        100.0 * leak)
        payload["tasks"][task] = task_payload

        # ablation figure
        names = list(FEATURE_SETS) + [FUSION_LABEL]
        fig, ax = plt.subplots(figsize=(8.4, 3.9))
        grouped_bars(
            ax, names,
            {
                "accuracy": [results[n]["test"]["accuracy"] for n in names],
                "macro-F1": [results[n]["test"]["macro_f1"] for n in names],
            },
        )
        ax.set_ylabel("score")
        savefig(fig, cfg.figures_dir / f"ablation_{task}.png",
                title=f"Modality ablation — {task} (test split)")

        # fusion training curves (loss + val macro-F1 as small multiples)
        hist = history["log_history"]
        fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(8.4, 3.2))
        epochs = [h["epoch"] for h in hist]
        ax_loss.plot(epochs, [h["train_loss"] for h in hist], color=ACCENT, linewidth=2)
        ax_loss.set_xlabel("epoch")
        ax_loss.set_ylabel("train loss")
        ax_f1.plot(epochs, [h["val_macro_f1"] for h in hist], color=ACCENT, linewidth=2)
        ax_f1.set_xlabel("epoch")
        ax_f1.set_ylabel("val macro-F1")
        savefig(fig, cfg.figures_dir / f"fusion_training_{task}.png",
                title=f"Late-fusion MLP training — {task}")

        # best model (by VAL macro-F1; nothing is picked on test) -> artifacts
        best_name = max(results, key=lambda n: results[n]["val"]["macro_f1"])
        LOGGER.info("best %s model by val macro-F1: %s", task, best_name)
        if results[best_name]["model"] == "late_fusion_mlp":
            y_best = y_test_pred
        else:
            best_model, best_X = fitted[best_name]
            y_best = best_model.predict(best_X[test_mask])
        payload["tasks"][task]["best_model"] = {
            "feature_set": best_name,
            "selected_by": "val macro_f1",
        }
        _write_predictions_sample(cfg, frame, test_mask, y_all, y_best, labels, task, best_name)
        if task == "usage":
            _write_confusion_figure(cfg, y_all[test_mask], y_best, labels, best_name)

    payload["train_summaries"] = {t: train_summaries[t]["summary"] for t in train_summaries}
    save_json(cfg.reports_dir / "train_summary.json", payload["train_summaries"])
    save_json(cfg.reports_dir / "fusion_log_history.json",
              {t: train_summaries[t]["log_history"] for t in train_summaries})
    save_json(out_path, payload)
    LOGGER.info("wrote %s", out_path)
    return payload


def _write_predictions_sample(cfg: Config, frame: pd.DataFrame, test_mask: np.ndarray,
                              y_all: np.ndarray, y_pred: np.ndarray, labels: list[str],
                              task: str, model_name: str) -> None:
    """First 50 test rows (row_idx, title, true, pred, correct) as JSONL."""
    import json

    test_frame = frame[test_mask].reset_index(drop=True)
    y_true = y_all[test_mask]
    rows = []
    for i in range(min(50, len(test_frame))):
        rows.append(
            {
                "row_idx": int(test_frame.loc[i, "row_idx"]),
                "title": str(test_frame.loc[i, "productDisplayName"]),
                "true": labels[int(y_true[i])],
                "pred": labels[int(y_pred[i])],
                "correct": bool(y_true[i] == y_pred[i]),
            }
        )
    path = cfg.reports_dir / f"predictions_{task}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    LOGGER.info("predictions sample (%s, %s) -> %s", task, model_name, path)


def _write_confusion_figure(cfg: Config, y_true: np.ndarray, y_pred: np.ndarray,
                            labels: list[str], model_name: str) -> None:
    """Row-normalized confusion matrix for the best usage model."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    from mmfashion.plotting import heatmap, savefig

    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)), normalize="true")
    fig, ax = plt.subplots(figsize=(0.85 * len(labels) + 2.6, 0.85 * len(labels) + 1.6))
    heatmap(ax, cm, labels, labels, fmt="{:.2f}", cbar_label="recall (row-normalized)")
    savefig(fig, cfg.figures_dir / "confusion_usage.png",
            title=f"Usage confusion matrix — {model_name} (row-normalized)")


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m mmfashion.classify --config configs/smoke.yaml``."""
    import argparse

    parser = argparse.ArgumentParser(description="Modality-ablation classification")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    from mmfashion.config import load_config

    cfg = load_config(args.config)
    run_classify_step(cfg, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
