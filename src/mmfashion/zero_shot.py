"""CLIP zero-shot image classification for the articleType task.

Each class label is turned into the prompt
``"a photo of a {label}, a type of fashion product."`` (label lowercased,
CamelCase split into words); the class whose prompt embedding has the highest
cosine similarity with the image embedding wins.
"""

from __future__ import annotations

import re

import numpy as np

from mmfashion.config import Config
from mmfashion.utils import get_logger, save_json

LOGGER = get_logger(__name__)

PROMPT_TEMPLATE = "a photo of a {}, a type of fashion product."


def format_label_for_prompt(label: str) -> str:
    """Lowercase a class label and split CamelCase words.

    >>> format_label_for_prompt("Casual Shoes")
    'casual shoes'
    >>> format_label_for_prompt("Tshirts")
    'tshirts'
    """
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(label))
    return " ".join(spaced.lower().split())


def label_prompts(labels: list[str]) -> list[str]:
    """Build the zero-shot prompt for every class label."""
    return [PROMPT_TEMPLATE.format(format_label_for_prompt(label)) for label in labels]


def run_zero_shot_step(cfg: Config, force: bool = False) -> dict:
    """Zero-shot articleType classification on the test split -> ``zero_shot.json``."""
    out_path = cfg.reports_dir / "zero_shot.json"
    if out_path.exists() and not force:
        LOGGER.info("zero-shot results already exist at %s (use --force to rebuild)", out_path)
        import json

        with open(out_path, encoding="utf-8") as fh:
            return json.load(fh)

    from mmfashion.data import read_metadata, task_frame
    from mmfashion.embed import load_embeddings

    meta = read_metadata()
    task = task_frame(meta, "articleType", cfg.tasks.top_k, cfg.tasks.min_count)
    labels = [str(c) for c in task["label"].cat.categories]
    test = task[task["split"] == "test"]

    # align embeddings with metadata row order, then select the test rows
    image_emb, _, ids = load_embeddings(cfg)
    pos = {int(row_idx): i for i, row_idx in enumerate(ids)}
    rows = np.array([pos[int(r)] for r in test["row_idx"]], dtype=np.int64)
    X = image_emb[rows]
    y_true = test["label"].astype(str).to_numpy()

    from mmfashion.embed import encode_query_text

    prompts = label_prompts(labels)
    prompt_emb = encode_query_text(cfg, prompts)  # (n_classes, dim), L2-normalized
    sim = X @ prompt_emb.T
    y_pred = np.array([labels[i] for i in sim.argmax(axis=1)])

    from sklearn.metrics import accuracy_score, f1_score

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    result = {
        "task": "articleType",
        "model": cfg.embed.model,
        "prompt_template": PROMPT_TEMPLATE,
        "n_classes": len(labels),
        "n_test": int(len(test)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "labels": labels,
    }
    save_json(out_path, result)
    LOGGER.info("zero-shot accuracy %.4f macro-F1 %.4f -> %s", accuracy, macro_f1, out_path)
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m mmfashion.zero_shot --config configs/smoke.yaml``."""
    import argparse

    parser = argparse.ArgumentParser(description="CLIP zero-shot classification")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    from mmfashion.config import load_config

    cfg = load_config(args.config)
    run_zero_shot_step(cfg, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
