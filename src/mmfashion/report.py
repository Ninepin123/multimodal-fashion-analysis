"""Assemble ``reports/<run_name>/results.md`` from the step JSON outputs."""

from __future__ import annotations

from pathlib import Path

from mmfashion.config import Config
from mmfashion.utils import get_logger, load_json, save_json

LOGGER = get_logger(__name__)

FIGURES_TO_LINK = [
    "masterCategory.png",
    "articleType.png",
    "gender.png",
    "season.png",
    "usage.png",
    "baseColour.png",
    "year_hist.png",
    "title_length_hist.png",
    "gender_mastercategory_heatmap.png",
    "image_grid.png",
    "ablation_articleType.png",
    "ablation_usage.png",
    "fusion_training_articleType.png",
    "fusion_training_usage.png",
    "confusion_usage.png",
    "embedding_map.png",
    "free_text_queries.png",
]


def _fmt(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}" if isinstance(x, (int, float)) else "—"


def _load(reports_dir: Path, name: str) -> dict | None:
    path = reports_dir / name
    if not path.exists():
        return None
    return load_json(path)


def _dataset_section(eda: dict | None) -> list[str]:
    lines = ["## Dataset", ""]
    if eda is None:
        lines.append("_EDA summary not found — run the `eda` step._")
        return lines + [""]
    lines += [
        f"- source: `{eda['dataset']}` (split `{eda['split']}`)",
        f"- rows used: **{eda['n_rows']:,}** of {eda['n_rows_raw']:,} raw "
        "(after dropping rows with missing key values and any `max_samples` sub-sampling)",
        "- rows per split: "
        + ", ".join(f"`{k}` {v:,}" for k, v in eda["rows_per_split"].items()),
        "- classes: " + ", ".join(f"`{c}` {n}" for c, n in eda["n_classes"].items()),
        f"- year range: {eda['year_range'][0]}–{eda['year_range'][1]}",
        f"- median title length: {_fmt(eda['title_length_words']['median'], 1)} words",
        "",
        "| column | missing (raw) | missing (after cleaning) |",
        "|---|---:|---:|",
    ]
    for col, missing in eda["missing_values_raw"].items():
        lines.append(f"| {col} | {missing:,} | {eda['missing_values_after_cleaning'][col]:,} |")
    return lines + [""]


def _zero_shot_section(zero: dict | None) -> list[str]:
    lines = ["## Zero-shot classification (CLIP)", ""]
    if zero is None:
        lines.append("_Zero-shot results not found — run the `zero_shot` step._")
        return lines + [""]
    lines += [
        f"Prompting `{zero['model']}` with `{zero['prompt_template']}` over the "
        f"{zero['n_classes']} articleType classes, evaluated on the test split "
        f"({zero['n_test']:,} rows).",
        "",
        "| accuracy | macro-F1 |",
        "|---:|---:|",
        f"| {_fmt(zero['accuracy'])} | {_fmt(zero['macro_f1'])} |",
        "",
    ]
    return lines


def _classification_section(clf: dict | None) -> list[str]:
    lines = ["## Classification — modality ablation", ""]
    if clf is None:
        lines.append("_Classification results not found — run the `classify` step._")
        return lines + [""]
    for task, payload in clf["tasks"].items():
        lines += [
            f"### {task} ({payload['n_classes']} classes; "
            f"train {payload['n_train']:,} / val {payload['n_val']:,} / "
            f"test {payload['n_test']:,})",
            "",
            "| feature set | model | test accuracy | test macro-F1 |",
            "|---|---|---:|---:|",
        ]
        for name, res in payload["results"].items():
            lines.append(
                f"| {name} | {res['model']} | {_fmt(res['test']['accuracy'])} "
                f"| {_fmt(res['test']['macro_f1'])} |"
            )
        if "best_model" in payload:
            lines += [
                "",
                f"Best by validation macro-F1: **{payload['best_model']['feature_set']}**.",
            ]
        if "title_label_leakage" in payload:
            leak = payload["title_label_leakage"]
            lines += [
                "",
                f"**Title-label leakage:** {_fmt(leak['all_rows']['fraction'] * 100, 1)}% of "
                f"titles literally contain the label words "
                f"({_fmt(leak['test_rows']['fraction'] * 100, 1)}% on the test split) — "
                "the text modality is partly reading the answer off the title.",
            ]
        lines.append("")
    return lines


def _retrieval_section(ret: dict | None) -> list[str]:
    lines = ["## Cross-modal retrieval", ""]
    if ret is None:
        lines.append("_Retrieval results not found — run the `retrieval` step._")
        return lines + [""]
    lines += [
        f"Same-item retrieval on the test split ({ret['n_test']:,} rows) with "
        f"`{ret['model']}` embeddings.",
        "",
        "| direction | Recall@1 | Recall@5 | Recall@10 | MRR | median rank |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for direction, label in (("text_to_image", "text → image"), ("image_to_text", "image → text")):
        m = ret[direction]
        lines.append(
            f"| {label} | {_fmt(m['recall@1'])} "
            f"| {_fmt(m['recall@5'])} | {_fmt(m['recall@10'])} | {_fmt(m['mrr'])} "
            f"| {_fmt(m['median_rank'], 1)} |"
        )
    return lines + [""]


def _clustering_section(clu: dict | None) -> list[str]:
    lines = ["## Clustering (NMI / ARI vs catalogue labels)", ""]
    if clu is None:
        lines.append("_Cluster metrics not found — run the `cluster` step._")
        return lines + [""]
    lines += [
        f"Computed on a seeded subsample of {clu['n_points']:,} products "
        f"(UMAP cosine, n_neighbors={clu['umap']['n_neighbors']}, "
        f"min_dist={clu['umap']['min_dist']}).",
        "",
        "| embedding | method | NMI masterCategory | ARI masterCategory | "
        "NMI articleType | ARI articleType |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for emb_name, payload in clu["embeddings"].items():
        for method in ("kmeans", "hdbscan"):
            m = payload[method]
            detail = f"k={m['k']}" if method == "kmeans" else f"n_clusters={m['n_clusters']}"
            lines.append(
                f"| {emb_name} | {method} ({detail}) "
                f"| {_fmt(m['nmi_masterCategory'])} | {_fmt(m['ari_masterCategory'])} "
                f"| {_fmt(m['nmi_articleType'])} | {_fmt(m['ari_articleType'])} |"
            )
    return lines + [""]


def _figures_section(reports_dir: Path) -> list[str]:
    lines = ["## Figures", ""]
    existing = [f for f in FIGURES_TO_LINK if (reports_dir / "figures" / f).exists()]
    if not existing:
        return lines + ["_No figures found (run the pipeline steps)._"]
    for name in existing:
        label = name.removesuffix(".png").replace("_", " ")
        lines.append(f"- [{label}](figures/{name})")
    lines.append("- [interactive embedding map](embedding_map.html)"
                 if (reports_dir / "embedding_map.html").exists() else "")
    return [line for line in lines if line != ""] + [""]


def run_report_step(cfg: Config, force: bool = True) -> Path:
    """Render ``results.md`` from the JSON outputs of the other steps."""
    reports_dir = cfg.reports_dir
    eda = _load(reports_dir, "eda_summary.json")
    zero = _load(reports_dir, "zero_shot.json")
    clf = _load(reports_dir, "classification.json")
    ret = _load(reports_dir, "retrieval.json")
    clu = _load(reports_dir, "cluster_metrics.json")

    lines = [
        f"# Multimodal fashion analysis — run `{cfg.run_name}`",
        "",
        f"Embedding model: `{cfg.embed.model}` · seed {cfg.seed}"
        + (f" · max_samples {cfg.data.max_samples}" if cfg.data.max_samples else ""),
        "",
    ]
    lines += _dataset_section(eda)
    lines += _zero_shot_section(zero)
    lines += _classification_section(clf)
    lines += _retrieval_section(ret)
    lines += _clustering_section(clu)
    lines += _figures_section(reports_dir)

    out = reports_dir / "results.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines).rstrip() + "\n")
    # the dashboard rebuilds the run's Config from this file
    save_json(reports_dir / "config.json", cfg.to_dict())
    LOGGER.info("report -> %s", out)
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m mmfashion.report --config configs/smoke.yaml``."""
    import argparse

    parser = argparse.ArgumentParser(description="Render results.md")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    from mmfashion.config import load_config

    cfg = load_config(args.config)
    run_report_step(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
