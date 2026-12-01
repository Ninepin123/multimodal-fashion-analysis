"""Streamlit dashboard for the multimodal fashion analysis runs.

    streamlit run app/dashboard.py

Four tabs: EDA figures, the interactive embedding map (plotly, from
``umap_2d.csv``), a text-to-image search box (CLIP text encoder + the saved
FAISS index, showing the top-12 catalogue images) and the classification /
retrieval result tables. Models and data are cached with
``st.cache_resource``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# make src/ importable when running from a fresh clone without an install
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mmfashion.config import Config, config_from_dict  # noqa: E402
from mmfashion.utils import load_json  # noqa: E402

REPORTS_DIR = ROOT / "reports"
EDA_FIGURES = [
    "masterCategory.png", "articleType.png", "gender.png", "season.png", "usage.png",
    "baseColour.png", "year_hist.png", "title_length_hist.png",
    "gender_mastercategory_heatmap.png", "image_grid.png",
]


@st.cache_resource(show_spinner="reading runs ...")
def list_runs() -> list[str]:
    """Run names that have a reports directory."""
    if not REPORTS_DIR.exists():
        return []
    return sorted(d.name for d in REPORTS_DIR.iterdir() if d.is_dir())


@st.cache_resource(show_spinner="loading run data ...")
def load_run(run_name: str) -> dict:
    """Everything the dashboard needs for one run (cached per run)."""
    run_dir = REPORTS_DIR / run_name
    cfg: Config | None = None
    config_path = run_dir / "config.json"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as fh:
            cfg = config_from_dict(json.load(fh))
    return {
        "run_dir": run_dir,
        "cfg": cfg,
        "figures_dir": run_dir / "figures",
        "meta": pd.read_parquet(ROOT / "data" / "processed" / "metadata.parquet")
        if (ROOT / "data" / "processed" / "metadata.parquet").exists() else None,
        "umap": pd.read_csv(run_dir / "umap_2d.csv")
        if (run_dir / "umap_2d.csv").exists() else None,
        "json": {
            name: load_json(run_dir / f"{name}.json")
            for name in ("eda_summary", "zero_shot", "classification", "retrieval",
                         "cluster_metrics")
            if (run_dir / f"{name}.json").exists()
        },
    }


@st.cache_resource(show_spinner="loading CLIP model ...")
def load_clip(model_name: str):
    """The CLIP/SigLIP model + processor (kept alive across interactions)."""
    from mmfashion.embed import load_vision_text_model

    return load_vision_text_model(model_name)


@st.cache_resource(show_spinner="loading FAISS index ...")
def load_index(model_name: str):
    """The saved image-embedding index (keyed by embedding model)."""
    import faiss

    path = ROOT / "data" / "index" / f"{_model_slug(model_name)}.faiss"
    return faiss.read_index(str(path))


@st.cache_resource(show_spinner="loading catalogue images ...")
def load_image_dataset(dataset: str, split: str):
    """The HF dataset (images decoded lazily per row)."""
    from datasets import load_dataset

    return load_dataset(dataset, split=split)


def _model_slug(model_name: str) -> str:
    slug = model_name.split("/")[-1].lower()
    return "".join(c if c.isalnum() or c == "-" else "-" for c in slug).strip("-")


def encode_query(model_name: str, query: str) -> np.ndarray:
    """Embed one free-text query with the cached model."""
    from mmfashion.embed import embed_texts

    model, processor, device, dtype = load_clip(model_name)
    return embed_texts(model, processor, [query], device, dtype, 1)


def render_eda_tab(run: dict) -> None:
    st.subheader("Exploratory data analysis")
    figures_dir = run["figures_dir"]
    existing = [name for name in EDA_FIGURES if (figures_dir / name).exists()]
    if not existing:
        st.info("No EDA figures found — run the `eda` step first.")
        return
    cols = st.columns(2)
    for i, name in enumerate(existing):
        with cols[i % 2]:
            st.image(str(figures_dir / name), caption=name.removesuffix(".png").replace("_", " "))
    summary = run["json"].get("eda_summary")
    if summary:
        st.dataframe(
            pd.DataFrame(
                {"rows per split": summary["rows_per_split"],
                 "classes": summary["n_classes"]}
            ).T,
            use_container_width=True,
        )


def render_map_tab(run: dict) -> None:
    st.subheader("Embedding map (UMAP 2-D)")
    table = run["umap"]
    if table is None:
        st.info("No `umap_2d.csv` found — run the `cluster` step first.")
        return
    import plotly.express as px

    order = list(table["masterCategory"].value_counts().index)
    fig = px.scatter(
        table, x="x", y="y", color="masterCategory",
        hover_name="productDisplayName",
        hover_data={"articleType": True, "row_idx": True, "x": False, "y": False},
        category_orders={"masterCategory": order},
        labels={"x": "UMAP 1", "y": "UMAP 2"},
        render_mode="webgl",
    )
    fig.update_traces(marker={"size": 4, "opacity": 0.6})
    fig.update_layout(
        template="plotly_white", height=620,
        font={"family": "system-ui, -apple-system, Segoe UI, sans-serif"},
        legend={"itemsizing": "constant"},
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"{len(table)} products (seeded subsample of the image embeddings).")


def render_search_tab(run: dict, cfg: Config) -> None:
    st.subheader("Text → image search")
    query = st.text_input(
        "Query", value="red dress for women",
        help="Encoded with the run's CLIP text encoder and searched against the "
             "FAISS index of all catalogue image embeddings.",
    )
    if not query.strip():
        return
    embedding = encode_query(cfg.embed.model, query.strip())
    index = load_index(cfg.embed.model)
    scores, ids = index.search(np.ascontiguousarray(embedding.astype(np.float32)), 12)
    ids = [int(i) for i in ids[0] if i != -1]
    scores = [float(s) for s, i in zip(scores[0], ids, strict=False)]
    if not ids:
        st.info("No results — build the FAISS index first (run the `retrieval` step).")
        return

    ds = load_image_dataset(cfg.data.dataset, cfg.data.split)
    titles = run["meta"].set_index("row_idx")["productDisplayName"].to_dict() \
        if run["meta"] is not None else {}

    cols = st.columns(4)
    for i, (row_idx, score) in enumerate(zip(ids, scores, strict=False)):
        with cols[i % 4]:
            st.image(ds[row_idx]["image"], use_container_width=True)
            st.caption(f"#{row_idx} · {score:.3f}\n{titles.get(row_idx, '')}")


def render_results_tab(run: dict) -> None:
    st.subheader("Classification — modality ablation")
    clf = run["json"].get("classification")
    if clf:
        frames = []
        for task, payload in clf["tasks"].items():
            for name, res in payload["results"].items():
                frames.append(
                    {
                        "task": task, "feature set": name, "model": res["model"],
                        "test accuracy": round(res["test"]["accuracy"], 4),
                        "test macro-F1": round(res["test"]["macro_f1"], 4),
                    }
                )
        st.dataframe(pd.DataFrame(frames), use_container_width=True, hide_index=True)
        leak = clf["tasks"].get("articleType", {}).get("title_label_leakage")
        if leak:
            st.caption(
                f"articleType title-label leakage: {leak['all_rows']['fraction']:.1%} "
                "of titles literally contain the label words."
            )
    else:
        st.info("No `classification.json` — run the `classify` step first.")

    st.subheader("Zero-shot classification")
    zero = run["json"].get("zero_shot")
    if zero:
        st.metric("accuracy", f"{zero['accuracy']:.4f}")
        st.metric("macro-F1", f"{zero['macro_f1']:.4f}")

    st.subheader("Cross-modal retrieval")
    ret = run["json"].get("retrieval")
    if ret:
        rows = []
        for direction in ("text_to_image", "image_to_text"):
            m = ret[direction]
            rows.append({
                "direction": direction.replace("_", " → "), **{
                    k: round(v, 4) for k, v in m.items()
                }
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No `retrieval.json` — run the `retrieval` step first.")

    st.subheader("Clustering")
    clu = run["json"].get("cluster_metrics")
    if clu:
        rows = []
        for emb, payload in clu["embeddings"].items():
            for method in ("kmeans", "hdbscan"):
                m = payload[method]
                rows.append({
                    "embedding": emb, "method": method,
                    "NMI masterCategory": round(m["nmi_masterCategory"], 4),
                    "ARI masterCategory": round(m["ari_masterCategory"], 4),
                    "NMI articleType": round(m["nmi_articleType"], 4),
                    "ARI articleType": round(m["ari_articleType"], 4),
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="mmfashion dashboard", page_icon="👕", layout="wide")
    st.title("Multimodal fashion analysis")
    st.caption("CLIP image/text embeddings · tabular attributes · clustering · retrieval")

    runs = list_runs()
    if not runs:
        st.info("No runs found under `reports/` — run the pipeline first.")
        return
    run_name = st.sidebar.selectbox("Run", runs)
    run = load_run(run_name)
    cfg = run["cfg"]
    if cfg is None:
        st.warning(
            f"`reports/{run_name}/config.json` is missing; the search tab needs it. "
            "Re-run the `report` step."
        )

    tab_eda, tab_map, tab_search, tab_results = st.tabs(
        ["EDA", "Embedding map", "Search", "Results"]
    )
    with tab_eda:
        render_eda_tab(run)
    with tab_map:
        render_map_tab(run)
    with tab_search:
        if cfg is None:
            st.info("Run configuration unavailable — cannot load the search model.")
        else:
            render_search_tab(run, cfg)
    with tab_results:
        render_results_tab(run)


if __name__ == "__main__":
    main()
