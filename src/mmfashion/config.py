"""Typed configuration loaded from YAML.

Every YAML key maps onto a dataclass field; unknown keys raise a
:class:`ConfigError` so typos fail loudly instead of being silently ignored.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or has unknown keys."""


@dataclass
class DataConfig:
    """Dataset loading and the global train/val/test split."""

    dataset: str = "ashraq/fashion-product-images-small"
    split: str = "train"
    max_samples: int | None = None  # None = all rows; otherwise stratified sample
    test_size: float = 0.2
    val_size: float = 0.1  # fraction of the FULL dataset, not of the remainder
    key_columns: list[str] = field(
        default_factory=lambda: [
            "id",
            "gender",
            "masterCategory",
            "subCategory",
            "articleType",
            "baseColour",
            "season",
            "usage",
            "productDisplayName",
        ]
    )


@dataclass
class TaskConfig:
    """Label-space construction for the two classification tasks."""

    top_k: int = 20  # articleType: keep the k most frequent classes
    min_count: int = 200  # usage: keep classes with at least this many samples


@dataclass
class EmbedConfig:
    """CLIP/SigLIP embedding extraction."""

    model: str = "openai/clip-vit-base-patch32"
    batch_size: int = 64
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    max_text_length: int | None = None  # None = model tokenizer default (77)


@dataclass
class ClassifyConfig:
    """Heads trained on top of frozen embeddings."""

    C: float = 1.0
    max_iter: int = 2000
    fusion_hidden: int = 256
    fusion_dropout: float = 0.1  # modality dropout probability
    fusion_epochs: int = 60
    fusion_batch_size: int = 64
    fusion_lr: float = 1e-3
    fusion_patience: int = 10  # early-stopping patience on val macro-F1


@dataclass
class UmapConfig:
    """UMAP / clustering parameters."""

    n_neighbors: int = 15
    min_dist: float = 0.1
    max_points: int = 8000  # subsample for the 2-D map
    hdbscan_min_cluster_size: int = 50


@dataclass
class RetrievalConfig:
    """Cross-modal retrieval settings."""

    recall_ks: list[int] = field(default_factory=lambda: [1, 5, 10])
    free_text_queries: list[str] = field(
        default_factory=lambda: [
            "red dress for women",
            "black leather formal shoes for men",
            "blue denim jeans",
            "sports watch",
        ]
    )


@dataclass
class ReportConfig:
    """Experiment tracking; never requires a login or token."""

    report_to: str = "none"  # "none" | "tensorboard" | "wandb"


@dataclass
class Config:
    """Top-level configuration for one run."""

    run_name: str
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    tasks: TaskConfig = field(default_factory=TaskConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    classify: ClassifyConfig = field(default_factory=ClassifyConfig)
    umap: UmapConfig = field(default_factory=UmapConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    # ---- paths (derived from the repo root, not configurable via YAML) ----
    @property
    def reports_dir(self) -> Path:
        return Path("reports") / self.run_name

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def outputs_dir(self) -> Path:
        return Path("outputs") / self.run_name

    @property
    def model_slug(self) -> str:
        """Filesystem-safe slug of the embedding model name."""
        slug = self.embed.model.split("/")[-1].lower()
        return "".join(c if c.isalnum() or c == "-" else "-" for c in slug).strip("-")

    @property
    def embeddings_dir(self) -> Path:
        return Path("data") / "embeddings" / self.model_slug

    @property
    def index_path(self) -> Path:
        return Path("data") / "index" / f"{self.model_slug}.faiss"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls: type, payload: Any, where: str) -> Any:
    """Construct dataclass ``cls`` from ``payload``, rejecting unknown keys."""
    if payload is None:
        return cls()
    if not isinstance(payload, dict):
        msg = f"{where}: expected a mapping, got {type(payload).__name__}"
        raise ConfigError(msg)
    valid = {f.name for f in fields(cls)}
    unknown = set(payload) - valid
    if unknown:
        msg = f"{where}: unknown key(s) {sorted(unknown)}; valid keys are {sorted(valid)}"
        raise ConfigError(msg)
    try:
        return cls(**payload)
    except TypeError as err:  # bad arity / missing required key
        msg = f"{where}: {err}"
        raise ConfigError(msg) from err


def load_config(path: str | Path) -> Config:
    """Load a YAML config file into a :class:`Config`.

    Raises
    ------
    ConfigError
        If the file is missing, not a mapping, or contains unknown keys.
    """
    path = Path(path)
    if not path.exists():
        msg = f"config file not found: {path}"
        raise ConfigError(msg)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        msg = f"{path}: top level must be a mapping"
        raise ConfigError(msg)

    sections = {
        "data": DataConfig,
        "tasks": TaskConfig,
        "embed": EmbedConfig,
        "classify": ClassifyConfig,
        "umap": UmapConfig,
        "retrieval": RetrievalConfig,
        "report": ReportConfig,
    }
    unknown = set(raw) - {"run_name", "seed", *sections}
    if unknown:
        msg = f"{path}: unknown key(s) {sorted(unknown)}; valid keys are "
        msg += f"{['run_name', 'seed', *sorted(sections)]}"
        raise ConfigError(msg)
    if "run_name" not in raw:
        msg = f"{path}: missing required key 'run_name'"
        raise ConfigError(msg)

    kwargs: dict[str, Any] = {
        "run_name": str(raw["run_name"]),
        "seed": int(raw.get("seed", 42)),
    }
    for name, cls in sections.items():
        kwargs[name] = _build(cls, raw.get(name), f"{path} [{name}]")
    return Config(**kwargs)


def config_from_dict(payload: dict[str, Any]) -> Config:
    """Rebuild a :class:`Config` from :meth:`Config.to_dict` output.

    Used by the dashboard to restore a run's configuration from the
    ``config.json`` saved alongside its reports.
    """
    if not isinstance(payload, dict) or "run_name" not in payload:
        msg = "payload must be a dict with at least a 'run_name' key"
        raise ConfigError(msg)
    sections = {
        "data": DataConfig,
        "tasks": TaskConfig,
        "embed": EmbedConfig,
        "classify": ClassifyConfig,
        "umap": UmapConfig,
        "retrieval": RetrievalConfig,
        "report": ReportConfig,
    }
    unknown = set(payload) - {"run_name", "seed", *sections}
    if unknown:
        msg = f"unknown key(s) {sorted(unknown)} in config payload"
        raise ConfigError(msg)
    kwargs: dict[str, Any] = {
        "run_name": str(payload["run_name"]),
        "seed": int(payload.get("seed", 42)),
    }
    for name, cls in sections.items():
        kwargs[name] = _build(cls, payload.get(name), f"config payload [{name}]")
    return Config(**kwargs)
