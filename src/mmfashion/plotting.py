"""Shared matplotlib styling.

One place for every visual decision, following a documented rule set:
nominal bars are a single hue (slot 1); grouped series take categorical slots
in fixed order; magnitude grids (heatmaps, confusion matrices) take a
one-hue sequential ramp; text wears ink tokens, never series colors; grids
are hairline and solid; marks are thin with rounded data-ends.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe; must run before pyplot is imported

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# --- documented reference palette (light mode), used verbatim -------------
CATEGORICAL = [
    "#2a78d6",  # slot 1 blue
    "#eb6834",  # slot 2 orange
    "#1baf7a",  # slot 3 aqua
    "#eda100",  # slot 4 yellow
    "#e87ba4",  # slot 5 magenta
    "#008300",  # slot 6 green
    "#4a3aa7",  # slot 7 violet
    "#e34948",  # slot 8 red
]
ACCENT = CATEGORICAL[0]
DEEMPHASIS = "#c3c2b7"  # gray for context series (emphasis form)

# one-hue blue ramp, light -> dark (sequential job: magnitude)
BLUE_RAMP = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)

# ink & chrome tokens
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

_MARKER_CYCLE = ["o", "s", "^", "D", "v", "P", "X", "*"]

_STYLE_APPLIED = False


def apply_style() -> None:
    """Apply the shared rcParams (idempotent)."""
    global _STYLE_APPLIED
    if _STYLE_APPLIED:
        return
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": [
                "system-ui", "-apple-system", "Segoe UI", "DejaVu Sans", "sans-serif",
            ],
            "font.size": 9.5,
            "text.color": INK,
            "axes.edgecolor": BASELINE,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "600",
            "axes.titlepad": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "legend.frameon": False,
            "figure.dpi": 110,
        }
    )
    _STYLE_APPLIED = True


def horizontal_bars(
    ax: plt.Axes,
    labels: list[str],
    values: list[float],
    color: str = ACCENT,
    value_fmt: str = "{:,.0f}",
    label_max: int | None = None,
) -> None:
    """Nominal-magnitude horizontal bar chart: one series, one hue.

    Values are labeled at the bar tip in secondary ink; long label lists can
    be capped with ``label_max``.
    """
    apply_style()
    y = np.arange(len(labels))
    ax.barh(y, values, height=0.62, color=color)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()  # largest on top
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    vmax = max(values) if len(values) else 1
    ax.set_xlim(0, vmax * 1.14)
    for yi, v in zip(y, values, strict=True):
        ax.text(v + vmax * 0.012, yi, value_fmt.format(v), va="center", ha="left",
                color=INK_2, fontsize=8.5)
    ax.tick_params(axis="y", length=0)


def grouped_bars(
    ax: plt.Axes,
    labels: list[str],
    series: dict[str, list[float]],
    value_fmt: str = "{:.3f}",
) -> None:
    """Grouped vertical bars for 2-3 named series (categorical slots 1..N).

    A legend is always drawn (>= 2 series); values are labeled on the caps in
    secondary ink.
    """
    apply_style()
    n = len(labels)
    names = list(series)
    width = 0.8 / len(names)
    x = np.arange(n)
    for i, name in enumerate(names):
        vals = series[name]
        offset = (i - (len(names) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width=width * 0.88, color=CATEGORICAL[i], label=name)
        for rect, v in zip(bars, vals, strict=True):
            ax.text(rect.get_x() + rect.get_width() / 2, v, value_fmt.format(v),
                    ha="center", va="bottom", color=INK_2, fontsize=7.5)
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncols=len(names))
    ax.set_ylim(0, max(max(v) for v in series.values()) * 1.18)


def histogram(ax: plt.Axes, values, bins, color: str = ACCENT) -> None:
    """Single-series histogram: thin marks, slot-1 hue, no legend."""
    apply_style()
    ax.hist(values, bins=bins, color=color, rwidth=0.94, edgecolor=SURFACE, linewidth=1.0)
    ax.grid(axis="x", visible=False)


def heatmap(
    ax: plt.Axes,
    matrix: np.ndarray,
    xticklabels: list[str],
    yticklabels: list[str],
    fmt: str = "{:,.0f}",
    cbar_label: str = "",
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Magnitude grid: one-hue sequential ramp, hairline cell separators."""
    apply_style()
    im = ax.imshow(matrix, cmap=SEQUENTIAL_CMAP, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(xticklabels)), xticklabels, rotation=30, ha="right")
    ax.set_yticks(range(len(yticklabels)), yticklabels)
    ax.grid(visible=False)
    # white surface gap between cells reads as separation without borders
    ax.set_xticks(np.arange(-0.5, len(xticklabels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(yticklabels)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.4)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0)
    if fmt:
        threshold = (np.nanmax(matrix) - np.nanmin(matrix)) * 0.55 + np.nanmin(matrix)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                v = matrix[i, j]
                if np.isnan(v):
                    continue
                ink = "#ffffff" if v > threshold else INK_2
                ax.text(j, i, fmt.format(v), ha="center", va="center", color=ink, fontsize=7.5)
    cbar = ax.figure.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label(cbar_label, color=INK_2, fontsize=8.5)
    cbar.ax.tick_params(labelsize=8, length=0)
    cbar.outline.set_visible(False)


def scatter_series(
    ax: plt.Axes,
    groups: dict[str, np.ndarray],
    other: np.ndarray | None = None,
    s: float = 4.0,
    alpha: float = 0.55,
    max_series: int = 8,
) -> None:
    """Categorical scatter: fixed slot order + marker shape as the backup channel.

    ``groups`` maps a class name to an ``(n, 2)`` array of points; ``other``
    (optional) collects classes past ``max_series`` into one gray "Other" mass.
    """
    apply_style()
    for k, (name, pts) in enumerate(groups.items()):
        if k >= max_series:
            break
        ax.scatter(
            pts[:, 0], pts[:, 1], s=s, c=CATEGORICAL[k], alpha=alpha,
            marker=_MARKER_CYCLE[k % len(_MARKER_CYCLE)], linewidths=0, label=name,
        )
    if other is not None and len(other):
        ax.scatter(other[:, 0], other[:, 1], s=s, c=MUTED, alpha=0.45,
                   marker="o", linewidths=0, label="Other")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), ncols=1, markerscale=2.4, fontsize=8,
              labelcolor=INK_2)


def savefig(fig: plt.Figure, path: str | Path, title: str | None = None) -> Path:
    """Finalize (title, layout) and save; returns the path."""
    if title:
        fig.suptitle(title, color=INK, fontsize=12, fontweight="600")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
