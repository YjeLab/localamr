"""Shared visual system for Clinical_MS_AMR paper exhibits."""
from __future__ import annotations

import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Low-saturation blue/teal/green/ochre system distilled from the reference figures.
PALETTE = {
    "teal": "#1F6F73",
    "blue": "#4E7398",
    "green": "#679B77",
    "sage": "#98AE7E",
    "ochre": "#C49A52",
    "rust": "#B9684F",
    "purple": "#75688C",
    "cyan": "#5A9EA6",
    "grey": "#5B5B5B",
    "lightgrey": "#B9B9B9",
    "black": "#111111",
}

SEQ_CMAP = LinearSegmentedColormap.from_list(
    "paper_seq", ["#F7F8F5", "#D8E5E1", "#9DBDB4", "#4E8580", "#1F5F66"]
)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "paper_div", ["#B9684F", "#E7D7B7", "#F7F8F5", "#8EB8B2", "#1F6F73"]
)
BLUE_GREEN_CMAP = LinearSegmentedColormap.from_list(
    "paper_bg", ["#F7F8F5", "#D7E6E5", "#9EC4C4", "#4E8994", "#255F73"]
)


def set_paper_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Segoe UI", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "black",
        "axes.labelcolor": "#222222",
        "axes.titleweight": "bold",
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "grid.color": "#BDBDBD",
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.55,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_ax(ax, grid: bool = True):
    for side in ["left", "right", "top", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(0.85)
    ax.tick_params(axis="both", direction="in", top=True, right=True)
    if grid:
        ax.grid(True, axis="both", zorder=0)
    ax.set_axisbelow(True)
    return ax


def panel_label(ax, label: str):
    ax.text(
        -0.14, 1.06, label, transform=ax.transAxes,
        fontsize=10.5, fontweight="bold", va="top", ha="left", color="black",
    )


def finish_panel(ax, label: str, title: str, grid: bool = True):
    style_ax(ax, grid=grid)
    ax.set_title(title, loc="center", pad=5.5)
    panel_label(ax, label)
    return ax


def make_2x3(width: float = 12.8, height: float = 6.4):
    fig, axes = plt.subplots(
        2, 3, figsize=(width, height),
        gridspec_kw={"wspace": 0.34, "hspace": 0.46},
    )
    return fig, axes.ravel()


def save_figure(fig, outstem: str, dpi: int = 450):
    os.makedirs(os.path.dirname(outstem), exist_ok=True)
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(f"{outstem}.{ext}", dpi=dpi if ext == "png" else None)
    plt.close(fig)


def mean_sem(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, 0
    return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0, len(x)


def bootstrap_mean_ci(x, nboot: int = 5000, seed: int = 0):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) == 1 or np.allclose(x, x[0]):
        m = float(np.mean(x))
        return m, m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(nboot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.mean(x)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def jitter_positions(n, center, width=0.16, seed=0):
    rng = np.random.default_rng(seed + int(center * 1000))
    return center + rng.uniform(-width, width, size=n)


def legend_outside_or_inside(ax, **kwargs):
    return ax.legend(**kwargs)
