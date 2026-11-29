from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from contextual_memory.schema import CONDITIONS

COLORS = {"neutral": "#7b8494", "compatible": "#136a65", "competing": "#a94029"}


def labeled_axes(title: str, ylabel: str) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(6.6, 3.8), layout="constrained")
    ax.set_title(title, loc="left", fontweight="bold", pad=14)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5e9ef")
    return fig, ax


def save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)
    print(path)


def plot_condition_margins(metrics: pd.DataFrame, path: Path) -> None:
    data = metrics[metrics["model"] == "M1"].set_index("condition").loc[list(CONDITIONS)]
    fig, ax = labeled_axes("M1 retrieval by condition", "Mean target − competitor score")
    values = data["mean_margin"]
    bars = ax.bar(CONDITIONS, values, width=0.55, color=[COLORS[c] for c in CONDITIONS])
    ax.bar_label(bars, fmt="%+.3f", padding=4)
    ax.axhline(0, linewidth=0.8, color="#454e5b")
    ax.margins(y=0.18)
    save(fig, path)


def plot_ablation(metrics: pd.DataFrame, path: Path) -> None:
    fig, ax = labeled_axes("Context-weight ablation", "Mean Δmargin from neutral")
    for condition in CONDITIONS[1:]:
        data = metrics[metrics["condition"] == condition].sort_values("alpha", ascending=False)
        ax.plot(
            1 - data["alpha"], data["mean_delta_margin"], marker="o",
            color=COLORS[condition], label=condition.capitalize(),
        )
    ax.set_xlabel("Context weight (1 − α)")
    ax.set_xticks(sorted(1 - metrics["alpha"].unique()))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.axhline(0, linewidth=0.8, color="#454e5b")
    ax.legend(frameon=False, loc="best")
    save(fig, path)


def plot_model_comparison(metrics: pd.DataFrame, path: Path) -> None:
    fig, ax = labeled_axes("Target retrieval across models", "Top-1 accuracy")
    models = ("M0", "M1", "M2")
    positions = np.arange(len(models))
    for offset, condition in enumerate(CONDITIONS, start=-1):
        data = metrics[metrics["condition"] == condition].set_index("model").loc[list(models)]
        bars = ax.bar(
            positions + offset * 0.23, data["top1_accuracy"], width=0.21,
            color=COLORS[condition], label=condition.capitalize(),
        )
        ax.bar_label(bars, labels=[f"{value:.0%}" for value in data["top1_accuracy"]],
                     padding=3, fontsize=8)
    ax.set_xticks(positions, ["M0\nSemantic only", "M1\nWeighted context", "M2\nCombined query"])
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncols=3, frameon=False)
    save(fig, path)
