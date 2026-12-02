"""Shared plotting style so the notebook, report and app look like one project."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

INK = "#1F2421"
MUTED = "#6B6F68"
RULE = "#D9D7CF"
OOB = "#2F5D50"  # forest green
TEST = "#B5651D"  # burnt orange


def apply_mpl_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": RULE,
            "axes.labelcolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#EEEDE8",
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "font.size": 10,
            "font.family": "sans-serif",
            "legend.frameon": False,
            "savefig.bbox": "tight",
        }
    )


def error_figure(summary: pd.DataFrame, plateau_n: int | None = None):
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    n = summary["n_trees"]
    for col, color, label in (
        ("oob_error", OOB, "Out-of-bag error"),
        ("test_error", TEST, "Test error"),
    ):
        m, sd = summary[col], summary[f"{col}_std"]
        ax.fill_between(n, m - sd, m + sd, color=color, alpha=0.12, linewidth=0)
        ax.plot(n, m, color=color, linewidth=1.8, label=label)

    if plateau_n is not None:
        ax.axvline(plateau_n, color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)))
        ax.annotate(
            f"plateau · {plateau_n} trees",
            xy=(plateau_n, ax.get_ylim()[1]),
            xytext=(6, -14),
            textcoords="offset points",
            color=MUTED,
            fontsize=9,
        )

    ax.set_xlabel("Number of trees")
    ax.set_ylabel("Error rate")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlim(n.min(), n.max())
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig
