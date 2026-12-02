"""Shared plotting style so the notebook, report and app look like one project."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

INK = "#1F2421"
MUTED = "#6B6F68"
RULE = "#D9D7CF"
OOB = "#2F5D50"  # forest green
TEST = "#B5651D"  # burnt orange

# Two palettes with the same roles. Dark keeps the green/orange pairing but
# lifts both so they hold >= 4.5:1 against the dark surface.
PALETTES = {
    "light": {
        "bg": "#FAFAF7", "surface": "#FFFFFF", "surface2": "#F1F0EB",
        "ink": INK, "muted": MUTED, "rule": "#DEDCD4", "grid": "#EEEDE8",
        "oob": OOB, "test": TEST,
        "oob_soft": "#E6EDE9", "test_soft": "#F3E6D8", "neutral_bar": "#C9C7BE",
        "mid": "#EFE6D6", "oob_mid": "#A9C2B6",
    },
    "dark": {
        "bg": "#111412", "surface": "#181C19", "surface2": "#1F2420",
        "ink": "#E7E5DD", "muted": "#9AA096", "rule": "#2D332E", "grid": "#232824",
        "oob": "#7DBFA3", "test": "#E39A5C",
        "oob_soft": "#1E2E27", "test_soft": "#33261B", "neutral_bar": "#4A504B",
        "mid": "#2B2A25", "oob_mid": "#3E6455",
    },
    # For charts in the app. Text, grid and background are left as None so
    # Streamlit's chart theme fills them in the browser and they follow a
    # live light/dark switch. Series colours are mid-tones that keep >= 3:1
    # against both page backgrounds.
    "chart": {
        "bg": None, "surface": None, "surface2": None,
        "ink": None, "muted": None, "rule": None, "grid": None,
        "oob": "#4C9C7F", "test": "#D07B38",
        "oob_soft": "rgba(76,156,127,0.20)", "test_soft": "rgba(208,123,56,0.20)",
        "neutral_bar": "rgba(140,146,138,0.45)", "mark": "rgba(140,146,138,0.95)",
        "mid": "#A9A99F", "oob_mid": "#86B6A3",
    },
}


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
