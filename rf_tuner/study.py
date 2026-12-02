"""Tree-count sweep: out-of-bag error vs held-out test error."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from .data import FEATURE_COLS, SEED, TARGET_COL

TREE_COUNTS = list(range(10, 301, 10))
# Ten forest seeds per tree count. The spread across seeds is how we
# measure stability: same data, same settings, different random trees.
FOREST_SEEDS = tuple(range(10))
TEST_SIZE = 0.30
PLATEAU_TOL = 0.01  # 1 percentage point


@dataclass
class Split:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray


def split(df: pd.DataFrame, seed: int = SEED) -> Split:
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[FEATURE_COLS].to_numpy(),
        df[TARGET_COL].to_numpy(),
        test_size=TEST_SIZE,
        stratify=df[TARGET_COL],
        random_state=seed,
    )
    return Split(X_tr, X_te, y_tr, y_te)


def make_forest(n_trees: int, seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_trees,
        max_features="sqrt",  # sklearn default; decorrelates trees
        bootstrap=True,  # required for OOB
        oob_score=True,
        n_jobs=-1,
        random_state=seed,
    )


def fit_one(s: Split, n_trees: int, seed: int) -> tuple[RandomForestClassifier, dict]:
    model = make_forest(n_trees, seed)
    with warnings.catch_warnings():
        # With very few trees a handful of rows are never out-of-bag;
        # sklearn warns and scores OOB on the rest. Expected at n=10.
        warnings.simplefilter("ignore", UserWarning)
        model.fit(s.X_train, s.y_train)
    oob_acc = float(model.oob_score_)
    test_acc = float(model.score(s.X_test, s.y_test))
    row = {
        "n_trees": n_trees,
        "seed": seed,
        "oob_accuracy": oob_acc,
        "test_accuracy": test_acc,
        "oob_error": 1 - oob_acc,
        "test_error": 1 - test_acc,
    }
    return model, row


def run_sweep(
    s: Split, tree_counts=TREE_COUNTS, seeds=FOREST_SEEDS
) -> pd.DataFrame:
    rows = [fit_one(s, n, seed)[1] for n in tree_counts for seed in seeds]
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby("n_trees")
    out = pd.DataFrame(
        {
            "oob_error": g["oob_error"].mean(),
            "oob_error_std": g["oob_error"].std(ddof=0),
            "test_error": g["test_error"].mean(),
            "test_error_std": g["test_error"].std(ddof=0),
        }
    ).reset_index()
    out["gap"] = out["test_error"] - out["oob_error"]
    return out


def plateau_point(summary: pd.DataFrame, tol: float = PLATEAU_TOL) -> int:
    """Smallest tree count after which mean OOB error never moves more than
    ``tol`` away from its value at the largest tree count."""
    final = summary["oob_error"].iloc[-1]
    within = (summary["oob_error"] - final).abs() <= tol
    # walk backwards: last index where the curve was still outside the band
    outside = np.where(~within.to_numpy())[0]
    idx = 0 if len(outside) == 0 else outside[-1] + 1
    idx = min(idx, len(summary) - 1)
    return int(summary["n_trees"].iloc[idx])
