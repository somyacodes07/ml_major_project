"""Tree-count sweep: out-of-bag error vs held-out test error."""

from __future__ import annotations

import time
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


def make_forest(n_trees: int, seed: int, **params) -> RandomForestClassifier:
    params = {"max_features": "sqrt", **params}  # sqrt: sklearn default; decorrelates trees
    return RandomForestClassifier(
        n_estimators=n_trees,
        bootstrap=True,  # required for OOB
        oob_score=True,
        n_jobs=-1,
        random_state=seed,
        **params,
    )


def oob_votes(model: RandomForestClassifier, n_rows: int) -> np.ndarray:
    """How many trees left each training row out of their bootstrap sample."""
    inbag = np.zeros(n_rows, dtype=int)
    for idx in model.estimators_samples_:
        inbag[np.unique(idx)] += 1
    return len(model.estimators_) - inbag


def fit_one(
    s: Split, n_trees: int, seed: int, **params
) -> tuple[RandomForestClassifier, dict]:
    model = make_forest(n_trees, seed, **params)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        # With very few trees a handful of rows are never out-of-bag;
        # sklearn warns and scores OOB on the rest. Expected at n=10.
        warnings.simplefilter("ignore", UserWarning)
        model.fit(s.X_train, s.y_train)
    fit_seconds = time.perf_counter() - t0
    votes = oob_votes(model, len(s.y_train))
    oob_acc = float(model.oob_score_)
    test_acc = float(model.score(s.X_test, s.y_test))
    row = {
        "n_trees": n_trees,
        "seed": seed,
        "oob_accuracy": oob_acc,
        "test_accuracy": test_acc,
        "oob_error": 1 - oob_acc,
        "test_error": 1 - test_acc,
        "fit_seconds": fit_seconds,
        "mean_oob_votes": float(votes.mean()),
        "share_never_oob": float((votes == 0).mean()),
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
            "fit_seconds": g["fit_seconds"].median(),
            "mean_oob_votes": g["mean_oob_votes"].mean(),
            "share_never_oob": g["share_never_oob"].mean(),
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


# ------------------------------------------------------------ 3D grids

GRID_TREES = [10, 20, 30, 50, 75, 100, 150, 200, 300]
GRID_SEEDS = (0, 1, 2)
GRID_PARAMS = {
    "max_features": list(range(1, 13)),
    "max_depth": [1, 2, 3, 4, 5, 6, 8, 10, 14, 20],
}


def run_grid(s: Split, param: str, values=None, tree_counts=GRID_TREES,
             seeds=GRID_SEEDS) -> pd.DataFrame:
    """Mean OOB / test error over a (tree count x hyperparameter) grid."""
    values = GRID_PARAMS[param] if values is None else values
    rows = []
    for v in values:
        for n in tree_counts:
            for seed in seeds:
                _, r = fit_one(s, n, seed, **{param: v})
                rows.append({"param": param, "value": v, **r})
    df = pd.DataFrame(rows)
    return (
        df.groupby(["param", "value", "n_trees"])[["oob_error", "test_error"]]
        .mean()
        .reset_index()
    )


# ------------------------------------------------------- 2D landscape

LANDSCAPE_COLS = (0, 1)  # inf_1, inf_2: the two strongest features


def landscape_grid(s: Split, steps: int = 70):
    X = s.X_train[:, LANDSCAPE_COLS]
    lo, hi = X.min(axis=0) - 0.2, X.max(axis=0) + 0.2
    gx = np.linspace(lo[0], hi[0], steps)
    gy = np.linspace(lo[1], hi[1], steps)
    return gx, gy


def landscape(s: Split, n_trees: int, seed: int = 0, steps: int = 70):
    """P(label = 1) from a forest that sees only inf_1 and inf_2, on a grid.

    Only two inputs so the probability can be drawn as a surface; the
    point is how the surface changes shape as trees are added."""
    X = s.X_train[:, LANDSCAPE_COLS]
    # min_samples_leaf=5 stops single trees memorising each point, so the
    # averaging effect is visible instead of buried under overfit spikes.
    model = make_forest(n_trees, seed, max_features=None, min_samples_leaf=5)
    model.set_params(oob_score=False)
    model.fit(X, s.y_train)
    gx, gy = landscape_grid(s, steps)
    xx, yy = np.meshgrid(gx, gy)
    p = model.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
    return gx, gy, p
