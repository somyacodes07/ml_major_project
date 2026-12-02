"""Run the full tree-count study and write every artefact the project ships.

Outputs
  results/tree_count_runs.csv     one row per (tree count, forest seed)
  results/tree_count_summary.csv  mean and std across seeds, per tree count
  results/study_summary.json      plateau point and final-model scores
  results/hyperparam_grid.csv     mean error over tree count x max_features / max_depth
  models/random_forest.joblib     forest trained at the recommended tree count
  report/figures/error_curve.png  figure used in the report
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_tuner.data import FEATURE_COLS, SEED, generate_dataset  # noqa: E402
from rf_tuner.study import (  # noqa: E402
    FOREST_SEEDS,
    PLATEAU_TOL,
    TREE_COUNTS,
    fit_one,
    plateau_point,
    run_grid,
    run_sweep,
    split,
    summarise,
)
from rf_tuner.style import apply_mpl_style, error_figure  # noqa: E402


def main() -> None:
    df = generate_dataset()
    s = split(df)

    runs = run_sweep(s)
    summary = summarise(runs)
    n_star = plateau_point(summary)

    (ROOT / "results").mkdir(exist_ok=True)
    runs.round(6).to_csv(ROOT / "results/tree_count_runs.csv", index=False)
    summary.round(6).to_csv(ROOT / "results/tree_count_summary.csv", index=False)

    grid = pd.concat([run_grid(s, "max_features"), run_grid(s, "max_depth")])
    grid.round(6).to_csv(ROOT / "results/hyperparam_grid.csv", index=False)

    # Final model: recommended tree count, project seed.
    model, scores = fit_one(s, n_star, SEED)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "n_trees": n_star,
            "feature_names": FEATURE_COLS,
            "oob_accuracy": scores["oob_accuracy"],
            "test_accuracy": scores["test_accuracy"],
            "data_seed": SEED,
        },
        ROOT / "models/random_forest.joblib",
        compress=3,
    )

    importances = dict(
        sorted(
            zip(FEATURE_COLS, model.feature_importances_.round(4).tolist()),
            key=lambda kv: -kv[1],
        )
    )
    first, last = summary.iloc[0], summary.iloc[-1]
    at_star = summary.loc[summary.n_trees == n_star].iloc[0]
    meta = {
        "tree_counts": [TREE_COUNTS[0], TREE_COUNTS[-1], TREE_COUNTS[1] - TREE_COUNTS[0]],
        "forest_seeds": list(FOREST_SEEDS),
        "train_rows": int(len(s.y_train)),
        "test_rows": int(len(s.y_test)),
        "plateau_tolerance": PLATEAU_TOL,
        "plateau_n_trees": n_star,
        "oob_error_at_10": round(float(first.oob_error), 4),
        "oob_error_at_plateau": round(float(at_star.oob_error), 4),
        "oob_error_at_300": round(float(last.oob_error), 4),
        "test_error_at_10": round(float(first.test_error), 4),
        "test_error_at_plateau": round(float(at_star.test_error), 4),
        "test_error_at_300": round(float(last.test_error), 4),
        "oob_std_at_10": round(float(first.oob_error_std), 4),
        "oob_std_at_300": round(float(last.oob_error_std), 4),
        "test_std_at_10": round(float(first.test_error_std), 4),
        "test_std_at_300": round(float(last.test_error_std), 4),
        "saved_model": {"n_trees": n_star, **{k: round(v, 4) for k, v in scores.items()
                                              if k.endswith(("accuracy", "error"))}},
        "feature_importance": importances,
    }
    (ROOT / "results/study_summary.json").write_text(json.dumps(meta, indent=2) + "\n")

    apply_mpl_style()
    fig = error_figure(summary, n_star)
    (ROOT / "report/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "report/figures/error_curve.png", dpi=200)
    plt.close(fig)

    print(summary.round(4).to_string(index=False))
    print(f"\nplateau at {n_star} trees (tol {PLATEAU_TOL:.0%})")
    print(f"saved forest: OOB acc {scores['oob_accuracy']:.3f}  test acc {scores['test_accuracy']:.3f}")


if __name__ == "__main__":
    main()
