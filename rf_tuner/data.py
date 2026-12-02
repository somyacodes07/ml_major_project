"""Seeded synthetic classification dataset, built with NumPy only.

600 samples, 12 features:
  * 4 informative features (inf_1..inf_4) that drive the label through a
    non-linear rule, including an interaction term a single split cannot capture;
  * 8 noise features (noise_1..noise_8) drawn independently of the label, with
    mixed distributions and scales so they look like real nuisance columns.

Labels are sampled from a logistic link instead of thresholded, so even a
perfect model has some irreducible error. That keeps the error curves
honest: they flatten at a floor instead of falling to zero.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 172
N_SAMPLES = 600
N_INFORMATIVE = 4
N_NOISE = 8

INFORMATIVE_COLS = [f"inf_{i}" for i in range(1, N_INFORMATIVE + 1)]
NOISE_COLS = [f"noise_{i}" for i in range(1, N_NOISE + 1)]
FEATURE_COLS = INFORMATIVE_COLS + NOISE_COLS
TARGET_COL = "label"


def generate_dataset(n_samples: int = N_SAMPLES, seed: int = SEED) -> pd.DataFrame:
    """Return a DataFrame with 12 feature columns and a binary ``label``."""
    rng = np.random.default_rng(seed)

    # Informative block: standard normals that enter the decision rule.
    x = rng.normal(size=(n_samples, N_INFORMATIVE))
    logit = (
        1.6 * x[:, 0]
        - 1.1 * x[:, 1]
        + 1.3 * x[:, 2] * x[:, 3]  # interaction: needs depth to model
        + 0.9 * np.sin(2.0 * x[:, 1])  # mild non-linearity
    )
    p = 1.0 / (1.0 + np.exp(-3.5 * logit))
    y = (rng.random(n_samples) < p).astype(int)

    # Noise block: unrelated to y. Mixed shapes and scales on purpose.
    noise = np.column_stack(
        [
            rng.normal(0, 1, n_samples),
            rng.normal(5, 3, n_samples),
            rng.uniform(-2, 2, n_samples),
            rng.uniform(0, 10, n_samples),
            rng.exponential(1.0, n_samples),
            rng.standard_t(df=3, size=n_samples),
            rng.normal(0, 0.5, n_samples),
            rng.integers(0, 5, n_samples).astype(float),
        ]
    )

    df = pd.DataFrame(np.hstack([x, noise]), columns=FEATURE_COLS)
    df[TARGET_COL] = y
    return df
