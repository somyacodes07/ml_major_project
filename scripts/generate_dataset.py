"""Write the seeded synthetic dataset to data/forest_dataset.csv.

Usage:  python scripts/generate_dataset.py [--seed 172] [--n 600]
Re-running with the same seed reproduces the file byte for byte.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_tuner.data import N_SAMPLES, SEED, TARGET_COL, generate_dataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n", type=int, default=N_SAMPLES)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "forest_dataset.csv")
    args = ap.parse_args()

    df = generate_dataset(n_samples=args.n, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, float_format="%.6f")

    balance = df[TARGET_COL].mean()
    print(f"wrote {args.out.relative_to(ROOT)}  rows={len(df)}  cols={df.shape[1] - 1}  "
          f"seed={args.seed}  positive_rate={balance:.3f}")


if __name__ == "__main__":
    main()
