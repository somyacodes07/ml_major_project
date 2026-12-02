# Random Forest tree count tuner

Case Study 172 · Module VIII, Dimensionality Reduction & Ensembles · CO5

How does the number of trees in a Random Forest affect accuracy and stability? This project trains forests with 10 to 300 trees on a seeded synthetic dataset and records out-of-bag (OOB) error and held-out test error for each. A Streamlit app lets a learner move a slider and see both side by side.

![OOB and test error against number of trees](report/figures/error_curve.png)

## Results

| | 10 trees | 70 trees (plateau) | 300 trees |
|---|---|---|---|
| Mean OOB error | 23.6% | 15.5% | 15.0% |
| Mean test error | 19.3% | 16.1% | 15.7% |
| Test-error spread across seeds | ±1.9 pp | ±0.6 pp | ±0.6 pp |

- **Extra trees stop helping at about 70.** Going from 70 to 300 trees costs 4.3× the compute and lowers mean OOB error by only 0.55 pp.
- **The seed-to-seed spread keeps shrinking** after the mean has flattened. More trees buy stability even when they no longer buy accuracy.
- **OOB error is pessimistic with few trees**: at 10 trees each row is voted on by only 3–4 trees. From the plateau onward, OOB and test error agree within about 1 pp.
- **The saved forest** (70 trees, seed 172) scores 0.850 OOB accuracy and 0.850 test accuracy.

## What else the graphs show

Tree count does not act alone. The notebook and app also fit two grids, tree count × `max_features` and tree count × `max_depth`, and draw them as 3D error surfaces:

- With `max_features = 1` the error is still falling at 300 trees. Weak, very different trees need many more votes.
- Stumps (`max_depth = 1`) level off early at about 19% error. More trees remove variance, not bias.
- A forest trained on just `inf_1` and `inf_2` shows its predicted probability as a 3D landscape. It starts as blocky steps with one tree and turns into a smooth slope as trees are added.

<p>
  <img src="notebooks/figures/14_error_surfaces_3d.png" alt="3D error surfaces over tree count and max_features / max_depth" width="100%">
</p>

## Deliverables

| Deliverable | Path |
|---|---|
| Jupyter notebook: tree count study (18 figures) | [`notebooks/tree_count_study.ipynb`](notebooks/tree_count_study.ipynb) |
| Every figure as PNG, plus interactive 3D as HTML | [`notebooks/figures/`](notebooks/figures) |
| Streamlit app: tree count tuner | [`app/streamlit_app.py`](app/streamlit_app.py) |
| Model file: saved forest | [`models/random_forest.joblib`](models/random_forest.joblib) |
| Dataset: generation script with seed | [`scripts/generate_dataset.py`](scripts/generate_dataset.py) → [`data/forest_dataset.csv`](data/forest_dataset.csv) |
| Short report | [`report/report.pdf`](report/report.pdf) (source: [`report/report.html`](report/report.html)) |
| Table of error against tree count | [`results/tree_count_summary.csv`](results/tree_count_summary.csv) |
| Hyperparameter grids behind the 3D surfaces | [`results/hyperparam_grid.csv`](results/hyperparam_grid.csv) |

## The app

The header shows a slider and live scores. Below it are five tabs:

| Tab | What it shows |
|---|---|
| Error curve | `st.line_chart` of OOB vs test error, with stability, plateau and OOB-accuracy notes |
| Stability | every seed's curve, spread across seeds, a box plot of the 10 test errors, 3D seed ribbons |
| 3D views | a live probability landscape for the chosen tree count, 3D error surfaces over `max_features` / `max_depth`, the dataset in 3D |
| Cost and OOB | gain per extra 10 trees, error against fit time, OOB voters per row against the n/e theory |
| Table | the full error table, with a CSV download |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/generate_dataset.py      # writes data/forest_dataset.csv
python scripts/run_study.py             # sweep, grids, table, saved model, figure (~2–3 min)
streamlit run app/streamlit_app.py      # the tuner, at http://localhost:8501
```

To re-execute the notebook or rebuild the PDF, also install `requirements-dev.txt`:

```bash
python scripts/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/tree_count_study.ipynb
python -m weasyprint report/report.html report/report.pdf
```

## Design and justification

**Dataset.** 600 rows and 12 features, generated with NumPy from seed `172`. The four informative features drive the label through a linear term, an interaction (`inf_3 × inf_4`) and a sine term, so a single tree split can't capture the rule. The eight noise features use mixed distributions and scales and have no relation to the label. Labels are *sampled* from a logistic link, not thresholded. That gives the task an irreducible error floor (about 15%), so the curves flatten at a real value instead of falling toward zero.

**OOB scoring.** Each bootstrap sample leaves out about 37% of the training rows, and every tree is scored on the rows it never saw. This gives a validation estimate with no extra split and no extra fitting. The held-out test set exists only to show that the OOB estimate is honest.

**Tree counts 10 → 300 in steps of 10.** This range covers both the steep early drop and the long flat tail. Step 10 is fine enough to locate the plateau.

**10 seeds per tree count.** A single forest per setting would mix up the effect of the tree count with the luck of one seed. The spread across seeds is the measure of *stability*.

**Only the tree count varies.** `max_features="sqrt"`, full-depth trees and the split all stay fixed, so any change in error comes from the number of trees.

**Plateau rule.** The plateau is the smallest tree count after which mean OOB error stays within 1 pp of its 300-tree value. 1 pp is about two rows of the 180-row test set, so a smaller difference is within noise for this data.

**Stratified 70 / 30 split.** This keeps the classes balanced in both halves and leaves 180 test rows, enough to check OOB against.

## Layout

```
rf_tuner/            data generation, sweep and grids, plotting style, Plotly 3D figures
scripts/             generate_dataset.py, run_study.py, build_notebook.py
notebooks/           executed study notebook
app/                 Streamlit app
data/ results/ models/ report/
```
