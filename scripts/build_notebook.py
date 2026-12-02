"""(Re)create notebooks/tree_count_study.ipynb from the cells below.

Usage:
  python scripts/build_notebook.py
  jupyter nbconvert --to notebook --execute --inplace notebooks/tree_count_study.ipynb
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Tree count study

**Case Study 172 · Random Forest tree count with out-of-bag error**

How many trees does a Random Forest need? This notebook trains forests with 10 to 300 trees on a small tabular problem and tracks two error estimates for each:

- **Out-of-bag (OOB) error**: each tree is scored on the training rows its bootstrap sample left out. It costs nothing extra and needs no held-out data.
- **Test error**: accuracy on a 30% split that no forest ever sees.

Every forest is refit with 10 different random seeds. The mean shows accuracy and the spread across seeds shows stability.

Every figure is also saved to `notebooks/figures/`: PNGs, plus interactive 3D plots as standalone HTML you can open in a browser.
""")

code("""
import sys, json
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import plotly.io as pio
import joblib
from sklearn.metrics import confusion_matrix

from rf_tuner.data import generate_dataset, FEATURE_COLS, INFORMATIVE_COLS, SEED
from rf_tuner.study import (split, fit_one, run_sweep, summarise, plateau_point, landscape,
                            TREE_COUNTS, FOREST_SEEDS, PLATEAU_TOL, LANDSCAPE_COLS)
from rf_tuner.style import apply_mpl_style, error_figure, OOB, TEST, MUTED, INK, RULE
from rf_tuner import plots3d

apply_mpl_style()
pio.renderers.default = "plotly_mimetype+notebook_connected"   # interactive in Jupyter / VS Code
pd.set_option("display.precision", 4)

FIG_DIR = ROOT / "notebooks" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ERR_CMAP = LinearSegmentedColormap.from_list("err", [OOB, "#A9C2B6", "#EFE6D6", TEST])
PROB_CMAP = LinearSegmentedColormap.from_list("prob", [TEST, "#F4F1E8", OOB])

def save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=160, bbox_inches="tight")

def save_html(fig, name):
    fig.write_html(FIG_DIR / f"{name}.html", include_plotlyjs="cdn", full_html=True)

def style_3d(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 1))
        axis._axinfo["grid"].update(color="#E6E4DD", linewidth=0.6)
        axis.label.set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
""")

# ------------------------------------------------------------------ data
md("""
## 1 · Dataset

The data is generated with NumPy from a fixed seed (`172`), so every run sees the same 600 rows.

| Block | Columns | How it is made | Why |
|---|---|---|---|
| Informative | `inf_1`–`inf_4` | standard normals | They drive the label through a linear term, an interaction (`inf_3 × inf_4`) and a sine term. A single split can't capture these, so the trees have to work together. |
| Noise | `noise_1`–`noise_8` | normal, uniform, exponential, t, integer | They have no relation to the label. Mixed scales make them look like real nuisance columns that the forest must learn to ignore. |

Labels are **sampled** from a logistic link, not thresholded, so the task has an error floor that no model can beat. Without that floor the curves would fall toward zero and the plateau would be hard to see.
""")

code("""
df = generate_dataset()
print(f"shape {df.shape}   positive rate {df.label.mean():.3f}")
df.head()
""")

md("""
### What the features look like

Left: the two strongest features separate the classes, but with overlap. Middle: `inf_3` and `inf_4` only matter together, so the classes form a checkerboard by quadrant. Right: two noise columns, with no structure at all.
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
pairs = [("inf_1", "inf_2"), ("inf_3", "inf_4"), ("noise_1", "noise_3")]
for ax, (a, b) in zip(axes, pairs):
    for lab, c in ((0, TEST), (1, OOB)):
        d = df[df.label == lab]
        ax.scatter(d[a], d[b], s=9, color=c, alpha=0.7, linewidths=0, label=f"label {lab}")
    ax.set_xlabel(a); ax.set_ylabel(b)
axes[0].legend(loc="upper left", fontsize=8, handletextpad=0.2)
fig.tight_layout(); save(fig, "01_feature_pairs"); plt.show()
""")

md("### The dataset in 3D (drag to rotate)")

code("""
fig3d = plots3d.dataset_3d(df, cols=("inf_1", "inf_2", "inf_3"))
save_html(fig3d, "02_dataset_3d")
fig3d.show()
""")

code("""
fig = plt.figure(figsize=(6.4, 5))
ax = fig.add_subplot(projection="3d")
for lab, c in ((0, TEST), (1, OOB)):
    d = df[df.label == lab]
    ax.scatter(d.inf_1, d.inf_2, d.inf_3, s=6, color=c, alpha=0.75, depthshade=False)
ax.set_xlabel("inf_1"); ax.set_ylabel("inf_2"); ax.set_zlabel("inf_3")
ax.view_init(elev=22, azim=-55); style_3d(ax)
save(fig, "02_dataset_3d"); plt.show()
""")

# ------------------------------------------------------------------ split
md("""
## 2 · Split

A stratified 70 / 30 split gives 420 training rows and 180 test rows. The test set exists only to check that OOB error is an honest estimate. In practice the OOB number is the one you would tune on.
""")

code("""
s = split(df)
print(f"train {len(s.y_train)}   test {len(s.y_test)}")
""")

md("""
## 3 · One forest, two scores

Each bootstrap sample leaves out about 37% of the training rows (the chance a row is never drawn in *n* draws is (1 − 1/n)ⁿ ≈ e⁻¹). Every row is then predicted only by the trees that never saw it. Averaging those predictions gives the OOB score.
""")

code("""
model, row = fit_one(s, n_trees=100, seed=SEED)
pd.Series(row).drop(["seed"]).to_frame("100 trees").T
""")

# ------------------------------------------------------------------ sweep
md("""
## 4 · The sweep

30 tree counts × 10 seeds = 300 forests. Every setting uses `max_features="sqrt"` (the scikit-learn default for classification), so the only thing that changes is the number of trees.
""")

code("""
runs = run_sweep(s)
summary = summarise(runs)
n_star = plateau_point(summary)
print(f"{len(runs)} forests fitted · plateau at {n_star} trees")
""")

md("### Table of error against tree count")

code("""
table = summary[["n_trees", "oob_error", "oob_error_std", "test_error", "test_error_std", "gap"]].copy()
for c in table.columns[1:]:
    table[c] = (table[c] * 100).round(2)
table.columns = ["trees", "OOB error %", "OOB ± %", "test error %", "test ± %", "test − OOB (pp)"]
table.style.hide(axis="index").format(precision=2)
""")

md("""
## 5 · Error curve

Lines are the mean across 10 seeds. The shaded bands are ±1 standard deviation.
""")

code("""
fig = error_figure(summary, n_star)
save(fig, "03_error_curve"); plt.show()
""")

md("""
### Every seed, not just the mean

Each thin line is one seed. With few trees the lines fan out. With many trees they bunch together.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), sharey=True)
for ax, col, color, title in ((axes[0], "oob_error", OOB, "Out-of-bag error"),
                              (axes[1], "test_error", TEST, "Test error")):
    for seed, d in runs.groupby("seed"):
        ax.plot(d.n_trees, d[col], color=color, alpha=0.25, lw=1)
    ax.plot(summary.n_trees, summary[col], color=INK, lw=1.8, label="mean")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("Number of trees"); ax.set_xlim(10, 300)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[0].legend(fontsize=8)
fig.tight_layout(); save(fig, "04_every_seed"); plt.show()
""")

md("The same 10 test-error curves as ribbons in 3D, one per seed, with the mean in front:")

code("""
rib = plots3d.seed_ribbons_3d(runs, "test_error")
save_html(rib, "05_seed_ribbons_3d")
rib.show()
""")

# ------------------------------------------------------------------ stability
md("""
## 6 · Stability

Stability here means how much the error changes when only the random seed changes. A forest averages its trees, and the variance of an average of B weakly correlated trees shrinks roughly like ρσ² + (1 − ρ)σ²/B. The second term goes away as B grows, so the spread across seeds narrows. The first term, from the correlation between trees, stays no matter how many trees you add.
""")

code("""
fig, ax = plt.subplots(figsize=(7.2, 2.8))
ax.plot(summary.n_trees, summary.oob_error_std * 100, color=OOB, lw=1.8, label="OOB error spread")
ax.plot(summary.n_trees, summary.test_error_std * 100, color=TEST, lw=1.8, label="Test error spread")
ax.set_xlabel("Number of trees"); ax.set_ylabel("Std across seeds (pp)")
ax.set_xlim(10, 300); ax.legend()
save(fig, "06_seed_spread"); plt.show()

first, last = summary.iloc[0], summary.iloc[-1]
print(f"test-error spread: {first.test_error_std*100:.2f} pp at 10 trees  ->  {last.test_error_std*100:.2f} pp at 300 trees")
""")

md("Here is the same idea as distributions. Each box holds the 10 test errors at one tree count.")

code("""
picks = [10, 20, 30, 50, 70, 100, 150, 200, 300]
data = [runs.loc[runs.n_trees == n, "test_error"] * 100 for n in picks]
fig, ax = plt.subplots(figsize=(7.2, 3))
bp = ax.boxplot(data, tick_labels=[str(n) for n in picks], widths=0.5, patch_artist=True,
                medianprops=dict(color=INK, lw=1.4), whiskerprops=dict(color=MUTED),
                capprops=dict(color=MUTED), flierprops=dict(marker="o", ms=3, mfc=MUTED, mec="none"))
for b in bp["boxes"]:
    b.set(facecolor="#F3E6D8", edgecolor=TEST)
ax.set_xlabel("Number of trees"); ax.set_ylabel("Test error (%)"); ax.grid(axis="x", visible=False)
save(fig, "07_test_error_boxes"); plt.show()
""")

# ------------------------------------------------------------------ plateau
md(f"""
## 7 · When do extra trees stop helping?

**Rule:** the plateau is the smallest tree count after which mean OOB error stays within **1 percentage point** of its value at 300 trees. 1 pp is about two rows of the 180-row test set, which is close to the noise in a single test score. Gains smaller than that are not real for this data.
""")

code("""
at = summary.set_index("n_trees")
print(f"plateau at {n_star} trees")
print(f"OOB error:  10 trees {at.oob_error[10]:.3f}  |  {n_star} trees {at.oob_error[n_star]:.3f}  |  300 trees {at.oob_error[300]:.3f}")
print(f"test error: 10 trees {at.test_error[10]:.3f}  |  {n_star} trees {at.test_error[n_star]:.3f}  |  300 trees {at.test_error[300]:.3f}")
print(f"going from {n_star} to 300 trees costs {300/n_star:.1f}x the compute for "
      f"{(at.oob_error[n_star]-at.oob_error[300])*100:.2f} pp of OOB error")
""")

md("""
### Gain from each extra 10 trees

Each bar shows how much mean OOB error dropped compared with 10 fewer trees. After the plateau the bars are just noise around zero, some positive and some negative.
""")

code("""
gain = -summary.oob_error.diff() * 100
fig, ax = plt.subplots(figsize=(7.2, 2.8))
ax.bar(summary.n_trees, gain, width=7, color=[OOB if n <= n_star else "#C9C7BE" for n in summary.n_trees])
ax.axhline(0, color=RULE, lw=1)
ax.axvline(n_star + 5, color=MUTED, lw=0.9, ls=(0, (3, 3)))
ax.set_xlabel("Number of trees"); ax.set_ylabel("OOB error drop (pp)"); ax.set_xlim(5, 305)
ax.grid(axis="x", visible=False)
save(fig, "08_marginal_gain"); plt.show()
""")

md("""
### What the extra trees cost

Fit time grows linearly with the number of trees, but error does not keep falling. Each point is one tree count, using the median fit time over 10 seeds.
""")

code("""
fig, ax = plt.subplots(figsize=(7.2, 3))
sc = ax.scatter(summary.fit_seconds * 1000, summary.oob_error * 100, c=summary.n_trees,
                cmap=LinearSegmentedColormap.from_list("t", ["#C9DDD3", OOB]), s=28, zorder=3)
ax.plot(summary.fit_seconds * 1000, summary.oob_error * 100, color=RULE, lw=1, zorder=2)
p = summary.set_index("n_trees").loc[n_star]
ax.annotate(f"{n_star} trees", (p.fit_seconds * 1000, p.oob_error * 100), xytext=(8, 8),
            textcoords="offset points", fontsize=9, color=MUTED)
ax.set_xlabel("Fit time (ms, median)"); ax.set_ylabel("OOB error (%)")
fig.colorbar(sc, ax=ax, label="trees", pad=0.01)
save(fig, "09_error_vs_time"); plt.show()
""")

# ------------------------------------------------------------------ OOB
md("""
## 8 · Is OOB error trustworthy?

- **With few trees, OOB is pessimistic.** At 10 trees each row is scored by only about 3–4 trees that left it out, so its OOB vote is a weak mini-forest. The test set is scored by all 10 trees, which is why OOB error sits *above* test error at the far left of the curve.
- **Once the forest is large, the two agree.** From the plateau onward, the gap between OOB and test error is about 1 pp or less, which is within seed-to-seed noise. At that point OOB is a free stand-in for a validation set.
""")

code("""
fig, ax1 = plt.subplots(figsize=(7.2, 3))
ax1.plot(summary.n_trees, summary.mean_oob_votes, color=OOB, lw=1.8, label="measured")
ax1.plot(summary.n_trees, summary.n_trees * np.exp(-1), color=OOB, lw=1, ls=(0, (3, 3)), label="theory: n / e")
ax1.set_xlabel("Number of trees"); ax1.set_ylabel("OOB voters per row", color=OOB)
ax1.set_xlim(10, 300); ax1.legend(loc="upper left", fontsize=8)
ax2 = ax1.twinx()
ax2.bar(summary.n_trees[:6], summary.share_never_oob[:6] * 100, width=6, color=TEST, alpha=0.6)
ax2.set_ylabel("rows with no OOB vote (%)", color=TEST); ax2.grid(False)
ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(RULE)
save(fig, "10_oob_voters"); plt.show()
print(f"at 10 trees: {summary.mean_oob_votes.iloc[0]:.1f} voters per row, "
      f"{summary.share_never_oob.iloc[0]:.1%} of rows never out-of-bag")
""")

md("Each dot below is one forest. Points under the diagonal have OOB error above test error, which is the pessimistic case. They are almost all small forests.")

code("""
fig, ax = plt.subplots(figsize=(5.2, 4.6))
sc = ax.scatter(runs.oob_error * 100, runs.test_error * 100, c=runs.n_trees, s=14, alpha=0.8,
                cmap=LinearSegmentedColormap.from_list("t", [TEST, "#E9E4D4", OOB]))
lim = [12, 27]
ax.plot(lim, lim, color=MUTED, lw=0.9, ls=(0, (3, 3)))
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel("OOB error (%)"); ax.set_ylabel("Test error (%)")
fig.colorbar(sc, ax=ax, label="trees", shrink=0.8, pad=0.02)
save(fig, "11_oob_vs_test"); plt.show()
""")

code("""
summary.loc[summary.n_trees.isin([10, 20, 30, n_star, 150, 300]), ["n_trees", "oob_error", "test_error", "gap"]]
""")

# ------------------------------------------------------------------ landscape
md("""
## 9 · Watching the forest smooth out

To make the effect visible, train a forest on just `inf_1` and `inf_2` (with `min_samples_leaf=5`, so single trees can't memorise points) and draw its predicted probability over that plane.
A single tree gives a blocky, overconfident surface. As trees are added, the votes average out into a smooth slope.
""")

code("""
fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
Xtr = s.X_train[:, LANDSCAPE_COLS]
for ax, n in zip(axes, [1, 5, 20, 100]):
    gx, gy, p = landscape(s, n)
    ax.pcolormesh(gx, gy, p, cmap=PROB_CMAP, vmin=0, vmax=1, shading="auto")
    ax.contour(gx, gy, p, levels=[0.5], colors=INK, linewidths=1)
    ax.scatter(Xtr[:, 0], Xtr[:, 1], c=np.where(s.y_train == 1, OOB, TEST), s=5, linewidths=0.3, edgecolors="white")
    ax.set_title(f"{n} tree{'s' if n > 1 else ''}", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("inf_1"); ax.grid(False)
axes[0].set_ylabel("inf_2")
fig.tight_layout(); save(fig, "12_boundary_by_trees"); plt.show()
""")

md("The same surfaces in 3D. Height is P(label = 1):")

code("""
fig = plt.figure(figsize=(11, 4.2))
for i, n in enumerate([1, 100], start=1):
    gx, gy, p = landscape(s, n)
    xx, yy = np.meshgrid(gx, gy)
    ax = fig.add_subplot(1, 2, i, projection="3d")
    ax.plot_surface(xx, yy, p, cmap=PROB_CMAP, vmin=0, vmax=1, linewidth=0, antialiased=True, rcount=70, ccount=70)
    ax.set_title(f"{n} tree{'s' if n > 1 else ''}", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("inf_1"); ax.set_ylabel("inf_2"); ax.set_zlabel("P(1)")
    ax.set_zlim(0, 1); ax.view_init(elev=28, azim=-130); style_3d(ax)
fig.tight_layout(); save(fig, "13_probability_landscape_3d"); plt.show()
""")

code("""
gx, gy, p = landscape(s, 100)
land = plots3d.probability_landscape(gx, gy, p, s.X_train[:, LANDSCAPE_COLS], s.y_train)
save_html(land, "13_probability_landscape_3d")
land.show()
""")

# ------------------------------------------------------------------ grids
md("""
## 10 · Tree count does not act alone

The plateau depends on the other settings. Two grids were fitted by `scripts/run_study.py` (3 seeds per cell):

- **tree count × `max_features`** (features tried at each split)
- **tree count × `max_depth`**

Both are drawn as 3D error surfaces, where lower and greener is better.
""")

code("""
grid = pd.read_csv(ROOT / "results/hyperparam_grid.csv")
for param in ("max_features", "max_depth"):
    surf = plots3d.error_surface(grid, param)
    save_html(surf, f"14_surface_{param}")
    surf.show()
""")

code("""
fig = plt.figure(figsize=(12, 4.6))
for i, param in enumerate(("max_features", "max_depth"), start=1):
    piv = grid[grid.param == param].pivot(index="value", columns="n_trees", values="oob_error")
    xx, yy = np.meshgrid(np.arange(piv.shape[1]), np.arange(piv.shape[0]))
    ax = fig.add_subplot(1, 2, i, projection="3d")
    ax.plot_surface(xx, yy, piv.to_numpy() * 100, cmap=ERR_CMAP, linewidth=0.3, edgecolor="white", antialiased=True)
    ax.set_xticks(range(piv.shape[1])[::2], [str(c) for c in piv.columns[::2]])
    ax.set_yticks(range(piv.shape[0])[::2], [str(v) for v in piv.index[::2]])
    ax.set_xlabel("trees"); ax.set_ylabel(param); ax.set_zlabel("OOB error %")
    ax.view_init(elev=28, azim=38); style_3d(ax)
fig.tight_layout(); save(fig, "14_error_surfaces_3d"); plt.show()
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, param in zip(axes, ("max_features", "max_depth")):
    piv = grid[grid.param == param].pivot(index="value", columns="n_trees", values="oob_error") * 100
    im = ax.imshow(piv, cmap=ERR_CMAP, aspect="auto", origin="lower")
    ax.set_xticks(range(piv.shape[1]), piv.columns); ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.set_xlabel("trees"); ax.set_ylabel(param); ax.grid(False)
    for (r, c), v in np.ndenumerate(piv.to_numpy()):
        ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7, color=INK)
fig.colorbar(im, ax=axes, label="OOB error %", shrink=0.9, pad=0.01)
save(fig, "15_grid_heatmaps"); plt.show()
""")

code("""
mf = grid[grid.param == "max_features"].pivot(index="value", columns="n_trees", values="oob_error")
md_ = grid[grid.param == "max_depth"].pivot(index="value", columns="n_trees", values="oob_error")
print(f"max_features=1  : {mf.loc[1,10]:.3f} at 10 trees -> {mf.loc[1,300]:.3f} at 300 (still falling)")
print(f"max_features=12 : {mf.loc[12,10]:.3f} at 10 trees -> {mf.loc[12,300]:.3f} at 300 (bagging only, trees too alike)")
print(f"max_depth=1     : {md_.loc[1,10]:.3f} at 10 trees -> {md_.loc[1,300]:.3f} at 300 (stumps: levels off high, bias that more trees can't fix)")
""")

md("""
What the surfaces show:

- **`max_features = 1`** makes every tree weak and very different from the others. The surface keeps sloping down all the way to 300 trees, so the plateau moves far to the right.
- **`max_features = 12`** (plain bagging) has the opposite problem. The trees are too similar, so averaging helps less, and the error floor sits higher than at 3–5 features.
- **Shallow trees (`max_depth` 1–2)** level off early, by about 75 trees, at a *high* error (about 19% for stumps against about 15% for deep trees). They are biased, and averaging more biased trees gives a biased average. More trees only reduce variance.

## 11 · Sanity check: does the forest find the signal?

If the forest is working, the four informative columns should rank above the eight noise columns.
""")

code("""
bundle = joblib.load(ROOT / "models/random_forest.joblib")
rf = bundle["model"]
imp = pd.Series(rf.feature_importances_, index=bundle["feature_names"]).sort_values()
colors = [OOB if c in INFORMATIVE_COLS else "#C9C7BE" for c in imp.index]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ax.barh(imp.index, imp.values, color=colors)
ax.set_xlabel("Mean decrease in impurity"); ax.grid(axis="y", visible=False)
save(fig, "16_feature_importance"); plt.show()
print(f"saved forest: {bundle['n_trees']} trees · OOB acc {bundle['oob_accuracy']:.3f} · test acc {bundle['test_accuracy']:.3f}")
""")

md("""
`inf_3` and `inf_4` rank only a little above the noise. They act through an interaction, so neither one alone gives a strong split. That's a limitation of impurity-based importance, not a sign that the columns don't matter.

### Where the saved forest goes wrong
""")

code("""
cm = confusion_matrix(s.y_test, rf.predict(s.X_test))
fig, ax = plt.subplots(figsize=(3.6, 3.2))
ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("c", ["#FFFFFF", OOB]))
for (r, c), v in np.ndenumerate(cm):
    ax.text(c, r, v, ha="center", va="center", fontsize=12, color="white" if v > cm.max() / 2 else INK)
ax.set_xticks([0, 1], ["pred 0", "pred 1"]); ax.set_yticks([0, 1], ["true 0", "true 1"]); ax.grid(False)
save(fig, "17_confusion_matrix"); plt.show()
""")

md("""
The errors are balanced across the two classes. The model isn't biased toward one label; the mistakes come from the label noise built into the data.

## 12 · Saved model

`models/random_forest.joblib` holds the forest trained at the plateau tree count with seed 172, together with its feature names and scores. It was written by `scripts/run_study.py`, which reruns this whole study from scratch.

## Justification of choices

| Choice | Reason |
|---|---|
| OOB scoring | Uses data the forest already has, with no extra split and no extra fitting, and matches test error once the forest is large enough. |
| 10 → 300 trees, step 10 | Covers the steep early drop and the long flat tail. Step 10 is fine enough to place the plateau. |
| 10 seeds per setting | One forest per setting mixes up the effect of tree count with seed luck. The spread across seeds is what "stability" means here. |
| `max_features="sqrt"` held fixed | Changing one thing at a time keeps the tree-count effect clean. The grids in section 10 show what happens when it changes. |
| 1 pp plateau tolerance | About the size of a two-row change in a 180-row test set. Smaller differences are noise. |
| Stratified 70 / 30 split | Keeps the classes balanced in both halves and leaves a test set big enough to check OOB against. |
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks/tree_count_study.ipynb"
nbf.write(nb, out)
print("wrote", out.relative_to(ROOT))
