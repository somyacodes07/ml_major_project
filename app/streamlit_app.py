"""Tree count tuner: pick a tree count, see out-of-bag and test error side by side.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_tuner import plots3d  # noqa: E402
from rf_tuner.data import SEED, generate_dataset  # noqa: E402
from rf_tuner.study import (  # noqa: E402
    FOREST_SEEDS,
    LANDSCAPE_COLS,
    PLATEAU_TOL,
    TREE_COUNTS,
    fit_one,
    landscape,
    plateau_point,
    run_grid,
    run_sweep,
    split,
    summarise,
)
from rf_tuner.style import INK, MUTED, OOB, RULE, TEST  # noqa: E402

st.set_page_config(page_title="Tree count tuner", layout="centered")

st.markdown(
    """
    <style>
      .block-container { padding-top: 3rem; padding-bottom: 4rem; max-width: 900px; }
      h1 { font-weight: 600; letter-spacing: -0.01em; margin-bottom: 0; }
      h3 { font-weight: 600; margin-top: 1.6rem; }
      .cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; margin: 0.4rem 0 0.6rem; }
      @media (max-width: 640px) { .cards { grid-template-columns: repeat(2, 1fr); } }
      .card { background: #FFFFFF; border: 1px solid #DEDCD4; border-radius: 6px; padding: 0.85rem 1rem; }
      .card-label { font-size: 0.8rem; color: #6B6F68; display: flex; align-items: center; gap: 0.45rem; }
      .card-label span { width: 8px; height: 8px; border-radius: 2px; display: inline-block; }
      .card-value { font-size: 1.65rem; font-weight: 500; margin-top: 0.25rem;
                    font-variant-numeric: tabular-nums; color: #1F2421; }
      .card-sub { font-size: 0.78rem; color: #6B6F68; margin-top: 0.1rem; }
      .note { border-left: 2px solid #2F5D50; padding: 0.2rem 0 0.2rem 0.9rem;
              color: #1F2421; margin: 0.6rem 0 0.2rem; line-height: 1.55; }
      .note b { font-weight: 600; }
      .muted { color: #6B6F68; font-size: 0.88rem; }
      .stTabs [data-baseweb="tab-list"] { gap: 1.4rem; border-bottom: 1px solid #DEDCD4; }
      .stTabs [data-baseweb="tab"] { padding-left: 0; padding-right: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- data

@st.cache_data(show_spinner=False)
def load_df():
    return generate_dataset()


@st.cache_data(show_spinner=False)
def load_split():
    return split(load_df())


@st.cache_data(show_spinner="Running the sweep (first load only)…")
def load_runs() -> pd.DataFrame:
    path = ROOT / "results/tree_count_runs.csv"
    if path.exists():
        return pd.read_csv(path)
    return run_sweep(load_split())


@st.cache_data(show_spinner="Fitting the hyperparameter grids (first load only)…")
def load_grid() -> pd.DataFrame:
    path = ROOT / "results/hyperparam_grid.csv"
    if path.exists():
        return pd.read_csv(path)
    s = load_split()
    return pd.concat([run_grid(s, "max_features"), run_grid(s, "max_depth")])


@st.cache_data(show_spinner=False)
def live_fit(n_trees: int, seed: int) -> dict:
    _, row = fit_one(load_split(), n_trees, seed)
    return row


@st.cache_data(show_spinner=False)
def live_landscape(n_trees: int):
    return landscape(load_split(), n_trees)


s = load_split()
runs = load_runs()
summary = summarise(runs)
plateau = plateau_point(summary)
at = summary.set_index("n_trees")
pct = lambda v: f"{v * 100:.1f}%"  # noqa: E731
pp = lambda v: f"{v * 100:.1f} pp"  # noqa: E731
PLOTLY_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["toImage", "lasso2d", "select2d"]}
# WebGL scenes draw into a quarter of the canvas on some WebKit high-DPI setups
# when the GL pixel ratio is 2; 1 keeps buffer and viewport the same size.
PLOTLY_3D_CFG = {**PLOTLY_CFG, "plotGlPixelRatio": 1, "scrollZoom": "cartesian"}  # no wheel-zoom in 3D: page scroll stays page scroll


def fig2d(fig: go.Figure, height: int = 300, x_title="Number of trees", y_title="",
          mark: int | None = None) -> go.Figure:
    """House style for flat Plotly charts, with an optional marker at the slider value."""
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        font=plots3d.FONT, hovermode="x unified",
        legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=11, color=MUTED)),
    )
    ax = dict(gridcolor="#EEEDE8", linecolor=RULE, zeroline=False,
              tickfont=dict(size=10, color=MUTED), title_font=dict(size=11, color=MUTED))
    fig.update_xaxes(title=x_title, **ax)
    fig.update_yaxes(title=y_title, **ax)
    if mark is not None:
        fig.add_vline(x=mark, line=dict(color=INK, width=1, dash="dot"))
    return fig


def note(html: str) -> None:
    st.markdown(f"<div class='note'>{html}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- header

st.title("Tree count tuner")
st.markdown(
    f"<p class='muted'>Case Study 172 · Random Forest on {len(s.y_train) + len(s.y_test)} rows, "
    f"12 features (4 informative, 8 noise). Out-of-bag error is computed from the training rows "
    f"each tree never saw. Test error is computed on a held-out {len(s.y_test)}-row split.</p>",
    unsafe_allow_html=True,
)

n = st.slider(
    "Number of trees",
    min_value=TREE_COUNTS[0],
    max_value=TREE_COUNTS[-1],
    step=TREE_COUNTS[1] - TREE_COUNTS[0],
    value=plateau,
)

row = live_fit(n, SEED)
mean = at.loc[n]
first, last = summary.iloc[0], summary.iloc[-1]


def card(label: str, value: str, sub: str, color: str) -> str:
    return (
        f"<div class='card'><div class='card-label'><span style='background:{color}'></span>{label}</div>"
        f"<div class='card-value'>{value}</div><div class='card-sub'>{sub}</div></div>"
    )


st.markdown(
    "<div class='cards'>"
    + card("OOB score", f"{row['oob_accuracy']:.3f}", f"seed {SEED}", OOB)
    + card("Test score", f"{row['test_accuracy']:.3f}", f"seed {SEED}", TEST)
    + card("Mean OOB error", pct(mean.oob_error), f"± {pp(mean.oob_error_std)} across seeds", OOB)
    + card("Mean test error", pct(mean.test_error), f"± {pp(mean.test_error_std)} across seeds", TEST)
    + "</div>",
    unsafe_allow_html=True,
)
st.caption(
    f"Scores come from one forest fitted live with seed {SEED}. "
    f"The means and ± spreads come from {len(FOREST_SEEDS)} forests per tree count."
)

tab_curve, tab_stab, tab_3d, tab_cost, tab_table = st.tabs(
    ["Error curve", "Stability", "3D views", "Cost and OOB", "Table"]
)

# ================================================================ curve
with tab_curve:
    chart = pd.DataFrame(
        {
            "Out-of-bag error": summary.oob_error.to_numpy() * 100,
            "Test error": summary.test_error.to_numpy() * 100,
        },
        index=pd.Index(summary.n_trees, name="Number of trees"),
    )
    st.line_chart(chart, color=[OOB, TEST], y_label="Error (%)", height=320)

    spread = mean.test_error_std
    if spread > 1.5 * last.test_error_std:
        verdict = "still unstable"
    elif n < plateau:
        verdict = "settling"
    else:
        verdict = "stable"
    note(
        f"<b>Stability: {verdict}.</b> With {n} trees, the test error moves by ± {pp(spread)} when "
        f"only the random seed changes. That spread is ± {pp(first.test_error_std)} at 10 trees and "
        f"± {pp(last.test_error_std)} at 300. Averaging more trees cancels seed-to-seed noise, so "
        f"the bands narrow even after the mean stops improving."
    )

    if n < plateau:
        gain = mean.oob_error - at.loc[plateau].oob_error
        msg = (f"<b>More trees still help.</b> Going from {n} to {plateau} trees lowers mean OOB "
               f"error by {pp(gain)}.")
    else:
        gain = mean.oob_error - last.oob_error
        msg = (f"<b>Extra trees have stopped helping.</b> Going from {n} to 300 trees costs "
               f"{300 / n:.1f}× the compute and lowers mean OOB error by {pp(max(gain, 0))}.")
    note(
        f"{msg} The curve flattens at <b>{plateau} trees</b>: after that point, mean OOB error stays "
        f"within {PLATEAU_TOL * 100:.0f} pp of its value at 300 trees."
    )

    gap = mean.test_error - mean.oob_error
    if n <= 30:
        note(f"OOB error is <b>{'above' if gap < 0 else 'below'}</b> test error here by {pp(abs(gap))}. "
             f"With few trees, each training row is scored by only the ~37% of trees that left it "
             f"out, so the OOB estimate is pessimistic.")
    else:
        note(f"OOB and test error differ by {pp(abs(gap))}, which is within seed noise. Once the "
             f"forest is large, OOB works as a free validation set.")

# ================================================================ stability
with tab_stab:
    st.markdown("### Every seed")
    metric = st.radio("Metric", ["Test error", "Out-of-bag error"], horizontal=True,
                      label_visibility="collapsed")
    col, color = ("test_error", TEST) if metric == "Test error" else ("oob_error", OOB)
    fig = go.Figure()
    for seed, d in runs.groupby("seed"):
        fig.add_trace(go.Scatter(x=d.n_trees, y=d[col] * 100, mode="lines",
                                 line=dict(color=color, width=1), opacity=0.35,
                                 name=f"seed {seed}", showlegend=False,
                                 hovertemplate="%{y:.1f}%"))
    fig.add_trace(go.Scatter(x=summary.n_trees, y=summary[col] * 100, mode="lines",
                             line=dict(color=INK, width=2.2), name="mean",
                             hovertemplate="%{y:.1f}%"))
    st.plotly_chart(fig2d(fig, 300, y_title="Error (%)", mark=n), config=PLOTLY_CFG)
    st.caption("Each thin line is one seed. They fan out with few trees and bunch together with many.")

    st.markdown("### Spread across seeds")
    spread_df = pd.DataFrame(
        {
            "OOB error spread": summary.oob_error_std.to_numpy() * 100,
            "Test error spread": summary.test_error_std.to_numpy() * 100,
        },
        index=pd.Index(summary.n_trees, name="Number of trees"),
    )
    st.line_chart(spread_df, color=[OOB, TEST], y_label="Std across seeds (pp)", height=220)

    st.markdown(f"### 10 test errors at {n} trees vs at 10 and 300")
    picks = sorted({10, n, 300})
    fig = go.Figure()
    for k in picks:
        d = runs[runs.n_trees == k]
        fig.add_trace(go.Box(y=d.test_error * 100, name=f"{k} trees", boxpoints="all",
                             jitter=0.4, pointpos=0, marker=dict(color=TEST, size=6),
                             line=dict(color=INK if k == n else MUTED, width=1.2),
                             fillcolor="#F3E6D8" if k == n else "#FFFFFF"))
    fig = fig2d(fig, 280, x_title="", y_title="Test error (%)")
    fig.update_layout(showlegend=False, hovermode="closest")
    st.plotly_chart(fig, config=PLOTLY_CFG)

    st.markdown("### Seed ribbons in 3D")
    st.plotly_chart(plots3d.seed_ribbons_3d(runs, col, height=460), config=PLOTLY_3D_CFG)
    st.caption("Drag to rotate. One ribbon per seed, with the mean in black at the front.")

# ================================================================ 3D
with tab_3d:
    st.markdown(f"### Probability landscape at {n} trees")
    gx, gy, p = live_landscape(n)
    st.plotly_chart(
        plots3d.probability_landscape(gx, gy, p, s.X_train[:, LANDSCAPE_COLS], s.y_train, height=480),
        config=PLOTLY_3D_CFG,
    )
    st.caption(
        "Height is P(label = 1) from a forest that sees only inf_1 and inf_2 (min_samples_leaf = 5). "
        "Move the slider: with 10 trees the surface is a set of blocky steps, and with 300 the votes "
        "average into a smooth slope. Dots on the floor are training rows."
    )

    st.markdown("### Error surface over two settings")
    c1, c2 = st.columns(2)
    param = c1.selectbox("Second axis", ["max_features", "max_depth"])
    which = c2.selectbox("Error", ["Out-of-bag", "Test"])
    grid = load_grid()
    st.plotly_chart(
        plots3d.error_surface(grid, param, "oob_error" if which == "Out-of-bag" else "test_error",
                              height=500),
        config=PLOTLY_3D_CFG,
    )
    if param == "max_features":
        note("<b>Tree count does not act alone.</b> With max_features = 1 every tree is weak and "
             "different, so the error is still falling at 300 trees. With all 12 features (plain "
             "bagging) the trees are too alike and the floor sits higher. The lowest errors sit "
             "around 3–5 features, close to the default √12 ≈ 3.")
    else:
        note("<b>More trees cannot fix bias.</b> Stumps (max_depth = 1) level off early at about 19% "
             "error, against about 15% for deep trees. Averaging biased trees gives a biased "
             "average. Extra trees only remove variance.")
    st.caption("Mean over 3 seeds per cell. Drag to rotate.")

    st.markdown("### The data in 3D")
    st.plotly_chart(plots3d.dataset_3d(load_df(), height=440), config=PLOTLY_3D_CFG)
    st.caption("The three strongest features, coloured by label. The classes overlap, which is "
               "where the ~15% error floor comes from.")

# ================================================================ cost
with tab_cost:
    st.markdown("### Gain from each extra 10 trees")
    gain_pp = -summary.oob_error.diff() * 100
    fig = go.Figure(go.Bar(
        x=summary.n_trees, y=gain_pp,
        marker_color=[OOB if k <= plateau else "#C9C7BE" for k in summary.n_trees],
        hovertemplate="%{x} trees: %{y:.2f} pp<extra></extra>",
    ))
    fig = fig2d(fig, 260, y_title="OOB error drop (pp)", mark=n)
    fig.update_layout(hovermode="closest", bargap=0.35)
    st.plotly_chart(fig, config=PLOTLY_CFG)
    st.caption(f"Green bars are before the {plateau}-tree plateau. After it, the gains are noise around zero.")

    st.markdown("### Error against fit time")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=summary.fit_seconds * 1000, y=summary.oob_error * 100, mode="lines+markers",
        line=dict(color=RULE, width=1),
        marker=dict(size=[12 if k == n else 7 for k in summary.n_trees],
                    color=[INK if k == n else OOB for k in summary.n_trees]),
        customdata=summary.n_trees,
        hovertemplate="%{customdata} trees<br>%{x:.0f} ms<br>OOB error %{y:.1f}%<extra></extra>",
    ))
    fig = fig2d(fig, 280, x_title="Fit time (ms, median of 10 seeds)", y_title="OOB error (%)")
    fig.update_layout(hovermode="closest", showlegend=False)
    st.plotly_chart(fig, config=PLOTLY_CFG)
    st.caption(f"Fit time grows linearly with trees. At {n} trees the fit takes "
               f"{mean.fit_seconds * 1000:.0f} ms on this machine.")

    st.markdown("### How many trees vote on each row out-of-bag")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=summary.n_trees, y=summary.mean_oob_votes, mode="lines",
                             line=dict(color=OOB, width=2), name="measured",
                             hovertemplate="%{y:.1f}"))
    fig.add_trace(go.Scatter(x=summary.n_trees, y=summary.n_trees / np.e, mode="lines",
                             line=dict(color=OOB, width=1, dash="dot"), name="theory: n / e",
                             hovertemplate="%{y:.1f}"))
    st.plotly_chart(fig2d(fig, 260, y_title="OOB voters per row", mark=n), config=PLOTLY_CFG)
    note(f"At {n} trees each training row gets about <b>{mean.mean_oob_votes:.0f} OOB votes</b>, and "
         f"{mean.share_never_oob:.1%} of rows get none. At 10 trees that is only "
         f"{first.mean_oob_votes:.1f} votes, which is why OOB error starts out pessimistic.")

# ================================================================ table
with tab_table:
    table = pd.DataFrame(
        {
            "Trees": summary.n_trees,
            "OOB error %": summary.oob_error * 100,
            "OOB ± pp": summary.oob_error_std * 100,
            "Test error %": summary.test_error * 100,
            "Test ± pp": summary.test_error_std * 100,
            "Test − OOB pp": summary.gap * 100,
            "Fit ms": summary.fit_seconds * 1000,
        }
    )
    styled = table.style.format(precision=2).format({"Fit ms": "{:.0f}"}).apply(
        lambda r: ["background-color: #E6EDE9" if r["Trees"] == n else "" for _ in r], axis=1
    )
    st.dataframe(styled, hide_index=True, width="stretch", height=420)
    st.download_button("Download CSV", table.round(4).to_csv(index=False),
                       "tree_count_table.csv", "text/csv")

st.markdown(
    f"<p class='muted' style='margin-top:2rem'>Data seed {SEED} · stratified 70/30 split · "
    f"max_features = sqrt · {len(FOREST_SEEDS)} seeds × {len(TREE_COUNTS)} tree counts. "
    f"Saved forest: <code>models/random_forest.joblib</code> ({plateau} trees).</p>",
    unsafe_allow_html=True,
)
