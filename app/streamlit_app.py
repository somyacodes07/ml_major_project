"""Tree count tuner: pick a tree count, see out-of-bag and test error side by side.

Run:  streamlit run app/streamlit_app.py
Light and dark mode follow the viewer's system; switch in the menu -> Settings.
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
from rf_tuner.style import PALETTES  # noqa: E402

st.set_page_config(page_title="Tree count tuner", layout="centered")

# Light/dark is chosen by the viewer (menu -> Settings, default: their OS).
# Streamlit does not rerun the script when it changes, so nothing here asks
# which theme is active:
#  * custom HTML uses CSS light-dark(), keyed to the color-scheme Streamlit
#    sets on .stApp, so it flips instantly;
#  * charts leave text, grid and background to Streamlit's chart theme and
#    use series colours that read on both backgrounds.
L, D = PALETTES["light"], PALETTES["dark"]
P = PALETTES["chart"]


def ld(key: str) -> str:
    return f"light-dark({L[key]}, {D[key]})"

st.markdown(
    f"""
    <style>
      .stApp {{
        --ink: {ld('ink')}; --muted: {ld('muted')}; --rule: {ld('rule')};
        --surface: {ld('surface')}; --surface2: {ld('surface2')};
        --oob: {ld('oob')}; --test: {ld('test')};
      }}
      .block-container {{ padding-top: 3.25rem; padding-bottom: 3rem; max-width: 960px; }}

      /* type */
      h1, h2, h3 {{ letter-spacing: -0.015em; }}
      h1 {{ line-height: 1.05; margin: 0.15rem 0 0.6rem; padding: 0; }}
      h3 {{ margin: 2.25rem 0 0.15rem; padding: 0; }}
      p, li {{ font-feature-settings: "ss01", "cv11"; }}
      .eyebrow {{ font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase;
                  color: var(--muted); font-weight: 500; margin: 0; }}
      .lede {{ font-size: 1.05rem; line-height: 1.6; color: var(--muted); max-width: 62ch; margin: 0; }}
      .lede b {{ color: var(--ink); font-weight: 500; }}
      .sub {{ color: var(--muted); font-size: 0.9rem; line-height: 1.55; margin: 0 0 0.9rem; max-width: 68ch; }}
      .num {{ font-variant-numeric: tabular-nums; }}

      /* header meta strip */
      .meta {{ display: flex; flex-wrap: wrap; gap: 0 1.75rem; margin: 1.4rem 0 1.6rem;
               padding: 0.75rem 0; border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); }}
      .meta div {{ font-size: 0.8rem; color: var(--muted); }}
      .meta b {{ display: block; font-size: 0.98rem; color: var(--ink); font-weight: 500;
                 font-variant-numeric: tabular-nums; }}

      /* score cards */
      .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; margin: 0.9rem 0 0.4rem; }}
      @media (max-width: 720px) {{ .cards, .insights {{ grid-template-columns: repeat(2, 1fr) !important; }} }}
      .card {{ background: var(--surface); border: 1px solid var(--rule); border-radius: 6px;
               padding: 0.9rem 1rem 0.85rem; }}
      .card-label {{ font-size: 0.78rem; color: var(--muted); display: flex; align-items: center; gap: 0.45rem; }}
      .card-label span {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}
      .card-value {{ font-size: 1.9rem; font-weight: 450; margin-top: 0.3rem; line-height: 1.1;
                     font-variant-numeric: tabular-nums; letter-spacing: -0.02em; color: var(--ink); }}
      .card-sub {{ font-size: 0.76rem; color: var(--muted); margin-top: 0.3rem; font-variant-numeric: tabular-nums; }}

      /* insight cards under the main chart */
      .insights {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.75rem; margin-top: 0.75rem; }}
      .insight {{ border-top: 2px solid var(--oob); padding: 0.75rem 0.1rem 0; }}
      .insight.warn {{ border-top-color: var(--test); }}
      .insight .k {{ font-size: 0.7rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted); }}
      .insight .h {{ font-family: Newsreader, Georgia, serif; font-size: 1.2rem; line-height: 1.25;
                     color: var(--ink); margin: 0.2rem 0 0.35rem; }}
      .insight p {{ font-size: 0.86rem; line-height: 1.55; color: var(--muted); margin: 0; }}
      .insight p b {{ color: var(--ink); font-weight: 500; }}

      .note {{ border-left: 2px solid var(--oob); padding: 0.15rem 0 0.15rem 0.9rem; color: var(--ink);
               margin: 0.8rem 0 1.4rem; line-height: 1.6; font-size: 0.92rem; max-width: 72ch; }}
      .note b {{ font-weight: 600; }}

      /* tabs */
      .stTabs {{ margin-top: 1.75rem; }}
      .stTabs [data-baseweb="tab-list"] {{ gap: 1.75rem; border-bottom: 1px solid var(--rule); }}
      .stTabs [data-baseweb="tab"] {{ padding: 0 0 0.55rem; font-size: 0.9rem; }}
      .stTabs [data-baseweb="tab-highlight"] {{ height: 2px; }}
      [data-testid="stCaptionContainer"] {{ color: var(--muted); }}
      [data-testid="stHeaderActionElements"] {{ display: none; }}  /* hover link icons on headings */

      .foot {{ margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--rule);
               display: flex; justify-content: space-between; gap: 2rem; flex-wrap: wrap;
               font-size: 0.8rem; color: var(--muted); line-height: 1.6; }}
      .foot code {{ font-size: 0.78rem; }}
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
pp = lambda v: f"{v * 100:.1f}\u00a0pp"  # noqa: E731  (nbsp keeps number and unit together)
PLOTLY_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["toImage", "lasso2d", "select2d"]}
# WebGL scenes draw into a quarter of the canvas on some WebKit high-DPI setups
# when the GL pixel ratio is 2; 1 keeps buffer and viewport the same size.
# scrollZoom without gl3d: the mouse wheel scrolls the page, drag still rotates.
PLOTLY_3D_CFG = {**PLOTLY_CFG, "plotGlPixelRatio": 1, "scrollZoom": "cartesian"}


def fig2d(fig: go.Figure, height: int = 300, x_title="Number of trees", y_title="",
          mark: int | None = None) -> go.Figure:
    """House style for flat Plotly charts, with an optional marker at the slider value."""
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=plots3d.font(P), hovermode="x unified",
        legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=11)),
    )
    ax = dict(gridcolor=plots3d.GRID_ANY, linecolor=plots3d.LINE_ANY, zeroline=False,
              tickfont=dict(size=10), title_font=dict(size=11))
    fig.update_xaxes(title=x_title, **ax)
    fig.update_yaxes(title=y_title, **ax)
    if mark is not None:
        fig.add_vline(x=mark, line=dict(color=P["mark"], width=1, dash="dot"))
    return fig


def heading(title: str, sub: str | None = None) -> None:
    st.markdown(f"### {title}")
    if sub:
        st.markdown(f"<p class='sub'>{sub}</p>", unsafe_allow_html=True)


def note(html: str) -> None:
    st.markdown(f"<div class='note'>{html}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- header

st.markdown("<p class='eyebrow'>Case Study 172 · Random Forest · Ensembles</p>", unsafe_allow_html=True)
st.title("Tree count tuner")
st.markdown(
    "<p class='lede'>Move the slider to change how many trees the forest grows. "
    "<b>Out-of-bag error</b> scores each tree on the training rows it never saw. "
    "<b>Test error</b> scores the whole forest on a held-out split. "
    "If the two agree, you don't need the held-out split.</p>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='meta'>"
    f"<div><b>{len(s.y_train) + len(s.y_test)}</b>rows</div>"
    "<div><b>12</b>features (4 informative)</div>"
    f"<div><b>{len(s.y_train)} / {len(s.y_test)}</b>train / test</div>"
    f"<div><b>{len(FOREST_SEEDS)} × {len(TREE_COUNTS)}</b>seeds × tree counts</div>"
    f"<div><b>{plateau} trees</b>plateau</div>"
    "</div>",
    unsafe_allow_html=True,
)

n = st.slider(
    "Number of trees",
    min_value=TREE_COUNTS[0],
    max_value=TREE_COUNTS[-1],
    step=TREE_COUNTS[1] - TREE_COUNTS[0],
    value=plateau,
    help=f"Starts at the {plateau}-tree plateau. Steps of 10, as in the sweep.",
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
    + card("OOB score", f"{row['oob_accuracy']:.3f}", f"one forest · seed {SEED}", "var(--oob)")
    + card("Test score", f"{row['test_accuracy']:.3f}", f"one forest · seed {SEED}", "var(--test)")
    + card("Mean OOB error", pct(mean.oob_error), f"±\u00a0{pp(mean.oob_error_std)} across {len(FOREST_SEEDS)} seeds", "var(--oob)")
    + card("Mean test error", pct(mean.test_error), f"±\u00a0{pp(mean.test_error_std)} across {len(FOREST_SEEDS)} seeds", "var(--test)")
    + "</div>",
    unsafe_allow_html=True,
)

tab_curve, tab_stab, tab_3d, tab_cost, tab_table = st.tabs(
    ["Error curve", "Stability", "3D views", "Cost and OOB", "Table"]
)

# ================================================================ curve
with tab_curve:
    heading("Error against tree count",
            f"Mean of {len(FOREST_SEEDS)} forests at each tree count, as a percentage.")
    chart = pd.DataFrame(
        {
            "Out-of-bag error": summary.oob_error.to_numpy() * 100,
            "Test error": summary.test_error.to_numpy() * 100,
        },
        index=pd.Index(summary.n_trees, name="Number of trees"),
    )
    st.line_chart(chart, color=[P["oob"], P["test"]], y_label="Error (%)", height=340)

    spread = mean.test_error_std
    if spread > 1.5 * last.test_error_std:
        verdict, warn_s = "Still unstable", True
    elif n < plateau:
        verdict, warn_s = "Settling", True
    else:
        verdict, warn_s = "Stable", False
    stab = (f"With {n} trees, test error moves by <b>±\u00a0{pp(spread)}</b> when only the seed changes. "
            f"That spread is ±\u00a0{pp(first.test_error_std)} at 10 trees and ±\u00a0{pp(last.test_error_std)} at 300.")

    if n < plateau:
        gain = mean.oob_error - at.loc[plateau].oob_error
        plat_h, warn_p = "More trees still help", True
        plat = (f"Going to {plateau} trees lowers mean OOB error by <b>{pp(gain)}</b>. "
                f"After {plateau}, error stays within {PLATEAU_TOL * 100:.0f} pp of its 300-tree value.")
    else:
        gain = max(mean.oob_error - last.oob_error, 0)
        plat_h, warn_p = "Extra trees stopped helping", False
        plat = (f"Going from {n} to 300 trees costs <b>{300 / n:.1f}×</b> the compute for "
                f"{pp(gain)} less OOB error. The curve flattens at {plateau} trees.")

    gap = mean.test_error - mean.oob_error
    if n <= 30:
        oob_h, warn_o = "OOB is pessimistic here", True
        oob = (f"OOB error is {'above' if gap < 0 else 'below'} test error by <b>{pp(abs(gap))}</b>. "
               f"Each row is scored by only the ~37% of trees that left it out.")
    else:
        oob_h, warn_o = "OOB matches test", False
        oob = (f"The two differ by <b>{pp(abs(gap))}</b>, which is within seed noise, so OOB works "
               f"as a free validation set.")

    def insight(kicker, head, body, warn):
        return (f"<div class='insight{' warn' if warn else ''}'><div class='k'>{kicker}</div>"
                f"<div class='h'>{head}</div><p>{body}</p></div>")

    st.markdown(
        "<div class='insights'>"
        + insight("Stability", verdict, stab, warn_s)
        + insight("Tree count", plat_h, plat, warn_p)
        + insight("OOB vs test", oob_h, oob, warn_o)
        + "</div>",
        unsafe_allow_html=True,
    )

# ================================================================ stability
with tab_stab:
    heading("Every seed", "Each thin line is one seed. They fan out with few trees and bunch together with many.")
    metric = st.radio("Metric", ["Test error", "Out-of-bag error"], horizontal=True,
                      label_visibility="collapsed")
    col, color = ("test_error", P["test"]) if metric == "Test error" else ("oob_error", P["oob"])
    fig = go.Figure()
    for seed, d in runs.groupby("seed"):
        fig.add_trace(go.Scatter(x=d.n_trees, y=d[col] * 100, mode="lines",
                                 line=dict(color=color, width=1), opacity=0.3,
                                 name=f"seed {seed}", showlegend=False,
                                 hovertemplate="%{y:.1f}%"))
    fig.add_trace(go.Scatter(x=summary.n_trees, y=summary[col] * 100, mode="lines",
                             line=dict(color=color, width=2.6), name="mean",
                             hovertemplate="%{y:.1f}%"))
    st.plotly_chart(fig2d(fig, 300, y_title="Error (%)", mark=n), config=PLOTLY_CFG)

    heading("Spread across seeds", "Standard deviation of error over the 10 seeds, in percentage points.")
    spread_df = pd.DataFrame(
        {
            "OOB error spread": summary.oob_error_std.to_numpy() * 100,
            "Test error spread": summary.test_error_std.to_numpy() * 100,
        },
        index=pd.Index(summary.n_trees, name="Number of trees"),
    )
    st.line_chart(spread_df, color=[P["oob"], P["test"]], y_label="Std (pp)", height=220)

    heading(f"Ten test errors at {n} trees", "Compared with the two ends of the sweep. Each dot is one seed.")
    picks = sorted({10, n, 300})
    fig = go.Figure()
    for k in picks:
        d = runs[runs.n_trees == k]
        fig.add_trace(go.Box(y=d.test_error * 100, name=f"{k} trees", boxpoints="all",
                             jitter=0.4, pointpos=0, marker=dict(color=P["test"], size=6),
                             line=dict(color=P["test"] if k == n else P["mark"], width=1.2),
                             fillcolor=P["test_soft"] if k == n else "rgba(0,0,0,0)"))
    fig = fig2d(fig, 280, x_title="", y_title="Test error (%)")
    fig.update_layout(showlegend=False, hovermode="closest")
    st.plotly_chart(fig, config=PLOTLY_CFG)

    heading("Seed ribbons in 3D", "Drag to rotate. One ribbon per seed, with the mean in front.")
    st.plotly_chart(plots3d.seed_ribbons_3d(runs, col, height=460, pal=P), config=PLOTLY_3D_CFG)

# ================================================================ 3D
with tab_3d:
    heading(
        f"Probability landscape at {n} trees",
        "Height is P(label = 1) from a forest that sees only inf_1 and inf_2 (min_samples_leaf = 5). "
        "With 10 trees the surface is blocky steps. With 300, the votes average into a smooth slope.",
    )
    gx, gy, p = live_landscape(n)
    st.plotly_chart(
        plots3d.probability_landscape(gx, gy, p, s.X_train[:, LANDSCAPE_COLS], s.y_train,
                                      height=480, pal=P),
        config=PLOTLY_3D_CFG,
    )

    heading("Error surface over two settings",
            "Mean over 3 seeds per cell. Lower and greener is better. Drag to rotate.")
    c1, c2 = st.columns(2)
    param = c1.selectbox("Second axis", ["max_features", "max_depth"])
    which = c2.selectbox("Error", ["Out-of-bag", "Test"])
    grid = load_grid()
    st.plotly_chart(
        plots3d.error_surface(grid, param, "oob_error" if which == "Out-of-bag" else "test_error",
                              height=500, pal=P),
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

    heading("The data in 3D",
            "The three strongest features, coloured by label. The classes overlap, which is where "
            "the ~15% error floor comes from.")
    st.plotly_chart(plots3d.dataset_3d(load_df(), height=440, pal=P), config=PLOTLY_3D_CFG)

# ================================================================ cost
with tab_cost:
    heading("Gain from each extra 10 trees",
            f"Drop in mean OOB error compared with 10 fewer trees. Bars before the {plateau}-tree "
            "plateau are green. After it, the gains are noise around zero.")
    gain_pp = -summary.oob_error.diff() * 100
    fig = go.Figure(go.Bar(
        x=summary.n_trees, y=gain_pp,
        marker_color=[P["oob"] if k <= plateau else P["neutral_bar"] for k in summary.n_trees],
        hovertemplate="%{x} trees: %{y:.2f} pp<extra></extra>",
    ))
    fig = fig2d(fig, 260, y_title="OOB error drop (pp)", mark=n)
    fig.update_layout(hovermode="closest", bargap=0.35)
    st.plotly_chart(fig, config=PLOTLY_CFG)

    heading("Error against fit time",
            f"Fit time grows linearly with trees. At {n} trees a fit takes "
            f"{mean.fit_seconds * 1000:.0f} ms on the machine that ran the study.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=summary.fit_seconds * 1000, y=summary.oob_error * 100, mode="lines+markers",
        line=dict(color=plots3d.LINE_ANY, width=1),
        marker=dict(size=[12 if k == n else 7 for k in summary.n_trees],
                    color=[P["test"] if k == n else P["oob"] for k in summary.n_trees]),
        customdata=summary.n_trees,
        hovertemplate="%{customdata} trees<br>%{x:.0f} ms<br>OOB error %{y:.1f}%<extra></extra>",
    ))
    fig = fig2d(fig, 280, x_title="Fit time (ms, median of 10 seeds)", y_title="OOB error (%)")
    fig.update_layout(hovermode="closest", showlegend=False)
    st.plotly_chart(fig, config=PLOTLY_CFG)

    heading("Out-of-bag voters per row",
            "How many trees left each training row out of their bootstrap sample. Theory says n / e.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=summary.n_trees, y=summary.mean_oob_votes, mode="lines",
                             line=dict(color=P["oob"], width=2), name="measured",
                             hovertemplate="%{y:.1f}"))
    fig.add_trace(go.Scatter(x=summary.n_trees, y=summary.n_trees / np.e, mode="lines",
                             line=dict(color=P["mark"], width=1, dash="dot"), name="theory: n / e",
                             hovertemplate="%{y:.1f}"))
    st.plotly_chart(fig2d(fig, 260, y_title="OOB voters per row", mark=n), config=PLOTLY_CFG)
    note(f"At {n} trees each training row gets about <b>{mean.mean_oob_votes:.0f} OOB votes</b>, and "
         f"{mean.share_never_oob:.1%} of rows get none. At 10 trees that is only "
         f"{first.mean_oob_votes:.1f} votes, which is why OOB error starts out pessimistic.")

# ================================================================ table
with tab_table:
    heading("Error against tree count", f"The row for {n} trees is highlighted.")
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
        lambda r: [f"background-color: {P['oob_soft']}" if r["Trees"] == n else "" for _ in r], axis=1
    )
    st.dataframe(styled, hide_index=True, width="stretch", height=420)
    st.download_button("Download CSV", table.round(4).to_csv(index=False),
                       "tree_count_table.csv", "text/csv")

st.markdown(
    "<div class='foot'>"
    f"<div>Data seed {SEED} · stratified 70/30 split · max_features = sqrt<br>"
    f"Saved forest: <code>models/random_forest.joblib</code> ({plateau} trees)</div>"
    "<div style='text-align:right'>Light and dark mode follow your system.<br>"
    "Change it in the menu, top right → Settings.</div>"
    "</div>",
    unsafe_allow_html=True,
)
