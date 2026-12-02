"""Tree count tuner: pick a tree count, see out-of-bag and test error side by side.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_tuner.data import SEED, generate_dataset  # noqa: E402
from rf_tuner.study import (  # noqa: E402
    FOREST_SEEDS,
    PLATEAU_TOL,
    TREE_COUNTS,
    fit_one,
    plateau_point,
    run_sweep,
    split,
    summarise,
)
from rf_tuner.style import OOB, TEST  # noqa: E402

st.set_page_config(page_title="Tree count tuner", layout="centered")

st.markdown(
    """
    <style>
      .block-container { padding-top: 3rem; padding-bottom: 4rem; max-width: 860px; }
      h1 { font-weight: 600; letter-spacing: -0.01em; margin-bottom: 0; }
      h3 { font-weight: 600; margin-top: 2.2rem; }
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
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- data

@st.cache_data(show_spinner=False)
def load_split():
    return split(generate_dataset())


@st.cache_data(show_spinner="Running the sweep (first load only)…")
def load_summary() -> pd.DataFrame:
    path = ROOT / "results/tree_count_summary.csv"
    if path.exists():
        return pd.read_csv(path)
    return summarise(run_sweep(load_split()))


@st.cache_data(show_spinner=False)
def live_fit(n_trees: int, seed: int) -> dict:
    _, row = fit_one(load_split(), n_trees, seed)
    return row


s = load_split()
summary = load_summary()
plateau = plateau_point(summary)
at = summary.set_index("n_trees")
pct = lambda v: f"{v * 100:.1f}%"  # noqa: E731
pp = lambda v: f"{v * 100:.1f} pp"  # noqa: E731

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

# ---------------------------------------------------------------- scores

row = live_fit(n, SEED)
mean = at.loc[n]

st.markdown("### Scores at this setting")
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

# ---------------------------------------------------------------- curve

st.markdown("### Error against tree count")
chart = pd.DataFrame(
    {
        "Out-of-bag error": summary.oob_error.to_numpy() * 100,
        "Test error": summary.test_error.to_numpy() * 100,
    },
    index=pd.Index(summary.n_trees, name="Number of trees"),
)
st.line_chart(chart, color=[OOB, TEST], y_label="Error (%)", height=320)

# stability note
first, last = summary.iloc[0], summary.iloc[-1]
spread = mean.test_error_std
if spread > 1.5 * last.test_error_std:
    verdict = "still unstable"
elif n < plateau:
    verdict = "settling"
else:
    verdict = "stable"
st.markdown(
    f"<div class='note'><b>Stability: {verdict}.</b> With {n} trees, the test error moves by "
    f"± {pp(spread)} when only the random seed changes. That spread is ± {pp(first.test_error_std)} "
    f"at 10 trees and ± {pp(last.test_error_std)} at 300. Averaging more trees cancels "
    f"seed-to-seed noise, so the bands narrow even after the mean stops improving.</div>",
    unsafe_allow_html=True,
)

# plateau note
if n < plateau:
    gain = mean.oob_error - at.loc[plateau].oob_error
    msg = (
        f"<b>More trees still help.</b> Going from {n} to {plateau} trees lowers mean OOB error "
        f"by {pp(gain)}."
    )
else:
    gain = mean.oob_error - last.oob_error
    msg = (
        f"<b>Extra trees have stopped helping.</b> Going from {n} to 300 trees costs "
        f"{300 / n:.1f}× the compute and lowers mean OOB error by {pp(max(gain, 0))}."
    )
st.markdown(
    f"<div class='note'>{msg} The curve flattens at <b>{plateau} trees</b>: after that point, mean "
    f"OOB error stays within {PLATEAU_TOL * 100:.0f} pp of its value at 300 trees.</div>",
    unsafe_allow_html=True,
)

# OOB vs test note
gap = mean.test_error - mean.oob_error
if n <= 30:
    oob_msg = (
        f"OOB error is <b>{'above' if gap < 0 else 'below'}</b> test error here by {pp(abs(gap))}. "
        f"With few trees, each training row is scored by only the ~37% of trees that left it out, "
        f"so the OOB estimate is pessimistic."
    )
else:
    oob_msg = (
        f"OOB and test error differ by {pp(abs(gap))}, which is within seed noise. Once the "
        f"forest is large, OOB works as a free validation set."
    )
st.markdown(f"<div class='note'>{oob_msg}</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- spread

st.markdown("### Spread across seeds")
spread_df = pd.DataFrame(
    {
        "OOB error spread": summary.oob_error_std.to_numpy() * 100,
        "Test error spread": summary.test_error_std.to_numpy() * 100,
    },
    index=pd.Index(summary.n_trees, name="Number of trees"),
)
st.line_chart(spread_df, color=[OOB, TEST], y_label="Std across seeds (pp)", height=220)

# ---------------------------------------------------------------- table

st.markdown("### Table")
table = pd.DataFrame(
    {
        "Trees": summary.n_trees,
        "OOB error %": summary.oob_error * 100,
        "OOB ± pp": summary.oob_error_std * 100,
        "Test error %": summary.test_error * 100,
        "Test ± pp": summary.test_error_std * 100,
        "Test − OOB pp": summary.gap * 100,
    }
)
styled = table.style.format(precision=2).apply(
    lambda r: ["background-color: #E6EDE9" if r["Trees"] == n else "" for _ in r], axis=1
)
st.dataframe(styled, hide_index=True, width="stretch", height=380)

st.markdown(
    f"<p class='muted' style='margin-top:2rem'>Data seed {SEED} · stratified 70/30 split · "
    f"max_features = sqrt · {len(FOREST_SEEDS)} seeds × {len(TREE_COUNTS)} tree counts. "
    f"Saved forest: <code>models/random_forest.joblib</code> ({plateau} trees).</p>",
    unsafe_allow_html=True,
)
