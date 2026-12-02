"""Interactive Plotly figures (3D and otherwise) shared by the notebook and the app.

Every builder takes ``pal``, one of ``style.PALETTES``, so the same figure can
be drawn for a light or a dark page. The notebook uses the light default.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .style import PALETTES

LIGHT = PALETTES["light"]
FONT_FAMILY = "Geist, 'Helvetica Neue', Helvetica, Arial, sans-serif"
FONT = dict(family=FONT_FAMILY, size=12, color=LIGHT["ink"])  # kept for callers


# Fallbacks for palettes that leave text/grid colours to the host (the app's
# "chart" palette): translucent greys read on light and dark pages alike.
GRID_ANY = "rgba(128,128,128,0.22)"
LINE_ANY = "rgba(128,128,128,0.38)"


def _txt(color, **kw) -> dict:
    """Font dict; omits colour when None so the host theme supplies it."""
    return {**kw, **({"color": color} if color else {})}


def font(pal: dict = LIGHT) -> dict:
    return _txt(pal["ink"], family=FONT_FAMILY, size=12)


def error_scale(pal: dict = LIGHT) -> list:
    """Low error = green, high error = orange."""
    return [[0.0, pal["oob"]], [0.45, pal["oob_mid"]], [0.7, pal["mid"]], [1.0, pal["test"]]]


def prob_scale(pal: dict = LIGHT) -> list:
    """P(label=1): 0 -> orange, 0.5 -> neutral, 1 -> green."""
    return [[0.0, pal["test"]], [0.5, pal["mid"]], [1.0, pal["oob"]]]


def _axis(title: str, pal: dict, **kw) -> dict:
    return dict(
        title=dict(text=title, font=_txt(pal["muted"], size=11)),
        backgroundcolor=pal["surface"] or "rgba(0,0,0,0)",
        showbackground=True,
        gridcolor=pal["grid"] or GRID_ANY,
        zerolinecolor=pal["rule"] or LINE_ANY,
        linecolor=pal["rule"] or LINE_ANY,
        showspikes=False,
        tickfont=_txt(pal["muted"], size=10),
        **kw,
    )


def _layout(fig: go.Figure, height: int, pal: dict, camera=None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=font(pal),
        showlegend=False,
    )
    if pal["surface"]:
        fig.update_layout(hoverlabel=dict(bgcolor=pal["surface"], bordercolor=pal["rule"],
                                          font=dict(family=FONT_FAMILY, color=pal["ink"])))
    if camera:
        fig.update_layout(scene_camera=camera)
    return fig


def error_surface(grid: pd.DataFrame, param: str, metric: str = "oob_error",
                  height: int = 520, pal: dict = LIGHT) -> go.Figure:
    """Error as a 3D surface over tree count (x) and a hyperparameter (y)."""
    piv = grid[grid.param == param].pivot(index="value", columns="n_trees", values=metric)
    z = piv.to_numpy() * 100
    x = list(range(len(piv.columns)))  # evenly spaced; tick labels carry real counts
    y = list(range(len(piv.index)))
    hover = "trees %{customdata[0]}<br>" + param + " %{customdata[1]}<br>error %{z:.1f}%<extra></extra>"
    cd = np.dstack(np.meshgrid(piv.columns.to_numpy(), piv.index.to_numpy()))
    fig = go.Figure(
        go.Surface(
            x=x, y=y, z=z, customdata=cd, hovertemplate=hover,
            colorscale=error_scale(pal), showscale=True,
            colorbar=dict(title=dict(text="error %", font=_txt(pal["muted"], size=10)),
                          thickness=10, len=0.6, outlinewidth=0,
                          tickfont=_txt(pal["muted"], size=10)),
            contours=dict(z=dict(show=True, usecolormap=True, project_z=True, width=1)),
            lighting=dict(ambient=0.75, diffuse=0.5, specular=0.05, roughness=0.9),
        )
    )
    fig.update_layout(scene=dict(
        xaxis=_axis("trees", pal, tickvals=x, ticktext=[str(c) for c in piv.columns]),
        yaxis=_axis(param, pal, tickvals=y, ticktext=[str(v) for v in piv.index]),
        zaxis=_axis("error %", pal),
        aspectmode="manual", aspectratio=dict(x=1.25, y=1.1, z=0.65),
    ))
    return _layout(fig, height, pal, camera=dict(eye=dict(x=1.6, y=1.5, z=0.9)))


def probability_landscape(gx, gy, p, X=None, y=None, height: int = 480,
                          pal: dict = LIGHT) -> go.Figure:
    """P(label=1) over (inf_1, inf_2) as a 3D surface, with training points on the floor."""
    fig = go.Figure(
        go.Surface(
            x=gx, y=gy, z=p, colorscale=prob_scale(pal), cmin=0, cmax=1, showscale=False,
            hovertemplate="inf_1 %{x:.2f}<br>inf_2 %{y:.2f}<br>P(1) %{z:.2f}<extra></extra>",
            lighting=dict(ambient=0.8, diffuse=0.45, specular=0.05, roughness=1.0),
        )
    )
    if X is not None:
        fig.add_trace(go.Scatter3d(
            x=X[:, 0], y=X[:, 1], z=np.full(len(X), -0.02), mode="markers",
            marker=dict(size=2.4, color=np.where(y == 1, pal["oob"], pal["test"]), opacity=0.75),
            hoverinfo="skip",
        ))
    fig.update_layout(scene=dict(
        xaxis=_axis("inf_1", pal), yaxis=_axis("inf_2", pal),
        zaxis=_axis("P(label = 1)", pal, range=[-0.05, 1.02]),
        aspectmode="manual", aspectratio=dict(x=1.1, y=1.1, z=0.55),
    ))
    return _layout(fig, height, pal, camera=dict(eye=dict(x=-1.35, y=-1.6, z=0.95)))


def dataset_3d(df: pd.DataFrame, cols=("inf_1", "inf_2", "inf_3"), height: int = 480,
               pal: dict = LIGHT) -> go.Figure:
    fig = go.Figure()
    for label, color, name in ((0, pal["test"], "label 0"), (1, pal["oob"], "label 1")):
        d = df[df.label == label]
        fig.add_trace(go.Scatter3d(
            x=d[cols[0]], y=d[cols[1]], z=d[cols[2]], mode="markers", name=name,
            marker=dict(size=3, color=color, opacity=0.85, line=dict(width=0)),
            hovertemplate=f"{cols[0]} %{{x:.2f}}<br>{cols[1]} %{{y:.2f}}<br>{cols[2]} %{{z:.2f}}<extra>{name}</extra>",
        ))
    fig.update_layout(scene=dict(
        xaxis=_axis(cols[0], pal), yaxis=_axis(cols[1], pal), zaxis=_axis(cols[2], pal),
        aspectmode="cube",
    ))
    fig = _layout(fig, height, pal, camera=dict(eye=dict(x=1.5, y=1.4, z=0.8)))
    fig.update_layout(showlegend=True, legend=dict(x=0, y=1, font=_txt(pal["muted"], size=11)))
    return fig


def seed_ribbons_3d(runs: pd.DataFrame, metric: str = "test_error", height: int = 480,
                    pal: dict = LIGHT) -> go.Figure:
    """Every seed's error curve as its own ribbon, stacked along a seed axis."""
    fig = go.Figure()
    seeds = sorted(runs.seed.unique())
    color = pal["oob"] if metric == "oob_error" else pal["test"]
    for s in seeds:
        d = runs[runs.seed == s].sort_values("n_trees")
        fig.add_trace(go.Scatter3d(
            x=d.n_trees, y=np.full(len(d), s), z=d[metric] * 100, mode="lines",
            line=dict(width=4, color=color),
            hovertemplate="seed " + str(s) + "<br>trees %{x}<br>error %{z:.1f}%<extra></extra>",
        ))
    mean = runs.groupby("n_trees")[metric].mean()
    fig.add_trace(go.Scatter3d(
        x=mean.index, y=np.full(len(mean), -1.5), z=mean.values * 100, mode="lines",
        line=dict(width=7, color=pal["ink"] or pal["mark"]),
        hovertemplate="mean<br>trees %{x}<br>error %{z:.1f}%<extra></extra>",
    ))
    fig.update_layout(scene=dict(
        xaxis=_axis("trees", pal),
        yaxis=_axis("seed", pal, tickvals=[-1.5, *seeds], ticktext=["mean", *map(str, seeds)]),
        zaxis=_axis("error %", pal),
        aspectmode="manual", aspectratio=dict(x=1.4, y=1.0, z=0.6),
    ))
    return _layout(fig, height, pal, camera=dict(eye=dict(x=1.2, y=-1.7, z=0.7)))
