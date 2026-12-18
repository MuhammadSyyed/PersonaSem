from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


palette = ["#0F766E", "#B45309", "#1D4E89", "#9F1239", "#4D7C0F", "#0E7490", "#7C3AED"]


def _pretty(value: object) -> str:
    return str(value).replace("_", " ")


def _style(
    fig: go.Figure,
    height: int = 420,
    *,
    legend_rows: int = 1,
    angled_x: bool = False,
) -> go.Figure:
    # Keep title clear; place the legend under the plot so items don't collide in narrow columns.
    label_pad = 52 if angled_x else 0
    bottom = 48 + label_pad + max(legend_rows, 0) * 28
    legend_y = -0.32 if angled_x else -0.2
    fig.update_layout(
        height=height + max(legend_rows - 1, 0) * 24 + label_pad,
        margin=dict(l=24, r=24, t=56, b=bottom),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans 3, sans-serif", color="#1C2B2A", size=13),
        title=dict(font=dict(size=16, family="Fraunces, serif", color="#1C2B2A"), y=0.98, yanchor="top"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="center",
            x=0.5,
            title_text="",
            bgcolor="rgba(0,0,0,0)",
            itemsizing="constant",
            itemwidth=40,
            tracegroupgap=8,
            font=dict(size=12),
        ),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E4EBE7", zeroline=False)
    return fig


def count_bar(series: pd.Series, title: str, color: str = palette[0]) -> go.Figure:
    counts = series.value_counts().sort_index().reset_index()
    counts.columns = ["label", "count"]
    fig = px.bar(counts, x="label", y="count", text="count", title=title, color_discrete_sequence=[color])
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(xaxis_title="", yaxis_title="count")
    return _style(fig, height=360)


def length_hist(lengths: pd.Series, title: str) -> go.Figure:
    fig = px.histogram(
        lengths,
        nbins=30,
        title=title,
        color_discrete_sequence=[palette[2]],
    )
    fig.update_layout(xaxis_title="characters", yaxis_title="descriptions", showlegend=False)
    return _style(fig, height=360)


def crosstab_heatmap(df: pd.DataFrame, row: str, col: str, title: str) -> go.Figure:
    table = pd.crosstab(df[row], df[col])
    fig = px.imshow(
        table,
        text_auto=True,
        color_continuous_scale=["#ECFDF5", "#0F766E"],
        title=title,
        aspect="auto",
    )
    fig.update_layout(coloraxis_showscale=False, xaxis_title=col, yaxis_title=row)
    return _style(fig, height=420)


def grouped_metric_bars(
    frame: pd.DataFrame,
    x: str,
    y: str,
    color: str,
    title: str,
    y_label: str,
) -> go.Figure:
    plot_df = frame.copy()
    plot_df[color] = plot_df[color].map(_pretty)
    n_series = int(plot_df[color].nunique())
    fig = px.bar(
        plot_df,
        x=x,
        y=y,
        color=color,
        barmode="group",
        title=title,
        color_discrete_sequence=palette,
        text=plot_df[y].map(lambda v: f"{v:.3f}"),
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(xaxis_title="", yaxis_title=y_label, yaxis_range=[0, min(1.05, plot_df[y].max() * 1.18)])
    return _style(fig, height=440, legend_rows=1 if n_series <= 3 else 2)


def training_lines(history: pd.DataFrame, y_cols: list[str], title: str) -> go.Figure:
    long = history.melt(id_vars=["epoch"], value_vars=y_cols, var_name="metric", value_name="value")
    long["metric"] = long["metric"].map(_pretty)
    n_series = int(long["metric"].nunique())
    fig = px.line(
        long,
        x="epoch",
        y="value",
        color="metric",
        markers=True,
        title=title,
        color_discrete_sequence=palette,
    )
    fig.update_layout(xaxis_title="epoch", yaxis_title="value")
    return _style(fig, height=420, legend_rows=1 if n_series <= 3 else 2)


def confusion_heatmap(path: Path, title: str) -> go.Figure:
    payload = json.loads(path.read_text(encoding="utf-8"))
    labels = [str(x) for x in payload["labels"]]
    matrix = payload["matrix"]
    fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale=["#FFF7ED", "#B45309"],
        title=title,
        aspect="auto",
        labels=dict(x="predicted", y="actual", color="count"),
    )
    return _style(fig, height=420)


def loso_bars(frame: pd.DataFrame, title: str) -> go.Figure:
    plot_df = frame.copy()
    plot_df["system"] = plot_df["representation"] + " · " + plot_df["model"].map(_pretty)
    n_series = int(plot_df["system"].nunique())
    fig = px.bar(
        plot_df,
        x="held_out_source",
        y="macro_f1",
        color="system",
        barmode="group",
        title=title,
        color_discrete_sequence=palette,
    )
    fig.update_layout(xaxis_title="held-out source", yaxis_title="macro-F1", yaxis_range=[0, 1.05])
    fig.update_xaxes(tickangle=-35)
    return _style(fig, height=480, legend_rows=max(2, (n_series + 1) // 2), angled_x=True)


def probability_bars(probs: dict[str, float], title: str, color: str = palette[0]) -> go.Figure:
    frame = pd.DataFrame({"label": list(probs.keys()), "probability": list(probs.values())})
    fig = px.bar(
        frame,
        x="label",
        y="probability",
        title=title,
        color_discrete_sequence=[color],
        text=frame["probability"].map(lambda v: f"{v:.1%}"),
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(xaxis_title="", yaxis_title="probability", yaxis_range=[0, 1.1])
    return _style(fig, height=360)


def coral_threshold_bars(probs, title: str) -> go.Figure:
    labels = [f"> {k}" for k in range(1, 5)]
    frame = pd.DataFrame({"threshold": labels, "probability": list(probs)})
    fig = px.bar(
        frame,
        x="threshold",
        y="probability",
        title=title,
        color_discrete_sequence=[palette[1]],
        text=frame["probability"].map(lambda v: f"{v:.1%}"),
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(xaxis_title="coral thresholds", yaxis_title="P(level > k)", yaxis_range=[0, 1.1])
    return _style(fig, height=360)
