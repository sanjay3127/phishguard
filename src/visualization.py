"""Reusable Plotly and Matplotlib visualizations for account analytics."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go


def classification_pie(safe: int, phishing: int) -> go.Figure:
    figure = go.Figure(
        go.Pie(
            labels=["Safe", "Phishing"],
            values=[safe, phishing],
            hole=0.62,
            marker={"colors": ["#24d18f", "#ff5d73"]},
            textinfo="label+percent",
            hovertemplate="%{label}: %{value}<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin={"l": 8, "r": 8, "t": 12, "b": 8},
    )
    return figure


def daily_activity(rows: list[dict[str, Any]]) -> go.Figure:
    figure = px.line(
        rows,
        x="day",
        y="count",
        color="prediction",
        markers=True,
        color_discrete_map={"Safe": "#24d18f", "Phishing": "#ff5d73"},
        labels={"day": "Date (UTC)", "count": "Scans", "prediction": "Classification"},
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
        margin={"l": 8, "r": 8, "t": 12, "b": 8},
    )
    return figure


def model_comparison(metrics: dict[str, Any]) -> go.Figure:
    models = metrics.get("models", {})
    figure = go.Figure()
    colors = ["#39a7ff", "#9b8cff", "#24d18f", "#ffbf5e"]
    for index, metric in enumerate(("accuracy", "precision", "recall", "f1")):
        figure.add_bar(
            name=metric.title(),
            x=list(models),
            y=[models[name][metric] for name in models],
            marker_color=colors[index],
        )
    figure.update_layout(
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis={"range": [0, 1], "title": "Score"},
        legend_title_text="",
        margin={"l": 8, "r": 8, "t": 12, "b": 8},
    )
    return figure


def confusion_matrix_figure(matrix: list[list[int]], model_name: str):
    figure, axis = plt.subplots(figsize=(4.3, 3.2), facecolor="#111a2b")
    axis.set_facecolor("#111a2b")
    image = axis.imshow(matrix, cmap="GnBu")
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Safe", "Phishing"],
        yticklabels=["Safe", "Phishing"],
        xlabel="Predicted label",
        ylabel="Actual label",
        title=f"{model_name} — held-out test set",
    )
    axis.tick_params(colors="#e7edf7")
    axis.xaxis.label.set_color("#e7edf7")
    axis.yaxis.label.set_color("#e7edf7")
    axis.title.set_color("#e7edf7")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row][column]), ha="center", va="center", color="white")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    return figure
