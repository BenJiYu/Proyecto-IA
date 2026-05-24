"""Plotly chart helpers for the compact dashboard."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

AXIS_TEXT_COLOR = "#304457"
GRID_COLOR = "#d8e1ea"
LEGEND_TEXT_COLOR = "#243647"


def power_history_figure(values: list[dict[str, Any]]) -> go.Figure:
    """Build a line chart comparing actual and expected power over time."""
    x_values = [row.get("timestamp_utc") for row in values]
    actual_values = [row.get("actual_power") for row in values]
    expected_values = [row.get("expected_gen_act_pwr") for row in values]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=x_values,
            y=actual_values,
            mode="lines",
            line={"color": "#2f77b7", "width": 3},
            name="Potencia real",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=x_values,
            y=expected_values,
            mode="lines",
            line={"color": "#f3a650", "width": 2, "dash": "dot"},
            name="Potencia esperada",
        )
    )
    figure.update_layout(
        height=290,
        margin={"l": 8, "r": 8, "t": 24, "b": 18},
        title="Power Performance",
        font={"color": AXIS_TEXT_COLOR},
        title_font={"color": AXIS_TEXT_COLOR},
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend={"orientation": "h", "y": -0.22, "x": 0, "font": {"color": LEGEND_TEXT_COLOR}},
        yaxis_title="MW",
        xaxis_title=None,
    )
    figure.update_xaxes(
        color=AXIS_TEXT_COLOR,
        gridcolor=GRID_COLOR,
        tickfont={"color": AXIS_TEXT_COLOR},
        title_font={"color": AXIS_TEXT_COLOR},
        zerolinecolor=GRID_COLOR,
    )
    figure.update_yaxes(
        color=AXIS_TEXT_COLOR,
        gridcolor=GRID_COLOR,
        tickfont={"color": AXIS_TEXT_COLOR},
        title_font={"color": AXIS_TEXT_COLOR},
        zerolinecolor=GRID_COLOR,
    )
    return figure


def anomaly_gauge_figure(
    score: float | None,
    warning_threshold: float | None,
    anomaly_threshold: float | None,
) -> go.Figure:
    """Build a compact anomaly score gauge."""
    max_value = max(
        value
        for value in [
            _safe_float(score),
            _safe_float(warning_threshold),
            _safe_float(anomaly_threshold),
            0.35,
        ]
        if value is not None
    )
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=_safe_float(score) or 0,
            number={"valueformat": ".4f"},
            gauge={
                "axis": {"range": [0, max_value * 1.15]},
                "bar": {"color": "#2f80ed"},
                "steps": [
                    {"range": [0, _safe_float(warning_threshold) or 0], "color": "#e6f4ea"},
                    {
                        "range": [
                            _safe_float(warning_threshold) or 0,
                            _safe_float(anomaly_threshold) or max_value,
                        ],
                        "color": "#fff4dd",
                    },
                    {
                        "range": [_safe_float(anomaly_threshold) or max_value, max_value * 1.15],
                        "color": "#fde8e6",
                    },
                ],
                "threshold": {
                    "line": {"color": "#9d251d", "width": 3},
                    "thickness": 0.75,
                    "value": _safe_float(anomaly_threshold) or max_value,
                },
            },
            title={"text": "Anomaly score"},
        )
    )
    figure.update_layout(
        height=230,
        margin={"l": 8, "r": 8, "t": 36, "b": 8},
        paper_bgcolor="white",
        font={"color": AXIS_TEXT_COLOR},
    )
    return figure


def history_figure(series: list[dict[str, Any]]) -> go.Figure:
    """Build a multi-series line chart for selected variables."""
    palette = ["#2f77b7", "#63b65d", "#f3a650", "#8f75d6", "#db6a5c"]
    figure = go.Figure()
    for index, item in enumerate(series):
        values = item.get("values", [])
        figure.add_trace(
            go.Scatter(
                x=[row.get("timestamp_utc") for row in values],
                y=[row.get("value") for row in values],
                mode="lines+markers",
                line={"color": palette[index % len(palette)], "width": 2},
                marker={"size": 4},
                name=str(item.get("label") or item.get("variable_name") or f"Serie {index + 1}"),
            )
        )
    figure.update_layout(
        height=270,
        margin={"l": 8, "r": 8, "t": 30, "b": 18},
        title="Historico de variables",
        font={"color": AXIS_TEXT_COLOR},
        title_font={"color": AXIS_TEXT_COLOR},
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_title=None,
        yaxis_title=None,
        legend={"orientation": "h", "y": -0.26, "x": 0, "font": {"color": LEGEND_TEXT_COLOR}},
    )
    figure.update_xaxes(
        color=AXIS_TEXT_COLOR,
        gridcolor=GRID_COLOR,
        tickfont={"color": AXIS_TEXT_COLOR},
        title_font={"color": AXIS_TEXT_COLOR},
        zerolinecolor=GRID_COLOR,
    )
    figure.update_yaxes(
        color=AXIS_TEXT_COLOR,
        gridcolor=GRID_COLOR,
        tickfont={"color": AXIS_TEXT_COLOR},
        title_font={"color": AXIS_TEXT_COLOR},
        zerolinecolor=GRID_COLOR,
    )
    return figure


def _safe_float(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value)
    return None
