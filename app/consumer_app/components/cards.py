"""Metric card helpers for Streamlit."""

from __future__ import annotations

from html import escape
import math
from typing import Any

import streamlit as st


def render_metric(title: str, value: Any, unit: str | None = None, delta: Any | None = None) -> None:
    """Render one compact metric using Streamlit native metric cards."""
    st.metric(label=title, value=format_value(value, unit), delta=format_delta(delta))


def render_metric_card(
    title: str,
    value: Any,
    unit: str | None = None,
    note: str | None = None,
    *,
    value_class: str = "",
) -> None:
    """Render one compact metric card with optional note inside the card."""
    note_html = f'<div class="compact-metric-note">{escape(note)}</div>' if note else ""
    class_attr = f" compact-metric-value--{escape(value_class)}" if value_class else ""
    st.markdown(
        (
            '<div class="compact-metric-card">'
            f'<div class="compact-metric-label">{escape(title)}</div>'
            f'<div class="compact-metric-value{class_attr}">{escape(format_value(value, unit))}</div>'
            f"{note_html}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_live_value_cards(values: list[dict[str, Any]]) -> None:
    """Render a compact list of live values."""
    for item in values:
        label = item.get("label") or item.get("variable_name") or "variable"
        render_metric(label, item.get("value"), item.get("unit"))


def format_value(value: Any, unit: str | None = None) -> str:
    """Format numeric values for compact dashboard display."""
    if value is None:
        return "-"
    if isinstance(value, float) and not math.isfinite(value):
        return "-"
    if isinstance(value, int | float):
        text = f"{value:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
    else:
        text = str(value)
    if unit:
        return f"{text} {unit}"
    return text


def format_delta(value: Any | None) -> str | None:
    """Format metric delta values."""
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, int | float):
        return f"{value:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return str(value)
