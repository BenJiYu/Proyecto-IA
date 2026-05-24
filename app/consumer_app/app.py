"""Industrial single-screen dashboard for the consumer application."""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path
import re
from typing import Any

import streamlit as st

from consumer_app.api_client import ApiClient, ConsumerConfig
from consumer_app.components.cards import format_value, render_metric, render_metric_card
from consumer_app.components.charts import history_figure, power_history_figure
from consumer_app.components.layout import (
    configure_page,
    inject_css,
    render_bottom_footer,
    render_overview_map,
    render_overview_summary,
    render_panel_header,
    render_top_header,
)


CONFIG = ConsumerConfig.from_file()
CLIENT = ApiClient(CONFIG.server_base_url, CONFIG.request_timeout_seconds)
REFRESH_INTERVAL = f"{CONFIG.refresh_seconds}s"


OVERVIEW_BOXES = [
    ("0", [("Temperatura ambiente", "amb_temp")]),
    ("1", [("Tension sistema", "sys_volt"), ("Frecuencia sistema", "sys_freq")]),
    ("2", [("Potencia generador", "gen_act_pwr"), ("Tension generador", "gen_volt"), ("Frecuencia generador", "gen_freq")]),
    ("3", [("Caudal aire", "air_q"), ("Ratio compresion", "compr_ratio")]),
    ("4", [("Caudal GO inyeccion", "diesel_inj_q"), ("Caudal aire inyeccion", "water_inj_air_q")]),
    ("5", [("Revoluciones turbina", "turb_speed")]),
    ("6", [("Temp. gases escape", "turb_disch_temp")]),
]

DIGITAL_TWIN_BOXES = [
    ("2", [("Potencia generador", "gen_act_pwr"), ("Tension generador", "gen_volt"), ("Frecuencia generador", "gen_freq")]),
    ("3", [("Caudal aire", "air_q"), ("Ratio compresion", "compr_ratio")]),
    ("4", [("Caudal GO inyeccion", "diesel_inj_q"), ("Caudal aire inyeccion", "water_inj_air_q")]),
    ("5", [("Revoluciones turbina", "turb_speed")]),
    ("6", [("Temp. gases escape", "turb_disch_temp")]),
    ("7", [("Temp. cojinetes gen. media", "gen_brg_temp_mean"), ("Temp. cojinetes gen. max", "gen_brg_temp_max")]),
    ("8", [("Vib. reductora media", "gbx_vib_mean"), ("Temp. reductora max", "gbx_brg_temp_max")]),
    ("9", [("Temp. cojinetes comp. media", "comp_brg_temp_mean"), ("Temp. cojinetes comp. max", "comp_brg_temp_max")]),
    ("10", [("Vib. turbina media", "turb_vib_mean"), ("Vib. turbina max", "turb_vib_max")]),
    ("11", [("Temp. gases media", "turb_disch_temp_mean"), ("Temp. gases max", "turb_disch_temp_max")]),
]


def main() -> None:
    """Render the industrial single-screen dashboard."""
    configure_page()
    inject_css()

    variable_payload = CLIENT.variables()
    variables = variable_payload.get("variables", []) if variable_payload.get("status") == "ok" else []
    variable_map = {row.get("variable_name"): row for row in variables if row.get("variable_name")}
    variable_labels = _variable_labels(variables)

    live_dashboard = st.fragment(run_every=REFRESH_INTERVAL)(render_live_dashboard)
    footer_dashboard = st.fragment(run_every=REFRESH_INTERVAL)(render_footer_status)
    live_dashboard(variable_map)
    render_history_panel(variables, variable_labels)
    render_digital_twin_panel()
    footer_dashboard()


def render_live_dashboard(variable_map: dict[str, dict[str, Any]]) -> None:
    """Render the auto-refreshing live dashboard."""
    status = CLIENT.status()
    latest = CLIENT.latest()
    raw_summary = CLIENT.raw_summary()

    render_top_header(
        status=status,
        latest=latest,
        raw_summary=raw_summary,
        server_base_url=CONFIG.server_base_url,
    )

    if status.get("status") == "connection_error":
        st.error("SERVER no conectado.")
        return

    if not latest.get("has_data"):
        st.warning("SERVER conectado. Esperando datos validos.")
        return

    live_values_payload = CLIENT.live_values()
    power_payload = CLIENT.power()
    anomaly_payload = CLIENT.anomalies()
    inference_history_payload = CLIENT.inference_history(CONFIG.history_limit)

    live_values = {
        item.get("variable_name"): item
        for item in live_values_payload.get("values", [])
        if item.get("variable_name")
    }

    _render_center_turbine(latest, power_payload, anomaly_payload, live_values, variable_map)

    _render_power_performance(power_payload, inference_history_payload)


def render_history_panel(
    variables: list[dict[str, Any]],
    variable_labels: dict[str, str],
) -> None:
    """Render the multivariable history section."""
    with st.container(border=True):
        render_panel_header("Historico de variables", large=True)
        if not variables:
            st.warning("Variables no disponibles.")
            return

        raw_labels = {
            row["variable_name"]: str(row.get("label") or row["variable_name"])
            for row in variables
            if row.get("variable_name")
        }
        options = [row["variable_name"] for row in variables if row.get("history_available", True)]
        options.sort(key=lambda value: _natural_sort_key(raw_labels.get(value, value)))
        default_values = [CONFIG.default_history_variable] if CONFIG.default_history_variable in options else options[:1]
        selected_key = "history_selected_variables"
        if selected_key not in st.session_state:
            st.session_state[selected_key] = list(default_values)
        st.session_state[selected_key] = [
            value for value in st.session_state[selected_key] if value in options
        ]
        limit_key = "history_limit_selector"
        if limit_key not in st.session_state:
            st.session_state[limit_key] = CONFIG.history_limit
        limit_options = [30, 60, 120, 240, 500]
        current_limit = int(st.session_state.get(limit_key, CONFIG.history_limit))
        if current_limit not in limit_options:
            limit_options.append(current_limit)
            limit_options = sorted(limit_options)
        limit = current_limit
        controls_col, chart_col = st.columns([0.24, 0.76], vertical_alignment="top")
        with controls_col:
            with st.container(border=True):
                remaining_options = [value for value in options if value not in st.session_state[selected_key]]
                add_options = ["__none__"] + remaining_options
                add_col, button_col = st.columns([0.8, 0.2], vertical_alignment="center")
                with add_col:
                    selected_to_add = st.selectbox(
                        "Variables",
                        options=add_options,
                        index=0,
                        key="history_variable_selectbox_widget",
                        format_func=lambda value: "Seleccionar variable..." if value == "__none__" else variable_labels.get(value, value),
                        label_visibility="collapsed",
                    )
                with button_col:
                    add_disabled = selected_to_add == "__none__" or len(st.session_state[selected_key]) >= 5
                    if st.button("Añadir", key="history_add_button", disabled=add_disabled, use_container_width=True):
                        if selected_to_add != "__none__" and selected_to_add not in st.session_state[selected_key]:
                            st.session_state[selected_key].append(selected_to_add)
                            st.session_state[selected_key] = sorted(
                                st.session_state[selected_key],
                                key=lambda value: _natural_sort_key(raw_labels.get(value, value)),
                            )
                        st.rerun()

                selected_variables = sorted(
                    st.session_state[selected_key],
                    key=lambda value: _natural_sort_key(raw_labels.get(value, value)),
                )
                for variable_name in selected_variables:
                    row_col, remove_col = st.columns([0.88, 0.12], vertical_alignment="center")
                    with row_col:
                        st.markdown(
                            f'<div class="history-selected-chip"><div class="history-selected-text">{variable_labels.get(variable_name, variable_name)}</div></div>',
                            unsafe_allow_html=True,
                        )
                    with remove_col:
                        if st.button("x", key=f"history_remove_{variable_name}", use_container_width=True):
                            st.session_state[selected_key] = [
                                value for value in st.session_state[selected_key] if value != variable_name
                            ]
                            st.rerun()

        if not selected_variables:
            st.info("Selecciona al menos una variable.")
            return

        history_series: list[dict[str, Any]] = []
        for variable_name in selected_variables:
            payload = CLIENT.history(variable_name, int(limit), source="auto")
            history_series.append(
                {
                    "variable_name": variable_name,
                    "label": variable_labels.get(variable_name, variable_name),
                    "source": payload.get("source", "auto"),
                    "values": payload.get("values", []),
                }
            )

        with chart_col:
            st.plotly_chart(
                history_figure(history_series),
                width="stretch",
                config={"displayModeBar": False},
            )
            note_col, selector_col = st.columns([0.84, 0.16], vertical_alignment="center")
            with note_col:
                st.markdown(
                    '<div class="small-note">Las variables pueden tener escalas fisicas diferentes.</div>',
                    unsafe_allow_html=True,
                )
            with selector_col:
                if limit_key not in st.session_state or st.session_state[limit_key] not in limit_options:
                    st.session_state[limit_key] = current_limit
                limit = st.selectbox(
                    "Registros",
                    options=limit_options,
                    key=limit_key,
                    label_visibility="collapsed",
                )


def render_digital_twin_panel() -> None:
    """Render the reserved digital twin section."""
    with st.container(border=True):
        render_panel_header("Digital Twin", large=True)
        regime_key = "digital_twin_selected_regime"
        if regime_key not in st.session_state:
            st.session_state[regime_key] = "low"
        regimes = ["stop", "low", "medium", "high"]
        st.caption("Regimen")
        regime_columns = st.columns(4, vertical_alignment="center")
        for index, regime in enumerate(regimes):
            with regime_columns[index]:
                if st.button(
                    _regime_label(regime),
                    key=f"digital_twin_regime_{regime}",
                    type="primary" if st.session_state[regime_key] == regime else "secondary",
                    use_container_width=True,
                ):
                    st.session_state[regime_key] = regime
                    st.rerun()
        selected_state = st.session_state[regime_key]
        payload = CLIENT.digital_twin(str(selected_state or "low"))
        status = payload.get("status")
        if status == "connection_error":
            st.error("No se pudo consultar la referencia del digital twin.")
            return
        if status == "available_unprocessed":
            st.info("Referencia disponible pendiente de procesar. Ejecuta el script de generacion del digital twin.")
            return
        if status in {"unavailable", "invalid_regime", "regime_not_available"}:
            st.warning(payload.get("message") or "Referencia no disponible.")
            return
        groups = payload.get("groups", [])
        summary = payload.get("summary", {})
        st.caption(
            f"Regimen: {_regime_label(payload.get('regime', selected_state))} | "
            f"Items: {summary.get('total_items', 0)} | "
            f"Zonas con datos: {summary.get('total_groups', 0)}"
        )
        prepared_groups = [_prepare_digital_twin_group(group) for group in groups if group.get("items")]
        render_overview_map(_diagram_data_uri(), _build_digital_twin_boxes(prepared_groups))
        _render_digital_twin_zone_grid(prepared_groups)


def _render_center_turbine(
    latest: dict[str, Any],
    power_payload: dict[str, Any],
    anomaly_payload: dict[str, Any],
    live_values: dict[str, dict[str, Any]],
    variable_map: dict[str, dict[str, Any]],
) -> None:
    with st.container(border=True):
        render_panel_header("Overview", large=True)
        render_overview_summary(
            [
                {
                    "label": "Estado operacional",
                    "value": _translate_operational_state(latest.get("predicted_operational_state")),
                },
                {
                    "label": "Confianza",
                    "value": format_value(_as_percentage(latest.get("predicted_operational_state_confidence")), "%"),
                    "tone": "good" if (_as_percentage(latest.get("predicted_operational_state_confidence")) or 0) >= 60 else "warn",
                },
                {
                    "label": "Anomalia",
                    "value": _translate_anomaly_label(anomaly_payload.get("anomaly_label") or anomaly_payload.get("overall_status")),
                },
                {
                    "label": "Estado potencia",
                    "value": _translate_power_status(power_payload.get("status")),
                },
            ]
        )
        render_overview_map(_diagram_data_uri(), _build_overview_boxes(live_values, variable_map))


def _render_power_performance(
    power_payload: dict[str, Any],
    inference_history_payload: dict[str, Any],
) -> None:
    with st.container(border=True):
        render_panel_header("Power", large=True)
        recent_stats = _power_error_window_stats(inference_history_payload.get("values", []), 60)
        metric_cols = st.columns([1, 1, 1, 1, 1, 1, 1.18])
        with metric_cols[0]:
            render_metric_card("Potencia real", power_payload.get("actual_power"), "MW")
        with metric_cols[1]:
            render_metric_card("Potencia esperada", power_payload.get("expected_power"), "MW")
        with metric_cols[2]:
            render_metric_card("Delta abs", power_payload.get("power_abs_error"), "MW")
        with metric_cols[3]:
            render_metric_card("Delta %", power_payload.get("power_error_pct"), "%")
        with metric_cols[4]:
            render_metric_card("Error medio abs.", recent_stats["mean_abs_error"], "MW", note="ult. 60 reg.")
        with metric_cols[5]:
            render_metric_card("Error medio %", recent_stats["mean_abs_pct_error"], "%", note="ult. 60 reg.")
        with metric_cols[6]:
            render_metric_card("Modelo", _power_model_label(power_payload), value_class="model")

        values = inference_history_payload.get("values", [])
        if values:
            st.plotly_chart(
                power_history_figure(values),
                width="stretch",
                config={"displayModeBar": False},
            )
        else:
            st.info("No hay historico suficiente de potencia real vs esperada.")


def render_footer_status() -> None:
    """Render the bottom footer."""
    render_bottom_footer()


def _variable_labels(variables: list[dict[str, Any]]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for row in variables:
        variable_name = row.get("variable_name")
        if not variable_name:
            continue
        label = row.get("label") or variable_name
        unit = row.get("unit")
        labels[variable_name] = f"{label} ({unit})" if unit else label
    return labels


def _as_percentage(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value) * 100
    return None


def _bytes_to_mb(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value) / (1024 * 1024)
    return None


def _natural_sort_key(value: str) -> list[Any]:
    """Sort labels naturally so embedded numbers keep their numeric order."""
    parts = re.split(r"(\d+)", value.casefold())
    key: list[Any] = []
    for part in parts:
        if not part:
            continue
        key.append(int(part) if part.isdigit() else part)
    return key


@st.cache_data(show_spinner=False)
def _diagram_data_uri() -> str:
    """Encode the turbine diagram as a data URI for HTML rendering."""
    image_bytes = Path(CONFIG.diagram_asset).read_bytes()
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _build_overview_boxes(
    live_values: dict[str, dict[str, Any]],
    variable_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build the content for the positioned overview boxes."""
    boxes: list[dict[str, Any]] = []
    for slot, rows in OVERVIEW_BOXES:
        box_rows: list[dict[str, str]] = []
        for label, variable_name in rows:
            metadata = variable_map.get(variable_name, {})
            item = _resolve_live_item(variable_name, live_values, metadata)
            title = label or metadata.get("label") or item.get("label") or variable_name
            box_rows.append(
                {
                    "label": title,
                    "value": format_value(item.get("value"), item.get("unit")),
                }
            )
        boxes.append({"slot": slot, "rows": box_rows})
    return boxes


def _translate_operational_state(value: Any) -> str:
    mapping = {
        "stopped": "Parada",
        "transient": "Transitorio",
        "running_low_load": "Baja carga",
        "running_medium_load": "Media carga",
        "running_high_load": "Alta carga",
        "unknown": "Desconocido",
    }
    return mapping.get(str(value), str(value) if value else "Desconocido")


def _translate_anomaly_label(value: Any) -> str:
    mapping = {
        "ok": "Sin anomalia",
        "warning": "Advertencia",
        "anomaly": "Anomalia",
        "unknown": "Desconocido",
    }
    key = str(value).strip().lower() if value is not None else "unknown"
    return mapping.get(key, str(value) if value else "Desconocido")


def _translate_power_status(value: Any) -> str:
    mapping = {
        "ok": "Disponible",
        "not_applicable_state": "No aplicable",
        "model_unavailable": "No disponible",
        "validation_failed": "Validacion fallida",
        "out_of_range_prediction": "Fuera de rango",
        "inference_error": "Error de inferencia",
        "no_data": "Sin datos",
        "not_run": "No ejecutado",
    }
    key = str(value).strip().lower() if value is not None else "no_data"
    return mapping.get(key, str(value) if value else "Sin datos")


def _resolve_live_item(
    variable_name: str,
    live_values: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Return the live item or recover the latest value via history."""
    item = live_values.get(variable_name, {})
    if item.get("value") is not None:
        return item
    payload = CLIENT.history(variable_name, 1, source="auto")
    values = payload.get("values", [])
    if not values:
        return item
    latest_row = values[-1]
    return {
        "variable_name": variable_name,
        "value": latest_row.get("value"),
        "unit": item.get("unit") or metadata.get("unit"),
        "label": item.get("label") or metadata.get("label"),
    }


def _power_model_label(power_payload: dict[str, Any]) -> str:
    """Return the display name of the power regression model."""
    if power_payload.get("status") in {"no_data", "not_run"} and power_payload.get("expected_power") is None:
        return "N/D"
    return "Linear regression"


def _power_error_window_stats(values: list[dict[str, Any]], window_size: int) -> dict[str, float | None]:
    """Compute mean absolute power errors over the latest valid window."""
    valid_rows = [
        row for row in values
        if isinstance(row.get("power_abs_error"), int | float) or isinstance(row.get("power_error_pct"), int | float)
    ]
    window = valid_rows[-window_size:]
    abs_errors = [float(row["power_abs_error"]) for row in window if isinstance(row.get("power_abs_error"), int | float)]
    abs_pct_errors = [abs(float(row["power_error_pct"])) for row in window if isinstance(row.get("power_error_pct"), int | float)]
    mean_abs_error = (sum(abs_errors) / len(abs_errors)) if abs_errors else None
    mean_abs_pct_error = (sum(abs_pct_errors) / len(abs_pct_errors)) if abs_pct_errors else None
    return {
        "mean_abs_error": mean_abs_error,
        "mean_abs_pct_error": mean_abs_pct_error,
    }


def _prepare_digital_twin_group(group: dict[str, Any]) -> dict[str, Any]:
    """Normalize one digital twin group for visual rendering."""
    items = list(group.get("items", []))
    return {
        "zone": str(group.get("zone") or "").strip(),
        "zone_label": str(group.get("zone_label") or group.get("zone") or "Zona"),
        "items": items,
        "hero_items": items[:2],
        "detail_items": items[:4],
    }


def _render_digital_twin_zone_grid(groups: list[dict[str, Any]]) -> None:
    """Render detailed reference cards by zone with range bars."""
    cards_html: list[str] = []
    for group in groups:
        item_rows: list[str] = []
        for item in group.get("detail_items", []):
            item_rows.append(
                (
                    '<div class="dt-range-row">'
                    '<div class="dt-range-head">'
                    f'<div class="dt-range-label">{escape(str(item.get("label") or "Variable"))}</div>'
                    f'<div class="dt-range-expected">{escape(_dt_value(item))}</div>'
                    "</div>"
                    '<div class="dt-range-track">'
                    '<span class="dt-range-band"></span>'
                    f'<span class="dt-range-marker" style="left: {_dt_marker_position(item):.1f}%;"></span>'
                    "</div>"
                    '<div class="dt-range-meta">'
                    f'<span>Min {_dt_bound(item.get("normal_min"), item.get("unit"))}</span>'
                    f'<span>Max {_dt_bound(item.get("normal_max"), item.get("unit"))}</span>'
                    "</div>"
                    "</div>"
                )
            )
        cards_html.append(
            (
                '<div class="dt-zone-card">'
                '<div class="dt-zone-header">'
                f'<div class="dt-zone-title">{escape(str(group.get("zone_label") or "Zona"))}</div>'
                f'<div class="dt-zone-caption">{len(group.get("items", []))} referencias</div>'
                "</div>"
                f'{"".join(item_rows)}'
                "</div>"
            )
        )

    st.markdown(f'<div class="dt-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def _dt_value(item: dict[str, Any]) -> str:
    """Format the expected reference value with unit."""
    unit = str(item.get("unit") or "").strip() or None
    return format_value(item.get("expected_value"), unit)


def _dt_bound(value: Any, unit: Any) -> str:
    """Format min/max values for range labels."""
    unit_text = str(unit or "").strip() or None
    return format_value(value, unit_text)


def _dt_marker_position(item: dict[str, Any]) -> float:
    """Place the expected marker inside the displayed reference band."""
    expected = item.get("expected_value")
    normal_min = item.get("normal_min")
    normal_max = item.get("normal_max")
    if not isinstance(expected, int | float) or not isinstance(normal_min, int | float) or not isinstance(normal_max, int | float):
        return 50.0
    low = float(normal_min)
    high = float(normal_max)
    value = float(expected)
    if high <= low:
        return 50.0
    ratio = (value - low) / (high - low)
    ratio = max(0.0, min(1.0, ratio))
    return 8.0 + (ratio * 84.0)


def _slug(value: Any) -> str:
    """Normalize labels for simple slot matching."""
    text = str(value or "").strip().lower()
    text = text.replace("ó", "o").replace("í", "i").replace("á", "a").replace("é", "e").replace("ú", "u")
    return text


def _build_digital_twin_boxes(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build the expected-value boxes shown over the turbine in Digital Twin."""
    items_by_tag: dict[str, dict[str, Any]] = {}
    for group in groups:
        for item in group.get("items", []):
            tag = str(item.get("tag") or "").strip()
            if tag:
                items_by_tag[tag] = item

    boxes: list[dict[str, Any]] = []
    for slot, rows in DIGITAL_TWIN_BOXES:
        box_rows: list[dict[str, str]] = []
        for label, variable_name in rows:
            item = items_by_tag.get(variable_name, {})
            box_rows.append(
                {
                    "label": label,
                    "value": format_value(item.get("expected_value"), item.get("unit")),
                }
            )
        boxes.append({"slot": slot, "rows": box_rows})
    return boxes


def _regime_label(value: Any) -> str:
    """Translate digital twin regime labels."""
    mapping = {
        "stop": "Parado",
        "low": "Baja carga",
        "medium": "Media carga",
        "high": "Alta carga",
    }
    return mapping.get(str(value), str(value))


if __name__ == "__main__":
    main()
