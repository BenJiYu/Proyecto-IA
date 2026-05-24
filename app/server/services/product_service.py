"""Product JSON generation and loading."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from server.services.buffer_service import RecentBuffer
from server.services.config_service import ensure_parent_dir


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write one JSON product."""
    ensure_parent_dir(path)
    clean_payload = _json_safe(payload)
    path.write_text(
        json.dumps(clean_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_json_or_default(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    """Read a JSON product or return a controlled default."""
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default | {"status": "product_read_error"}


def update_products(
    server_dir: Path,
    product_config: dict[str, Any],
    enriched_record: dict[str, Any],
    variable_metadata: dict[str, dict[str, str]],
    buffer: RecentBuffer,
) -> None:
    """Update all product JSON files from the current record and buffer."""
    timestamp = enriched_record["timestamp_utc"]
    model_outputs = enriched_record["model_outputs"]
    record_by_variable = enriched_record["record_by_variable"]
    predicted_state = model_outputs["operational_state"]["predicted_operational_state"]

    latest_status = {
        "timestamp": timestamp,
        "has_data": True,
        "last_valid_record_at": timestamp,
        "predicted_operational_state": predicted_state,
        "predicted_operational_state_confidence": model_outputs["operational_state"].get(
            "predicted_operational_state_confidence"
        ),
        "operational_state_model_status": model_outputs["operational_state"]["model_status"],
        "products_ready": True,
    }

    power = model_outputs["power"]
    latest_power = {
        "timestamp": timestamp,
        "actual_power": record_by_variable.get("gen_act_pwr"),
        "expected_power": power.get("expected_gen_act_pwr"),
        "power_error": power.get("power_residual"),
        "power_error_pct": power.get("power_error_pct"),
        "power_abs_error": power.get("power_abs_error"),
        "status": power.get("status"),
        "model_status": power.get("model_status"),
    }

    anomaly = model_outputs["anomaly"]
    latest_anomaly = {
        "timestamp": timestamp,
        "overall_status": anomaly.get("overall_status", "unknown"),
        "anomaly_score": anomaly.get("anomaly_score"),
        "anomaly_label": anomaly.get("anomaly_label"),
        "anomaly_method": anomaly.get("anomaly_method"),
        "model_status": anomaly.get("model_status"),
        "items": anomaly.get("items", []),
    }

    visible_variables = product_config.get("live_value_variables", [])
    if not visible_variables:
        visible_variables = list(record_by_variable)[: product_config.get("visible_value_limit", 12)]
    live_values = {
        "timestamp": timestamp,
        "values": [
            {
                "variable_name": variable,
                "sensor_id": variable_metadata.get(variable, {}).get("sensor_id"),
                "label": variable_metadata.get(variable, {}).get("description", variable),
                "value": record_by_variable.get(variable),
                "unit": variable_metadata.get(variable, {}).get("unit"),
                "status": "ok" if variable in record_by_variable else "missing",
            }
            for variable in visible_variables
        ],
    }

    history_buffer = {
        "timestamp": timestamp,
        "records": [
            {
                "timestamp_utc": record["timestamp_utc"],
                "predicted_operational_state": record["model_outputs"]["operational_state"][
                    "predicted_operational_state"
                ],
                "values": record["record_by_variable"],
            }
            for record in buffer.to_list()
        ],
    }

    product_paths = {
        "latest_status_file": latest_status,
        "latest_power_file": latest_power,
        "latest_anomaly_file": latest_anomaly,
        "live_values_file": live_values,
        "history_buffer_file": history_buffer,
    }
    for config_key, payload in product_paths.items():
        write_json(server_dir / product_config[config_key], payload)


def empty_latest_status() -> dict[str, Any]:
    """Default latest status response."""
    return {
        "timestamp": None,
        "has_data": False,
        "last_valid_record_at": None,
        "predicted_operational_state": "unknown",
        "products_ready": False,
    }


def empty_live_values() -> dict[str, Any]:
    """Default live values response."""
    return {"timestamp": None, "values": []}


def empty_power() -> dict[str, Any]:
    """Default power response."""
    return {
        "timestamp": None,
        "actual_power": None,
        "expected_power": None,
        "power_error": None,
        "power_error_pct": None,
        "status": "no_data",
        "model_status": "not_run",
    }


def empty_anomaly() -> dict[str, Any]:
    """Default anomaly response."""
    return {
        "timestamp": None,
        "overall_status": "unknown",
        "items": [],
        "model_status": "not_run",
    }


def _json_safe(value: Any) -> Any:
    """Convert non-standard float values into JSON null recursively."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value
