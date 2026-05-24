"""CSV storage and reception logging helpers."""

from __future__ import annotations

import csv
from collections import Counter, deque
from pathlib import Path
from typing import Any

from server.services.config_service import ensure_parent_dir


RECEPTION_LOG_FIELDS = [
    "received_at",
    "event_type",
    "status",
    "message",
    "expected_field_count",
    "received_field_count",
    "raw_line",
]

INFERENCE_LOG_FIELDS = [
    "timestamp_utc",
    "predicted_operational_state",
    "predicted_operational_state_confidence",
    "operational_state_model_status",
    "actual_power",
    "expected_gen_act_pwr",
    "power_residual",
    "power_abs_error",
    "power_error_pct",
    "power_status",
    "power_model_status",
    "anomaly_score",
    "anomaly_label",
    "anomaly_method",
    "anomaly_overall_status",
    "anomaly_model_status",
]


def append_reception_log(
    log_path: Path,
    *,
    received_at: str,
    event_type: str,
    status: str,
    message: str,
    expected_field_count: int | None,
    received_field_count: int | None,
    raw_line: str,
) -> None:
    """Append one event to the server reception log."""
    ensure_parent_dir(log_path)
    file_exists = log_path.exists()
    with log_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RECEPTION_LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "received_at": received_at,
                "event_type": event_type,
                "status": status,
                "message": message,
                "expected_field_count": expected_field_count,
                "received_field_count": received_field_count,
                "raw_line": raw_line,
            }
        )


def append_raw_record(
    raw_csv_path: Path,
    *,
    timestamp_utc: str,
    record_by_tag: dict[str, float],
    tags: list[str],
    predicted_operational_state: str,
) -> None:
    """Append one structured RAW record to the server CSV."""
    ensure_parent_dir(raw_csv_path)
    fieldnames = ["timestamp_utc", *tags, "predicted_operational_state"]
    file_exists = raw_csv_path.exists()
    with raw_csv_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        row: dict[str, Any] = {"timestamp_utc": timestamp_utc}
        row.update({tag: record_by_tag[tag] for tag in tags})
        row["predicted_operational_state"] = predicted_operational_state
        writer.writerow(row)


def append_inference_log(
    inference_log_path: Path,
    *,
    timestamp_utc: str,
    model_outputs: dict[str, Any],
    actual_power: float | None,
) -> None:
    """Append one per-record model execution summary."""
    ensure_parent_dir(inference_log_path)
    file_exists = inference_log_path.exists()
    operational_state = model_outputs["operational_state"]
    power = model_outputs["power"]
    anomaly = model_outputs["anomaly"]
    with inference_log_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=INFERENCE_LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": timestamp_utc,
                "predicted_operational_state": operational_state.get("predicted_operational_state"),
                "predicted_operational_state_confidence": operational_state.get(
                    "predicted_operational_state_confidence"
                ),
                "operational_state_model_status": operational_state.get("model_status"),
                "actual_power": actual_power,
                "expected_gen_act_pwr": power.get("expected_gen_act_pwr"),
                "power_residual": power.get("power_residual"),
                "power_abs_error": power.get("power_abs_error"),
                "power_error_pct": power.get("power_error_pct"),
                "power_status": power.get("status"),
                "power_model_status": power.get("model_status"),
                "anomaly_score": anomaly.get("anomaly_score"),
                "anomaly_label": anomaly.get("anomaly_label"),
                "anomaly_method": anomaly.get("anomaly_method"),
                "anomaly_overall_status": anomaly.get("overall_status"),
                "anomaly_model_status": anomaly.get("model_status"),
            }
        )


def raw_csv_summary(raw_csv_path: Path) -> dict[str, Any]:
    """Return a lightweight summary of the structured RAW CSV."""
    if not raw_csv_path.exists():
        return {
            "status": "missing",
            "path": str(raw_csv_path),
            "row_count": 0,
            "size_bytes": 0,
            "last_timestamp_utc": None,
            "last_predicted_operational_state": None,
            "state_distribution": {},
        }

    row_count = 0
    last_row: dict[str, str] | None = None
    state_counter: Counter[str] = Counter()
    with raw_csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            row_count += 1
            last_row = row
            state = row.get("predicted_operational_state") or "unknown"
            state_counter[state] += 1

    return {
        "status": "ok",
        "path": str(raw_csv_path),
        "row_count": row_count,
        "size_bytes": raw_csv_path.stat().st_size,
        "last_timestamp_utc": last_row.get("timestamp_utc") if last_row else None,
        "last_predicted_operational_state": (
            last_row.get("predicted_operational_state") if last_row else None
        ),
        "state_distribution": dict(state_counter),
    }


def raw_history_by_tag(raw_csv_path: Path, tag: str, limit: int) -> list[dict[str, Any]]:
    """Read recent timestamp/value pairs for one raw tag from the structured RAW CSV."""
    if not raw_csv_path.exists() or limit <= 0:
        return []

    rows: deque[dict[str, Any]] = deque(maxlen=limit)
    with raw_csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or tag not in reader.fieldnames:
            return []
        for row in reader:
            raw_value = row.get(tag)
            if raw_value in (None, ""):
                continue
            try:
                value: float | None = float(raw_value)
            except ValueError:
                value = None
            rows.append(
                {
                    "timestamp_utc": row.get("timestamp_utc"),
                    "tag": tag,
                    "value": value,
                }
            )
    return list(rows)


def inference_history(inference_log_path: Path, limit: int) -> list[dict[str, Any]]:
    """Read recent per-record inference summaries from the inference log."""
    if not inference_log_path.exists() or limit <= 0:
        return []

    rows: deque[dict[str, Any]] = deque(maxlen=limit)
    with inference_log_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append(
                {
                    "timestamp_utc": row.get("timestamp_utc"),
                    "predicted_operational_state": row.get("predicted_operational_state"),
                    "predicted_operational_state_confidence": _to_float(row.get("predicted_operational_state_confidence")),
                    "actual_power": _to_float(row.get("actual_power")),
                    "expected_gen_act_pwr": _to_float(row.get("expected_gen_act_pwr")),
                    "power_residual": _to_float(row.get("power_residual")),
                    "power_abs_error": _to_float(row.get("power_abs_error")),
                    "power_error_pct": _to_float(row.get("power_error_pct")),
                    "power_status": row.get("power_status"),
                    "power_model_status": row.get("power_model_status"),
                    "anomaly_score": _to_float(row.get("anomaly_score")),
                    "anomaly_label": row.get("anomaly_label"),
                    "anomaly_overall_status": row.get("anomaly_overall_status"),
                    "anomaly_model_status": row.get("anomaly_model_status"),
                }
            )
    return list(rows)


def _to_float(value: str | None) -> float | None:
    """Convert CSV text values into floats when possible."""
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None
