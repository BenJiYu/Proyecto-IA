"""Server ingestion workflow."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from server.services.buffer_service import RecentBuffer
from server.services.model_service import ModelService
from server.services.product_service import update_products
from server.services.storage_service import append_inference_log, append_raw_record, append_reception_log
from server.services.validation_service import parse_raw_line


@dataclass(frozen=True)
class IngestionContext:
    """Runtime dependencies required to process one raw line."""

    server_dir: Path
    server_config: dict[str, Any]
    product_config: dict[str, Any]
    tags: list[str]
    sensor_to_variable: dict[str, str]
    variable_metadata: dict[str, dict[str, str]]
    raw_csv_path: Path
    reception_log_path: Path
    inference_log_path: Path
    buffer: RecentBuffer
    model_service: ModelService


def process_raw_line(raw_line: str, context: IngestionContext) -> dict[str, Any]:
    """Validate, enrich, store and publish products for one raw signal line."""
    received_at = _utc_now()
    received_field_count = _field_count(raw_line, context.server_config["separator"])

    append_reception_log(
        context.reception_log_path,
        received_at=received_at,
        event_type="RECEIVED",
        status="RECEIVED",
        message="raw_line_received",
        expected_field_count=len(context.tags),
        received_field_count=received_field_count,
        raw_line=raw_line,
    )

    validation = parse_raw_line(
        raw_line,
        context.tags,
        context.sensor_to_variable,
        context.server_config["separator"],
        context.server_config["decimal_separator"],
    )
    if not validation.is_valid or validation.parsed_record is None:
        append_reception_log(
            context.reception_log_path,
            received_at=received_at,
            event_type="VALIDATION",
            status=validation.status,
            message=validation.message,
            expected_field_count=validation.expected_field_count,
            received_field_count=validation.received_field_count,
            raw_line=raw_line,
        )
        return {
            "status": "discarded",
            "validation_status": validation.status,
            "message": validation.message,
            "expected_field_count": validation.expected_field_count,
            "received_field_count": validation.received_field_count,
            "timestamp_utc": None,
        }

    parsed = validation.parsed_record
    timestamp_utc = _utc_now()

    operational_state = context.model_service.predict_operational_state(parsed.record_by_variable)
    predicted_state = operational_state.get("predicted_operational_state", "unknown")
    power = context.model_service.predict_power(parsed.record_by_variable, predicted_state)
    anomaly = context.model_service.detect_anomaly(parsed.record_by_variable, predicted_state)
    model_outputs = {
        "operational_state": operational_state,
        "power": power,
        "anomaly": anomaly,
    }

    try:
        append_raw_record(
            context.raw_csv_path,
            timestamp_utc=timestamp_utc,
            record_by_tag=parsed.record_by_tag,
            tags=context.tags,
            predicted_operational_state=predicted_state,
        )
        append_inference_log(
            context.inference_log_path,
            timestamp_utc=timestamp_utc,
            model_outputs=model_outputs,
            actual_power=parsed.record_by_variable.get("gen_act_pwr"),
        )
    except Exception as exc:  # noqa: BLE001 - API returns controlled storage errors.
        append_reception_log(
            context.reception_log_path,
            received_at=timestamp_utc,
            event_type="STORAGE",
            status="ERROR_STORAGE",
            message=f"{type(exc).__name__}: {exc}",
            expected_field_count=validation.expected_field_count,
            received_field_count=validation.received_field_count,
            raw_line=parsed.raw_line,
        )
        return {
            "status": "error",
            "validation_status": validation.status,
            "message": "storage_error",
            "error_type": type(exc).__name__,
            "timestamp_utc": timestamp_utc,
        }

    enriched_record = {
        "timestamp_utc": timestamp_utc,
        "raw_line": parsed.raw_line,
        "record_by_tag": parsed.record_by_tag,
        "record_by_variable": parsed.record_by_variable,
        "model_outputs": model_outputs,
    }
    context.buffer.append(enriched_record)

    products_updated = False
    product_update_error = None
    if context.server_config.get("update_products_after_ingest", True):
        try:
            update_products(
                context.server_dir,
                context.product_config,
                enriched_record,
                context.variable_metadata,
                context.buffer,
            )
            products_updated = True
        except Exception as exc:  # noqa: BLE001 - keep ingestion alive if product refresh fails.
            product_update_error = f"{type(exc).__name__}: {exc}"

    storage_status = (
        "OK_STORED"
        if products_updated or not context.server_config.get("update_products_after_ingest", True)
        else "OK_STORED_PRODUCT_ERROR"
    )
    append_reception_log(
        context.reception_log_path,
        received_at=timestamp_utc,
        event_type="STORAGE",
        status=storage_status,
        message=product_update_error or "raw_line_stored",
        expected_field_count=validation.expected_field_count,
        received_field_count=validation.received_field_count,
        raw_line=parsed.raw_line,
    )

    return {
        "status": "stored",
        "validation_status": validation.status,
        "timestamp_utc": timestamp_utc,
        "predicted_operational_state": predicted_state,
        "products_updated": products_updated,
        "product_update_error": product_update_error,
        "model_statuses": {
            "operational_state": operational_state.get("model_status"),
            "power_regression": power.get("model_status"),
            "anomaly_detection": anomaly.get("model_status"),
        },
        "outputs": {
            "operational_state": operational_state,
            "power": power,
            "anomaly": anomaly,
        },
    }


def _utc_now() -> str:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _field_count(raw_line: str | None, separator: str) -> int:
    """Count received fields without validating content."""
    if raw_line is None:
        return 0
    cleaned = raw_line.strip()
    if not cleaned:
        return 0
    return len(cleaned.split(separator))
