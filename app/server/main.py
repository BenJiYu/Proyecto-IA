"""FastAPI entry point for the local backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Query

from server.schemas.api_schemas import IngestRequest
from server.services.buffer_service import RecentBuffer
from server.services.config_service import (
    SERVER_DIR,
    load_csv_rows,
    load_json,
    load_model_config,
    load_product_config,
    load_runtime_model_config,
    load_server_config,
    resolve_server_path,
)
from server.services.digital_twin_service import get_digital_twin_reference
from server.services.health_service import build_status
from server.services.ingestion_service import IngestionContext, process_raw_line
from server.services.model_service import ModelService
from server.services.product_service import (
    empty_anomaly,
    empty_latest_status,
    empty_live_values,
    empty_power,
    read_json_or_default,
)
from server.services.storage_service import inference_history, raw_csv_summary, raw_history_by_tag


class ServerRuntime:
    """Load configuration and hold mutable runtime state."""

    def __init__(self) -> None:
        self.server_dir = SERVER_DIR
        self.server_config = load_server_config()
        self.product_config = load_product_config()
        self.model_config = load_model_config()
        self.runtime_model_config = load_runtime_model_config(self.model_config)
        self.tag_schema = load_json(self.server_config["tag_schema_path"])
        self.tags = list(self.tag_schema["tags"])
        self.tag_dictionary_rows = load_csv_rows(self.server_config["tag_dictionary_path"])
        self.sensor_to_variable, self.variable_metadata = self._build_metadata()
        self.raw_csv_path = resolve_server_path(self.server_config["raw_csv_path"])
        self.reception_log_path = resolve_server_path(self.server_config["reception_log_path"])
        self.inference_log_path = resolve_server_path(self.server_config["inference_log_path"])
        self.products_dir = resolve_server_path(self.server_config["products_dir"])
        self.products_dir.mkdir(parents=True, exist_ok=True)
        self.buffer = RecentBuffer(int(self.server_config.get("structured_buffer_size", 60)))
        self.model_service = ModelService(self.server_dir, self.model_config, self.runtime_model_config)
        self.models_loaded = False

    def load_models(self) -> None:
        """Load model artifacts once if startup loading is enabled."""
        if self.models_loaded:
            return
        if self.model_config.get("load_models_on_startup", True):
            self.model_service.load_all()
        self.models_loaded = True

    def ingestion_context(self) -> IngestionContext:
        """Build the ingestion context with current runtime objects."""
        return IngestionContext(
            server_dir=self.server_dir,
            server_config=self.server_config,
            product_config=self.product_config,
            tags=self.tags,
            sensor_to_variable=self.sensor_to_variable,
            variable_metadata=self.variable_metadata,
            raw_csv_path=self.raw_csv_path,
            reception_log_path=self.reception_log_path,
            inference_log_path=self.inference_log_path,
            buffer=self.buffer,
            model_service=self.model_service,
        )

    def product_path(self, config_key: str):
        """Resolve a product path from product_config."""
        return self.server_dir / self.product_config[config_key]

    def resolve_variable(self, tag_or_variable: str) -> str | None:
        """Resolve either a raw sensor id or a variable name to a variable name."""
        if tag_or_variable in self.variable_metadata:
            return tag_or_variable
        return self.sensor_to_variable.get(tag_or_variable)

    def _build_metadata(self) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
        sensor_to_variable: dict[str, str] = {}
        variable_metadata: dict[str, dict[str, str]] = {}
        for row in self.tag_dictionary_rows:
            sensor_id = row.get("sensor_id", "").strip()
            variable_name = row.get("variable_name", "").strip()
            if not sensor_id or not variable_name:
                continue
            sensor_to_variable[sensor_id] = variable_name
            variable_metadata[variable_name] = {key: value for key, value in row.items()}
            variable_metadata[variable_name]["sensor_id"] = sensor_id
        return sensor_to_variable, variable_metadata


STATE = ServerRuntime()


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE.load_models()
    yield


app = FastAPI(title="APP Server", version="0.2.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    """Return a minimal health check response for the emitter."""
    return {"status": "ok"}


@app.get("/status")
def status() -> dict[str, Any]:
    """Return backend status, products readiness and model load states."""
    return build_status(
        service_name="APP Server",
        buffer=STATE.buffer,
        products_dir=STATE.products_dir,
        model_statuses=STATE.model_service.statuses,
    )


@app.post("/ingest")
def ingest(payload: IngestRequest) -> dict[str, Any]:
    """Receive one raw semicolon-separated line from emitter."""
    return process_raw_line(payload.raw_line, STATE.ingestion_context())


@app.get("/api/latest")
def latest() -> dict[str, Any]:
    """Return latest operational status product."""
    return read_json_or_default(STATE.product_path("latest_status_file"), empty_latest_status())


@app.get("/api/live-values")
def live_values() -> dict[str, Any]:
    """Return latest visible signal values product."""
    return read_json_or_default(STATE.product_path("live_values_file"), empty_live_values())


@app.get("/api/variables")
def variables(
    visible_only: bool = Query(False, description="Return only compact dashboard variables."),
) -> dict[str, Any]:
    """Return variable metadata for visual selectors."""
    live_value_variables = set(STATE.product_config.get("live_value_variables", []))
    rows: list[dict[str, Any]] = []
    for sensor_id in STATE.tags:
        variable_name = STATE.sensor_to_variable.get(sensor_id)
        if variable_name is None:
            continue
        metadata = STATE.variable_metadata.get(variable_name, {})
        visible_default = variable_name in live_value_variables
        if visible_only and not visible_default:
            continue
        rows.append(
            {
                "variable_name": variable_name,
                "sensor_id": sensor_id,
                "label": metadata.get("description") or variable_name,
                "unit": metadata.get("unit"),
                "operational_family": metadata.get("operational_family"),
                "physical_quantity": metadata.get("physical_quantity"),
                "visible_default": visible_default,
                "history_available": True,
            }
        )
    return {
        "status": "ok",
        "count": len(rows),
        "variables": rows,
        "live_value_variables": list(STATE.product_config.get("live_value_variables", [])),
    }


@app.get("/api/power")
def power() -> dict[str, Any]:
    """Return latest power regression product."""
    return read_json_or_default(STATE.product_path("latest_power_file"), empty_power())


@app.get("/api/anomalies")
def anomalies() -> dict[str, Any]:
    """Return latest anomaly detection product."""
    return read_json_or_default(STATE.product_path("latest_anomaly_file"), empty_anomaly())


@app.get("/api/raw-summary")
def raw_summary() -> dict[str, Any]:
    """Return a lightweight summary of the persisted RAW dataset."""
    summary = raw_csv_summary(STATE.raw_csv_path)
    if summary["status"] == "ok":
        summary["path"] = str(STATE.raw_csv_path.relative_to(STATE.server_dir))
    return summary


@app.get("/api/inference-history")
def inference_history_endpoint(
    limit: int | None = Query(None, ge=1, description="Maximum number of inference rows to return."),
) -> dict[str, Any]:
    """Return recent per-record model outputs from the inference log."""
    default_limit = int(STATE.product_config.get("history_limit_default", 60))
    safe_limit = max(1, min(limit or default_limit, 500))
    rows = inference_history(STATE.inference_log_path, safe_limit)
    return {
        "status": "ok" if rows else "no_data",
        "limit": safe_limit,
        "count": len(rows),
        "values": rows,
    }


@app.get("/api/history")
def history(
    tag: str = Query("gen_act_pwr", description="Variable name or raw sensor id."),
    limit: int | None = Query(None, ge=1, description="Maximum buffered points."),
    source: str = Query("auto", description="History source: auto, buffer or raw."),
) -> dict[str, Any]:
    """Return history for one variable from buffer and, optionally, persisted RAW."""
    default_limit = int(STATE.product_config.get("history_limit_default", 60))
    max_limit = 500
    requested_limit = limit or default_limit
    safe_limit = max(1, min(requested_limit, max_limit))
    variable_name = STATE.resolve_variable(tag)
    if variable_name is None:
        return {
            "status": "unknown_tag",
            "tag": tag,
            "variable_name": None,
            "limit": safe_limit,
            "source": source,
            "values": [],
        }
    normalized_source = source if source in {"auto", "buffer", "raw"} else "auto"
    values = STATE.buffer.history(variable_name, safe_limit)
    resolved_source = "buffer"
    if normalized_source == "raw" or (normalized_source == "auto" and len(values) < safe_limit):
        sensor_id = STATE.variable_metadata.get(variable_name, {}).get("sensor_id")
        if sensor_id:
            raw_values = raw_history_by_tag(STATE.raw_csv_path, sensor_id, safe_limit)
            if raw_values:
                values = [
                    {
                        "timestamp_utc": row["timestamp_utc"],
                        "tag": variable_name,
                        "value": row["value"],
                    }
                    for row in raw_values
                ]
                resolved_source = "raw"
    return {
        "status": "ok",
        "tag": tag,
        "variable_name": variable_name,
        "limit": safe_limit,
        "source": resolved_source,
        "values": values,
    }


@app.get("/api/digital-twin")
def digital_twin(
    regime: str | None = Query(None, description="Digital twin selector regime: stop, low, medium or high."),
    state: str | None = Query(None, description="Legacy alias for regime."),
) -> dict[str, Any]:
    """Return static digital twin reference grouped by zones."""
    selected_regime = regime or state or "low"
    return get_digital_twin_reference(selected_regime)


@app.post("/admin/reset-buffer")
def reset_buffer() -> dict[str, Any]:
    """Clear the in-memory recent buffer for local development sessions."""
    previous_count = len(STATE.buffer.to_list())
    STATE.buffer.clear()
    return {"status": "ok", "previous_count": previous_count, "current_count": 0}


@app.post("/admin/clear-products")
def clear_products() -> dict[str, Any]:
    """Delete generated JSON products for local development sessions."""
    deleted: list[str] = []
    missing: list[str] = []
    for config_key in [
        "latest_status_file",
        "latest_power_file",
        "latest_anomaly_file",
        "live_values_file",
        "history_buffer_file",
    ]:
        path = STATE.product_path(config_key)
        if path.exists():
            path.unlink()
            deleted.append(str(path.relative_to(STATE.server_dir)))
        else:
            missing.append(str(path.relative_to(STATE.server_dir)))
    return {"status": "ok", "deleted": deleted, "missing": missing}
