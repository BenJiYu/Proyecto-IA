"""HTTP client for the Streamlit consumer application."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from requests import RequestException


CONSUMER_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = CONSUMER_DIR / "config" / "consumer_config.json"


@dataclass(frozen=True)
class ConsumerConfig:
    """Runtime settings for the visual consumer."""

    server_base_url: str
    refresh_seconds: int
    history_limit: int
    diagram_asset: Path
    request_timeout_seconds: float
    digital_twin_enabled: bool
    default_history_variable: str

    @classmethod
    def from_file(cls, config_path: Path = DEFAULT_CONFIG_PATH) -> "ConsumerConfig":
        """Load Streamlit configuration."""
        with config_path.open("r", encoding="utf-8") as file:
            raw_config = json.load(file)

        diagram_asset = Path(raw_config.get("diagram_asset", "assets/turbine.png"))
        if not diagram_asset.is_absolute():
            diagram_asset = CONSUMER_DIR / diagram_asset

        return cls(
            server_base_url=str(raw_config["server_base_url"]),
            refresh_seconds=int(raw_config.get("refresh_seconds", 5)),
            history_limit=int(raw_config.get("history_limit", 60)),
            diagram_asset=diagram_asset,
            request_timeout_seconds=float(raw_config.get("request_timeout_seconds", 3)),
            digital_twin_enabled=bool(raw_config.get("digital_twin_enabled", False)),
            default_history_variable=str(raw_config.get("default_history_variable", "gen_act_pwr")),
        )


class ApiClient:
    """Small HTTP wrapper around the server product API."""

    def __init__(self, base_url: str, timeout_seconds: float = 3) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def health(self) -> dict[str, Any]:
        """Return server health."""
        return self._get("/health")

    def status(self) -> dict[str, Any]:
        """Return server status."""
        return self._get("/status")

    def latest(self) -> dict[str, Any]:
        """Return latest operational status."""
        return self._get("/api/latest")

    def live_values(self) -> dict[str, Any]:
        """Return compact live values."""
        return self._get("/api/live-values")

    def variables(self, *, visible_only: bool = False) -> dict[str, Any]:
        """Return variable metadata."""
        return self._get("/api/variables", params={"visible_only": str(visible_only).lower()})

    def power(self) -> dict[str, Any]:
        """Return latest power product."""
        return self._get("/api/power")

    def anomalies(self) -> dict[str, Any]:
        """Return latest anomaly product."""
        return self._get("/api/anomalies")

    def inference_history(self, limit: int) -> dict[str, Any]:
        """Return recent per-record model outputs."""
        return self._get("/api/inference-history", params={"limit": limit})

    def raw_summary(self) -> dict[str, Any]:
        """Return persisted RAW dataset summary."""
        return self._get("/api/raw-summary")

    def history(self, variable_name: str, limit: int, source: str = "auto") -> dict[str, Any]:
        """Return in-memory history for one variable."""
        return self._get("/api/history", params={"tag": variable_name, "limit": limit, "source": source})

    def digital_twin(self, regime: str) -> dict[str, Any]:
        """Return digital twin reference for one regime."""
        return self._get("/api/digital-twin", params={"regime": regime})

    def _get(self, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a GET request and normalize errors."""
        try:
            response = requests.get(
                f"{self.base_url}/{endpoint.lstrip('/')}",
                params=params,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict):
                return payload
            return {"status": "invalid_response", "payload": payload}
        except RequestException as exc:
            return {"status": "connection_error", "error": str(exc)}
        except ValueError as exc:
            return {"status": "decode_error", "error": str(exc)}
