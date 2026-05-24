"""Server health helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from server.services.buffer_service import RecentBuffer


def build_status(
    *,
    service_name: str,
    buffer: RecentBuffer,
    products_dir: Path,
    model_statuses: dict[str, str],
) -> dict[str, Any]:
    """Build the /status payload."""
    latest = buffer.latest()
    has_data = latest is not None
    product_files_ready = all(
        (products_dir / filename).exists()
        for filename in [
            "latest_status.json",
            "latest_power.json",
            "latest_anomaly.json",
            "live_values.json",
            "history_buffer.json",
        ]
    )
    return {
        "status": "ok",
        "service": service_name,
        "has_data": has_data,
        "last_valid_record_at": latest.get("timestamp_utc") if latest else None,
        "products_ready": bool(has_data and product_files_ready),
        "model_statuses": model_statuses,
    }
