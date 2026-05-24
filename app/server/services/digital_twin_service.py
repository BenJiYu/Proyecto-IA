"""Digital twin static reference service."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from server.services.config_service import SERVER_DIR, load_json, resolve_server_path


DIGITAL_TWIN_CONFIG_PATH = SERVER_DIR / "config" / "digital_twin_config.json"
DIGITAL_TWIN_MAPPING_PATH = SERVER_DIR / "config" / "digital_twin_mapping.json"
VALID_DIGITAL_TWIN_REGIMES = ("stop", "low", "medium", "high")


def get_digital_twin_reference(regime: str) -> dict[str, Any]:
    """Return the static digital twin reference grouped by functional zones."""
    normalized_regime = regime if regime in VALID_DIGITAL_TWIN_REGIMES else ""
    if not normalized_regime:
        return {
            "status": "invalid_regime",
            "message": "Requested regime is not valid.",
            "regime": regime,
            "available_regimes": list(VALID_DIGITAL_TWIN_REGIMES),
            "groups": [],
        }

    config = load_json(DIGITAL_TWIN_CONFIG_PATH)
    mapping = load_json(DIGITAL_TWIN_MAPPING_PATH)
    reference_path = resolve_server_path(config["output_reference_path"])
    source_path = resolve_server_path(config["input_dataset_path"])
    summary_path = resolve_server_path(config["output_summary_path"])

    if not reference_path.exists():
        status = "available_unprocessed" if source_path.exists() else "unavailable"
        message = (
            "Digital twin reference file not found or not generated yet."
            if source_path.exists()
            else "Digital twin source dataset not found."
        )
        return {
            "status": status,
            "message": message,
            "regime": normalized_regime,
            "available_regimes": list(VALID_DIGITAL_TWIN_REGIMES),
            "groups": _empty_groups(mapping),
        }

    frame = load_reference_frame(reference_path)
    available_regimes = sorted(frame["regime"].dropna().astype(str).unique().tolist())
    if normalized_regime not in available_regimes:
        return {
            "status": "regime_not_available",
            "message": "Requested regime is not available in the generated digital twin reference.",
            "regime": normalized_regime,
            "available_regimes": available_regimes,
            "groups": _empty_groups(mapping),
        }

    regime_frame = frame[frame["regime"] == normalized_regime].copy()
    groups = build_groups(regime_frame, mapping)
    total_items = sum(len(group["items"]) for group in groups)
    non_empty_groups = sum(1 for group in groups if group["items"])
    summary_payload = load_summary_payload(summary_path)

    return {
        "status": "ok",
        "regime": normalized_regime,
        "available_regimes": available_regimes,
        "groups": groups,
        "summary": {
            "total_items": total_items,
            "total_groups": non_empty_groups,
            "generated_at_utc": summary_payload.get("generated_at_utc"),
            "source_dataset": summary_payload.get("input_dataset"),
        },
    }


@lru_cache(maxsize=4)
def load_reference_frame(reference_path: Path) -> pd.DataFrame:
    """Load the reference parquet with simple caching."""
    return pd.read_parquet(reference_path)


def load_summary_payload(summary_path: Path) -> dict[str, Any]:
    """Load the summary JSON if available."""
    if not summary_path.exists():
        return {}
    return json.loads(summary_path.read_text(encoding="utf-8"))


def build_groups(regime_frame: pd.DataFrame, mapping: dict[str, Any]) -> list[dict[str, Any]]:
    """Build ordered groups for the API payload."""
    zones_order = mapping.get("zones_order", [])
    zone_labels = mapping.get("zone_labels", {})
    groups: list[dict[str, Any]] = []

    for zone in zones_order:
        zone_frame = regime_frame[regime_frame["zone"] == zone].copy()
        zone_frame = zone_frame.sort_values(by=["display_order", "label", "tag"], kind="stable")
        items = [
            {
                "tag": str(row["tag"]),
                "label": str(row["label"]),
                "family": str(row.get("family", "")),
                "unit": str(row.get("unit", "")),
                "expected_value": float(row["expected_value"]),
                "normal_min": float(row["normal_min"]),
                "normal_max": float(row["normal_max"]),
                "median": float(row["median"]),
                "p05": float(row["p05"]),
                "p95": float(row["p95"]),
                "n_samples": int(row["n_samples"]),
            }
            for row in zone_frame.to_dict(orient="records")
        ]
        groups.append(
            {
                "zone": zone,
                "zone_label": zone_labels.get(zone, zone_frame["zone_label"].iloc[0] if not zone_frame.empty else zone),
                "items": items,
            }
        )
    return groups


def _empty_groups(mapping: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the configured zones as empty groups."""
    zone_labels = mapping.get("zone_labels", {})
    return [
        {"zone": zone, "zone_label": zone_labels.get(zone, zone), "items": []}
        for zone in mapping.get("zones_order", [])
    ]
