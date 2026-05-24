"""Configuration loading helpers for the server."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


SERVER_DIR = Path(__file__).resolve().parents[1]


def resolve_server_path(relative_path: str | Path) -> Path:
    """Resolve a path relative to the server directory."""
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return SERVER_DIR / path


def load_json(relative_path: str | Path) -> dict[str, Any]:
    """Load a JSON file using a server-relative path."""
    with resolve_server_path(relative_path).open("r", encoding="utf-8") as file:
        return json.load(file)


def load_csv_rows(relative_path: str | Path) -> list[dict[str, str]]:
    """Load CSV rows using a server-relative path."""
    with resolve_server_path(relative_path).open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_server_config() -> dict[str, Any]:
    """Load the main server configuration."""
    return load_json("config/server_config.json")


def load_product_config() -> dict[str, Any]:
    """Load product generation configuration."""
    return load_json("config/product_config.json")


def load_model_config() -> dict[str, Any]:
    """Load model artifact configuration."""
    return load_json("config/model_config.json")


def load_runtime_model_config(model_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load consolidated runtime model configuration."""
    current_model_config = model_config or load_model_config()
    return load_json(current_model_config["runtime_config_path"])


def ensure_parent_dir(path: Path) -> None:
    """Create a file parent directory if it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
