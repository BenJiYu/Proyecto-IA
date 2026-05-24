"""HTTP emitter for local raw signal lines."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import requests
from requests import RequestException


EMITTER_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = EMITTER_DIR / "config" / "emitter_config.json"


@dataclass(frozen=True)
class EmitterConfig:
    """Runtime settings for the emitter."""

    source_txt: Path
    server_base_url: str
    status_endpoint: str
    ingest_endpoint: str
    delay_seconds: float
    encoding: str
    request_timeout_seconds: float

    @classmethod
    def from_file(cls, config_path: Path = DEFAULT_CONFIG_PATH) -> "EmitterConfig":
        """Load emitter configuration from JSON."""
        with config_path.open("r", encoding="utf-8") as file:
            raw_config = json.load(file)

        source_txt = Path(raw_config["source_txt"])
        if not source_txt.is_absolute():
            source_txt = EMITTER_DIR / source_txt

        return cls(
            source_txt=source_txt,
            server_base_url=str(raw_config["server_base_url"]),
            status_endpoint=str(raw_config.get("status_endpoint", "/status")),
            ingest_endpoint=str(raw_config.get("ingest_endpoint", "/ingest")),
            delay_seconds=float(raw_config.get("delay_seconds", 10)),
            encoding=str(raw_config.get("encoding", "utf-8-sig")),
            request_timeout_seconds=float(raw_config.get("request_timeout_seconds", 5)),
        )


def build_url(base_url: str, endpoint: str) -> str:
    """Build an endpoint URL from a base URL and configured path."""
    return f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"


def is_server_available(config: EmitterConfig) -> bool:
    """Return True when the configured SERVER status endpoint responds successfully."""
    try:
        response = requests.get(
            build_url(config.server_base_url, config.status_endpoint),
            timeout=config.request_timeout_seconds,
        )
    except RequestException:
        return False

    return response.ok


def send_raw_line(config: EmitterConfig, raw_line: str) -> tuple[bool, int | None, str]:
    """Send one raw line to SERVER without interpreting validation responses."""
    payload: dict[str, Any] = {"raw_line": raw_line}
    try:
        response = requests.post(
            build_url(config.server_base_url, config.ingest_endpoint),
            json=payload,
            timeout=config.request_timeout_seconds,
        )
    except RequestException as exc:
        return False, None, str(exc)

    return response.ok, response.status_code, response.text[:200]


def run_emitter(config: EmitterConfig, *, max_lines: int | None = None, loop: bool = False) -> int:
    """Emit raw lines to SERVER while the source file has data."""
    if not config.source_txt.exists():
        print(f"Archivo fuente no encontrado: {config.source_txt}")
        return 1

    sent_count = 0
    with config.source_txt.open("r", encoding=config.encoding, errors="replace") as file:
        while max_lines is None or sent_count < max_lines:
            if not is_server_available(config):
                print("SERVER no disponible.")
                time.sleep(config.delay_seconds)
                continue

            raw_line = file.readline()
            if raw_line == "":
                if loop:
                    file.seek(0)
                    continue
                print(f"Fin del archivo. Lineas enviadas: {sent_count}.")
                return 0

            raw_line = raw_line.rstrip("\r\n")
            sent, status_code, message = send_raw_line(config, raw_line)
            if sent:
                sent_count += 1
                print(f"Linea {sent_count} enviada. HTTP {status_code}.")
            else:
                detail = f" HTTP {status_code}" if status_code is not None else ""
                print(f"Error al enviar linea.{detail} {message}".strip())

            time.sleep(config.delay_seconds)

    print(f"Limite alcanzado. Lineas enviadas: {sent_count}.")
    return 0


def main() -> int:
    """Run the emitter using the default configuration file."""
    parser = argparse.ArgumentParser(description="Local HTTP emitter for raw signal lines.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--max-lines", type=int, default=None)
    parser.add_argument("--delay-seconds", type=float, default=None)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--server-base-url", type=str, default=None)
    parser.add_argument("--source-txt", type=Path, default=None)
    args = parser.parse_args()

    try:
        config = EmitterConfig.from_file(args.config)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"Configuracion invalida del emitter: {exc}")
        return 1

    if args.delay_seconds is not None:
        config = replace(config, delay_seconds=args.delay_seconds)
    if args.server_base_url is not None:
        config = replace(config, server_base_url=args.server_base_url)
    if args.source_txt is not None:
        source_txt = args.source_txt
        if not source_txt.is_absolute():
            source_txt = Path.cwd() / source_txt
        config = replace(config, source_txt=source_txt)

    if args.max_lines is not None and args.max_lines < 0:
        print("--max-lines no puede ser negativo.")
        return 1

    return run_emitter(config, max_lines=args.max_lines, loop=args.loop)


if __name__ == "__main__":
    sys.exit(main())
