from __future__ import annotations

import hashlib
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


LOG_COLUMNS = [
    "batch_id",
    "detected_at",
    "file_name",
    "landing_path",
    "extension",
    "size_mb",
    "modified_at",
    "sha256",
    "year",
    "month",
    "period",
    "landing_status",
    "landing_action",
    "raw_copy_status",
    "notes",
]


@dataclass(frozen=True)
class RuntimePaths:
    incoming_path: Path
    raw_excel_path: Path
    log_path: Path


@dataclass(frozen=True)
class RuntimeSettings:
    batch_prefix: str
    timestamp_format: str
    expected_extension: str
    file_pattern: str
    min_size_mb: float
    max_size_mb: float
    hash_chunk_size: int
    statuses: dict[str, str]
    actions: dict[str, str]


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def get_paths(config: dict[str, Any]) -> RuntimePaths:
    datalake_path = Path(config["datalake_path"])
    return RuntimePaths(
        incoming_path=datalake_path / config["landing"]["incoming"],
        raw_excel_path=datalake_path / config["raw"]["excel_original"],
        log_path=datalake_path / config["logs"]["ingestion"],
    )


def get_settings(config: dict[str, Any]) -> RuntimeSettings:
    project = config.get("project", {})
    hashing = config.get("hashing", {})
    return RuntimeSettings(
        batch_prefix=project.get("batch_prefix", "LOT"),
        timestamp_format=project.get("timestamp_format", "%Y-%m-%d %H:%M:%S"),
        expected_extension=config["expected_extension"],
        file_pattern=config["file_pattern"],
        min_size_mb=float(config["file_size"]["min_mb"]),
        max_size_mb=float(config["file_size"]["max_mb"]),
        hash_chunk_size=int(hashing.get("chunk_size_bytes", 1024 * 1024)),
        statuses=config["landing_states"],
        actions=config["landing_actions"],
    )


def validate_extension(file_path: Path, expected_extension: str) -> bool:
    return file_path.suffix.lower() == expected_extension.lower()


def validate_name(file_name: str, pattern: str) -> bool:
    return re.fullmatch(pattern, file_name) is not None


def extract_period_from_filename(file_name: str, pattern: str) -> tuple[int | None, int | None, str | None]:
    match = re.fullmatch(pattern, file_name)
    if match is None:
        return None, None, None

    year = int(match.group(0).split("_")[2])
    month = int(match.group(0).split("_")[3].split(".")[0])
    period = f"{year:04d}-{month:02d}"
    return year, month, period


def is_valid_month(month: int | None) -> bool:
    return month is not None and 1 <= month <= 12


def validate_file_size(file_path: Path, min_mb: float, max_mb: float) -> tuple[bool, float]:
    size_mb = file_path.stat().st_size / (1024 * 1024)
    is_valid = size_mb > 0 and min_mb <= size_mb <= max_mb
    return is_valid, round(size_mb, 4)


def check_accessibility(file_path: Path) -> tuple[bool, str]:
    try:
        if not file_path.exists():
            return False, "File does not exist."
        with file_path.open("rb"):
            return True, ""
    except OSError as exc:
        return False, str(exc)


def calculate_sha256(file_path: Path, chunk_size: int) -> str:
    sha256 = hashlib.sha256()
    with file_path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(chunk_size), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_existing_log(log_path: Path) -> pd.DataFrame:
    if not log_path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)

    log_df = pd.read_csv(log_path, dtype=str)
    for column in LOG_COLUMNS:
        if column not in log_df.columns:
            log_df[column] = pd.NA
    return log_df[LOG_COLUMNS]


def copy_file_to_raw(source_path: Path, raw_directory: Path) -> tuple[str, str]:
    raw_directory.mkdir(parents=True, exist_ok=True)
    destination_path = raw_directory / source_path.name

    if destination_path.exists():
        return "SKIPPED", "Raw target already exists."

    try:
        shutil.copy2(source_path, destination_path)
        return "COPIED", f"File copied to raw: {destination_path.as_posix()}"
    except OSError as exc:
        return "FAILED", f"Raw copy failed: {exc}"


def collect_raw_periods(raw_path: Path, pattern: str, expected_extension: str) -> set[str]:
    if not raw_path.exists():
        return set()

    periods: set[str] = set()
    for file_path in raw_path.iterdir():
        if not file_path.is_file():
            continue
        if not validate_extension(file_path, expected_extension):
            continue
        if not validate_name(file_path.name, pattern):
            continue

        _, month, period = extract_period_from_filename(file_path.name, pattern)
        if is_valid_month(month) and period is not None:
            periods.add(period)

    return periods


def detect_duplicate_periods(file_paths: list[Path], settings: RuntimeSettings) -> set[str]:
    periods: list[str] = []
    for file_path in file_paths:
        if not validate_extension(file_path, settings.expected_extension):
            continue
        if not validate_name(file_path.name, settings.file_pattern):
            continue

        _, month, period = extract_period_from_filename(file_path.name, settings.file_pattern)
        if not is_valid_month(month) or period is None:
            continue

        is_accessible, _ = check_accessibility(file_path)
        if not is_accessible:
            continue

        size_is_valid, _ = validate_file_size(file_path, settings.min_size_mb, settings.max_size_mb)
        if not size_is_valid:
            continue

        periods.append(period)

    counts = Counter(periods)
    return {period for period, count in counts.items() if count > 1}


def find_log_match(file_name: str, sha256_hash: str | None, existing_log_df: pd.DataFrame) -> tuple[str | None, str]:
    if existing_log_df.empty or not sha256_hash:
        return None, ""

    same_name_same_hash = existing_log_df[
        (existing_log_df["file_name"] == file_name) & (existing_log_df["sha256"] == sha256_hash)
    ]
    if not same_name_same_hash.empty:
        return "already_ingested", "File name and hash already exist in the ingestion log."

    same_name_different_hash = existing_log_df[
        (existing_log_df["file_name"] == file_name) & (existing_log_df["sha256"] != sha256_hash)
    ]
    if not same_name_different_hash.empty:
        return "modified_file", "Same file name found with a different hash in the ingestion log."

    different_name_same_hash = existing_log_df[
        (existing_log_df["file_name"] != file_name) & (existing_log_df["sha256"] == sha256_hash)
    ]
    if not different_name_same_hash.empty:
        return "possible_duplicate", "Different file name found with the same hash in the ingestion log."

    return None, ""


def build_log_row(
    file_path: Path,
    batch_id: str,
    detected_at: str,
    settings: RuntimeSettings,
    duplicate_periods: set[str],
    raw_periods: set[str],
    existing_log_df: pd.DataFrame,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "batch_id": batch_id,
        "detected_at": detected_at,
        "file_name": file_path.name,
        "landing_path": file_path.as_posix(),
        "extension": file_path.suffix.lower(),
        "size_mb": "",
        "modified_at": "",
        "sha256": "",
        "year": "",
        "month": "",
        "period": "",
        "landing_status": "",
        "landing_action": settings.actions["do_not_process"],
        "raw_copy_status": "SKIPPED",
        "notes": "",
    }

    is_accessible, access_note = check_accessibility(file_path)
    if not is_accessible:
        row["landing_status"] = settings.statuses["access_error"]
        row["notes"] = access_note or "File cannot be accessed in binary read mode."
        return row

    row["modified_at"] = datetime.fromtimestamp(file_path.stat().st_mtime).strftime(settings.timestamp_format)

    size_is_valid, size_mb = validate_file_size(file_path, settings.min_size_mb, settings.max_size_mb)
    row["size_mb"] = size_mb

    row["sha256"] = calculate_sha256(file_path, settings.hash_chunk_size)

    extension_is_valid = validate_extension(file_path, settings.expected_extension)
    if not extension_is_valid:
        row["landing_status"] = settings.statuses["extension_error"]
        row["notes"] = f"Expected extension {settings.expected_extension}."
        return row

    name_is_valid = validate_name(file_path.name, settings.file_pattern)
    if not name_is_valid:
        row["landing_status"] = settings.statuses["name_error"]
        row["notes"] = "File name does not match the expected pattern."
        return row

    year, month, period = extract_period_from_filename(file_path.name, settings.file_pattern)
    row["year"] = year
    row["month"] = f"{month:02d}" if month is not None else ""
    row["period"] = period or ""

    if not is_valid_month(month):
        row["landing_status"] = settings.statuses["invalid_month_error"]
        row["notes"] = "Month extracted from file name is outside the valid range 01-12."
        return row

    if not size_is_valid:
        row["landing_status"] = settings.statuses["size_error"]
        row["notes"] = (
            f"File size {size_mb:.4f} MB is outside the configured range "
            f"{settings.min_size_mb}-{settings.max_size_mb} MB."
        )
        return row

    if period in duplicate_periods:
        row["landing_status"] = settings.statuses["duplicated_period_in_incoming_error"]
        row["notes"] = "More than one valid landing candidate was found for the same period in incoming."
        return row

    log_match_key, log_note = find_log_match(file_path.name, row["sha256"], existing_log_df)
    if log_match_key is not None:
        row["landing_status"] = settings.statuses[log_match_key]
        row["notes"] = log_note
        return row

    if period in raw_periods:
        row["landing_status"] = settings.statuses["period_already_in_raw_error"]
        row["notes"] = "A file for the same period already exists in raw."
        return row

    row["landing_status"] = settings.statuses["new"]
    row["landing_action"] = settings.actions["pass_validation"]
    row["notes"] = "File passed landing checks and is ready for the next validation stage."
    return row


def should_copy_to_raw(row: dict[str, Any], raw_target_path: Path) -> bool:
    if row["landing_status"] == "NEW":
        return True
    if row["landing_status"] == "ALREADY_INGESTED" and not raw_target_path.exists():
        return True
    return False


def append_log(log_path: Path, rows: list[dict[str, Any]]) -> pd.DataFrame:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing_log_df = load_existing_log(log_path)
    new_log_df = pd.DataFrame(rows, columns=LOG_COLUMNS)
    combined_df = pd.concat([existing_log_df, new_log_df], ignore_index=True)
    combined_df.to_csv(log_path, index=False)
    return new_log_df


def build_batch_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def print_summary(batch_id: str, log_path: Path, current_batch_df: pd.DataFrame) -> None:
    status_counts = current_batch_df["landing_status"].value_counts()
    copy_counts = current_batch_df["raw_copy_status"].value_counts()
    error_count = int(current_batch_df["landing_action"].eq("DO_NOT_PROCESS").sum()) - int(
        status_counts.get("ALREADY_INGESTED", 0)
        + status_counts.get("MODIFIED_FILE", 0)
        + status_counts.get("POSSIBLE_DUPLICATE", 0)
    )

    print("Landing check completed.")
    print()
    print(f"Batch ID: {batch_id}")
    print(f"Files detected: {len(current_batch_df)}")
    print(f"New files: {int(status_counts.get('NEW', 0))}")
    print(f"Already ingested: {int(status_counts.get('ALREADY_INGESTED', 0))}")
    print(f"Modified files: {int(status_counts.get('MODIFIED_FILE', 0))}")
    print(f"Possible duplicates: {int(status_counts.get('POSSIBLE_DUPLICATE', 0))}")
    print(f"Errors: {max(error_count, 0)}")
    print(f"Files copied to raw: {int(copy_counts.get('COPIED', 0))}")
    print(f"Raw copy failures: {int(copy_counts.get('FAILED', 0))}")
    print(f"Log updated: {log_path.as_posix()}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "config" / "config.yaml"
    config = load_config(config_path)
    paths = get_paths(config)
    settings = get_settings(config)

    incoming_files = sorted(file_path for file_path in paths.incoming_path.iterdir() if file_path.is_file())
    existing_log_df = load_existing_log(paths.log_path)
    duplicate_periods = detect_duplicate_periods(incoming_files, settings)
    raw_periods = collect_raw_periods(paths.raw_excel_path, settings.file_pattern, settings.expected_extension)

    batch_id = build_batch_id(settings.batch_prefix)
    detected_at = datetime.now().strftime(settings.timestamp_format)
    rows: list[dict[str, Any]] = []
    for file_path in incoming_files:
        row = build_log_row(
            file_path=file_path,
            batch_id=batch_id,
            detected_at=detected_at,
            settings=settings,
            duplicate_periods=duplicate_periods,
            raw_periods=raw_periods,
            existing_log_df=existing_log_df,
        )
        raw_target_path = paths.raw_excel_path / file_path.name
        if should_copy_to_raw(row, raw_target_path):
            raw_copy_status, copy_note = copy_file_to_raw(file_path, paths.raw_excel_path)
            row["raw_copy_status"] = raw_copy_status
            if raw_copy_status == "FAILED":
                row["notes"] = f"{row['notes']} {copy_note}".strip()
            elif raw_copy_status == "COPIED" and row["landing_status"] != settings.statuses["new"]:
                row["notes"] = f"{row['notes']} {copy_note}".strip()
        rows.append(row)

    current_batch_df = append_log(paths.log_path, rows)
    print_summary(batch_id, paths.log_path, current_batch_df)


if __name__ == "__main__":
    main()
