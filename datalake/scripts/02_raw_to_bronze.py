from __future__ import annotations

import hashlib
import logging
import re
import shutil
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


RAW_STATUS = {
    "validated": "RAW_VALIDATED",
    "validated_with_warnings": "RAW_VALIDATED_WITH_WARNINGS",
    "already_validated": "ALREADY_VALIDATED",
    "error_read": "ERROR_READ",
    "error_structure": "ERROR_STRUCTURE",
    "error_columns": "ERROR_COLUMNS",
    "error_timestamp": "ERROR_TIMESTAMP",
    "error_dates": "ERROR_DATES",
    "error_period_mismatch": "ERROR_PERIOD_MISMATCH",
    "error_no_valid_rows": "ERROR_NO_VALID_ROWS",
    "error_types": "ERROR_TYPES",
    "modified_raw_file": "MODIFIED_RAW_FILE",
    "review_required": "REVIEW_REQUIRED",
}

BRONZE_STATUS = {
    "created": "BRONZE_CREATED",
    "created_with_warnings": "BRONZE_CREATED_WITH_WARNINGS",
    "not_created": "BRONZE_NOT_CREATED",
    "already_created": "ALREADY_CREATED",
    "error_readback": "ERROR_BRONZE_READBACK",
}

ACTION = {
    "create": "CREATE_BRONZE_PARQUET",
    "quarantine": "SEND_TO_QUARANTINE",
    "review": "REVIEW_MANUALLY",
    "skip": "SKIP",
}

LOG_COLUMNS = [
    "batch_id",
    "processed_at",
    "file_name",
    "raw_path",
    "bronze_path",
    "quarantine_path",
    "raw_sha256",
    "year",
    "month",
    "period",
    "rows_original",
    "columns_original",
    "rows_after_empty_drop",
    "empty_rows_removed",
    "invalid_timestamp_rows_removed",
    "rows_outside_period_removed",
    "rows_bronze",
    "columns_bronze",
    "timestamp_column_original",
    "timestamp_local_column",
    "timestamp_utc_column",
    "timestamp_ok",
    "min_timestamp_local_before_filter",
    "max_timestamp_local_before_filter",
    "min_timestamp_local_after_filter",
    "max_timestamp_local_after_filter",
    "min_timestamp_utc",
    "max_timestamp_utc",
    "expected_period_start",
    "expected_period_end",
    "dates_ok",
    "expected_minutes",
    "coverage_percentage",
    "missing_minutes_count",
    "duplicated_local_timestamps_total",
    "duplicated_local_timestamps_expected_dst",
    "duplicated_utc_timestamps_total",
    "frequency_gaps_total",
    "unexpected_gap_count",
    "max_gap_minutes",
    "dst_forward_gap_detected",
    "dst_backward_duplicates_detected",
    "month_end_incomplete",
    "empty_columns_removed",
    "duplicated_columns_count",
    "columns_renamed_count",
    "non_numeric_values_total",
    "columns_with_non_numeric_values",
    "full_nan_sensor_count",
    "constant_columns_count",
    "constant_columns_list",
    "max_null_percentage_sensor",
    "worst_null_sensor",
    "nulls_total",
    "nulls_percentage",
    "parquet_compression_codec",
    "raw_status",
    "bronze_status",
    "action",
    "processing_time_seconds",
    "notes",
]

SENSOR_STATUS_LOG_COLUMNS = [
    "batch_id",
    "file_name",
    "period",
    "sensor_column",
    "status_code",
    "count",
]

SUCCESSFUL_BRONZE_STATUSES = {
    BRONZE_STATUS["created"],
    BRONZE_STATUS["created_with_warnings"],
    BRONZE_STATUS["already_created"],
}


@dataclass(frozen=True)
class RuntimePaths:
    raw_excel_path: Path
    bronze_path: Path
    log_path: Path
    sensor_status_log_path: Path
    quarantine_path: Path


@dataclass(frozen=True)
class RuntimeSettings:
    batch_prefix: str
    timestamp_format: str
    file_pattern: str
    expected_extension: str
    hash_chunk_size: int
    expected_columns: int
    timestamp_column: str
    timestamp_utc_column: str
    expected_frequency_minutes: int
    min_valid_rows: int
    generate_sensor_status_log: bool
    validate_bronze_readback: bool
    source_timezone: str
    target_timezone: str
    keep_local_timestamp: bool
    ambiguous_policy: str
    nonexistent_policy: str
    sensor_status_codes: list[str]
    parquet_compression: str | None


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def normalize_compression(value: Any) -> str | None:
    if value is None:
        return None
    compression_value = str(value).strip().lower()
    if compression_value in {"", "none", "null"}:
        return None
    return compression_value


def compression_label(value: str | None) -> str:
    return value if value is not None else "none"


def resolve_paths(config: dict[str, Any]) -> RuntimePaths:
    datalake_path = Path(config["datalake_path"])
    return RuntimePaths(
        raw_excel_path=datalake_path / config["raw"]["excel_original"],
        bronze_path=datalake_path / config["bronze"]["parquet_monthly"],
        log_path=datalake_path / config["logs"]["raw_to_bronze"],
        sensor_status_log_path=datalake_path / config["logs"]["sensor_status_codes"],
        quarantine_path=datalake_path / config["quarantine"]["raw_validation"],
    )


def load_settings(config: dict[str, Any]) -> RuntimeSettings:
    project = config.get("project", {})
    hashing = config.get("hashing", {})
    parquet = config.get("parquet", {})
    raw_to_bronze = config["raw_to_bronze"]
    time_config = config["time"]

    return RuntimeSettings(
        batch_prefix=project.get("batch_prefix", "LOT"),
        timestamp_format=project.get("timestamp_format", "%Y-%m-%d %H:%M:%S"),
        file_pattern=config["file_pattern"],
        expected_extension=config["expected_extension"],
        hash_chunk_size=int(hashing.get("chunk_size_bytes", 1024 * 1024)),
        expected_columns=int(raw_to_bronze["expected_columns"]),
        timestamp_column=raw_to_bronze["timestamp_column"],
        timestamp_utc_column="timestamp_utc",
        expected_frequency_minutes=int(raw_to_bronze["expected_frequency_minutes"]),
        min_valid_rows=int(raw_to_bronze["min_valid_rows"]),
        generate_sensor_status_log=bool(raw_to_bronze["generate_sensor_status_log"]),
        validate_bronze_readback=bool(raw_to_bronze["validate_bronze_readback"]),
        source_timezone=time_config["source_timezone"],
        target_timezone=time_config["target_timezone"],
        keep_local_timestamp=bool(time_config["keep_local_timestamp"]),
        ambiguous_policy=time_config["ambiguous_policy"],
        nonexistent_policy=time_config["nonexistent_policy"],
        sensor_status_codes=list(config.get("sensor_status_codes", [])),
        parquet_compression=normalize_compression(parquet.get("compression_codec", "snappy")),
    )


def generate_batch_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def list_raw_excel_files(raw_path: Path) -> list[Path]:
    return sorted(file_path for file_path in raw_path.glob("*.xlsx") if file_path.is_file())


def calculate_sha256(file_path: Path, chunk_size: int) -> str:
    sha256 = hashlib.sha256()
    with file_path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(chunk_size), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def extract_period_from_filename(file_name: str) -> tuple[int, int, str]:
    match = re.fullmatch(r"^TG_SENSORES_(\d{4})_(\d{2})\.xlsx$", file_name)
    if match is None:
        raise ValueError(f"Unexpected file name format: {file_name}")
    year = int(match.group(1))
    month = int(match.group(2))
    return year, month, f"{year:04d}-{month:02d}"


def compute_period_bounds(year: int, month: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    period_start = pd.Timestamp(year=year, month=month, day=1)
    if month == 12:
        period_end = pd.Timestamp(year=year + 1, month=1, day=1)
    else:
        period_end = pd.Timestamp(year=year, month=month + 1, day=1)
    return period_start, period_end


def load_existing_log(log_path: Path, columns: list[str]) -> pd.DataFrame:
    if not log_path.exists():
        return pd.DataFrame(columns=columns)

    log_df = pd.read_csv(log_path, dtype=str)
    for column in columns:
        if column not in log_df.columns:
            log_df[column] = pd.NA
    return log_df[columns]


def format_timestamp(value: pd.Timestamp | None) -> str:
    if value is None or pd.isna(value):
        return ""
    if getattr(value, "tzinfo", None) is not None:
        return value.isoformat()
    return value.strftime("%Y-%m-%d %H:%M:%S")


def append_log(log_path: Path, rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing_log_df = load_existing_log(log_path, columns)
    new_log_df = pd.DataFrame(rows, columns=columns)
    combined_df = pd.concat([existing_log_df, new_log_df], ignore_index=True)
    combined_df.to_csv(log_path, index=False)
    return new_log_df


def append_sensor_status_log(log_path: Path, rows: list[dict[str, Any]]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing_log_df = load_existing_log(log_path, SENSOR_STATUS_LOG_COLUMNS)
    new_log_df = pd.DataFrame(rows, columns=SENSOR_STATUS_LOG_COLUMNS)
    combined_df = pd.concat([existing_log_df, new_log_df], ignore_index=True)
    combined_df.to_csv(log_path, index=False)


def read_excel_file(file_path: Path) -> pd.DataFrame:
    return pd.read_excel(file_path, engine="openpyxl")


def clean_blank_strings(df: pd.DataFrame) -> pd.DataFrame:
    object_columns = df.select_dtypes(include=["object", "string"]).columns
    if len(object_columns) == 0:
        return df
    cleaned_df = df.copy()
    cleaned_df[object_columns] = cleaned_df[object_columns].replace(r"^\s*$", pd.NA, regex=True)
    return cleaned_df


def identify_and_rename_timestamp_column(df: pd.DataFrame, timestamp_column_name: str) -> tuple[pd.DataFrame, str]:
    if df.empty or len(df.columns) == 0:
        raise ValueError("The DataFrame has no columns.")
    timestamp_column_original = str(df.columns[0])
    renamed_df = df.copy()
    renamed_df.rename(columns={renamed_df.columns[0]: timestamp_column_name}, inplace=True)
    return renamed_df, timestamp_column_original


def slugify_column_name(column_name: str) -> str:
    normalized = unicodedata.normalize("NFKD", column_name).encode("ascii", "ignore").decode("ascii")
    normalized = normalized.lower().strip()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    return normalized or "column"


def normalize_column_names(columns: list[str]) -> tuple[list[str], int, int]:
    normalized_columns: list[str] = []
    base_name_counter: dict[str, int] = {}
    renamed_count = 0
    duplicated_count = 0

    for original_column in columns:
        base_name = slugify_column_name(str(original_column))
        if base_name != str(original_column):
            renamed_count += 1

        if base_name in base_name_counter:
            duplicated_count += 1
            base_name_counter[base_name] += 1
            unique_name = f"{base_name}_{base_name_counter[base_name]}"
        else:
            base_name_counter[base_name] = 0
            unique_name = base_name

        normalized_columns.append(unique_name)

    return normalized_columns, renamed_count, duplicated_count


def drop_empty_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    before_rows = len(df)
    cleaned_df = df.dropna(how="all").copy()
    removed_rows = before_rows - len(cleaned_df)
    return cleaned_df, removed_rows


def safe_remove_empty_extra_columns(df: pd.DataFrame, expected_columns: int) -> tuple[pd.DataFrame, int]:
    if len(df.columns) <= expected_columns:
        return df, 0

    empty_columns = [column for column in df.columns if df[column].isna().all()]
    removable_count = min(len(empty_columns), len(df.columns) - expected_columns)
    if removable_count <= 0:
        return df, 0

    cleaned_df = df.drop(columns=empty_columns[:removable_count]).copy()
    return cleaned_df, removable_count


def parse_timestamp_local(df: pd.DataFrame, timestamp_column: str) -> tuple[pd.DataFrame, int]:
    parsed_df = df.copy()
    parsed_df[timestamp_column] = pd.to_datetime(parsed_df[timestamp_column], errors="coerce")
    invalid_timestamp_rows_removed = int(parsed_df[timestamp_column].isna().sum())
    parsed_df = parsed_df.dropna(subset=[timestamp_column]).copy()
    return parsed_df, invalid_timestamp_rows_removed


def filter_monthly_interval(
    df: pd.DataFrame,
    timestamp_column: str,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
) -> tuple[pd.DataFrame, int]:
    mask = (df[timestamp_column] >= period_start) & (df[timestamp_column] < period_end)
    filtered_df = df.loc[mask].copy()
    rows_outside_period_removed = int((~mask).sum())
    return filtered_df, rows_outside_period_removed


def last_sunday(year: int, month: int) -> pd.Timestamp:
    period_end = compute_period_bounds(year, month)[1]
    current_day = period_end - pd.Timedelta(days=1)
    while current_day.weekday() != 6:
        current_day -= pd.Timedelta(days=1)
    return current_day.normalize()


def detect_dst_events(
    timestamp_series: pd.Series,
    year: int,
    month: int,
    expected_frequency_minutes: int,
) -> dict[str, Any]:
    diffs_minutes = timestamp_series.sort_values().diff().dropna().dt.total_seconds().div(60)
    duplicated_mask = timestamp_series.duplicated(keep="first")
    duplicated_total = int(duplicated_mask.sum())
    duplicated_expected_dst = 0
    dst_forward_gap_detected = False
    dst_backward_duplicates_detected = False
    notes: list[str] = []

    if month == 3 and not diffs_minutes.empty:
        march_last_sunday = last_sunday(year, 3).date()
        forward_gap_mask = diffs_minutes == (expected_frequency_minutes + 60)
        if forward_gap_mask.any():
            previous_values = timestamp_series.sort_values().shift(1)
            current_values = timestamp_series.sort_values()
            gap_rows = pd.DataFrame({"previous": previous_values, "current": current_values, "diff": diffs_minutes})
            gap_rows = gap_rows[gap_rows["diff"] == (expected_frequency_minutes + 60)]
            if not gap_rows.empty:
                previous_ts = gap_rows.iloc[0]["previous"]
                current_ts = gap_rows.iloc[0]["current"]
                if (
                    previous_ts.date() == march_last_sunday
                    and current_ts.date() == march_last_sunday
                    and previous_ts.hour == 0
                    and current_ts.hour == 2
                ):
                    dst_forward_gap_detected = True
                    notes.append("Expected DST forward gap detected.")

    if month == 10 and duplicated_total > 0:
        october_last_sunday = last_sunday(year, 10).date()
        duplicated_values = timestamp_series[timestamp_series.duplicated(keep=False)].sort_values()
        is_expected_shape = (
            duplicated_values.nunique() == 60
            and duplicated_total == 60
            and duplicated_values.value_counts().eq(2).all()
            and duplicated_values.dt.date.eq(october_last_sunday).all()
            and duplicated_values.dt.hour.eq(1).all()
        )
        if is_expected_shape:
            duplicated_expected_dst = 60
            dst_backward_duplicates_detected = True
            notes.append("Expected DST backward duplicated hour detected.")

    return {
        "duplicated_local_timestamps_total": duplicated_total,
        "duplicated_local_timestamps_expected_dst": duplicated_expected_dst,
        "dst_forward_gap_detected": dst_forward_gap_detected,
        "dst_backward_duplicates_detected": dst_backward_duplicates_detected,
        "notes": notes,
    }


def build_dst_backward_ambiguous_mask(
    timestamp_series: pd.Series,
    year: int,
    month: int,
) -> list[bool] | None:
    if month != 10:
        return None

    october_last_sunday = last_sunday(year, 10).date()
    duplicated_values = timestamp_series[timestamp_series.duplicated(keep=False)].sort_values()
    is_expected_shape = (
        duplicated_values.nunique() == 60
        and timestamp_series.duplicated(keep="first").sum() == 60
        and duplicated_values.value_counts().eq(2).all()
        and duplicated_values.dt.date.eq(october_last_sunday).all()
        and duplicated_values.dt.hour.eq(1).all()
    )
    if not is_expected_shape:
        return None

    ambiguous_mask = pd.Series(False, index=timestamp_series.index)
    repeated_hour_mask = timestamp_series.dt.date.eq(october_last_sunday) & timestamp_series.dt.hour.eq(1)
    repeated_hour_series = timestamp_series.loc[repeated_hour_mask]
    repeated_occurrence = repeated_hour_series.groupby(repeated_hour_series).cumcount()
    ambiguous_mask.loc[repeated_occurrence.index] = repeated_occurrence.eq(0)
    return ambiguous_mask.tolist()


def create_timestamp_utc(
    df: pd.DataFrame,
    settings: RuntimeSettings,
    year: int,
    month: int,
) -> pd.Series:
    try:
        localized_timestamp = df[settings.timestamp_column].dt.tz_localize(
            settings.source_timezone,
            ambiguous=settings.ambiguous_policy,
            nonexistent=settings.nonexistent_policy,
        )
    except Exception:
        explicit_ambiguous_mask = build_dst_backward_ambiguous_mask(df[settings.timestamp_column], year, month)
        if explicit_ambiguous_mask is None:
            raise
        localized_timestamp = df[settings.timestamp_column].dt.tz_localize(
            settings.source_timezone,
            ambiguous=explicit_ambiguous_mask,
            nonexistent=settings.nonexistent_policy,
        )
    return localized_timestamp.dt.tz_convert(settings.target_timezone)


def count_sensor_status_codes(
    df: pd.DataFrame,
    sensor_columns: list[str],
    status_codes: list[str],
    batch_id: str,
    file_name: str,
    period: str,
) -> tuple[list[dict[str, Any]], int, list[str]]:
    log_rows: list[dict[str, Any]] = []
    total_non_numeric = 0
    affected_columns: list[str] = []

    for column in sensor_columns:
        column_affected = False
        for status_code in status_codes:
            count = int(df[column].eq(status_code).sum())
            if count > 0:
                log_rows.append(
                    {
                        "batch_id": batch_id,
                        "file_name": file_name,
                        "period": period,
                        "sensor_column": column,
                        "status_code": status_code,
                        "count": count,
                    }
                )
                total_non_numeric += count
                column_affected = True
        if column_affected:
            affected_columns.append(column)

    return log_rows, total_non_numeric, affected_columns


def convert_sensor_columns_to_numeric(df: pd.DataFrame, sensor_columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric_df = df.copy()
    sensor_numeric_df = numeric_df[sensor_columns].apply(pd.to_numeric, errors="coerce")
    numeric_df[sensor_columns] = sensor_numeric_df
    return numeric_df, sensor_numeric_df


def detect_constant_columns(sensor_numeric_df: pd.DataFrame) -> tuple[int, list[str]]:
    constant_columns = [
        column
        for column in sensor_numeric_df.columns
        if sensor_numeric_df[column].dropna().nunique() == 1 and sensor_numeric_df[column].notna().any()
    ]
    return len(constant_columns), constant_columns


def detect_gaps(
    timestamp_utc_series: pd.Series,
    expected_frequency_minutes: int,
) -> tuple[int, int, int]:
    unique_sorted_series = timestamp_utc_series.drop_duplicates().sort_values()
    if unique_sorted_series.empty:
        return 0, 0, 0

    diff_minutes = unique_sorted_series.diff().dropna().dt.total_seconds().div(60)
    gaps = diff_minutes[diff_minutes > expected_frequency_minutes]
    if gaps.empty:
        return 0, 0, 0

    frequency_gaps_total = int(len(gaps))
    unexpected_gap_count = int(len(gaps))
    max_gap_minutes = int(gaps.max())
    return frequency_gaps_total, unexpected_gap_count, max_gap_minutes


def calculate_expected_minutes(
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
    source_timezone: str,
    expected_frequency_minutes: int,
) -> int:
    timezone_range = pd.date_range(
        start=period_start.tz_localize(source_timezone),
        end=period_end.tz_localize(source_timezone),
        inclusive="left",
        freq=f"{expected_frequency_minutes}min",
    )
    return int(len(timezone_range))


def calculate_coverage(
    timestamp_utc_series: pd.Series,
    expected_minutes: int,
) -> tuple[float, int]:
    available_minutes = int(timestamp_utc_series.drop_duplicates().shape[0])
    missing_minutes_count = max(expected_minutes - available_minutes, 0)
    if expected_minutes == 0:
        return 0.0, missing_minutes_count
    coverage_percentage = round((available_minutes / expected_minutes) * 100, 4)
    return coverage_percentage, missing_minutes_count


def write_bronze_parquet(df: pd.DataFrame, bronze_path: Path, compression: str | None) -> None:
    bronze_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(bronze_path, index=False, compression=compression)


def validate_bronze_readback(
    bronze_path: Path,
    timestamp_local_column: str,
    timestamp_utc_column: str,
    keep_local_timestamp: bool,
) -> None:
    if not bronze_path.exists():
        raise ValueError("Bronze parquet file was not created.")

    readback_df = pd.read_parquet(bronze_path)
    if readback_df.empty:
        raise ValueError("Bronze parquet file is empty.")
    if len(readback_df.columns) == 0:
        raise ValueError("Bronze parquet file has no columns.")
    if keep_local_timestamp and timestamp_local_column not in readback_df.columns:
        raise ValueError(f"Missing required column: {timestamp_local_column}")
    if timestamp_utc_column not in readback_df.columns:
        raise ValueError(f"Missing required column: {timestamp_utc_column}")


def copy_to_quarantine(file_path: Path, quarantine_root: Path, subfolder: str) -> str:
    target_directory = quarantine_root / subfolder
    target_directory.mkdir(parents=True, exist_ok=True)
    destination_path = target_directory / file_path.name
    shutil.copy2(file_path, destination_path)
    return destination_path.as_posix()


def determine_quarantine_subfolder(reason: str) -> str:
    mapping = {
        "read_error": "read_error",
        "column_error": "column_error",
        "date_error": "date_error",
        "duplicated": "duplicated",
        "type_error": "type_error",
    }
    return mapping[reason]


def initialize_log_row(
    batch_id: str,
    processed_at: str,
    file_path: Path,
    bronze_path: Path,
    raw_sha256: str,
    year: int,
    month: int,
    period: str,
) -> dict[str, Any]:
    row = {column: "" for column in LOG_COLUMNS}
    row.update(
        {
            "batch_id": batch_id,
            "processed_at": processed_at,
            "file_name": file_path.name,
            "raw_path": file_path.as_posix(),
            "bronze_path": bronze_path.as_posix(),
            "quarantine_path": "",
            "raw_sha256": raw_sha256,
            "year": year,
            "month": f"{month:02d}",
            "period": period,
            "timestamp_local_column": "timestamp_local",
            "timestamp_utc_column": "timestamp_utc",
            "parquet_compression_codec": "",
            "action": "",
            "notes": "",
        }
    )
    return row


def join_values(values: list[str]) -> str:
    return ";".join(values)


def find_matching_bronze_record(existing_log_df: pd.DataFrame, file_name: str, raw_sha256: str) -> pd.DataFrame:
    if existing_log_df.empty:
        return existing_log_df
    return existing_log_df[
        (existing_log_df["file_name"] == file_name)
        & (existing_log_df["raw_sha256"] == raw_sha256)
        & (existing_log_df["bronze_status"].isin(SUCCESSFUL_BRONZE_STATUSES))
    ]


def evaluate_existing_bronze(
    bronze_path: Path,
    existing_log_df: pd.DataFrame,
    file_name: str,
    raw_sha256: str,
) -> tuple[str | None, str]:
    if not bronze_path.exists():
        return None, ""

    matching_log_df = find_matching_bronze_record(existing_log_df, file_name, raw_sha256)
    if not matching_log_df.empty:
        return "already_created", "Bronze parquet already exists for the same raw file hash."

    return "modified_or_unknown", "Bronze parquet exists but the current raw file hash does not match a previous successful record."


def build_failure_result(
    row: dict[str, Any],
    raw_status: str,
    bronze_status: str,
    action: str,
    notes: list[str],
    quarantine_path: str = "",
) -> dict[str, Any]:
    row["raw_status"] = raw_status
    row["bronze_status"] = bronze_status
    row["action"] = action
    row["quarantine_path"] = quarantine_path
    row["notes"] = " | ".join(notes)
    return row


def process_file(
    file_path: Path,
    batch_id: str,
    processed_at: str,
    paths: RuntimePaths,
    settings: RuntimeSettings,
    existing_log_df: pd.DataFrame,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    process_start = time.perf_counter()
    logging.info("Processing file: %s", file_path.name)

    year, month, period = extract_period_from_filename(file_path.name)
    period_start, period_end = compute_period_bounds(year, month)
    bronze_path = paths.bronze_path / file_path.with_suffix(".parquet").name
    raw_sha256 = calculate_sha256(file_path, settings.hash_chunk_size)
    row = initialize_log_row(batch_id, processed_at, file_path, bronze_path, raw_sha256, year, month, period)
    row["expected_period_start"] = format_timestamp(period_start)
    row["expected_period_end"] = format_timestamp(period_end)
    row["parquet_compression_codec"] = compression_label(settings.parquet_compression)
    sensor_status_rows: list[dict[str, Any]] = []
    notes: list[str] = []

    existing_bronze_state, existing_bronze_note = evaluate_existing_bronze(
        bronze_path=bronze_path,
        existing_log_df=existing_log_df,
        file_name=file_path.name,
        raw_sha256=raw_sha256,
    )
    if existing_bronze_state == "already_created":
        notes.append(existing_bronze_note)
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["already_validated"],
            bronze_status=BRONZE_STATUS["already_created"],
            action=ACTION["skip"],
            notes=notes,
        )
        logging.info("Status: %s", result["bronze_status"])
        return result, sensor_status_rows

    if existing_bronze_state == "modified_or_unknown":
        notes.append(existing_bronze_note)
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["modified_raw_file"],
            bronze_status=BRONZE_STATUS["already_created"],
            action=ACTION["review"],
            notes=notes,
        )
        logging.warning("Status: %s", result["raw_status"])
        return result, sensor_status_rows

    try:
        df = read_excel_file(file_path)
    except Exception as exc:  # noqa: BLE001
        notes.append(f"Excel read failed: {exc}")
        quarantine_file_path = copy_to_quarantine(
            file_path=file_path,
            quarantine_root=paths.quarantine_path,
            subfolder=determine_quarantine_subfolder("read_error"),
        )
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["error_read"],
            bronze_status=BRONZE_STATUS["not_created"],
            action=ACTION["quarantine"],
            notes=notes,
            quarantine_path=quarantine_file_path,
        )
        logging.error("File sent to quarantine: %s", quarantine_file_path)
        return result, sensor_status_rows

    row["rows_original"] = int(len(df))
    row["columns_original"] = int(len(df.columns))
    logging.info("Period detected: %s", period)
    logging.info("Rows loaded: %s | Columns loaded: %s", row["rows_original"], row["columns_original"])

    if df.empty or len(df.columns) == 0:
        notes.append("The Excel file is empty or has no columns.")
        quarantine_file_path = copy_to_quarantine(
            file_path=file_path,
            quarantine_root=paths.quarantine_path,
            subfolder=determine_quarantine_subfolder("read_error"),
        )
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["error_structure"],
            bronze_status=BRONZE_STATUS["not_created"],
            action=ACTION["quarantine"],
            notes=notes,
            quarantine_path=quarantine_file_path,
        )
        logging.error("Status: %s", result["raw_status"])
        return result, sensor_status_rows

    df = clean_blank_strings(df)

    try:
        df, timestamp_column_original = identify_and_rename_timestamp_column(df, settings.timestamp_column)
    except ValueError as exc:
        notes.append(str(exc))
        quarantine_file_path = copy_to_quarantine(
            file_path=file_path,
            quarantine_root=paths.quarantine_path,
            subfolder=determine_quarantine_subfolder("column_error"),
        )
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["error_columns"],
            bronze_status=BRONZE_STATUS["not_created"],
            action=ACTION["quarantine"],
            notes=notes,
            quarantine_path=quarantine_file_path,
        )
        logging.error("Status: %s", result["raw_status"])
        return result, sensor_status_rows

    row["timestamp_column_original"] = timestamp_column_original

    normalized_columns, columns_renamed_count, duplicated_columns_count = normalize_column_names(
        [str(column) for column in df.columns]
    )
    df.columns = normalized_columns
    row["columns_renamed_count"] = columns_renamed_count
    row["duplicated_columns_count"] = duplicated_columns_count

    df, empty_columns_removed = safe_remove_empty_extra_columns(df, settings.expected_columns)
    row["empty_columns_removed"] = empty_columns_removed

    if len(df.columns) != settings.expected_columns:
        notes.append(
            f"Unexpected number of columns after safe cleanup: {len(df.columns)}. Expected {settings.expected_columns}."
        )
        quarantine_file_path = copy_to_quarantine(
            file_path=file_path,
            quarantine_root=paths.quarantine_path,
            subfolder=determine_quarantine_subfolder("column_error"),
        )
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["error_columns"],
            bronze_status=BRONZE_STATUS["not_created"],
            action=ACTION["quarantine"],
            notes=notes,
            quarantine_path=quarantine_file_path,
        )
        logging.error("Status: %s", result["raw_status"])
        return result, sensor_status_rows

    df, empty_rows_removed = drop_empty_rows(df)
    row["rows_after_empty_drop"] = int(len(df))
    row["empty_rows_removed"] = empty_rows_removed
    logging.info("Empty rows removed: %s", empty_rows_removed)

    df, invalid_timestamp_rows_removed = parse_timestamp_local(df, settings.timestamp_column)
    row["invalid_timestamp_rows_removed"] = invalid_timestamp_rows_removed
    row["timestamp_ok"] = bool(len(df) > 0)
    logging.info("Invalid timestamp rows removed: %s", invalid_timestamp_rows_removed)

    if len(df) == 0:
        notes.append("No valid timestamps remained after parsing.")
        quarantine_file_path = copy_to_quarantine(
            file_path=file_path,
            quarantine_root=paths.quarantine_path,
            subfolder=determine_quarantine_subfolder("date_error"),
        )
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["error_timestamp"],
            bronze_status=BRONZE_STATUS["not_created"],
            action=ACTION["quarantine"],
            notes=notes,
            quarantine_path=quarantine_file_path,
        )
        logging.error("Status: %s", result["raw_status"])
        return result, sensor_status_rows

    row["min_timestamp_local_before_filter"] = format_timestamp(df[settings.timestamp_column].min())
    row["max_timestamp_local_before_filter"] = format_timestamp(df[settings.timestamp_column].max())

    df, rows_outside_period_removed = filter_monthly_interval(df, settings.timestamp_column, period_start, period_end)
    row["rows_outside_period_removed"] = rows_outside_period_removed
    logging.info("Rows outside period removed: %s", rows_outside_period_removed)

    if len(df) == 0:
        notes.append("No valid rows remained after applying the monthly interval filter.")
        quarantine_file_path = copy_to_quarantine(
            file_path=file_path,
            quarantine_root=paths.quarantine_path,
            subfolder=determine_quarantine_subfolder("date_error"),
        )
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["error_no_valid_rows"],
            bronze_status=BRONZE_STATUS["not_created"],
            action=ACTION["quarantine"],
            notes=notes,
            quarantine_path=quarantine_file_path,
        )
        logging.error("Status: %s", result["raw_status"])
        return result, sensor_status_rows

    df = df.sort_values(by=settings.timestamp_column).reset_index(drop=True)
    row["min_timestamp_local_after_filter"] = format_timestamp(df[settings.timestamp_column].min())
    row["max_timestamp_local_after_filter"] = format_timestamp(df[settings.timestamp_column].max())
    row["dates_ok"] = bool(df[settings.timestamp_column].min() >= period_start and df[settings.timestamp_column].max() < period_end)

    if len(df) < settings.min_valid_rows:
        notes.append(
            f"Only {len(df)} rows remained after technical cleanup. Minimum expected threshold is {settings.min_valid_rows}."
        )
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["error_period_mismatch"],
            bronze_status=BRONZE_STATUS["not_created"],
            action=ACTION["review"],
            notes=notes,
        )
        logging.warning("Status: %s", result["raw_status"])
        return result, sensor_status_rows

    dst_info = detect_dst_events(df[settings.timestamp_column], year, month, settings.expected_frequency_minutes)
    row["duplicated_local_timestamps_total"] = dst_info["duplicated_local_timestamps_total"]
    row["duplicated_local_timestamps_expected_dst"] = dst_info["duplicated_local_timestamps_expected_dst"]
    row["dst_forward_gap_detected"] = dst_info["dst_forward_gap_detected"]
    row["dst_backward_duplicates_detected"] = dst_info["dst_backward_duplicates_detected"]
    notes.extend(dst_info["notes"])

    unexpected_local_duplicates = (
        int(row["duplicated_local_timestamps_total"]) - int(row["duplicated_local_timestamps_expected_dst"])
    )
    if unexpected_local_duplicates > 0:
        notes.append(f"Unexpected duplicated local timestamps detected: {unexpected_local_duplicates}.")
        quarantine_file_path = copy_to_quarantine(
            file_path=file_path,
            quarantine_root=paths.quarantine_path,
            subfolder=determine_quarantine_subfolder("duplicated"),
        )
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["error_dates"],
            bronze_status=BRONZE_STATUS["not_created"],
            action=ACTION["quarantine"],
            notes=notes,
            quarantine_path=quarantine_file_path,
        )
        logging.error("Status: %s", result["raw_status"])
        return result, sensor_status_rows

    sensor_columns = [column for column in df.columns if column != settings.timestamp_column]
    if len(sensor_columns) != settings.expected_columns - 1:
        notes.append(
            f"Unexpected number of sensor columns: {len(sensor_columns)}. Expected {settings.expected_columns - 1}."
        )
        quarantine_file_path = copy_to_quarantine(
            file_path=file_path,
            quarantine_root=paths.quarantine_path,
            subfolder=determine_quarantine_subfolder("column_error"),
        )
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["error_columns"],
            bronze_status=BRONZE_STATUS["not_created"],
            action=ACTION["quarantine"],
            notes=notes,
            quarantine_path=quarantine_file_path,
        )
        logging.error("Status: %s", result["raw_status"])
        return result, sensor_status_rows

    sensor_status_rows, non_numeric_values_total, columns_with_non_numeric_values = count_sensor_status_codes(
        df=df,
        sensor_columns=sensor_columns,
        status_codes=settings.sensor_status_codes,
        batch_id=batch_id,
        file_name=file_path.name,
        period=period,
    )

    numeric_df, sensor_numeric_df = convert_sensor_columns_to_numeric(df, sensor_columns)
    row["non_numeric_values_total"] = non_numeric_values_total
    row["columns_with_non_numeric_values"] = join_values(columns_with_non_numeric_values)
    logging.info("Non numeric values converted to NaN: %s", non_numeric_values_total)

    full_nan_sensor_count = int(sensor_numeric_df.isna().all().sum())
    row["full_nan_sensor_count"] = full_nan_sensor_count
    if full_nan_sensor_count == len(sensor_columns):
        notes.append("All sensor columns became fully NaN after numeric conversion.")
        quarantine_file_path = copy_to_quarantine(
            file_path=file_path,
            quarantine_root=paths.quarantine_path,
            subfolder=determine_quarantine_subfolder("type_error"),
        )
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["error_types"],
            bronze_status=BRONZE_STATUS["not_created"],
            action=ACTION["quarantine"],
            notes=notes,
            quarantine_path=quarantine_file_path,
        )
        logging.error("Status: %s", result["raw_status"])
        return result, sensor_status_rows

    if full_nan_sensor_count > 0:
        notes.append(f"Full NaN sensor columns detected: {full_nan_sensor_count}.")

    constant_columns_count, constant_columns_list = detect_constant_columns(sensor_numeric_df)
    row["constant_columns_count"] = constant_columns_count
    row["constant_columns_list"] = join_values(constant_columns_list)
    if constant_columns_count > 0:
        notes.append(f"Constant sensor columns detected: {constant_columns_count}.")

    try:
        numeric_df[settings.timestamp_utc_column] = create_timestamp_utc(numeric_df, settings, year, month)
    except Exception as exc:  # noqa: BLE001
        notes.append(f"Timestamp UTC conversion failed: {exc}")
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["review_required"],
            bronze_status=BRONZE_STATUS["not_created"],
            action=ACTION["review"],
            notes=notes,
        )
        logging.error("Status: %s", result["raw_status"])
        return result, sensor_status_rows

    duplicated_utc_timestamps_total = int(numeric_df[settings.timestamp_utc_column].duplicated().sum())
    row["duplicated_utc_timestamps_total"] = duplicated_utc_timestamps_total
    if duplicated_utc_timestamps_total > 0:
        notes.append(f"Duplicated UTC timestamps detected: {duplicated_utc_timestamps_total}.")
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["review_required"],
            bronze_status=BRONZE_STATUS["not_created"],
            action=ACTION["review"],
            notes=notes,
        )
        logging.error("Status: %s", result["raw_status"])
        return result, sensor_status_rows

    row["min_timestamp_utc"] = format_timestamp(numeric_df[settings.timestamp_utc_column].min())
    row["max_timestamp_utc"] = format_timestamp(numeric_df[settings.timestamp_utc_column].max())

    expected_minutes = calculate_expected_minutes(
        period_start=period_start,
        period_end=period_end,
        source_timezone=settings.source_timezone,
        expected_frequency_minutes=settings.expected_frequency_minutes,
    )
    row["expected_minutes"] = expected_minutes

    coverage_percentage, missing_minutes_count = calculate_coverage(
        timestamp_utc_series=numeric_df[settings.timestamp_utc_column],
        expected_minutes=expected_minutes,
    )
    row["coverage_percentage"] = coverage_percentage
    row["missing_minutes_count"] = missing_minutes_count

    frequency_gaps_total, unexpected_gap_count, max_gap_minutes = detect_gaps(
        timestamp_utc_series=numeric_df[settings.timestamp_utc_column],
        expected_frequency_minutes=settings.expected_frequency_minutes,
    )
    row["frequency_gaps_total"] = frequency_gaps_total
    row["unexpected_gap_count"] = unexpected_gap_count
    row["max_gap_minutes"] = max_gap_minutes
    if unexpected_gap_count > 0:
        notes.append(f"Unexpected UTC gaps detected: {unexpected_gap_count}.")

    expected_last_local = period_end - pd.Timedelta(minutes=settings.expected_frequency_minutes)
    month_end_incomplete = bool(numeric_df[settings.timestamp_column].max() < expected_last_local)
    row["month_end_incomplete"] = month_end_incomplete
    if month_end_incomplete:
        notes.append("Month end is incomplete after monthly interval filtering.")

    if settings.keep_local_timestamp:
        final_columns = [settings.timestamp_column, settings.timestamp_utc_column, *sensor_columns]
    else:
        final_columns = [settings.timestamp_utc_column, *sensor_columns]

    bronze_df = numeric_df[final_columns].copy()
    row["rows_bronze"] = int(len(bronze_df))
    row["columns_bronze"] = int(len(bronze_df.columns))

    nulls_total = int(bronze_df.isna().sum().sum())
    row["nulls_total"] = nulls_total
    total_cells = int(bronze_df.shape[0] * bronze_df.shape[1]) if not bronze_df.empty else 0
    row["nulls_percentage"] = round((nulls_total / total_cells) * 100, 4) if total_cells else 0.0

    sensor_null_percentage = sensor_numeric_df.isna().mean().mul(100)
    row["worst_null_sensor"] = str(sensor_null_percentage.idxmax()) if not sensor_null_percentage.empty else ""
    row["max_null_percentage_sensor"] = round(float(sensor_null_percentage.max()), 4) if not sensor_null_percentage.empty else 0.0

    if row["rows_bronze"] == 0:
        notes.append("No rows remain in bronze output after technical normalization.")
        quarantine_file_path = copy_to_quarantine(
            file_path=file_path,
            quarantine_root=paths.quarantine_path,
            subfolder=determine_quarantine_subfolder("date_error"),
        )
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["error_no_valid_rows"],
            bronze_status=BRONZE_STATUS["not_created"],
            action=ACTION["quarantine"],
            notes=notes,
            quarantine_path=quarantine_file_path,
        )
        logging.error("Status: %s", result["raw_status"])
        return result, sensor_status_rows

    try:
        write_bronze_parquet(bronze_df, bronze_path, settings.parquet_compression)
        if settings.validate_bronze_readback:
            validate_bronze_readback(
                bronze_path=bronze_path,
                timestamp_local_column=settings.timestamp_column,
                timestamp_utc_column=settings.timestamp_utc_column,
                keep_local_timestamp=settings.keep_local_timestamp,
            )
    except Exception as exc:  # noqa: BLE001
        notes.append(f"Bronze parquet creation or readback validation failed: {exc}")
        if bronze_path.exists():
            bronze_path.unlink(missing_ok=True)
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        result = build_failure_result(
            row=row,
            raw_status=RAW_STATUS["review_required"],
            bronze_status=BRONZE_STATUS["error_readback"],
            action=ACTION["review"],
            notes=notes,
        )
        logging.error("Status: %s", result["bronze_status"])
        return result, sensor_status_rows

    warning_detected = any(
        [
            int(row["empty_rows_removed"] or 0) > 0,
            int(row["invalid_timestamp_rows_removed"] or 0) > 0,
            int(row["rows_outside_period_removed"] or 0) > 0,
            int(row["non_numeric_values_total"] or 0) > 0,
            bool(row["dst_forward_gap_detected"]),
            bool(row["dst_backward_duplicates_detected"]),
            int(row["frequency_gaps_total"] or 0) > 0,
            bool(row["month_end_incomplete"]),
            int(row["full_nan_sensor_count"] or 0) > 0,
            int(row["constant_columns_count"] or 0) > 0,
        ]
    )

    row["raw_status"] = RAW_STATUS["validated_with_warnings"] if warning_detected else RAW_STATUS["validated"]
    row["bronze_status"] = (
        BRONZE_STATUS["created_with_warnings"] if warning_detected else BRONZE_STATUS["created"]
    )
    row["action"] = ACTION["create"]
    row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
    row["notes"] = " | ".join(notes)

    logging.info("Bronze parquet created: %s", bronze_path.as_posix())
    logging.info("Status: %s", row["bronze_status"])
    return row, sensor_status_rows


def print_summary(
    batch_id: str,
    current_batch_df: pd.DataFrame,
    log_path: Path,
    sensor_status_log_path: Path,
    sensor_status_rows_count: int,
    parquet_compression: str | None,
) -> None:
    total_empty_rows_removed = int(pd.to_numeric(current_batch_df["empty_rows_removed"], errors="coerce").fillna(0).sum())
    total_invalid_timestamp_rows_removed = int(
        pd.to_numeric(current_batch_df["invalid_timestamp_rows_removed"], errors="coerce").fillna(0).sum()
    )
    total_rows_outside_period_removed = int(
        pd.to_numeric(current_batch_df["rows_outside_period_removed"], errors="coerce").fillna(0).sum()
    )
    total_non_numeric_values = int(
        pd.to_numeric(current_batch_df["non_numeric_values_total"], errors="coerce").fillna(0).sum()
    )

    bronze_created = int(current_batch_df["bronze_status"].eq(BRONZE_STATUS["created"]).sum())
    bronze_created_with_warnings = int(
        current_batch_df["bronze_status"].eq(BRONZE_STATUS["created_with_warnings"]).sum()
    )
    already_created = int(current_batch_df["bronze_status"].eq(BRONZE_STATUS["already_created"]).sum())
    sent_to_quarantine = int(current_batch_df["action"].eq(ACTION["quarantine"]).sum())
    review_manually = int(current_batch_df["action"].eq(ACTION["review"]).sum())

    print("Raw to bronze process completed.")
    print()
    print(f"Batch ID: {batch_id}")
    print()
    print(f"Files detected in raw: {len(current_batch_df)}")
    print(f"Bronze created: {bronze_created}")
    print(f"Bronze created with warnings: {bronze_created_with_warnings}")
    print(f"Already created / skipped: {already_created}")
    print(f"Sent to quarantine: {sent_to_quarantine}")
    print(f"Review manually: {review_manually}")
    print()
    print(f"Parquet compression codec: {compression_label(parquet_compression)}")
    print(f"Sensor status events logged: {sensor_status_rows_count}")
    print()
    print(f"Total empty rows removed: {total_empty_rows_removed}")
    print(f"Total invalid timestamp rows removed: {total_invalid_timestamp_rows_removed}")
    print(f"Total rows outside period removed: {total_rows_outside_period_removed}")
    print(f"Total non numeric values converted to NaN: {total_non_numeric_values}")
    print()
    print("Logs updated:")
    print(log_path.as_posix())
    if sensor_status_rows_count > 0:
        print(sensor_status_log_path.as_posix())


def main() -> None:
    setup_logging()

    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "config" / "config.yaml"
    config = load_config(config_path)
    paths = resolve_paths(config)
    settings = load_settings(config)

    batch_id = generate_batch_id(settings.batch_prefix)
    processed_at = datetime.now().strftime(settings.timestamp_format)
    raw_files = list_raw_excel_files(paths.raw_excel_path)
    existing_log_df = load_existing_log(paths.log_path, LOG_COLUMNS)

    rows: list[dict[str, Any]] = []
    sensor_status_rows: list[dict[str, Any]] = []

    for file_path in raw_files:
        row, current_sensor_status_rows = process_file(
            file_path=file_path,
            batch_id=batch_id,
            processed_at=processed_at,
            paths=paths,
            settings=settings,
            existing_log_df=existing_log_df,
        )
        rows.append(row)
        sensor_status_rows.extend(current_sensor_status_rows)

    current_batch_df = append_log(paths.log_path, rows, LOG_COLUMNS)
    if settings.generate_sensor_status_log and sensor_status_rows:
        append_sensor_status_log(paths.sensor_status_log_path, sensor_status_rows)

    print_summary(
        batch_id=batch_id,
        current_batch_df=current_batch_df,
        log_path=paths.log_path,
        sensor_status_log_path=paths.sensor_status_log_path,
        sensor_status_rows_count=len(sensor_status_rows),
        parquet_compression=settings.parquet_compression,
    )


if __name__ == "__main__":
    main()
