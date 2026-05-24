from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


CLEANING_STATUS = {
    "created": "SILVER_CREATED",
    "created_with_warnings": "SILVER_CREATED_WITH_WARNINGS",
    "not_created": "SILVER_NOT_CREATED",
    "review_required": "REVIEW_REQUIRED",
    "skipped": "SKIPPED",
}

CLEANING_ACTION = {
    "create": "CREATE_SILVER_CLEANED",
    "review": "REVIEW_MANUALLY",
    "skip": "SKIP",
}

LOG_COLUMNS = [
    "batch_id",
    "processed_at",
    "file_name",
    "bronze_path",
    "silver_path",
    "period",
    "rows_bronze",
    "rows_silver",
    "columns_bronze",
    "columns_silver",
    "timestamp_reference",
    "timestamp_sorted",
    "timestamp_was_sorted",
    "duplicated_timestamp_utc_before",
    "exact_duplicate_rows_removed",
    "conflicting_duplicate_timestamps",
    "conflicting_duplicate_rows_resolved",
    "conflicting_duplicate_percentage",
    "duplicate_resolution_policy",
    "duplicate_warning_triggered",
    "duplicated_timestamp_utc_after",
    "inf_values_found",
    "inf_values_replaced",
    "nulls_total",
    "nulls_percentage",
    "full_nan_columns_count",
    "full_nan_columns_list",
    "max_null_percentage_sensor",
    "worst_null_sensor",
    "constant_columns_count",
    "constant_columns_list",
    "zero_only_columns_count",
    "zero_only_columns_list",
    "unexpected_gap_count",
    "max_gap_minutes",
    "total_missing_minutes",
    "coverage_percentage",
    "month_end_incomplete",
    "incomplete_reason",
    "schema_ok",
    "missing_columns",
    "extra_columns",
    "duplicated_columns_count",
    "columns_reordered",
    "silver_readback_ok",
    "parquet_compression_codec",
    "cleaning_status",
    "cleaning_action",
    "processing_time_seconds",
    "notes",
]


@dataclass(frozen=True)
class RuntimePaths:
    bronze_path: Path
    silver_path: Path
    log_path: Path


@dataclass(frozen=True)
class RuntimeSettings:
    batch_prefix: str
    timestamp_format: str
    timestamp_reference: str
    local_timestamp_column: str
    expected_frequency_minutes: int
    reprocess_existing_outputs: bool
    schema_reference_mode: str
    duplicate_conflict_policy: str
    duplicate_conflict_fallback: str
    min_numeric_values_for_duplicate_score: int
    duplicate_warning_threshold_count: int
    duplicate_warning_threshold_percentage: float
    duplicate_critical_threshold_percentage: float
    gap_warning_minutes: int
    gap_critical_minutes: int
    gap_warning_count: int
    allow_incomplete_latest_period: bool
    latest_period_policy: str
    latest_period_requires_current_calendar_month: bool
    preserve_constant_columns: bool
    preserve_zero_only_columns: bool
    preserve_full_nan_columns: bool
    preserve_outliers: bool
    validate_silver_readback: bool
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
        bronze_path=datalake_path / config["bronze"]["parquet_monthly"],
        silver_path=datalake_path / config["silver"]["cleaned_monthly"],
        log_path=datalake_path / config["logs"]["bronze_to_silver"],
    )


def load_settings(config: dict[str, Any]) -> RuntimeSettings:
    project = config.get("project", {})
    parquet = config.get("parquet", {})
    silver_cleaning = config["silver_cleaning"]
    return RuntimeSettings(
        batch_prefix=project.get("batch_prefix", "LOT"),
        timestamp_format=project.get("timestamp_format", "%Y-%m-%d %H:%M:%S"),
        timestamp_reference=silver_cleaning["timestamp_reference"],
        local_timestamp_column=silver_cleaning["local_timestamp_column"],
        expected_frequency_minutes=int(silver_cleaning["expected_frequency_minutes"]),
        reprocess_existing_outputs=bool(silver_cleaning.get("reprocess_existing_outputs", True)),
        schema_reference_mode=silver_cleaning.get("schema_reference_mode", "first_bronze_file"),
        duplicate_conflict_policy=silver_cleaning["duplicate_conflict_policy"],
        duplicate_conflict_fallback=silver_cleaning["duplicate_conflict_fallback"],
        min_numeric_values_for_duplicate_score=int(silver_cleaning.get("min_numeric_values_for_duplicate_score", 3)),
        duplicate_warning_threshold_count=int(silver_cleaning["duplicate_warning_threshold_count"]),
        duplicate_warning_threshold_percentage=float(silver_cleaning["duplicate_warning_threshold_percentage"]),
        duplicate_critical_threshold_percentage=float(silver_cleaning["duplicate_critical_threshold_percentage"]),
        gap_warning_minutes=int(silver_cleaning["gap_warning_minutes"]),
        gap_critical_minutes=int(silver_cleaning["gap_critical_minutes"]),
        gap_warning_count=int(silver_cleaning["gap_warning_count"]),
        allow_incomplete_latest_period=bool(silver_cleaning["allow_incomplete_latest_period"]),
        latest_period_policy=silver_cleaning["latest_period_policy"],
        latest_period_requires_current_calendar_month=bool(
            silver_cleaning["latest_period_requires_current_calendar_month"]
        ),
        preserve_constant_columns=bool(silver_cleaning["preserve_constant_columns"]),
        preserve_zero_only_columns=bool(silver_cleaning["preserve_zero_only_columns"]),
        preserve_full_nan_columns=bool(silver_cleaning["preserve_full_nan_columns"]),
        preserve_outliers=bool(silver_cleaning["preserve_outliers"]),
        validate_silver_readback=bool(silver_cleaning["validate_silver_readback"]),
        parquet_compression=normalize_compression(parquet.get("compression_codec", "snappy")),
    )


def generate_batch_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def list_bronze_files(bronze_path: Path) -> list[Path]:
    return sorted(file_path for file_path in bronze_path.glob("*.parquet") if file_path.is_file())


def extract_period_from_filename(file_name: str) -> tuple[int, int, str]:
    match = re.fullmatch(r"^TG_SENSORES_(\d{4})_(\d{2})\.parquet$", file_name)
    if match is None:
        raise ValueError(f"Unexpected bronze file name format: {file_name}")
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


def load_existing_log(log_path: Path) -> pd.DataFrame:
    if not log_path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)

    log_df = pd.read_csv(log_path, dtype=str)
    for column in LOG_COLUMNS:
        if column not in log_df.columns:
            log_df[column] = pd.NA
    return log_df[LOG_COLUMNS]


def append_log(log_path: Path, rows: list[dict[str, Any]]) -> pd.DataFrame:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing_log_df = load_existing_log(log_path)
    new_log_df = pd.DataFrame(rows, columns=LOG_COLUMNS)
    combined_df = pd.concat([existing_log_df, new_log_df], ignore_index=True)
    combined_df.to_csv(log_path, index=False)
    return new_log_df


def detect_latest_available_period(bronze_files: list[Path]) -> tuple[int, int] | None:
    if not bronze_files:
        return None
    periods = [extract_period_from_filename(file_path.name)[:2] for file_path in bronze_files]
    return max(periods)


def is_current_calendar_period(year: int, month: int) -> bool:
    now = datetime.now()
    return year == now.year and month == now.month


def read_bronze_parquet(file_path: Path) -> pd.DataFrame:
    return pd.read_parquet(file_path)


def validate_schema(
    df: pd.DataFrame,
    settings: RuntimeSettings,
    expected_columns: list[str] | None,
) -> tuple[bool, list[str], list[str], int, bool]:
    missing_columns: list[str] = []
    extra_columns: list[str] = []
    duplicated_columns_count = int(pd.Index(df.columns).duplicated().sum())
    columns_reordered = False

    if settings.timestamp_reference not in df.columns:
        missing_columns.append(settings.timestamp_reference)
    if settings.local_timestamp_column not in df.columns:
        missing_columns.append(settings.local_timestamp_column)

    extra_columns.extend(
        [
            str(column)
            for column in df.columns
            if str(column).startswith("__index_level_") or str(column).lower() in {"index", "unnamed_0"}
        ]
    )

    if expected_columns:
        missing_from_reference = [column for column in expected_columns if column not in df.columns]
        extra_from_reference = [str(column) for column in df.columns if column not in expected_columns]
        missing_columns.extend(column for column in missing_from_reference if column not in missing_columns)
        extra_columns.extend(column for column in extra_from_reference if column not in extra_columns)
        columns_reordered = list(df.columns) != expected_columns

    schema_ok = not missing_columns and not extra_columns and duplicated_columns_count == 0
    return schema_ok, missing_columns, extra_columns, duplicated_columns_count, columns_reordered


def sort_by_timestamp(df: pd.DataFrame, timestamp_col: str) -> tuple[pd.DataFrame, bool]:
    timestamp_was_sorted = bool(df[timestamp_col].is_monotonic_increasing)
    if timestamp_was_sorted:
        return df, False
    sorted_df = df.sort_values(by=timestamp_col, kind="mergesort").reset_index(drop=True)
    return sorted_df, True


def detect_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    duplicated_mask = df.duplicated(keep="first")
    exact_duplicate_rows_removed = int(duplicated_mask.sum())
    if exact_duplicate_rows_removed == 0:
        return df, 0
    cleaned_df = df.loc[~duplicated_mask].reset_index(drop=True)
    return cleaned_df, exact_duplicate_rows_removed


def compute_duplicate_coherence_score(
    candidate_row: pd.Series,
    previous_row: pd.Series | None,
    next_row: pd.Series | None,
    numeric_columns: list[str],
    min_numeric_values_for_score: int,
) -> float:
    score_parts: list[float] = []
    comparable_values = 0

    for reference_row in (previous_row, next_row):
        if reference_row is None:
            continue
        candidate_values = pd.to_numeric(candidate_row[numeric_columns], errors="coerce")
        reference_values = pd.to_numeric(reference_row[numeric_columns], errors="coerce")
        diff_values = (candidate_values - reference_values).abs()
        diff_values = diff_values.dropna()
        if not diff_values.empty:
            comparable_values += int(diff_values.shape[0])
            score_parts.append(float(diff_values.mean()))

    if not score_parts or comparable_values < min_numeric_values_for_score:
        return math.inf
    return float(sum(score_parts))


def resolve_conflicting_timestamp_duplicates(
    df: pd.DataFrame,
    timestamp_col: str,
    numeric_columns: list[str],
    policy: str,
    fallback: str,
    min_numeric_values_for_score: int,
) -> tuple[pd.DataFrame, int, int, str, bool]:
    duplicated_groups = df[df.duplicated(subset=[timestamp_col], keep=False)].groupby(timestamp_col, sort=False)
    if duplicated_groups.ngroups == 0:
        return df, 0, 0, policy, False

    resolved_df = df.copy()
    indexes_to_drop: list[int] = []
    conflicting_duplicate_timestamps = 0
    conflicting_duplicate_rows_resolved = 0
    fallback_used = False

    for _, group_df in duplicated_groups:
        if len(group_df) <= 1:
            continue

        conflicting_duplicate_timestamps += 1
        group_indexes = list(group_df.index)
        previous_index = group_indexes[0] - 1 if group_indexes[0] > 0 else None
        next_index = group_indexes[-1] + 1 if group_indexes[-1] < len(resolved_df) - 1 else None
        previous_row = resolved_df.loc[previous_index] if previous_index is not None else None
        next_row = resolved_df.loc[next_index] if next_index is not None else None

        best_index = group_indexes[0]
        best_score = math.inf
        if policy == "keep_most_coherent":
            for current_index in group_indexes:
                candidate_row = resolved_df.loc[current_index]
                score = compute_duplicate_coherence_score(
                    candidate_row,
                    previous_row,
                    next_row,
                    numeric_columns,
                    min_numeric_values_for_score,
                )
                if score < best_score:
                    best_index = current_index
                    best_score = score

        if math.isinf(best_score):
            fallback_used = True
            if fallback == "keep_first":
                best_index = group_indexes[0]

        for current_index in group_indexes:
            if current_index != best_index:
                indexes_to_drop.append(current_index)
                conflicting_duplicate_rows_resolved += 1

    if indexes_to_drop:
        resolved_df = resolved_df.drop(index=indexes_to_drop).reset_index(drop=True)

    resolution_policy_used = policy
    if fallback_used:
        resolution_policy_used = f"{policy}+{fallback}"

    return (
        resolved_df,
        conflicting_duplicate_timestamps,
        conflicting_duplicate_rows_resolved,
        resolution_policy_used,
        fallback_used,
    )


def replace_inf_with_nan(df: pd.DataFrame, numeric_columns: list[str]) -> tuple[pd.DataFrame, int]:
    cleaned_df = df.copy()
    if not numeric_columns:
        return cleaned_df, 0
    inf_mask = np.isinf(cleaned_df[numeric_columns].to_numpy(dtype=float, copy=True))
    inf_values_found = int(inf_mask.sum())
    if inf_values_found > 0:
        cleaned_df[numeric_columns] = cleaned_df[numeric_columns].replace([np.inf, -np.inf], np.nan)
    return cleaned_df, inf_values_found


def detect_full_nan_columns(df: pd.DataFrame, data_columns: list[str]) -> tuple[int, list[str]]:
    full_nan_columns = [column for column in data_columns if df[column].isna().all()]
    return len(full_nan_columns), full_nan_columns


def detect_constant_columns(df: pd.DataFrame, data_columns: list[str]) -> tuple[int, list[str]]:
    constant_columns = [
        column for column in data_columns if df[column].dropna().nunique() == 1 and df[column].notna().any()
    ]
    return len(constant_columns), constant_columns


def detect_zero_only_columns(df: pd.DataFrame, data_columns: list[str]) -> tuple[int, list[str]]:
    zero_only_columns: list[str] = []
    for column in data_columns:
        non_null_values = df[column].dropna()
        if not non_null_values.empty and (non_null_values == 0).all():
            zero_only_columns.append(column)
    return len(zero_only_columns), zero_only_columns


def analyze_nulls(df: pd.DataFrame, data_columns: list[str]) -> tuple[int, float, float, str]:
    nulls_total = int(df[data_columns].isna().sum().sum())
    total_cells = int(df[data_columns].shape[0] * df[data_columns].shape[1]) if data_columns else 0
    nulls_percentage = round((nulls_total / total_cells) * 100, 4) if total_cells else 0.0

    if not data_columns:
        return nulls_total, nulls_percentage, 0.0, ""

    null_percentage_by_sensor = df[data_columns].isna().mean().mul(100)
    worst_null_sensor = str(null_percentage_by_sensor.idxmax()) if not null_percentage_by_sensor.empty else ""
    max_null_percentage_sensor = (
        round(float(null_percentage_by_sensor.max()), 4) if not null_percentage_by_sensor.empty else 0.0
    )
    return nulls_total, nulls_percentage, max_null_percentage_sensor, worst_null_sensor


def detect_temporal_gaps(
    timestamp_series: pd.Series,
    expected_frequency_minutes: int,
) -> tuple[int, int, int, float]:
    unique_sorted_series = timestamp_series.drop_duplicates().sort_values()
    if unique_sorted_series.empty:
        return 0, 0, 0, 0.0

    diff_minutes = unique_sorted_series.diff().dropna().dt.total_seconds().div(60)
    gap_series = diff_minutes[diff_minutes > expected_frequency_minutes]
    if gap_series.empty:
        return 0, 0, 0, 0.0

    unexpected_gap_count = int(len(gap_series))
    max_gap_minutes = int(gap_series.max())
    total_missing_minutes = int(((gap_series / expected_frequency_minutes) - 1).sum())
    return unexpected_gap_count, max_gap_minutes, total_missing_minutes, float(gap_series.max())


def calculate_expected_minutes(
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
    timestamp_series: pd.Series,
    expected_frequency_minutes: int,
) -> int:
    if timestamp_series.dt.tz is None:
        return int(((period_end - period_start).total_seconds() / 60) / expected_frequency_minutes)

    full_range = pd.date_range(
        start=period_start.tz_localize(timestamp_series.dt.tz),
        end=period_end.tz_localize(timestamp_series.dt.tz),
        inclusive="left",
        freq=f"{expected_frequency_minutes}min",
    )
    return int(len(full_range))


def evaluate_month_end_incomplete(
    df: pd.DataFrame,
    year: int,
    month: int,
    latest_available_period: tuple[int, int] | None,
    settings: RuntimeSettings,
) -> tuple[bool, str]:
    period_start, period_end = compute_period_bounds(year, month)
    expected_last_timestamp = period_end - pd.Timedelta(minutes=settings.expected_frequency_minutes)
    local_reference_column = settings.local_timestamp_column if settings.local_timestamp_column in df.columns else settings.timestamp_reference
    max_timestamp = pd.to_datetime(df[local_reference_column], errors="coerce").max()

    if pd.isna(max_timestamp):
        return False, ""

    if getattr(max_timestamp, "tzinfo", None) is not None:
        expected_last_timestamp = expected_last_timestamp.tz_localize(max_timestamp.tzinfo)

    is_incomplete = bool(max_timestamp < expected_last_timestamp)
    if not is_incomplete:
        return False, ""

    if (
        settings.allow_incomplete_latest_period
        and latest_available_period is not None
        and (year, month) == latest_available_period
        and (
            not settings.latest_period_requires_current_calendar_month
            or is_current_calendar_period(year, month)
        )
    ):
        return True, "latest_available_period"

    return True, "historical_closed_period_incomplete"


def validate_silver_readback(silver_path: Path, timestamp_reference: str) -> None:
    if not silver_path.exists():
        raise ValueError("Silver parquet file does not exist after write.")

    readback_df = pd.read_parquet(silver_path)
    if readback_df.empty:
        raise ValueError("Silver parquet file is empty.")
    if timestamp_reference not in readback_df.columns:
        raise ValueError(f"Missing timestamp reference column in silver parquet: {timestamp_reference}")
    if len(readback_df.columns) == 0:
        raise ValueError("Silver parquet file has no columns.")


def initialize_log_row(
    batch_id: str,
    processed_at: str,
    bronze_file_path: Path,
    silver_file_path: Path,
    period: str,
) -> dict[str, Any]:
    row = {column: "" for column in LOG_COLUMNS}
    row.update(
        {
            "batch_id": batch_id,
            "processed_at": processed_at,
            "file_name": bronze_file_path.name,
            "bronze_path": bronze_file_path.as_posix(),
            "silver_path": silver_file_path.as_posix(),
            "period": period,
            "timestamp_reference": "",
            "timestamp_sorted": "",
            "timestamp_was_sorted": False,
            "duplicate_warning_triggered": False,
            "schema_ok": False,
            "silver_readback_ok": False,
            "parquet_compression_codec": "",
            "notes": "",
        }
    )
    return row


def join_values(values: list[str]) -> str:
    return ";".join(values)


def should_skip_file(
    bronze_file_path: Path,
    silver_file_path: Path,
    existing_log_df: pd.DataFrame,
    reprocess_existing_outputs: bool,
) -> bool:
    if reprocess_existing_outputs:
        return False

    if not silver_file_path.exists():
        return False

    if not existing_log_df.empty:
        successful_previous = existing_log_df[
            (existing_log_df["file_name"] == bronze_file_path.name)
            & (
                existing_log_df["cleaning_status"].isin(
                    [CLEANING_STATUS["created"], CLEANING_STATUS["created_with_warnings"], CLEANING_STATUS["skipped"]]
                )
            )
        ]
        if successful_previous.empty:
            return False

    return silver_file_path.stat().st_mtime >= bronze_file_path.stat().st_mtime


def write_silver_parquet(df: pd.DataFrame, silver_path: Path, compression: str | None) -> None:
    silver_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(silver_path, index=False, compression=compression)


def process_file(
    bronze_file_path: Path,
    batch_id: str,
    processed_at: str,
    paths: RuntimePaths,
    settings: RuntimeSettings,
    existing_log_df: pd.DataFrame,
    latest_available_period: tuple[int, int] | None,
    expected_columns: list[str] | None,
) -> dict[str, Any]:
    process_start = time.perf_counter()
    logging.info("Processing bronze file: %s", bronze_file_path.name)

    year, month, period = extract_period_from_filename(bronze_file_path.name)
    silver_file_name = bronze_file_path.name.replace(".parquet", "_cleaned.parquet")
    silver_file_path = paths.silver_path / silver_file_name
    row = initialize_log_row(batch_id, processed_at, bronze_file_path, silver_file_path, period)
    row["parquet_compression_codec"] = compression_label(settings.parquet_compression)
    notes: list[str] = []

    if should_skip_file(
        bronze_file_path,
        silver_file_path,
        existing_log_df,
        settings.reprocess_existing_outputs,
    ):
        row["cleaning_status"] = CLEANING_STATUS["skipped"]
        row["cleaning_action"] = CLEANING_ACTION["skip"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = "ALREADY_CLEANED"
        logging.info("Status: %s", row["cleaning_status"])
        return row

    try:
        df = read_bronze_parquet(bronze_file_path)
    except Exception as exc:  # noqa: BLE001
        row["cleaning_status"] = CLEANING_STATUS["not_created"]
        row["cleaning_action"] = CLEANING_ACTION["review"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = f"READ_ERROR: {exc}"
        logging.error("Status: %s", row["cleaning_status"])
        return row

    row["rows_bronze"] = int(len(df))
    row["columns_bronze"] = int(len(df.columns))
    logging.info("Rows loaded: %s | Columns loaded: %s", row["rows_bronze"], row["columns_bronze"])

    schema_ok, missing_columns, extra_columns, duplicated_columns_count, columns_reordered = validate_schema(
        df,
        settings,
        expected_columns,
    )
    row["schema_ok"] = schema_ok
    row["missing_columns"] = join_values(missing_columns)
    row["extra_columns"] = join_values(extra_columns)
    row["duplicated_columns_count"] = duplicated_columns_count
    row["columns_reordered"] = columns_reordered
    row["timestamp_reference"] = settings.timestamp_reference
    logging.info("Timestamp reference: %s", settings.timestamp_reference)

    if not schema_ok:
        row["cleaning_status"] = CLEANING_STATUS["not_created"]
        row["cleaning_action"] = CLEANING_ACTION["review"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = "SCHEMA_INVALID"
        logging.error("Status: %s", row["cleaning_status"])
        return row

    df[settings.timestamp_reference] = pd.to_datetime(df[settings.timestamp_reference], errors="coerce", utc=True)
    if df[settings.timestamp_reference].isna().all():
        row["cleaning_status"] = CLEANING_STATUS["not_created"]
        row["cleaning_action"] = CLEANING_ACTION["review"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = "TIMESTAMP_REFERENCE_INVALID"
        logging.error("Status: %s", row["cleaning_status"])
        return row

    df, timestamp_was_sorted = sort_by_timestamp(df, settings.timestamp_reference)
    row["timestamp_was_sorted"] = timestamp_was_sorted
    row["timestamp_sorted"] = True

    duplicated_timestamp_before = int(df[settings.timestamp_reference].duplicated().sum())
    row["duplicated_timestamp_utc_before"] = duplicated_timestamp_before

    df, exact_duplicate_rows_removed = detect_exact_duplicates(df)
    row["exact_duplicate_rows_removed"] = exact_duplicate_rows_removed
    if exact_duplicate_rows_removed > 0:
        notes.append("EXACT_DUPLICATES_REMOVED")
        logging.info("Exact duplicate rows removed: %s", exact_duplicate_rows_removed)

    sensor_columns = [
        column
        for column in df.columns
        if column not in {settings.timestamp_reference, settings.local_timestamp_column}
    ]
    numeric_columns = [
        column
        for column in sensor_columns
        if pd.api.types.is_numeric_dtype(df[column])
    ]

    (
        df,
        conflicting_duplicate_timestamps,
        conflicting_duplicate_rows_resolved,
        duplicate_resolution_policy,
        fallback_used,
    ) = resolve_conflicting_timestamp_duplicates(
        df=df,
        timestamp_col=settings.timestamp_reference,
        numeric_columns=numeric_columns,
        policy=settings.duplicate_conflict_policy,
        fallback=settings.duplicate_conflict_fallback,
        min_numeric_values_for_score=settings.min_numeric_values_for_duplicate_score,
    )
    row["conflicting_duplicate_timestamps"] = conflicting_duplicate_timestamps
    row["conflicting_duplicate_rows_resolved"] = conflicting_duplicate_rows_resolved
    row["duplicate_resolution_policy"] = duplicate_resolution_policy
    if conflicting_duplicate_rows_resolved > 0:
        notes.append("CONFLICTING_DUPLICATES_RESOLVED")
        logging.info(
            "Conflicting duplicate timestamps resolved: %s",
            conflicting_duplicate_rows_resolved,
        )
    if fallback_used:
        notes.append("DUPLICATE_CONFLICT_FALLBACK_USED")

    unique_timestamp_count = int(df[settings.timestamp_reference].nunique()) if not df.empty else 0
    conflicting_duplicate_ratio = (
        conflicting_duplicate_timestamps / unique_timestamp_count if unique_timestamp_count else 0.0
    )
    row["conflicting_duplicate_percentage"] = round(conflicting_duplicate_ratio * 100, 4)

    duplicate_warning_triggered = (
        conflicting_duplicate_timestamps >= settings.duplicate_warning_threshold_count
        or conflicting_duplicate_ratio >= settings.duplicate_warning_threshold_percentage
    )
    duplicate_critical_triggered = conflicting_duplicate_ratio >= settings.duplicate_critical_threshold_percentage
    row["duplicate_warning_triggered"] = duplicate_warning_triggered
    if duplicate_warning_triggered:
        notes.append("DUPLICATE_WARNING_TRIGGERED")

    row["duplicated_timestamp_utc_after"] = int(df[settings.timestamp_reference].duplicated().sum())

    df, inf_values_found = replace_inf_with_nan(df, numeric_columns)
    row["inf_values_found"] = inf_values_found
    row["inf_values_replaced"] = inf_values_found
    if inf_values_found > 0:
        notes.append("INF_VALUES_REPLACED")
        logging.info("Inf values replaced: %s", inf_values_found)

    nulls_total, nulls_percentage, max_null_percentage_sensor, worst_null_sensor = analyze_nulls(df, sensor_columns)
    row["nulls_total"] = nulls_total
    row["nulls_percentage"] = nulls_percentage
    row["max_null_percentage_sensor"] = max_null_percentage_sensor
    row["worst_null_sensor"] = worst_null_sensor

    full_nan_columns_count, full_nan_columns_list = detect_full_nan_columns(df, sensor_columns)
    row["full_nan_columns_count"] = full_nan_columns_count
    row["full_nan_columns_list"] = join_values(full_nan_columns_list)
    if full_nan_columns_count > 0 and settings.preserve_full_nan_columns:
        notes.append("FULL_NAN_COLUMNS_PRESERVED")
        logging.info("Full-NaN columns preserved: %s", full_nan_columns_count)

    constant_columns_count, constant_columns_list = detect_constant_columns(df, sensor_columns)
    row["constant_columns_count"] = constant_columns_count
    row["constant_columns_list"] = join_values(constant_columns_list)
    if constant_columns_count > 0 and settings.preserve_constant_columns:
        notes.append("CONSTANT_COLUMNS_PRESERVED")
        logging.info("Constant columns preserved: %s", constant_columns_count)

    zero_only_columns_count, zero_only_columns_list = detect_zero_only_columns(df, numeric_columns)
    row["zero_only_columns_count"] = zero_only_columns_count
    row["zero_only_columns_list"] = join_values(zero_only_columns_list)
    if zero_only_columns_count > 0 and settings.preserve_zero_only_columns:
        notes.append("ZERO_ONLY_COLUMNS_PRESERVED")
        logging.info("Zero-only columns preserved: %s", zero_only_columns_count)

    (
        unexpected_gap_count,
        max_gap_minutes,
        total_missing_minutes,
        _,
    ) = detect_temporal_gaps(df[settings.timestamp_reference], settings.expected_frequency_minutes)
    row["unexpected_gap_count"] = unexpected_gap_count
    row["max_gap_minutes"] = max_gap_minutes
    row["total_missing_minutes"] = total_missing_minutes

    year_int, month_int = year, month
    period_start, period_end = compute_period_bounds(year_int, month_int)
    expected_minutes = calculate_expected_minutes(
        period_start=period_start,
        period_end=period_end,
        timestamp_series=df[settings.timestamp_reference],
        expected_frequency_minutes=settings.expected_frequency_minutes,
    )
    coverage_percentage = round((len(df) / expected_minutes) * 100, 4) if expected_minutes else 0.0
    row["coverage_percentage"] = coverage_percentage

    month_end_incomplete, incomplete_reason = evaluate_month_end_incomplete(
        df=df,
        year=year_int,
        month=month_int,
        latest_available_period=latest_available_period,
        settings=settings,
    )
    row["month_end_incomplete"] = month_end_incomplete
    row["incomplete_reason"] = incomplete_reason
    if month_end_incomplete:
        notes.append("LATEST_PERIOD_INCOMPLETE" if incomplete_reason == "latest_available_period" else "HISTORICAL_PERIOD_INCOMPLETE")

    if unexpected_gap_count > 0 and (
        max_gap_minutes >= settings.gap_warning_minutes or unexpected_gap_count >= settings.gap_warning_count
    ):
        notes.append("LONG_GAPS_DETECTED")
        logging.warning("Unexpected gap detected. Max gap: %s minutes", max_gap_minutes)
    elif unexpected_gap_count > 0:
        logging.info("Short gaps detected and preserved: %s", unexpected_gap_count)

    if duplicate_critical_triggered or max_gap_minutes >= settings.gap_critical_minutes:
        row["cleaning_status"] = CLEANING_STATUS["review_required"]
        row["cleaning_action"] = CLEANING_ACTION["review"]
    else:
        duplicate_warning_condition = duplicate_warning_triggered
        gap_warning_condition = bool(
            unexpected_gap_count > 0
            and (
                max_gap_minutes >= settings.gap_warning_minutes
                or unexpected_gap_count >= settings.gap_warning_count
            )
        )
        full_nan_warning_condition = full_nan_columns_count > 0
        month_incomplete_warning_condition = month_end_incomplete
        inf_warning_condition = inf_values_found > 0
        warning_conditions = any(
            [
                duplicate_warning_condition,
                gap_warning_condition,
                month_incomplete_warning_condition,
                full_nan_warning_condition,
                inf_warning_condition,
            ]
        )
        row["cleaning_status"] = (
            CLEANING_STATUS["created_with_warnings"] if warning_conditions else CLEANING_STATUS["created"]
        )
        row["cleaning_action"] = CLEANING_ACTION["create"]

    row["rows_silver"] = int(len(df))
    row["columns_silver"] = int(len(df.columns))

    if row["cleaning_status"] != CLEANING_STATUS["not_created"]:
        try:
            write_silver_parquet(df, silver_file_path, settings.parquet_compression)
            if settings.validate_silver_readback:
                validate_silver_readback(silver_file_path, settings.timestamp_reference)
            row["silver_readback_ok"] = True
            logging.info("Silver cleaned created: %s", silver_file_path.as_posix())
        except Exception as exc:  # noqa: BLE001
            if silver_file_path.exists():
                silver_file_path.unlink(missing_ok=True)
            row["cleaning_status"] = CLEANING_STATUS["not_created"]
            row["cleaning_action"] = CLEANING_ACTION["review"]
            notes.append(f"SILVER_READBACK_ERROR:{exc}")
            row["silver_readback_ok"] = False

    row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
    row["notes"] = " | ".join(notes)
    logging.info("Status: %s", row["cleaning_status"])
    return row


def print_summary(
    batch_id: str,
    current_batch_df: pd.DataFrame,
    log_path: Path,
    parquet_compression: str | None,
) -> None:
    total_exact_duplicates_removed = int(
        pd.to_numeric(current_batch_df["exact_duplicate_rows_removed"], errors="coerce").fillna(0).sum()
    )
    total_conflicting_duplicates_resolved = int(
        pd.to_numeric(current_batch_df["conflicting_duplicate_rows_resolved"], errors="coerce").fillna(0).sum()
    )
    total_inf_values_replaced = int(
        pd.to_numeric(current_batch_df["inf_values_replaced"], errors="coerce").fillna(0).sum()
    )
    total_unexpected_gaps = int(
        pd.to_numeric(current_batch_df["unexpected_gap_count"], errors="coerce").fillna(0).sum()
    )
    total_constant_columns_detected = int(
        pd.to_numeric(current_batch_df["constant_columns_count"], errors="coerce").fillna(0).sum()
    )
    total_zero_only_columns_detected = int(
        pd.to_numeric(current_batch_df["zero_only_columns_count"], errors="coerce").fillna(0).sum()
    )

    silver_created = int(current_batch_df["cleaning_status"].eq(CLEANING_STATUS["created"]).sum())
    silver_created_with_warnings = int(
        current_batch_df["cleaning_status"].eq(CLEANING_STATUS["created_with_warnings"]).sum()
    )
    review_required = int(current_batch_df["cleaning_status"].eq(CLEANING_STATUS["review_required"]).sum())
    skipped = int(current_batch_df["cleaning_status"].eq(CLEANING_STATUS["skipped"]).sum())
    failed = int(current_batch_df["cleaning_status"].eq(CLEANING_STATUS["not_created"]).sum())

    print("Bronze to silver cleaning completed.")
    print()
    print(f"Batch ID: {batch_id}")
    print()
    print(f"Files detected in bronze: {len(current_batch_df)}")
    print(f"Silver created: {silver_created}")
    print(f"Silver created with warnings: {silver_created_with_warnings}")
    print(f"Review required: {review_required}")
    print(f"Skipped: {skipped}")
    print(f"Failed: {failed}")
    print()
    print(f"Parquet compression codec: {compression_label(parquet_compression)}")
    print()
    print(f"Total exact duplicates removed: {total_exact_duplicates_removed}")
    print(f"Total conflicting duplicates resolved: {total_conflicting_duplicates_resolved}")
    print(f"Total inf values replaced: {total_inf_values_replaced}")
    print(f"Total unexpected gaps: {total_unexpected_gaps}")
    print(f"Total constant columns detected: {total_constant_columns_detected}")
    print(f"Total zero-only columns detected: {total_zero_only_columns_detected}")
    print()
    print("Log updated:")
    print(log_path.as_posix())


def main() -> None:
    setup_logging()

    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "config" / "config.yaml"
    config = load_config(config_path)
    paths = resolve_paths(config)
    settings = load_settings(config)

    batch_id = generate_batch_id(settings.batch_prefix)
    processed_at = datetime.now().strftime(settings.timestamp_format)
    bronze_files = list_bronze_files(paths.bronze_path)
    existing_log_df = load_existing_log(paths.log_path)
    latest_available_period = detect_latest_available_period(bronze_files)
    expected_columns: list[str] | None = None
    if bronze_files and settings.schema_reference_mode == "first_bronze_file":
        expected_columns = list(read_bronze_parquet(bronze_files[0]).columns)

    rows = [
        process_file(
            bronze_file_path=file_path,
            batch_id=batch_id,
            processed_at=processed_at,
            paths=paths,
            settings=settings,
            existing_log_df=existing_log_df,
            latest_available_period=latest_available_period,
            expected_columns=expected_columns,
        )
        for file_path in bronze_files
    ]

    current_batch_df = append_log(paths.log_path, rows)
    print_summary(
        batch_id=batch_id,
        current_batch_df=current_batch_df,
        log_path=paths.log_path,
        parquet_compression=settings.parquet_compression,
    )


if __name__ == "__main__":
    main()
