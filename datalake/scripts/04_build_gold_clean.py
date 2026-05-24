from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


GOLD_STATUS = {
    "created": "GOLD_CREATED",
    "created_with_warnings": "GOLD_CREATED_WITH_WARNINGS",
    "not_created": "GOLD_NOT_CREATED",
    "current_preserved": "GOLD_CURRENT_PRESERVED",
    "review_required": "REVIEW_REQUIRED",
    "skipped": "SKIPPED",
}

GOLD_ACTION = {
    "create": "CREATE_GOLD_CLEAN",
    "update_current": "CREATE_BACKUP_AND_UPDATE_CURRENT",
    "preserve": "PRESERVE_CURRENT",
    "review": "REVIEW_MANUALLY",
    "skip": "SKIP",
}

INTEGRATED_STATUS = {
    "integrated": "INTEGRATED",
    "already_integrated": "ALREADY_INTEGRATED",
    "failed": "FAILED",
    "skipped": "SKIPPED",
    "review_required": "REVIEW_REQUIRED",
}

BUILD_LOG_COLUMNS = [
    "batch_id",
    "built_at",
    "build_mode",
    "input_files_count",
    "input_files",
    "pending_periods",
    "new_periods_integrated",
    "already_integrated_periods",
    "missing_periods_detected",
    "gold_current_path",
    "gold_backup_path",
    "gold_version_path",
    "temporary_gold_path",
    "current_compression_codec",
    "backup_compression_codec",
    "version_compression_codec",
    "previous_rows",
    "new_rows",
    "row_difference",
    "columns_total",
    "min_timestamp_utc",
    "max_timestamp_utc",
    "months_included",
    "first_period",
    "last_period",
    "duplicated_timestamp_utc_before",
    "exact_duplicates_removed",
    "conflicting_duplicates_resolved",
    "duplicated_timestamp_utc_after",
    "schema_ok",
    "gold_readback_ok",
    "current_updated",
    "backup_created",
    "version_created",
    "replication_factor_required",
    "replication_copies_found",
    "replication_copies_created",
    "replication_ok",
    "versions_deleted_by_retention",
    "retention_enabled",
    "raw_retention_policy",
    "bronze_retention_policy",
    "silver_retention_policy",
    "gold_status",
    "gold_action",
    "processing_time_seconds",
    "notes",
]

INTEGRATED_LOG_COLUMNS = [
    "batch_id",
    "integrated_at",
    "period",
    "silver_file",
    "silver_path",
    "silver_sha256",
    "gold_version_id",
    "gold_path",
    "rows_integrated",
    "status",
    "notes",
]

INTERNAL_COLUMNS = {"__source_period"}


@dataclass(frozen=True)
class RuntimePaths:
    silver_path: Path
    current_dir: Path
    backup_dir: Path
    versions_dir: Path
    current_path: Path
    backup_path: Path
    temp_path: Path
    build_log_path: Path
    integrated_log_path: Path
    silver_log_path: Path


@dataclass(frozen=True)
class RuntimeSettings:
    batch_prefix: str
    timestamp_format: str
    build_mode: str
    allow_full_rebuild_if_silver_available: bool
    prevent_duplicate_periods: bool
    validate_before_update: bool
    output_file_name: str
    timestamp_reference: str
    local_timestamp_column: str
    expected_frequency_minutes: int
    schema_reference_mode: str
    strict_schema_match: bool
    validate_readback: bool
    require_non_empty_dataset: bool
    require_timestamp_sorted: bool
    allow_row_decrease: bool
    temporary_suffix: str
    inherit_incomplete_boundaries_from_silver_log: bool
    duplicate_conflict_policy: str
    duplicate_conflict_fallback: str
    min_numeric_values_for_duplicate_score: int
    duplicate_warning_threshold_count: int
    duplicate_warning_threshold_percentage: float
    duplicate_critical_threshold_percentage: float
    gap_warning_minutes: int
    gap_critical_minutes: int
    gap_warning_count: int
    replication_factor: int
    max_versions_to_keep: int
    retention_enabled: bool
    raw_retention_policy: dict[str, Any]
    bronze_retention_policy: dict[str, Any]
    silver_retention_policy: dict[str, Any]
    current_compression: str | None
    backup_compression: str | None
    versions_compression: str | None
    hash_algorithm: str
    hash_chunk_size_bytes: int
    enforce_official_closed_period: bool
    official_last_period: str
    period_after_official_policy: str


@dataclass(frozen=True)
class SilverFileMeta:
    period: str
    file_path: Path
    sha256: str


@dataclass
class SilverInput:
    meta: SilverFileMeta
    df: pd.DataFrame


@dataclass
class ExistingGoldDataset:
    source_name: str
    path: Path
    df: pd.DataFrame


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


def resolve_compression(parquet_config: dict[str, Any], specific_key: str, default: str = "snappy") -> str | None:
    if specific_key in parquet_config:
        return normalize_compression(parquet_config.get(specific_key))
    return normalize_compression(parquet_config.get("compression_codec", default))


def compression_label(value: str | None) -> str:
    return value if value is not None else "none"


def resolve_paths(config: dict[str, Any]) -> RuntimePaths:
    datalake_path = Path(config["datalake_path"])
    output_file_name = config["gold_clean"]["output_file_name"]
    output_stem = Path(output_file_name).stem
    output_suffix = Path(output_file_name).suffix
    temp_file_name = f"{output_stem}{config['gold_clean']['temporary_suffix']}{output_suffix}"
    backup_file_name = output_file_name.replace("_current", "_backup")

    current_dir = datalake_path / config["gold"]["final_clean_current"]
    backup_dir = datalake_path / config["gold"]["final_clean_backup"]
    versions_dir = datalake_path / config["gold"]["final_clean_versions"]

    return RuntimePaths(
        silver_path=datalake_path / config["silver"]["cleaned_monthly"],
        current_dir=current_dir,
        backup_dir=backup_dir,
        versions_dir=versions_dir,
        current_path=current_dir / output_file_name,
        backup_path=backup_dir / backup_file_name,
        temp_path=current_dir / temp_file_name,
        build_log_path=datalake_path / config["logs"]["build_gold_clean"],
        integrated_log_path=datalake_path / config["logs"]["gold_integrated_periods"],
        silver_log_path=datalake_path / config["logs"]["bronze_to_silver"],
    )


def load_settings(config: dict[str, Any]) -> RuntimeSettings:
    project = config.get("project", {})
    gold = config["gold"]
    gold_clean = config["gold_clean"]
    retention = config.get("retention", {})
    parquet = config.get("parquet", {})
    hashing = config.get("hashing", {})

    build_mode = str(gold_clean.get("build_mode", "incremental")).strip().lower()
    if build_mode not in {"incremental", "full_rebuild"}:
        build_mode = "incremental"

    return RuntimeSettings(
        batch_prefix=project.get("batch_prefix", "LOT"),
        timestamp_format=project.get("timestamp_format", "%Y-%m-%d %H:%M:%S"),
        build_mode=build_mode,
        allow_full_rebuild_if_silver_available=bool(
            gold_clean.get("allow_full_rebuild_if_silver_available", True)
        ),
        prevent_duplicate_periods=bool(gold_clean.get("prevent_duplicate_periods", True)),
        validate_before_update=bool(gold_clean.get("validate_before_update", True)),
        output_file_name=gold_clean["output_file_name"],
        timestamp_reference=gold_clean["timestamp_reference"],
        local_timestamp_column=gold_clean["local_timestamp_column"],
        expected_frequency_minutes=int(gold_clean["expected_frequency_minutes"]),
        schema_reference_mode=gold_clean.get("schema_reference_mode", "first_silver_file"),
        strict_schema_match=bool(gold_clean.get("strict_schema_match", True)),
        validate_readback=bool(gold_clean["validate_readback"]),
        require_non_empty_dataset=bool(gold_clean["require_non_empty_dataset"]),
        require_timestamp_sorted=bool(gold_clean["require_timestamp_sorted"]),
        allow_row_decrease=bool(gold_clean["allow_row_decrease"]),
        temporary_suffix=gold_clean["temporary_suffix"],
        inherit_incomplete_boundaries_from_silver_log=bool(
            gold_clean.get("inherit_incomplete_boundaries_from_silver_log", True)
        ),
        duplicate_conflict_policy=gold_clean["duplicate_conflict_policy"],
        duplicate_conflict_fallback=gold_clean["duplicate_conflict_fallback"],
        min_numeric_values_for_duplicate_score=int(gold_clean["min_numeric_values_for_duplicate_score"]),
        duplicate_warning_threshold_count=int(gold_clean["duplicate_warning_threshold_count"]),
        duplicate_warning_threshold_percentage=float(gold_clean["duplicate_warning_threshold_percentage"]),
        duplicate_critical_threshold_percentage=float(gold_clean["duplicate_critical_threshold_percentage"]),
        gap_warning_minutes=int(gold_clean["gap_warning_minutes"]),
        gap_critical_minutes=int(gold_clean["gap_critical_minutes"]),
        gap_warning_count=int(gold_clean["gap_warning_count"]),
        replication_factor=int(gold["replication_factor"]),
        max_versions_to_keep=int(gold["max_versions_to_keep"]),
        retention_enabled=bool(retention.get("enabled", False)),
        raw_retention_policy=retention.get("raw", {}),
        bronze_retention_policy=retention.get("bronze", {}),
        silver_retention_policy=retention.get("silver", {}),
        current_compression=resolve_compression(parquet, "clean_current_compression"),
        backup_compression=resolve_compression(parquet, "clean_backup_compression"),
        versions_compression=resolve_compression(parquet, "clean_versions_compression"),
        hash_algorithm=str(hashing.get("algorithm", "sha256")).strip().lower(),
        hash_chunk_size_bytes=int(hashing.get("chunk_size_bytes", 1_048_576)),
        enforce_official_closed_period=bool(gold_clean.get("enforce_official_closed_period", False)),
        official_last_period=str(gold_clean.get("official_last_period", "")).strip(),
        period_after_official_policy=str(
            gold_clean.get("period_after_official_policy", "exclude_from_official_gold")
        ).strip(),
    )


def generate_batch_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def list_silver_files(silver_path: Path) -> list[Path]:
    return sorted(
        file_path
        for file_path in silver_path.glob("*_cleaned.parquet")
        if file_path.is_file()
    )


def extract_period_from_silver_filename(file_name: str) -> str:
    match = re.fullmatch(r"^TG_SENSORES_(\d{4})_(\d{2})_cleaned\.parquet$", file_name)
    if match is None:
        raise ValueError(f"Unexpected silver file name format: {file_name}")
    return f"{match.group(1)}-{match.group(2)}"


def calculate_sha256(file_path: Path, settings: RuntimeSettings) -> str:
    if settings.hash_algorithm != "sha256":
        raise ValueError(f"Unsupported hashing algorithm for gold integration: {settings.hash_algorithm}")

    hasher = hashlib.sha256()
    with file_path.open("rb") as file_handle:
        while True:
            chunk = file_handle.read(settings.hash_chunk_size_bytes)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def build_silver_file_metadata(silver_files: list[Path], settings: RuntimeSettings) -> list[SilverFileMeta]:
    return [
        SilverFileMeta(
            period=extract_period_from_silver_filename(file_path.name),
            file_path=file_path,
            sha256=calculate_sha256(file_path, settings),
        )
        for file_path in silver_files
    ]


def period_is_after_official(period: str, settings: RuntimeSettings) -> bool:
    if not settings.enforce_official_closed_period or not settings.official_last_period:
        return False
    return str(period) > settings.official_last_period


def split_metas_by_official_period(
    silver_metas: list[SilverFileMeta],
    settings: RuntimeSettings,
) -> tuple[list[SilverFileMeta], list[SilverFileMeta]]:
    accepted_metas: list[SilverFileMeta] = []
    excluded_metas: list[SilverFileMeta] = []
    for meta in silver_metas:
        if period_is_after_official(meta.period, settings):
            excluded_metas.append(meta)
        else:
            accepted_metas.append(meta)
    return accepted_metas, excluded_metas


def find_periods_after_official(periods: list[str], settings: RuntimeSettings) -> list[str]:
    return sorted(period for period in set(periods) if period_is_after_official(period, settings))


def join_values(values: list[str]) -> str:
    return ";".join(value for value in values if str(value))


def serialize_policy(policy: dict[str, Any]) -> str:
    return json.dumps(policy, sort_keys=True, ensure_ascii=True)


def initialize_build_log_row(
    batch_id: str,
    built_at: str,
    paths: RuntimePaths,
    settings: RuntimeSettings,
) -> dict[str, Any]:
    row = {column: "" for column in BUILD_LOG_COLUMNS}
    row.update(
        {
            "batch_id": batch_id,
            "built_at": built_at,
            "build_mode": settings.build_mode,
            "gold_current_path": paths.current_path.as_posix(),
            "gold_backup_path": paths.backup_path.as_posix(),
            "gold_version_path": "",
            "temporary_gold_path": paths.temp_path.as_posix(),
            "current_compression_codec": compression_label(settings.current_compression),
            "backup_compression_codec": compression_label(settings.backup_compression),
            "version_compression_codec": compression_label(settings.versions_compression),
            "schema_ok": False,
            "gold_readback_ok": False,
            "current_updated": False,
            "backup_created": False,
            "version_created": False,
            "replication_ok": False,
            "replication_factor_required": settings.replication_factor,
            "replication_copies_found": 0,
            "replication_copies_created": 0,
            "versions_deleted_by_retention": 0,
            "retention_enabled": settings.retention_enabled,
            "raw_retention_policy": serialize_policy(settings.raw_retention_policy),
            "bronze_retention_policy": serialize_policy(settings.bronze_retention_policy),
            "silver_retention_policy": serialize_policy(settings.silver_retention_policy),
            "notes": "",
        }
    )
    return row


def initialize_integrated_log_row() -> dict[str, Any]:
    return {column: "" for column in INTEGRATED_LOG_COLUMNS}


def load_csv_log(log_path: Path, columns: list[str]) -> pd.DataFrame:
    if not log_path.exists():
        return pd.DataFrame(columns=columns)

    log_df = pd.read_csv(log_path, dtype=str)
    for column in columns:
        if column not in log_df.columns:
            log_df[column] = pd.NA
    return log_df[columns]


def append_csv_rows(log_path: Path, columns: list[str], rows: list[dict[str, Any]]) -> pd.DataFrame:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing_df = load_csv_log(log_path, columns)
    new_df = pd.DataFrame(rows, columns=columns)
    combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    combined_df.to_csv(log_path, index=False)
    return new_df


def get_public_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column not in INTERNAL_COLUMNS]


def parse_timestamp_series(series: pd.Series, utc: bool = False) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=utc)


def derive_source_period_series(df: pd.DataFrame, settings: RuntimeSettings) -> pd.Series:
    local_timestamp = parse_timestamp_series(df[settings.local_timestamp_column], utc=False)
    return local_timestamp.dt.strftime("%Y-%m")


def infer_column_kind(column: str, series: pd.Series, settings: RuntimeSettings) -> str:
    if column == settings.timestamp_reference:
        return "timestamp_reference"
    if column == settings.local_timestamp_column:
        return "local_timestamp"
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return "numeric_like"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime_like"
    return "object"


def column_kinds_are_compatible(column: str, kinds: set[str], settings: RuntimeSettings) -> bool:
    if column == settings.timestamp_reference:
        return kinds.issubset({"timestamp_reference", "datetime_like", "object"})
    if column == settings.local_timestamp_column:
        return kinds.issubset({"local_timestamp", "datetime_like", "object"})
    return kinds.issubset({"numeric_like"}) or kinds.issubset({"datetime_like"}) or kinds.issubset({"object"})


def validate_and_prepare_dataset(
    df: pd.DataFrame,
    dataset_label: str,
    settings: RuntimeSettings,
    expected_period: str | None,
) -> pd.DataFrame:
    if df.empty:
        raise ValueError(f"{dataset_label} is empty.")
    if len(df.columns) == 0:
        raise ValueError(f"{dataset_label} has no columns.")
    if int(pd.Index(df.columns).duplicated().sum()) > 0:
        raise ValueError(f"{dataset_label} has duplicated column names.")
    if settings.timestamp_reference not in df.columns:
        raise ValueError(f"{dataset_label} is missing {settings.timestamp_reference}.")
    if settings.local_timestamp_column not in df.columns:
        raise ValueError(f"{dataset_label} is missing {settings.local_timestamp_column}.")

    prepared_df = df.copy()
    prepared_df[settings.timestamp_reference] = parse_timestamp_series(
        prepared_df[settings.timestamp_reference],
        utc=True,
    )
    if prepared_df[settings.timestamp_reference].isna().any():
        raise ValueError(f"{dataset_label} has invalid values in {settings.timestamp_reference}.")

    source_periods = derive_source_period_series(prepared_df, settings)
    if source_periods.isna().any():
        raise ValueError(f"{dataset_label} has invalid values in {settings.local_timestamp_column}.")
    prepared_df["__source_period"] = source_periods

    if expected_period is not None:
        unique_periods = sorted(prepared_df["__source_period"].dropna().unique())
        if unique_periods != [expected_period]:
            raise ValueError(
                f"{dataset_label} period mismatch. Expected {expected_period}, found {unique_periods}."
            )

    prepared_df = prepared_df.sort_values(
        by=settings.timestamp_reference,
        kind="mergesort",
    ).reset_index(drop=True)
    return prepared_df


def read_silver_input(meta: SilverFileMeta, settings: RuntimeSettings) -> SilverInput:
    df = pd.read_parquet(meta.file_path)
    prepared_df = validate_and_prepare_dataset(
        df=df,
        dataset_label=f"silver file {meta.file_path.name}",
        settings=settings,
        expected_period=meta.period,
    )
    return SilverInput(meta=meta, df=prepared_df)


def load_silver_inputs(silver_metas: list[SilverFileMeta], settings: RuntimeSettings) -> list[SilverInput]:
    return [read_silver_input(meta, settings) for meta in silver_metas]


def read_existing_gold_dataset(
    path: Path,
    source_name: str,
    settings: RuntimeSettings,
) -> ExistingGoldDataset:
    df = pd.read_parquet(path)
    prepared_df = validate_and_prepare_dataset(
        df=df,
        dataset_label=f"{source_name} gold dataset",
        settings=settings,
        expected_period=None,
    )
    return ExistingGoldDataset(source_name=source_name, path=path, df=prepared_df)


def resolve_existing_gold_baseline(
    paths: RuntimePaths,
    settings: RuntimeSettings,
) -> tuple[ExistingGoldDataset | None, list[str]]:
    notes: list[str] = []

    if paths.current_path.exists():
        try:
            dataset = read_existing_gold_dataset(paths.current_path, "current", settings)
            logging.info("Current gold found and validated")
            return dataset, notes
        except Exception as exc:  # noqa: BLE001
            notes.append(f"CURRENT_INVALID:{exc}")
            logging.warning("Current gold validation failed: %s", exc)

    if paths.backup_path.exists():
        try:
            dataset = read_existing_gold_dataset(paths.backup_path, "backup", settings)
            notes.append("BASELINE_RECOVERED_FROM_BACKUP")
            logging.info("Backup gold found and validated")
            return dataset, notes
        except Exception as exc:  # noqa: BLE001
            notes.append(f"BACKUP_INVALID:{exc}")
            logging.warning("Backup gold validation failed: %s", exc)

    return None, notes


def validate_and_align_frames(
    frames: list[pd.DataFrame],
    settings: RuntimeSettings,
) -> tuple[bool, list[str], list[str], bool, list[str], list[pd.DataFrame]]:
    if not frames:
        return False, [], [], False, [], []

    reference_columns = get_public_columns(frames[0])
    union_columns = list(reference_columns)
    missing_detected: set[str] = set()
    extra_detected: set[str] = set()
    columns_aligned = False
    column_kind_map: dict[str, set[str]] = {}

    for frame in frames:
        current_columns = get_public_columns(frame)
        missing_columns = [column for column in reference_columns if column not in current_columns]
        extra_columns = [column for column in current_columns if column not in reference_columns]
        missing_detected.update(missing_columns)
        extra_detected.update(extra_columns)

        for column in current_columns:
            column_kind_map.setdefault(column, set()).add(
                infer_column_kind(column, frame[column], settings)
            )
            if column not in union_columns:
                union_columns.append(column)

        if current_columns != reference_columns:
            columns_aligned = True

    incompatible_columns = sorted(
        column
        for column, kinds in column_kind_map.items()
        if not column_kinds_are_compatible(column, kinds, settings)
    )
    if incompatible_columns:
        return False, sorted(missing_detected), sorted(extra_detected), columns_aligned, incompatible_columns, []

    if settings.strict_schema_match and (missing_detected or extra_detected):
        return False, sorted(missing_detected), sorted(extra_detected), columns_aligned, [], []

    target_columns = reference_columns if settings.strict_schema_match else union_columns
    aligned_frames: list[pd.DataFrame] = []

    for frame in frames:
        aligned_df = frame.copy()
        current_columns = get_public_columns(aligned_df)
        missing_for_target = [column for column in target_columns if column not in current_columns]
        if missing_for_target:
            for column in missing_for_target:
                aligned_df[column] = pd.NA
            columns_aligned = True

        final_columns = [*target_columns, "__source_period"]
        if list(aligned_df.columns) != final_columns:
            aligned_df = aligned_df.reindex(columns=final_columns)
            columns_aligned = True
        aligned_frames.append(aligned_df)

    return True, sorted(missing_detected), sorted(extra_detected), columns_aligned, [], aligned_frames


def remove_exact_duplicates(df: pd.DataFrame, subset_columns: list[str]) -> tuple[pd.DataFrame, int]:
    duplicated_mask = df.duplicated(subset=subset_columns, keep="first")
    exact_duplicates_removed = int(duplicated_mask.sum())
    if exact_duplicates_removed == 0:
        return df, 0
    return df.loc[~duplicated_mask].reset_index(drop=True), exact_duplicates_removed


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
        diff_values = (candidate_values - reference_values).abs().dropna()
        if not diff_values.empty:
            comparable_values += int(diff_values.shape[0])
            score_parts.append(float(diff_values.mean()))

    if not score_parts or comparable_values < min_numeric_values_for_score:
        return math.inf
    return float(sum(score_parts))


def resolve_conflicting_duplicates(
    df: pd.DataFrame,
    settings: RuntimeSettings,
) -> tuple[pd.DataFrame, int, int, str, bool]:
    timestamp_col = settings.timestamp_reference
    sensor_columns = [
        column
        for column in get_public_columns(df)
        if column not in {settings.timestamp_reference, settings.local_timestamp_column}
    ]
    numeric_columns = [
        column for column in sensor_columns if pd.api.types.is_numeric_dtype(df[column])
    ]

    duplicated_groups = df[df.duplicated(subset=[timestamp_col], keep=False)].groupby(timestamp_col, sort=False)
    if duplicated_groups.ngroups == 0:
        return df, 0, 0, settings.duplicate_conflict_policy, False

    resolved_df = df.copy()
    indexes_to_drop: list[int] = []
    conflicting_duplicate_timestamps = int(duplicated_groups.ngroups)
    conflicting_duplicates_resolved = 0
    fallback_used = False

    for _, group_df in duplicated_groups:
        group_indexes = list(group_df.index)
        previous_index = group_indexes[0] - 1 if group_indexes[0] > 0 else None
        next_index = group_indexes[-1] + 1 if group_indexes[-1] < len(resolved_df) - 1 else None
        previous_row = resolved_df.loc[previous_index] if previous_index is not None else None
        next_row = resolved_df.loc[next_index] if next_index is not None else None

        best_index = group_indexes[0]
        best_score = math.inf

        if settings.duplicate_conflict_policy == "keep_most_coherent":
            for current_index in group_indexes:
                candidate_row = resolved_df.loc[current_index]
                score = compute_duplicate_coherence_score(
                    candidate_row=candidate_row,
                    previous_row=previous_row,
                    next_row=next_row,
                    numeric_columns=numeric_columns,
                    min_numeric_values_for_score=settings.min_numeric_values_for_duplicate_score,
                )
                if score < best_score:
                    best_index = current_index
                    best_score = score

        if math.isinf(best_score):
            fallback_used = True
            if settings.duplicate_conflict_fallback == "keep_first":
                best_index = group_indexes[0]

        for current_index in group_indexes:
            if current_index != best_index:
                indexes_to_drop.append(current_index)
                conflicting_duplicates_resolved += 1

    if indexes_to_drop:
        resolved_df = resolved_df.drop(index=indexes_to_drop).reset_index(drop=True)

    resolution_policy = settings.duplicate_conflict_policy
    if fallback_used:
        resolution_policy = f"{settings.duplicate_conflict_policy}+{settings.duplicate_conflict_fallback}"

    return (
        resolved_df,
        conflicting_duplicate_timestamps,
        conflicting_duplicates_resolved,
        resolution_policy,
        fallback_used,
    )


def load_incomplete_periods_from_silver_log(paths: RuntimePaths, settings: RuntimeSettings) -> set[str]:
    if not settings.inherit_incomplete_boundaries_from_silver_log:
        return set()
    if not paths.silver_log_path.exists():
        return set()

    silver_log_df = pd.read_csv(paths.silver_log_path, dtype=str)
    if silver_log_df.empty:
        return set()
    if "file_name" not in silver_log_df.columns or "period" not in silver_log_df.columns:
        return set()

    latest_entries = silver_log_df.drop_duplicates(subset=["file_name"], keep="last").copy()
    latest_entries["month_end_incomplete"] = latest_entries["month_end_incomplete"].fillna("False").str.lower()
    incomplete_periods = latest_entries[latest_entries["month_end_incomplete"].eq("true")]["period"].dropna()
    return set(str(period) for period in incomplete_periods)


def detect_global_gap_notes(
    df: pd.DataFrame,
    settings: RuntimeSettings,
    inherited_incomplete_periods: set[str],
) -> list[str]:
    if df.empty:
        return []

    expected_frequency = settings.expected_frequency_minutes
    diff_minutes = df[settings.timestamp_reference].diff().dt.total_seconds().div(60)
    unexpected_gap_count = 0
    unexpected_max_gap_minutes = 0
    expected_boundary_gap_count = 0

    for row_index, gap_minutes_value in diff_minutes.items():
        if pd.isna(gap_minutes_value) or gap_minutes_value <= expected_frequency:
            continue

        gap_minutes = int(gap_minutes_value)
        previous_period = str(df.loc[row_index - 1, "__source_period"])
        current_period = str(df.loc[row_index, "__source_period"])
        is_inherited_boundary_gap = (
            previous_period != current_period and previous_period in inherited_incomplete_periods
        )

        if is_inherited_boundary_gap:
            expected_boundary_gap_count += 1
        else:
            unexpected_gap_count += 1
            unexpected_max_gap_minutes = max(unexpected_max_gap_minutes, gap_minutes)

    notes: list[str] = []
    if expected_boundary_gap_count > 0:
        notes.append(f"INHERITED_BOUNDARY_GAPS:{expected_boundary_gap_count}")
    if unexpected_gap_count > 0:
        notes.append(f"UNEXPECTED_GAPS:{unexpected_gap_count}")
        notes.append(f"UNEXPECTED_MAX_GAP_MINUTES:{unexpected_max_gap_minutes}")
    return notes


def validate_temp_gold_readback(
    temp_path: Path,
    settings: RuntimeSettings,
) -> tuple[bool, list[str]]:
    if not temp_path.exists():
        return False, ["TEMP_FILE_MISSING"]

    df = pd.read_parquet(temp_path)
    if settings.require_non_empty_dataset and df.empty:
        return False, ["TEMP_GOLD_EMPTY"]
    if len(df.columns) == 0:
        return False, ["TEMP_GOLD_NO_COLUMNS"]
    if settings.timestamp_reference not in df.columns:
        return False, ["TEMP_GOLD_MISSING_TIMESTAMP_REFERENCE"]

    validated_df = validate_and_prepare_dataset(
        df=df,
        dataset_label="temporary gold dataset",
        settings=settings,
        expected_period=None,
    )
    if settings.require_timestamp_sorted and not validated_df[settings.timestamp_reference].is_monotonic_increasing:
        return False, ["TEMP_GOLD_NOT_SORTED"]
    if int(validated_df[settings.timestamp_reference].duplicated().sum()) > 0:
        return False, ["TEMP_GOLD_DUPLICATES_REMAIN"]
    return True, []


def write_parquet(df: pd.DataFrame, path: Path, compression: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, compression=compression)


def version_base_name(output_file_name: str) -> str:
    output_stem = Path(output_file_name).stem
    if output_stem.endswith("_current"):
        return output_stem[:-8]
    return output_stem


def list_version_files(versions_dir: Path, version_base: str) -> list[Path]:
    pattern = re.compile(rf"^{re.escape(version_base)}_v(\d{{3}})\.parquet$")
    version_files = [
        file_path
        for file_path in versions_dir.glob("*.parquet")
        if file_path.is_file() and pattern.fullmatch(file_path.name)
    ]
    return sorted(version_files)


def extract_version_number(file_name: str, version_base: str) -> int:
    match = re.fullmatch(rf"^{re.escape(version_base)}_v(\d{{3}})\.parquet$", file_name)
    if match is None:
        raise ValueError(f"Unexpected version file name: {file_name}")
    return int(match.group(1))


def get_next_version_path(versions_dir: Path, version_base: str) -> Path:
    versions_dir.mkdir(parents=True, exist_ok=True)
    existing_files = list_version_files(versions_dir, version_base)
    if not existing_files:
        next_number = 1
    else:
        next_number = max(
            extract_version_number(file_path.name, version_base)
            for file_path in existing_files
        ) + 1
    return versions_dir / f"{version_base}_v{next_number:03d}.parquet"


def get_latest_version_id(versions_dir: Path, version_base: str) -> str:
    existing_files = list_version_files(versions_dir, version_base)
    if not existing_files:
        return ""
    latest_file = max(
        existing_files,
        key=lambda file_path: extract_version_number(file_path.name, version_base),
    )
    return latest_file.stem


def apply_version_retention(versions_dir: Path, version_base: str, max_versions_to_keep: int) -> int:
    if max_versions_to_keep < 0:
        return 0

    version_files = list_version_files(versions_dir, version_base)
    if len(version_files) <= max_versions_to_keep:
        return 0

    version_files_sorted = sorted(
        version_files,
        key=lambda file_path: extract_version_number(file_path.name, version_base),
    )
    files_to_delete = version_files_sorted[: len(version_files_sorted) - max_versions_to_keep]
    for file_path in files_to_delete:
        file_path.unlink(missing_ok=True)
    return len(files_to_delete)


def count_replication_copies(backup_path: Path, versions_dir: Path, version_base: str) -> int:
    backup_count = 1 if backup_path.exists() else 0
    versions_count = len(list_version_files(versions_dir, version_base))
    return backup_count + versions_count


def enforce_replication_factor(
    current_df: pd.DataFrame,
    paths: RuntimePaths,
    settings: RuntimeSettings,
    version_base: str,
) -> tuple[int, int, bool, bool, list[str]]:
    replication_copies_created = 0
    backup_created_for_replication = False
    created_version_names: list[str] = []
    replication_copies_found = count_replication_copies(paths.backup_path, paths.versions_dir, version_base)

    if replication_copies_found < settings.replication_factor and not paths.backup_path.exists():
        write_parquet(current_df, paths.backup_path, settings.backup_compression)
        replication_copies_created += 1
        backup_created_for_replication = True
        replication_copies_found = count_replication_copies(paths.backup_path, paths.versions_dir, version_base)

    while replication_copies_found < settings.replication_factor:
        current_version_files = list_version_files(paths.versions_dir, version_base)
        if settings.max_versions_to_keep >= 0 and len(current_version_files) >= settings.max_versions_to_keep:
            break

        next_version_path = get_next_version_path(paths.versions_dir, version_base)
        write_parquet(current_df, next_version_path, settings.versions_compression)
        replication_copies_created += 1
        created_version_names.append(next_version_path.name)
        replication_copies_found = count_replication_copies(paths.backup_path, paths.versions_dir, version_base)

    replication_ok = replication_copies_found >= settings.replication_factor
    return (
        replication_copies_found,
        replication_copies_created,
        replication_ok,
        backup_created_for_replication,
        created_version_names,
    )


def load_integrated_periods_log(paths: RuntimePaths) -> pd.DataFrame:
    return load_csv_log(paths.integrated_log_path, INTEGRATED_LOG_COLUMNS)


def append_integrated_period_rows(paths: RuntimePaths, rows: list[dict[str, Any]]) -> pd.DataFrame:
    return append_csv_rows(paths.integrated_log_path, INTEGRATED_LOG_COLUMNS, rows)


def append_build_log_row(build_log_path: Path, row: dict[str, Any]) -> pd.DataFrame:
    return append_csv_rows(build_log_path, BUILD_LOG_COLUMNS, [row])


def latest_integrated_state_by_period(integrated_log_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if integrated_log_df.empty:
        return {}

    successful_df = integrated_log_df[integrated_log_df["status"].eq(INTEGRATED_STATUS["integrated"])]
    if successful_df.empty:
        return {}

    latest_successful = successful_df.drop_duplicates(subset=["period"], keep="last")
    return {
        str(row["period"]): row.to_dict()
        for _, row in latest_successful.iterrows()
    }


def build_integrated_log_row(
    batch_id: str,
    integrated_at: str,
    period: str,
    silver_file: str,
    silver_path: str,
    silver_sha256: str,
    gold_version_id: str,
    gold_path: str,
    rows_integrated: int | str,
    status: str,
    notes: str,
) -> dict[str, Any]:
    row = initialize_integrated_log_row()
    row.update(
        {
            "batch_id": batch_id,
            "integrated_at": integrated_at,
            "period": period,
            "silver_file": silver_file,
            "silver_path": silver_path,
            "silver_sha256": silver_sha256,
            "gold_version_id": gold_version_id,
            "gold_path": gold_path,
            "rows_integrated": rows_integrated,
            "status": status,
            "notes": notes,
        }
    )
    return row


def bootstrap_integrated_periods_log_if_needed(
    batch_id: str,
    built_at: str,
    paths: RuntimePaths,
    settings: RuntimeSettings,
    integrated_log_df: pd.DataFrame,
    silver_metas: list[SilverFileMeta],
    baseline_dataset: ExistingGoldDataset | None,
    version_base: str,
) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    if settings.build_mode != "incremental":
        return integrated_log_df, notes
    if baseline_dataset is None:
        return integrated_log_df, notes
    if not integrated_log_df.empty:
        return integrated_log_df, notes

    available_meta_by_period = {meta.period: meta for meta in silver_metas}
    baseline_periods = sorted(set(baseline_dataset.df["__source_period"].dropna().astype(str)))
    latest_version_id = get_latest_version_id(paths.versions_dir, version_base)
    bootstrap_rows: list[dict[str, Any]] = []

    for period in baseline_periods:
        silver_meta = available_meta_by_period.get(period)
        source_notes = f"BOOTSTRAPPED_FROM_EXISTING_{baseline_dataset.source_name.upper()}"
        if silver_meta is None:
            source_notes = f"{source_notes}_WITHOUT_AVAILABLE_SILVER"
        rows_integrated = int(baseline_dataset.df["__source_period"].eq(period).sum())
        bootstrap_rows.append(
            build_integrated_log_row(
                batch_id=batch_id,
                integrated_at=built_at,
                period=period,
                silver_file=silver_meta.file_path.name if silver_meta else "",
                silver_path=silver_meta.file_path.as_posix() if silver_meta else "",
                silver_sha256=silver_meta.sha256 if silver_meta else "",
                gold_version_id=latest_version_id,
                gold_path=baseline_dataset.path.as_posix(),
                rows_integrated=rows_integrated,
                status=INTEGRATED_STATUS["integrated"],
                notes=source_notes,
            )
        )

    if bootstrap_rows:
        append_integrated_period_rows(paths, bootstrap_rows)
        integrated_log_df = load_integrated_periods_log(paths)
        notes.append("BOOTSTRAPPED_INTEGRATED_PERIODS_LOG")
        logging.info("Integrated periods log bootstrapped from existing %s", baseline_dataset.source_name)

    return integrated_log_df, notes


def classify_incremental_periods(
    silver_metas: list[SilverFileMeta],
    integrated_state: dict[str, dict[str, Any]],
    settings: RuntimeSettings,
) -> tuple[list[SilverFileMeta], list[SilverFileMeta], list[SilverFileMeta], list[str]]:
    pending_metas: list[SilverFileMeta] = []
    already_integrated_metas: list[SilverFileMeta] = []
    changed_metas: list[SilverFileMeta] = []

    for meta in silver_metas:
        integrated_row = integrated_state.get(meta.period)
        if integrated_row is None:
            pending_metas.append(meta)
            continue

        previous_sha = str(integrated_row.get("silver_sha256") or "")
        if not settings.prevent_duplicate_periods:
            pending_metas.append(meta)
        elif previous_sha in {"", meta.sha256}:
            already_integrated_metas.append(meta)
        else:
            changed_metas.append(meta)

    available_periods = {meta.period for meta in silver_metas}
    missing_periods_detected = sorted(set(integrated_state) - available_periods)
    return pending_metas, already_integrated_metas, changed_metas, missing_periods_detected


def write_skip_integrated_rows(
    batch_id: str,
    built_at: str,
    paths: RuntimePaths,
    metas: list[SilverFileMeta],
    status: str,
    notes: str,
) -> None:
    rows = [
        build_integrated_log_row(
            batch_id=batch_id,
            integrated_at=built_at,
            period=meta.period,
            silver_file=meta.file_path.name,
            silver_path=meta.file_path.as_posix(),
            silver_sha256=meta.sha256,
            gold_version_id="",
            gold_path=paths.current_path.as_posix(),
            rows_integrated="",
            status=status,
            notes=notes,
        )
        for meta in metas
    ]
    if rows:
        append_integrated_period_rows(paths, rows)


def build_gold_dataframe(
    base_dataset: ExistingGoldDataset | None,
    silver_inputs: list[SilverInput],
    settings: RuntimeSettings,
) -> tuple[pd.DataFrame, list[str], list[str], bool, list[str], int, int, int, str, bool]:
    frames = []
    if base_dataset is not None:
        frames.append(base_dataset.df)
    frames.extend(silver_input.df for silver_input in silver_inputs)

    schema_ok, missing_columns, extra_columns, columns_aligned, incompatible_columns, aligned_frames = (
        validate_and_align_frames(frames, settings)
    )
    if not schema_ok:
        raise ValueError(
            "SCHEMA_INVALID:"
            + join_values(incompatible_columns or (missing_columns + extra_columns))
        )

    consolidated_df = pd.concat(aligned_frames, ignore_index=True)
    consolidated_df = consolidated_df.sort_values(
        by=settings.timestamp_reference,
        kind="mergesort",
    ).reset_index(drop=True)

    public_columns = get_public_columns(consolidated_df)
    duplicated_before = int(consolidated_df[settings.timestamp_reference].duplicated().sum())
    consolidated_df, exact_duplicates_removed = remove_exact_duplicates(consolidated_df, public_columns)
    (
        consolidated_df,
        conflicting_duplicate_timestamps,
        conflicting_duplicates_resolved,
        duplicate_resolution_policy,
        fallback_used,
    ) = resolve_conflicting_duplicates(consolidated_df, settings)
    duplicated_after = int(consolidated_df[settings.timestamp_reference].duplicated().sum())

    unique_timestamp_count = int(consolidated_df[settings.timestamp_reference].nunique()) if not consolidated_df.empty else 0
    conflicting_duplicate_ratio = (
        conflicting_duplicate_timestamps / unique_timestamp_count if unique_timestamp_count else 0.0
    )
    duplicate_warning_triggered = (
        conflicting_duplicate_timestamps >= settings.duplicate_warning_threshold_count
        or conflicting_duplicate_ratio >= settings.duplicate_warning_threshold_percentage
    )
    duplicate_critical_triggered = conflicting_duplicate_ratio >= settings.duplicate_critical_threshold_percentage

    duplicate_notes: list[str] = []
    if exact_duplicates_removed > 0:
        duplicate_notes.append(f"EXACT_DUPLICATES_REMOVED:{exact_duplicates_removed}")
    if conflicting_duplicates_resolved > 0:
        duplicate_notes.append(f"CONFLICTING_DUPLICATES_RESOLVED:{conflicting_duplicates_resolved}")
    if duplicate_warning_triggered:
        duplicate_notes.append(f"DUPLICATE_POLICY:{duplicate_resolution_policy}")
    if fallback_used:
        duplicate_notes.append("DUPLICATE_CONFLICT_FALLBACK_USED")
    if duplicate_critical_triggered:
        duplicate_notes.append("DUPLICATE_CRITICAL_TRIGGERED")

    return (
        consolidated_df,
        missing_columns,
        extra_columns,
        columns_aligned,
        duplicate_notes,
        duplicated_before,
        exact_duplicates_removed,
        conflicting_duplicates_resolved,
        duplicated_after,
        duplicate_critical_triggered,
    )


def validate_expected_periods_in_final_dataset(df: pd.DataFrame, expected_periods: list[str]) -> bool:
    final_periods = sorted(df["__source_period"].dropna().astype(str).unique())
    return all(period in final_periods for period in expected_periods)


def build_period_row_count_map(silver_inputs: list[SilverInput]) -> dict[str, int]:
    return {silver_input.meta.period: int(len(silver_input.df)) for silver_input in silver_inputs}


def run_gold_build() -> tuple[dict[str, Any], Path, Path]:
    process_start = time.perf_counter()
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "config" / "config.yaml"
    config = load_config(config_path)
    paths = resolve_paths(config)
    settings = load_settings(config)

    batch_id = generate_batch_id(settings.batch_prefix)
    built_at = datetime.now().strftime(settings.timestamp_format)
    row = initialize_build_log_row(batch_id, built_at, paths, settings)
    notes: list[str] = []

    logging.info("Building gold clean dataset")
    logging.info("Build mode: %s", settings.build_mode)

    silver_files = list_silver_files(paths.silver_path)
    row["input_files_count"] = len(silver_files)
    row["input_files"] = join_values([file_path.name for file_path in silver_files])
    logging.info("Silver files detected: %s", len(silver_files))

    if not silver_files:
        row["gold_status"] = (
            GOLD_STATUS["current_preserved"] if paths.current_path.exists() else GOLD_STATUS["not_created"]
        )
        row["gold_action"] = GOLD_ACTION["preserve"] if paths.current_path.exists() else GOLD_ACTION["review"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = "NO_SILVER_INPUT_FILES"
        return row, paths.build_log_path, paths.integrated_log_path

    silver_metas = build_silver_file_metadata(silver_files, settings)
    silver_metas, official_excluded_metas = split_metas_by_official_period(silver_metas, settings)
    if settings.enforce_official_closed_period and settings.official_last_period:
        notes.append(f"OFFICIAL_LAST_PERIOD:{settings.official_last_period}")
        notes.append(f"OFFICIAL_PERIOD_POLICY:{settings.period_after_official_policy}")
        logging.info("Official closed period limit: %s", settings.official_last_period)
        if official_excluded_metas:
            excluded_periods = [meta.period for meta in official_excluded_metas]
            notes.append(f"SILVER_PERIODS_EXCLUDED_AFTER_OFFICIAL:{join_values(excluded_periods)}")
            logging.info(
                "Silver periods excluded from official gold by closed-period policy: %s",
                join_values(excluded_periods),
            )

    if not silver_metas:
        row["gold_status"] = (
            GOLD_STATUS["current_preserved"] if paths.current_path.exists() else GOLD_STATUS["not_created"]
        )
        row["gold_action"] = GOLD_ACTION["preserve"] if paths.current_path.exists() else GOLD_ACTION["review"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = " | ".join(notes + ["NO_SILVER_INPUT_FILES_WITHIN_OFFICIAL_PERIOD"])
        return row, paths.build_log_path, paths.integrated_log_path

    version_base = version_base_name(settings.output_file_name)
    baseline_dataset, baseline_notes = resolve_existing_gold_baseline(paths, settings)
    notes.extend(baseline_notes)

    if baseline_dataset is not None:
        baseline_periods = sorted(baseline_dataset.df["__source_period"].dropna().astype(str).unique())
        baseline_periods_after_official = find_periods_after_official(baseline_periods, settings)
        if baseline_periods_after_official:
            row["gold_status"] = GOLD_STATUS["review_required"]
            row["gold_action"] = GOLD_ACTION["review"]
            row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
            row["notes"] = " | ".join(
                notes
                + [
                    "BASELINE_CONTAINS_PERIODS_AFTER_OFFICIAL_LIMIT:"
                    f"{join_values(baseline_periods_after_official)}"
                ]
            )
            return row, paths.build_log_path, paths.integrated_log_path

    integrated_log_df = load_integrated_periods_log(paths)
    integrated_log_df, bootstrap_notes = bootstrap_integrated_periods_log_if_needed(
        batch_id=batch_id,
        built_at=built_at,
        paths=paths,
        settings=settings,
        integrated_log_df=integrated_log_df,
        silver_metas=silver_metas,
        baseline_dataset=baseline_dataset,
        version_base=version_base,
    )
    notes.extend(bootstrap_notes)

    effective_build_mode = settings.build_mode
    pending_metas: list[SilverFileMeta] = []
    already_integrated_metas: list[SilverFileMeta] = []
    changed_metas: list[SilverFileMeta] = []
    missing_periods_detected: list[str] = []

    if settings.build_mode == "incremental":
        integrated_state = latest_integrated_state_by_period(integrated_log_df)
        pending_metas, already_integrated_metas, changed_metas, missing_periods_detected = classify_incremental_periods(
            silver_metas=silver_metas,
            integrated_state=integrated_state,
            settings=settings,
        )
        row["pending_periods"] = join_values([meta.period for meta in pending_metas])
        row["already_integrated_periods"] = join_values([meta.period for meta in already_integrated_metas])
        row["missing_periods_detected"] = join_values(missing_periods_detected)

        if changed_metas:
            write_skip_integrated_rows(
                batch_id=batch_id,
                built_at=built_at,
                paths=paths,
                metas=changed_metas,
                status=INTEGRATED_STATUS["review_required"],
                notes="PERIOD_ALREADY_INTEGRATED_WITH_DIFFERENT_SHA256",
            )
            row["gold_status"] = (
                GOLD_STATUS["current_preserved"] if paths.current_path.exists() else GOLD_STATUS["review_required"]
            )
            row["gold_action"] = GOLD_ACTION["preserve"] if paths.current_path.exists() else GOLD_ACTION["review"]
            row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
            row["notes"] = " | ".join(notes + ["REINTEGRATION_REQUIRES_MANUAL_REVIEW"])
            return row, paths.build_log_path, paths.integrated_log_path

        if baseline_dataset is None:
            if settings.allow_full_rebuild_if_silver_available:
                effective_build_mode = "full_rebuild"
                notes.append("FALLBACK_TO_FULL_REBUILD")
                logging.info("No valid current/backup baseline. Falling back to full rebuild.")
            else:
                row["gold_status"] = GOLD_STATUS["review_required"]
                row["gold_action"] = GOLD_ACTION["review"]
                row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
                row["notes"] = " | ".join(notes + ["NO_VALID_BASELINE_FOR_INCREMENTAL_BUILD"])
                return row, paths.build_log_path, paths.integrated_log_path

        elif not pending_metas:
            row["build_mode"] = effective_build_mode
            row["new_periods_integrated"] = ""
            row["previous_rows"] = int(len(baseline_dataset.df))
            row["new_rows"] = int(len(baseline_dataset.df))
            row["row_difference"] = 0
            row["columns_total"] = len(get_public_columns(baseline_dataset.df))
            row["min_timestamp_utc"] = str(baseline_dataset.df[settings.timestamp_reference].min())
            row["max_timestamp_utc"] = str(baseline_dataset.df[settings.timestamp_reference].max())
            periods_in_baseline = sorted(baseline_dataset.df["__source_period"].dropna().astype(str).unique())
            row["months_included"] = join_values(periods_in_baseline)
            row["first_period"] = periods_in_baseline[0]
            row["last_period"] = periods_in_baseline[-1]
            row["schema_ok"] = True
            row["gold_readback_ok"] = True

            if baseline_dataset.source_name == "backup":
                try:
                    write_parquet(
                        baseline_dataset.df.drop(columns=list(INTERNAL_COLUMNS)),
                        paths.temp_path,
                        settings.current_compression,
                    )
                    if settings.validate_before_update and settings.validate_readback:
                        gold_readback_ok, readback_notes = validate_temp_gold_readback(paths.temp_path, settings)
                    else:
                        gold_readback_ok, readback_notes = True, []

                    row["gold_readback_ok"] = gold_readback_ok
                    notes.extend(readback_notes)
                    if not gold_readback_ok:
                        raise ValueError("BACKUP_RESTORED_TEMP_VALIDATION_FAILED")

                    paths.current_dir.mkdir(parents=True, exist_ok=True)
                    paths.temp_path.replace(paths.current_path)
                    row["current_updated"] = True
                    notes.append("CURRENT_RESTORED_FROM_BACKUP")
                    logging.info("Current gold restored from backup")
                except Exception as exc:  # noqa: BLE001
                    if paths.temp_path.exists():
                        paths.temp_path.unlink(missing_ok=True)
                    row["gold_status"] = GOLD_STATUS["current_preserved"]
                    row["gold_action"] = GOLD_ACTION["preserve"]
                    row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
                    row["notes"] = " | ".join(notes + [f"BACKUP_RESTORE_FAILED:{exc}"])
                    return row, paths.build_log_path, paths.integrated_log_path

            row["replication_copies_found"] = count_replication_copies(paths.backup_path, paths.versions_dir, version_base)
            row["replication_ok"] = row["replication_copies_found"] >= settings.replication_factor
            row["gold_status"] = (
                GOLD_STATUS["created_with_warnings"] if row["current_updated"] else GOLD_STATUS["skipped"]
            )
            row["gold_action"] = (
                GOLD_ACTION["update_current"] if row["current_updated"] else GOLD_ACTION["skip"]
            )
            row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
            row["notes"] = " | ".join(notes + ["NO_PENDING_PERIODS"])
            return row, paths.build_log_path, paths.integrated_log_path

    row["build_mode"] = effective_build_mode

    if effective_build_mode == "full_rebuild":
        selected_metas = silver_metas
        row["pending_periods"] = join_values([meta.period for meta in selected_metas])
        row["already_integrated_periods"] = ""
        row["missing_periods_detected"] = row["missing_periods_detected"] or join_values(missing_periods_detected)
        selected_baseline = baseline_dataset
    else:
        selected_metas = pending_metas
        selected_baseline = baseline_dataset

    try:
        silver_inputs = load_silver_inputs(selected_metas, settings)
    except Exception as exc:  # noqa: BLE001
        write_skip_integrated_rows(
            batch_id=batch_id,
            built_at=built_at,
            paths=paths,
            metas=selected_metas,
            status=INTEGRATED_STATUS["failed"],
            notes=f"SILVER_VALIDATION_FAILED:{exc}",
        )
        row["gold_status"] = (
            GOLD_STATUS["current_preserved"] if paths.current_path.exists() else GOLD_STATUS["not_created"]
        )
        row["gold_action"] = GOLD_ACTION["preserve"] if paths.current_path.exists() else GOLD_ACTION["review"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = " | ".join(notes + [f"SILVER_LOADING_ERROR:{exc}"])
        return row, paths.build_log_path, paths.integrated_log_path

    logging.info("Loading selected silver files completed")
    logging.info("Silver files used: %s", len(silver_inputs))

    if selected_baseline is not None:
        row["previous_rows"] = int(len(selected_baseline.df))
    else:
        row["previous_rows"] = 0

    try:
        (
            consolidated_df,
            missing_columns,
            extra_columns,
            columns_aligned,
            duplicate_notes,
            duplicated_before,
            exact_duplicates_removed,
            conflicting_duplicates_resolved,
            duplicated_after,
            duplicate_critical_triggered,
        ) = build_gold_dataframe(
            base_dataset=selected_baseline if effective_build_mode == "incremental" else None,
            silver_inputs=silver_inputs,
            settings=settings,
        )
    except Exception as exc:  # noqa: BLE001
        write_skip_integrated_rows(
            batch_id=batch_id,
            built_at=built_at,
            paths=paths,
            metas=selected_metas,
            status=INTEGRATED_STATUS["failed"],
            notes=f"GOLD_BUILD_FAILED:{exc}",
        )
        row["gold_status"] = (
            GOLD_STATUS["current_preserved"] if paths.current_path.exists() else GOLD_STATUS["review_required"]
        )
        row["gold_action"] = GOLD_ACTION["preserve"] if paths.current_path.exists() else GOLD_ACTION["review"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = " | ".join(notes + [str(exc)])
        return row, paths.build_log_path, paths.integrated_log_path

    row["schema_ok"] = True
    row["columns_total"] = len(get_public_columns(consolidated_df))
    row["duplicated_timestamp_utc_before"] = duplicated_before
    row["exact_duplicates_removed"] = exact_duplicates_removed
    row["conflicting_duplicates_resolved"] = conflicting_duplicates_resolved
    row["duplicated_timestamp_utc_after"] = duplicated_after
    notes.extend(duplicate_notes)

    inherited_incomplete_periods = load_incomplete_periods_from_silver_log(paths, settings)
    notes.extend(detect_global_gap_notes(consolidated_df, settings, inherited_incomplete_periods))

    expected_periods = [silver_input.meta.period for silver_input in silver_inputs]
    if effective_build_mode == "incremental" and selected_baseline is not None:
        expected_periods.extend(sorted(selected_baseline.df["__source_period"].dropna().astype(str).unique()))

    if not validate_expected_periods_in_final_dataset(consolidated_df, expected_periods):
        write_skip_integrated_rows(
            batch_id=batch_id,
            built_at=built_at,
            paths=paths,
            metas=selected_metas,
            status=INTEGRATED_STATUS["review_required"],
            notes="EXPECTED_PERIODS_NOT_PRESENT_IN_FINAL_GOLD",
        )
        row["gold_status"] = (
            GOLD_STATUS["current_preserved"] if paths.current_path.exists() else GOLD_STATUS["review_required"]
        )
        row["gold_action"] = GOLD_ACTION["preserve"] if paths.current_path.exists() else GOLD_ACTION["review"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = " | ".join(notes + ["EXPECTED_PERIODS_NOT_PRESENT_IN_FINAL_GOLD"])
        return row, paths.build_log_path, paths.integrated_log_path

    public_gold_df = consolidated_df.drop(columns=list(INTERNAL_COLUMNS))
    row["new_rows"] = int(len(public_gold_df))
    row["row_difference"] = int(row["new_rows"]) - int(row["previous_rows"])
    row["min_timestamp_utc"] = str(public_gold_df[settings.timestamp_reference].min())
    row["max_timestamp_utc"] = str(public_gold_df[settings.timestamp_reference].max())

    months_included = sorted(consolidated_df["__source_period"].dropna().astype(str).unique())
    row["months_included"] = join_values(months_included)
    row["first_period"] = months_included[0] if months_included else ""
    row["last_period"] = months_included[-1] if months_included else ""

    periods_after_official = find_periods_after_official(months_included, settings)
    if periods_after_official:
        write_skip_integrated_rows(
            batch_id=batch_id,
            built_at=built_at,
            paths=paths,
            metas=selected_metas,
            status=INTEGRATED_STATUS["review_required"],
            notes="FINAL_GOLD_CONTAINS_PERIODS_AFTER_OFFICIAL_LIMIT",
        )
        row["gold_status"] = (
            GOLD_STATUS["current_preserved"] if paths.current_path.exists() else GOLD_STATUS["review_required"]
        )
        row["gold_action"] = GOLD_ACTION["preserve"] if paths.current_path.exists() else GOLD_ACTION["review"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = " | ".join(
            notes
            + [
                "FINAL_GOLD_CONTAINS_PERIODS_AFTER_OFFICIAL_LIMIT:"
                f"{join_values(periods_after_official)}"
            ]
        )
        return row, paths.build_log_path, paths.integrated_log_path

    if not settings.allow_row_decrease and int(row["new_rows"]) < int(row["previous_rows"]):
        write_skip_integrated_rows(
            batch_id=batch_id,
            built_at=built_at,
            paths=paths,
            metas=selected_metas,
            status=INTEGRATED_STATUS["review_required"],
            notes="ROW_DECREASE_BLOCKED",
        )
        row["gold_status"] = GOLD_STATUS["current_preserved"]
        row["gold_action"] = GOLD_ACTION["preserve"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = " | ".join(notes + ["ROW_DECREASE_BLOCKED"])
        return row, paths.build_log_path, paths.integrated_log_path

    try:
        write_parquet(public_gold_df, paths.temp_path, settings.current_compression)
        logging.info("Temporary gold dataset created")
    except Exception as exc:  # noqa: BLE001
        write_skip_integrated_rows(
            batch_id=batch_id,
            built_at=built_at,
            paths=paths,
            metas=selected_metas,
            status=INTEGRATED_STATUS["failed"],
            notes=f"TEMP_GOLD_WRITE_FAILED:{exc}",
        )
        row["gold_status"] = (
            GOLD_STATUS["current_preserved"] if paths.current_path.exists() else GOLD_STATUS["not_created"]
        )
        row["gold_action"] = GOLD_ACTION["preserve"] if paths.current_path.exists() else GOLD_ACTION["review"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = " | ".join(notes + [f"TEMP_GOLD_WRITE_FAILED:{exc}"])
        return row, paths.build_log_path, paths.integrated_log_path

    if settings.validate_before_update and settings.validate_readback:
        try:
            gold_readback_ok, readback_notes = validate_temp_gold_readback(paths.temp_path, settings)
        except Exception as exc:  # noqa: BLE001
            gold_readback_ok = False
            readback_notes = [f"TEMP_GOLD_READBACK_EXCEPTION:{exc}"]
    else:
        gold_readback_ok = True
        readback_notes = []

    row["gold_readback_ok"] = gold_readback_ok
    notes.extend(readback_notes)

    if not gold_readback_ok or duplicate_critical_triggered:
        if paths.temp_path.exists():
            paths.temp_path.unlink(missing_ok=True)
        write_skip_integrated_rows(
            batch_id=batch_id,
            built_at=built_at,
            paths=paths,
            metas=selected_metas,
            status=INTEGRATED_STATUS["review_required"],
            notes="TEMP_VALIDATION_FAILED",
        )
        row["gold_status"] = (
            GOLD_STATUS["current_preserved"] if paths.current_path.exists() else GOLD_STATUS["review_required"]
        )
        row["gold_action"] = GOLD_ACTION["preserve"] if paths.current_path.exists() else GOLD_ACTION["review"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = " | ".join(notes + ["TEMP_VALIDATION_FAILED"])
        return row, paths.build_log_path, paths.integrated_log_path

    logging.info("Temporary gold validation: OK")

    try:
        if selected_baseline is not None and selected_baseline.source_name == "current":
            write_parquet(
                selected_baseline.df.drop(columns=list(INTERNAL_COLUMNS)),
                paths.backup_path,
                settings.backup_compression,
            )
            row["backup_created"] = True
            notes.append("PREVIOUS_CURRENT_BACKED_UP")
            logging.info("Previous current backed up")

        paths.current_dir.mkdir(parents=True, exist_ok=True)
        paths.temp_path.replace(paths.current_path)
        row["current_updated"] = True
        logging.info("Current gold updated")
    except Exception as exc:  # noqa: BLE001
        if paths.temp_path.exists():
            paths.temp_path.unlink(missing_ok=True)
        write_skip_integrated_rows(
            batch_id=batch_id,
            built_at=built_at,
            paths=paths,
            metas=selected_metas,
            status=INTEGRATED_STATUS["failed"],
            notes=f"CURRENT_UPDATE_FAILED:{exc}",
        )
        row["gold_status"] = (
            GOLD_STATUS["current_preserved"] if paths.current_path.exists() else GOLD_STATUS["not_created"]
        )
        row["gold_action"] = GOLD_ACTION["preserve"] if paths.current_path.exists() else GOLD_ACTION["review"]
        row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
        row["notes"] = " | ".join(notes + [f"CURRENT_UPDATE_FAILED:{exc}"])
        return row, paths.build_log_path, paths.integrated_log_path

    version_path = get_next_version_path(paths.versions_dir, version_base)
    version_created = False
    try:
        write_parquet(public_gold_df, version_path, settings.versions_compression)
        version_created = True
        row["version_created"] = True
        row["gold_version_path"] = version_path.as_posix()
        logging.info("Version created: %s", version_path.name)
    except Exception as exc:  # noqa: BLE001
        notes.append(f"VERSION_CREATE_FAILED:{exc}")
        logging.warning("Version creation failed: %s", exc)

    row["versions_deleted_by_retention"] = apply_version_retention(
        versions_dir=paths.versions_dir,
        version_base=version_base,
        max_versions_to_keep=settings.max_versions_to_keep,
    )

    (
        replication_copies_found,
        replication_copies_created,
        replication_ok,
        backup_created_for_replication,
        replication_versions_created,
    ) = enforce_replication_factor(
        current_df=public_gold_df,
        paths=paths,
        settings=settings,
        version_base=version_base,
    )
    row["replication_copies_found"] = replication_copies_found
    row["replication_copies_created"] = replication_copies_created
    row["replication_ok"] = replication_ok
    if backup_created_for_replication:
        row["backup_created"] = True
        notes.append("BACKUP_CREATED_FOR_REPLICATION")
    if replication_versions_created:
        notes.append(f"REPLICATION_VERSIONS_CREATED:{join_values(replication_versions_created)}")

    integrated_period_row_count = build_period_row_count_map(silver_inputs)
    gold_version_id = version_path.stem if version_created else paths.current_path.stem
    integrated_rows = [
        build_integrated_log_row(
            batch_id=batch_id,
            integrated_at=built_at,
            period=silver_input.meta.period,
            silver_file=silver_input.meta.file_path.name,
            silver_path=silver_input.meta.file_path.as_posix(),
            silver_sha256=silver_input.meta.sha256,
            gold_version_id=gold_version_id,
            gold_path=paths.current_path.as_posix(),
            rows_integrated=integrated_period_row_count[silver_input.meta.period],
            status=INTEGRATED_STATUS["integrated"],
            notes=f"BUILD_MODE:{effective_build_mode}",
        )
        for silver_input in silver_inputs
    ]
    if integrated_rows:
        append_integrated_period_rows(paths, integrated_rows)

    row["new_periods_integrated"] = join_values([meta.period for meta in selected_metas])

    warning_conditions = any(
        [
            row["build_mode"] == "full_rebuild" and settings.build_mode == "incremental",
            bool(missing_columns),
            bool(extra_columns),
            columns_aligned,
            exact_duplicates_removed > 0,
            conflicting_duplicates_resolved > 0,
            not replication_ok,
            any(note.startswith("INHERITED_BOUNDARY_GAPS") for note in notes),
            any(note.startswith("UNEXPECTED_GAPS") for note in notes),
            any(note.startswith("VERSION_CREATE_FAILED") for note in notes),
        ]
    )

    if not replication_ok:
        notes.append("REPLICATION_WARNING")
        logging.warning("Replication factor could not be fully satisfied")
    else:
        notes.append("REPLICATION_OK")
        logging.info("Replication OK")

    row["gold_status"] = GOLD_STATUS["created_with_warnings"] if warning_conditions else GOLD_STATUS["created"]
    row["gold_action"] = GOLD_ACTION["update_current"]
    row["processing_time_seconds"] = round(time.perf_counter() - process_start, 4)
    row["notes"] = " | ".join(notes)
    logging.info("Status: %s", row["gold_status"])
    return row, paths.build_log_path, paths.integrated_log_path


def print_summary(row: dict[str, Any], build_log_path: Path, integrated_log_path: Path) -> None:
    print("Gold clean build completed.")
    print()
    print(f"Batch ID: {row['batch_id']}")
    print(f"Build mode: {row['build_mode']}")
    print()
    print(f"Silver files detected: {row['input_files_count']}")
    new_integrated_count = len([value for value in str(row['new_periods_integrated']).split(';') if value])
    already_integrated_count = len([value for value in str(row['already_integrated_periods']).split(';') if value])
    print(f"Pending periods integrated: {new_integrated_count}")
    print(f"Already integrated periods: {already_integrated_count}")
    print()
    print(f"Rows previous current: {row['previous_rows'] or 0}")
    print(f"Rows new gold: {row['new_rows'] or 0}")
    print(f"Columns total: {row['columns_total'] or 0}")
    print(f"Period range: {row['first_period'] or '-'} -> {row['last_period'] or '-'}")
    notes = [value for value in str(row.get("notes", "")).split(" | ") if value]
    official_notes = [value for value in notes if value.startswith("OFFICIAL_LAST_PERIOD:")]
    excluded_notes = [value for value in notes if value.startswith("SILVER_PERIODS_EXCLUDED_AFTER_OFFICIAL:")]
    if official_notes:
        print(f"Official closed period limit: {official_notes[-1].split(':', 1)[1]}")
    if excluded_notes:
        print(f"Periods excluded after official limit: {excluded_notes[-1].split(':', 1)[1]}")
    print()
    print(f"Current updated: {str(row['current_updated']).lower()}")
    print(f"Backup created: {str(row['backup_created']).lower()}")
    print(f"Version created: {str(row['version_created']).lower()}")
    print()
    print(f"Current compression codec: {row['current_compression_codec']}")
    print(f"Backup compression codec: {row['backup_compression_codec']}")
    print(f"Version compression codec: {row['version_compression_codec']}")
    print()
    print(f"Replication factor required: {row['replication_factor_required']}")
    print(f"Replication copies found: {row['replication_copies_found'] or 0}")
    print(f"Replication copies created: {row['replication_copies_created'] or 0}")
    print(f"Replication OK: {str(row['replication_ok']).lower()}")
    print()
    print(f"Retention enabled: {str(row['retention_enabled']).lower()}")
    print()
    print(f"Gold status: {row['gold_status']}")
    print()
    print("Logs updated:")
    print(build_log_path.as_posix())
    print(integrated_log_path.as_posix())


def main() -> None:
    setup_logging()
    row, build_log_path, integrated_log_path = run_gold_build()
    append_build_log_row(build_log_path, row)
    print_summary(row, build_log_path, integrated_log_path)


if __name__ == "__main__":
    main()
