from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

matplotlib.use("Agg")


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "config" / "configEDA_processed.yaml"
CSV_ENCODING = "utf-8-sig"


@dataclass
class Paths:
    root: Path
    gold_dataset: Path
    processed_dataset: Path
    sensor_dictionary: Path
    original_eda_results: Path
    transformation_main_log: Path
    transformation_detail_log: Path
    eda_root: Path
    data: Path
    results: Path
    figures: Path
    reports: Path
    logs: Path
    scripts: Path


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"No existe la configuracion EDA processed requerida: {config_path}"
        )
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_paths(config: dict[str, Any]) -> Paths:
    paths_cfg = config["paths"]
    return Paths(
        root=PROJECT_ROOT,
        gold_dataset=PROJECT_ROOT / paths_cfg["gold_clean_source"],
        processed_dataset=PROJECT_ROOT / paths_cfg["processed_source"],
        sensor_dictionary=PROJECT_ROOT / paths_cfg["sensor_dictionary"],
        original_eda_results=PROJECT_ROOT / paths_cfg["original_eda_results"],
        transformation_main_log=PROJECT_ROOT / paths_cfg["transformation_main_log"],
        transformation_detail_log=PROJECT_ROOT / paths_cfg["transformation_detail_log"],
        eda_root=PROJECT_ROOT / paths_cfg["eda_root"],
        data=PROJECT_ROOT / paths_cfg["data"],
        results=PROJECT_ROOT / paths_cfg["results"],
        figures=PROJECT_ROOT / paths_cfg["figures"],
        reports=PROJECT_ROOT / paths_cfg["reports"],
        logs=PROJECT_ROOT / paths_cfg["logs"],
        scripts=PROJECT_ROOT / paths_cfg["scripts"],
    )


def ensure_directories(paths: Paths) -> None:
    for directory in (
        paths.eda_root,
        paths.data,
        paths.results,
        paths.figures,
        paths.reports,
        paths.logs,
        paths.scripts,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def clear_directory_files(directory: Path, pattern: str) -> None:
    for candidate in directory.glob(pattern):
        if candidate.is_file():
            candidate.unlink()


def setup_logger(log_file: Path, config: dict[str, Any]) -> logging.Logger:
    logger = logging.getLogger("eda_processed")
    logger.setLevel(getattr(logging, config["logging"]["level"], logging.INFO))
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if config["logging"].get("console_output", True):
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger


def relative_project_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def normalize_dataset_column(column_name: str) -> str:
    value = str(column_name).strip().lower()
    if value.startswith("pi_brrc_s1_"):
        value = value[len("pi_brrc_s1_") :]
    elif value.startswith("pi_"):
        value = value[len("pi_") :]
    return value.replace("-", "_")


def normalize_sensor_id(sensor_id: str) -> str:
    value = str(sensor_id).strip().lower().replace("/", "\\")
    value = re.sub(r"^\\\\+pi-brrc-s1\\", "", value)
    return value.replace("-", "_")


def normalize_variable_name(variable_name: str) -> str:
    return str(variable_name).strip().lower().replace("-", "_")


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding=CSV_ENCODING)


def expected_records_for_month(
    year_month: str, timezone_name: str, expected_frequency_minutes: int
) -> int:
    period_start = pd.Timestamp(f"{year_month}-01 00:00:00")
    next_month_start = (period_start + pd.offsets.MonthBegin(1)).replace(day=1)
    start = period_start.tz_localize(timezone_name)
    end = next_month_start.tz_localize(timezone_name)
    return len(
        pd.date_range(
            start=start,
            end=end,
            freq=f"{expected_frequency_minutes}min",
            inclusive="left",
        )
    )


def compute_mode_frequency_minutes(series: pd.Series) -> float | None:
    clean_series = pd.Series(series).dropna().drop_duplicates().sort_values()
    if len(clean_series) < 2:
        return None
    diffs = clean_series.diff().dropna().dt.total_seconds().div(60)
    diffs = diffs[diffs > 0]
    if diffs.empty:
        return None
    mode_values = diffs.mode()
    if mode_values.empty:
        return None
    return float(mode_values.iloc[0])


def validate_dictionary(sensor_dictionary: pd.DataFrame, config: dict[str, Any]) -> None:
    required_columns = config["dictionary"]["required_columns"]
    missing = [column for column in required_columns if column not in sensor_dictionary.columns]
    if missing:
        raise ValueError(
            f"Faltan columnas obligatorias en el diccionario para EDA processed: {missing}"
        )


def map_dataset_columns_to_dictionary(
    dataset_columns: list[str], sensor_dictionary: pd.DataFrame
) -> tuple[pd.DataFrame, list[str], list[str]]:
    dictionary = sensor_dictionary.copy()
    dictionary["normalized_sensor_id"] = dictionary["sensor_id"].map(normalize_sensor_id)
    dictionary["normalized_variable_name"] = dictionary["variable_name"].map(
        normalize_variable_name
    )

    exact_variable_frame = dictionary.drop_duplicates(subset=["variable_name"]).copy()
    exact_variable_frame["exact_variable_key"] = (
        exact_variable_frame["variable_name"].astype(str).str.strip().str.lower()
    )
    exact_variable_map = exact_variable_frame.set_index("exact_variable_key").to_dict("index")
    normalized_variable_map = (
        dictionary.drop_duplicates(subset=["normalized_variable_name"])
        .set_index("normalized_variable_name")
        .to_dict("index")
    )
    normalized_sensor_map = (
        dictionary.drop_duplicates(subset=["normalized_sensor_id"])
        .set_index("normalized_sensor_id")
        .to_dict("index")
    )

    mapped_rows: list[dict[str, Any]] = []
    unmapped_columns: list[str] = []
    used_dictionary_keys: list[str] = []

    for dataset_column in dataset_columns:
        column_lower = str(dataset_column).strip().lower()
        normalized_column = normalize_dataset_column(dataset_column)
        metadata: dict[str, Any] | None = None
        mapping_method = ""

        if column_lower in exact_variable_map:
            metadata = exact_variable_map[column_lower]
            mapping_method = "variable_name_exact"
        elif normalized_column in normalized_variable_map:
            metadata = normalized_variable_map[normalized_column]
            mapping_method = "variable_name_normalized"
        elif normalized_column in normalized_sensor_map:
            metadata = normalized_sensor_map[normalized_column]
            mapping_method = "sensor_id_normalized"

        if metadata is None:
            unmapped_columns.append(dataset_column)
            continue

        used_dictionary_keys.append(normalize_sensor_id(metadata["sensor_id"]))
        mapped_rows.append(
            {
                "dataset_column": dataset_column,
                "sensor_id": metadata["sensor_id"],
                "variable_name": metadata["variable_name"],
                "description": metadata.get("description"),
                "operational_family": metadata.get("operational_family"),
                "physical_quantity": metadata.get("physical_quantity"),
                "unit": metadata.get("unit"),
                "variable_type": metadata.get("variable_type"),
                "mapping_method": mapping_method,
            }
        )

    unused_dictionary_rows = dictionary[
        ~dictionary["normalized_sensor_id"].isin(set(used_dictionary_keys))
    ].copy()
    return pd.DataFrame(mapped_rows), unmapped_columns, unused_dictionary_rows["variable_name"].tolist()


def create_processed_validation_dataframe(
    mapping_df: pd.DataFrame,
    unmapped_columns: list[str],
    unused_dictionary_variables: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in mapping_df.to_dict("records"):
        rows.append(
            {
                **row,
                "exists_in_processed_dataset": True,
                "exists_in_dictionary": True,
                "status": "OK",
                "notes": "",
            }
        )
    for dataset_column in unmapped_columns:
        rows.append(
            {
                "dataset_column": dataset_column,
                "sensor_id": None,
                "variable_name": None,
                "description": None,
                "operational_family": None,
                "physical_quantity": None,
                "unit": None,
                "variable_type": None,
                "mapping_method": None,
                "exists_in_processed_dataset": True,
                "exists_in_dictionary": False,
                "status": "MISSING_IN_DICTIONARY",
                "notes": "Columna presente en processed_v1 sin correspondencia en el diccionario.",
            }
        )
    for variable_name in unused_dictionary_variables:
        rows.append(
            {
                "dataset_column": None,
                "sensor_id": None,
                "variable_name": variable_name,
                "description": None,
                "operational_family": None,
                "physical_quantity": None,
                "unit": None,
                "variable_type": None,
                "mapping_method": None,
                "exists_in_processed_dataset": False,
                "exists_in_dictionary": True,
                "status": "UNUSED_IN_PROCESSED_DATASET",
                "notes": "Tag presente en el diccionario maestro pero no activo en processed_v1.",
            }
        )
    validation_df = pd.DataFrame(rows)
    sort_columns = ["exists_in_processed_dataset", "status", "dataset_column", "variable_name"]
    return validation_df.sort_values(
        by=sort_columns,
        ascending=[False, True, True, True],
        na_position="last",
    ).reset_index(drop=True)


def create_columns_profile(
    dataset: pd.DataFrame, mapping_df: pd.DataFrame
) -> pd.DataFrame:
    total_rows = len(dataset)
    rows: list[dict[str, Any]] = []

    for meta in mapping_df.to_dict("records"):
        column = meta["dataset_column"]
        series = dataset[column]
        non_null = int(series.notna().sum())
        null_count = int(series.isna().sum())
        unique_count = int(series.nunique(dropna=True))
        is_numeric = pd.api.types.is_numeric_dtype(series)
        clean = series.dropna()

        row = {
            "dataset_column": column,
            "sensor_id": meta.get("sensor_id"),
            "variable_name": meta.get("variable_name"),
            "description": meta.get("description"),
            "operational_family": meta.get("operational_family"),
            "physical_quantity": meta.get("physical_quantity"),
            "unit": meta.get("unit"),
            "variable_type": meta.get("variable_type"),
            "dtype": str(series.dtype),
            "row_count": total_rows,
            "non_null_count": non_null,
            "null_count": null_count,
            "null_percentage": round((null_count / total_rows) * 100, 6)
            if total_rows
            else 0.0,
            "unique_count": unique_count,
            "is_constant": bool(unique_count <= 1 and non_null > 0),
            "is_all_null": bool(non_null == 0),
            "is_all_zero": bool(
                is_numeric and non_null > 0 and clean.eq(0).all()
            ),
            "min": float(clean.min()) if is_numeric and not clean.empty else None,
            "mean": float(clean.mean()) if is_numeric and not clean.empty else None,
            "median": float(clean.median()) if is_numeric and not clean.empty else None,
            "max": float(clean.max()) if is_numeric and not clean.empty else None,
            "std": float(clean.std()) if is_numeric and not clean.empty else None,
            "negative_values_count": int((clean < 0).sum()) if is_numeric else 0,
            "negative_values_percentage": round(
                (int((clean < 0).sum()) / non_null) * 100, 6
            )
            if is_numeric and non_null
            else 0.0,
        }
        rows.append(row)

    return pd.DataFrame(rows)


def create_time_coverage_by_month(
    dataset: pd.DataFrame,
    timestamp_column: str,
    timezone_name: str,
    expected_frequency_minutes: int,
) -> pd.DataFrame:
    frame = dataset[[timestamp_column]].dropna().copy()
    frame["_year_month"] = frame[timestamp_column].dt.tz_convert(timezone_name).dt.strftime(
        "%Y-%m"
    )

    rows: list[dict[str, Any]] = []
    for year_month, group in frame.groupby("_year_month", sort=True):
        timestamps = group[timestamp_column].dropna().sort_values()
        expected_records = expected_records_for_month(
            year_month, timezone_name, expected_frequency_minutes
        )
        actual_records = int(timestamps.shape[0])
        coverage = round((actual_records / expected_records) * 100, 6) if expected_records else 0.0

        diffs = timestamps.diff().dropna().dt.total_seconds().div(60)
        diffs = diffs[diffs > 0]
        largest_gap_minutes = (
            int(diffs.max()) if not diffs.empty else 0
        )
        gap_count = int((diffs > expected_frequency_minutes).sum()) if not diffs.empty else 0
        mode_frequency = (
            float(diffs.mode().iloc[0]) if not diffs.empty and not diffs.mode().empty else None
        )

        rows.append(
            {
                "year_month": year_month,
                "timestamp_min": timestamps.min().isoformat() if not timestamps.empty else None,
                "timestamp_max": timestamps.max().isoformat() if not timestamps.empty else None,
                "expected_records": expected_records,
                "actual_records": actual_records,
                "coverage_percentage": coverage,
                "missing_records_estimated": max(expected_records - actual_records, 0),
                "gap_count": gap_count,
                "largest_gap_minutes": largest_gap_minutes,
                "most_common_frequency_minutes": mode_frequency,
                "status": "OK" if coverage >= 99.0 else "WARNING",
                "notes": "" if coverage >= 99.0 else "Cobertura inferior al dataset original.",
            }
        )

    return pd.DataFrame(rows)


def create_processed_dataset_overview(
    dataset: pd.DataFrame,
    mapping_df: pd.DataFrame,
    config: dict[str, Any],
    paths: Paths,
    output_dataset_path: Path,
) -> pd.DataFrame:
    timestamp_column = config["eda"]["preferred_timestamp_column"]
    months_covered = (
        dataset[timestamp_column]
        .dt.tz_convert(config["project"]["timezone"])
        .dt.strftime("%Y-%m")
        .dropna()
        .unique()
        .tolist()
    )
    sensor_columns = mapping_df["dataset_column"].tolist()
    return pd.DataFrame(
        [
            {
                "dataset_name": paths.processed_dataset.name,
                "dataset_path": relative_project_path(paths.processed_dataset),
                "eda_dataset_path": relative_project_path(output_dataset_path),
                "sensor_dictionary_path": relative_project_path(paths.sensor_dictionary),
                "rows": len(dataset),
                "columns": len(dataset.columns),
                "sensor_count": len(sensor_columns),
                "timestamp_min_utc": dataset[timestamp_column].dropna().min().isoformat(),
                "timestamp_max_utc": dataset[timestamp_column].dropna().max().isoformat(),
                "months_covered": " | ".join(months_covered),
                "expected_frequency_minutes": config["eda"]["expected_frequency_minutes"],
                "dominant_frequency_minutes": compute_mode_frequency_minutes(
                    dataset[timestamp_column]
                ),
                "duplicated_rows": int(dataset.duplicated().sum()),
                "dataframe_memory_mb": dataset.memory_usage(deep=True).sum() / (1024**2),
                "total_sensor_nulls": int(dataset[sensor_columns].isna().sum().sum()),
                "total_sensor_negatives": int((dataset[sensor_columns] < 0).sum().sum()),
            }
        ]
    )


def create_records_by_month_comparison(
    original_coverage_df: pd.DataFrame, processed_coverage_df: pd.DataFrame
) -> pd.DataFrame:
    merged = original_coverage_df[
        ["year_month", "expected_records", "actual_records"]
    ].rename(
        columns={"actual_records": "original_actual_records"}
    ).merge(
        processed_coverage_df[["year_month", "actual_records"]],
        on="year_month",
        how="outer",
    )
    merged = merged.rename(columns={"actual_records": "processed_actual_records"})
    merged["records_delta"] = (
        merged["processed_actual_records"].fillna(0)
        - merged["original_actual_records"].fillna(0)
    )
    return merged.sort_values("year_month").reset_index(drop=True)


def create_monthly_coverage_comparison(
    original_coverage_df: pd.DataFrame, processed_coverage_df: pd.DataFrame
) -> pd.DataFrame:
    merged = original_coverage_df[
        ["year_month", "coverage_percentage", "missing_records_estimated", "gap_count"]
    ].rename(
        columns={
            "coverage_percentage": "coverage_percentage_original",
            "missing_records_estimated": "missing_records_original",
            "gap_count": "gap_count_original",
        }
    ).merge(
        processed_coverage_df[
            ["year_month", "coverage_percentage", "missing_records_estimated", "gap_count"]
        ].rename(
            columns={
                "coverage_percentage": "coverage_percentage_processed",
                "missing_records_estimated": "missing_records_processed",
                "gap_count": "gap_count_processed",
            }
        ),
        on="year_month",
        how="outer",
    )
    merged["coverage_delta"] = (
        merged["coverage_percentage_processed"].fillna(0)
        - merged["coverage_percentage_original"].fillna(0)
    )
    return merged.sort_values("year_month").reset_index(drop=True)


def create_nulls_comparison(
    original_profile: pd.DataFrame, processed_profile: pd.DataFrame
) -> pd.DataFrame:
    merged = original_profile[
        ["dataset_column", "sensor_id", "variable_name", "null_count", "null_percentage"]
    ].rename(
        columns={
            "null_count": "null_count_original",
            "null_percentage": "null_percentage_original",
        }
    ).merge(
        processed_profile[
            ["dataset_column", "sensor_id", "variable_name", "null_count", "null_percentage"]
        ].rename(
            columns={
                "null_count": "null_count_processed",
                "null_percentage": "null_percentage_processed",
            }
        ),
        on=["dataset_column", "sensor_id", "variable_name"],
        how="inner",
    )
    merged["null_count_reduction"] = (
        merged["null_count_original"] - merged["null_count_processed"]
    )
    merged["null_percentage_reduction"] = (
        merged["null_percentage_original"] - merged["null_percentage_processed"]
    )
    return merged.sort_values(
        by=["null_count_reduction", "null_count_original"], ascending=[False, False]
    ).reset_index(drop=True)


def create_negatives_comparison(
    original_profile: pd.DataFrame, processed_profile: pd.DataFrame
) -> pd.DataFrame:
    merged = original_profile[
        [
            "dataset_column",
            "sensor_id",
            "variable_name",
            "physical_quantity",
            "negative_values_count",
            "negative_values_percentage",
        ]
    ].rename(
        columns={
            "negative_values_count": "negative_values_count_original",
            "negative_values_percentage": "negative_values_percentage_original",
        }
    ).merge(
        processed_profile[
            [
                "dataset_column",
                "sensor_id",
                "variable_name",
                "physical_quantity",
                "negative_values_count",
                "negative_values_percentage",
            ]
        ].rename(
            columns={
                "negative_values_count": "negative_values_count_processed",
                "negative_values_percentage": "negative_values_percentage_processed",
            }
        ),
        on=["dataset_column", "sensor_id", "variable_name", "physical_quantity"],
        how="inner",
    )
    merged["negative_values_reduction"] = (
        merged["negative_values_count_original"] - merged["negative_values_count_processed"]
    )
    return merged.sort_values(
        by=["negative_values_reduction", "negative_values_count_original"],
        ascending=[False, False],
    ).reset_index(drop=True)


def create_sensor_change_summary(
    gold_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    original_profile: pd.DataFrame,
    processed_profile: pd.DataFrame,
) -> pd.DataFrame:
    sensor_columns = [
        column
        for column in processed_df.columns
        if column not in {"timestamp_local", "timestamp_utc"}
        and column in gold_df.columns
    ]
    original_lookup = original_profile.set_index("dataset_column").to_dict("index")
    processed_lookup = processed_profile.set_index("dataset_column").to_dict("index")

    rows: list[dict[str, Any]] = []
    total_rows = len(processed_df)

    for column in sensor_columns:
        original_series = gold_df[column]
        processed_series = processed_df[column]
        diff_mask = ~((original_series == processed_series) | (original_series.isna() & processed_series.isna()))
        changed_cells = int(diff_mask.sum())
        original_meta = original_lookup.get(column, {})
        processed_meta = processed_lookup.get(column, {})

        rows.append(
            {
                "dataset_column": column,
                "sensor_id": processed_meta.get("sensor_id"),
                "variable_name": processed_meta.get("variable_name"),
                "physical_quantity": processed_meta.get("physical_quantity"),
                "changed_cells_count": changed_cells,
                "changed_cells_percentage": round((changed_cells / total_rows) * 100, 6)
                if total_rows
                else 0.0,
                "null_count_original": original_meta.get("null_count"),
                "null_count_processed": processed_meta.get("null_count"),
                "negative_values_count_original": original_meta.get("negative_values_count"),
                "negative_values_count_processed": processed_meta.get(
                    "negative_values_count"
                ),
                "mean_original": original_meta.get("mean"),
                "mean_processed": processed_meta.get("mean"),
                "median_original": original_meta.get("median"),
                "median_processed": processed_meta.get("median"),
                "std_original": original_meta.get("std"),
                "std_processed": processed_meta.get("std"),
            }
        )

    return pd.DataFrame(rows).sort_values(
        by=["changed_cells_count", "variable_name"], ascending=[False, True]
    ).reset_index(drop=True)


def create_excluded_variables_comparison(
    original_profile: pd.DataFrame, processed_profile: pd.DataFrame
) -> pd.DataFrame:
    processed_columns = set(processed_profile["dataset_column"].tolist())
    excluded = original_profile[~original_profile["dataset_column"].isin(processed_columns)].copy()
    if excluded.empty:
        return pd.DataFrame(
            columns=[
                "dataset_column",
                "sensor_id",
                "variable_name",
                "operational_family",
                "physical_quantity",
                "null_count",
                "negative_values_count",
                "notes",
            ]
        )
    excluded["notes"] = "Variable presente en Gold Clean y excluida de processed_v1."
    return excluded[
        [
            "dataset_column",
            "sensor_id",
            "variable_name",
            "operational_family",
            "physical_quantity",
            "null_count",
            "negative_values_count",
            "notes",
        ]
    ].sort_values("variable_name").reset_index(drop=True)


def create_transformation_actions_summary(
    main_log_df: pd.DataFrame, detail_log_df: pd.DataFrame
) -> pd.DataFrame:
    summary_rows: list[dict[str, Any]] = []
    for action, frame in detail_log_df.groupby("action", dropna=False):
        if action == "excluded_variable":
            metric_type = "excluded_columns"
            impact_magnitude = int(frame.get("affected_columns_count", pd.Series(dtype=float)).fillna(0).sum())
        else:
            metric_type = "affected_rows_or_cells"
            impact_magnitude = int(frame["affected_rows"].fillna(0).sum())
        summary_rows.append(
            {
                "action": action,
                "metric_type": metric_type,
                "impact_magnitude": impact_magnitude,
                "variable_events": int(frame["variable_name"].count()),
            }
        )
    grouped = (
        pd.DataFrame(summary_rows)
        .sort_values(by="impact_magnitude", ascending=False)
        .reset_index(drop=True)
    )
    latest_main = main_log_df.iloc[-1]
    grouped["execution_id"] = latest_main["execution_id"]
    grouped["sampling_interval_minutes"] = latest_main["sampling_interval_minutes"]
    return grouped[
        [
            "execution_id",
            "sampling_interval_minutes",
            "action",
            "metric_type",
            "impact_magnitude",
            "variable_events",
        ]
    ]


def create_group_change_summary(
    sensor_change_summary: pd.DataFrame,
    original_profile: pd.DataFrame,
    processed_profile: pd.DataFrame,
    excluded_variables_df: pd.DataFrame,
    group_column: str,
) -> pd.DataFrame:
    original_meta = original_profile[
        ["dataset_column", "variable_name", group_column, "null_count", "negative_values_count"]
    ].copy()
    processed_meta = processed_profile[
        ["dataset_column", "variable_name", group_column, "null_count", "negative_values_count"]
    ].copy()

    merged = original_meta.rename(
        columns={
            "null_count": "null_count_original",
            "negative_values_count": "negative_values_count_original",
        }
    ).merge(
        processed_meta.rename(
            columns={
                "null_count": "null_count_processed",
                "negative_values_count": "negative_values_count_processed",
            }
        ),
        on=["dataset_column", "variable_name", group_column],
        how="left",
    )
    merged["null_count_processed"] = merged["null_count_processed"].fillna(0)
    merged["negative_values_count_processed"] = merged["negative_values_count_processed"].fillna(0)
    merged["null_count_reduction"] = (
        merged["null_count_original"] - merged["null_count_processed"]
    )
    merged["negative_values_reduction"] = (
        merged["negative_values_count_original"] - merged["negative_values_count_processed"]
    )

    change_lookup = sensor_change_summary[
        ["dataset_column", "changed_cells_count", "changed_cells_percentage"]
    ].copy()
    merged = merged.merge(change_lookup, on="dataset_column", how="left")
    merged["changed_cells_count"] = merged["changed_cells_count"].fillna(0)
    merged["changed_cells_percentage"] = merged["changed_cells_percentage"].fillna(0)

    excluded_counts = (
        excluded_variables_df.groupby(group_column, dropna=False)["variable_name"]
        .count()
        .rename("excluded_variables_count")
        if not excluded_variables_df.empty and group_column in excluded_variables_df.columns
        else pd.Series(dtype=int)
    )

    summary = (
        merged.groupby(group_column, dropna=False)
        .agg(
            sensor_count=("dataset_column", "count"),
            changed_cells_total=("changed_cells_count", "sum"),
            mean_changed_cells_percentage=("changed_cells_percentage", "mean"),
            null_count_original_total=("null_count_original", "sum"),
            null_count_processed_total=("null_count_processed", "sum"),
            null_count_reduction_total=("null_count_reduction", "sum"),
            negative_values_original_total=("negative_values_count_original", "sum"),
            negative_values_processed_total=("negative_values_count_processed", "sum"),
            negative_values_reduction_total=("negative_values_reduction", "sum"),
        )
        .reset_index()
        .rename(columns={group_column: "group_name"})
    )
    if not excluded_counts.empty:
        summary = summary.merge(
            excluded_counts.reset_index().rename(columns={group_column: "group_name"}),
            on="group_name",
            how="left",
        )
    else:
        summary["excluded_variables_count"] = 0
    summary["excluded_variables_count"] = summary["excluded_variables_count"].fillna(0).astype(int)
    return summary.sort_values(
        by=["null_count_reduction_total", "changed_cells_total"],
        ascending=[False, False],
    ).reset_index(drop=True)


def variable_name_to_column_map(mapping_df: pd.DataFrame) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for row in mapping_df.to_dict("records"):
        key = normalize_variable_name(row["variable_name"])
        mapping[key] = row["dataset_column"]
    return mapping


def create_key_variables_summary_comparison(
    original_profile: pd.DataFrame,
    processed_profile: pd.DataFrame,
    sensor_change_summary: pd.DataFrame,
    key_variables: list[str],
) -> pd.DataFrame:
    original_lookup = original_profile.set_index("variable_name").to_dict("index")
    processed_lookup = processed_profile.set_index("variable_name").to_dict("index")
    changes_lookup = sensor_change_summary.set_index("variable_name").to_dict("index")

    rows: list[dict[str, Any]] = []
    for variable_name in key_variables:
        original_row = original_lookup.get(variable_name)
        processed_row = processed_lookup.get(variable_name)
        if original_row is None:
            continue
        change_row = changes_lookup.get(variable_name, {})
        rows.append(
            {
                "variable_name": variable_name,
                "exists_in_processed": processed_row is not None,
                "mean_original": original_row.get("mean"),
                "mean_processed": processed_row.get("mean") if processed_row else None,
                "median_original": original_row.get("median"),
                "median_processed": processed_row.get("median") if processed_row else None,
                "null_count_original": original_row.get("null_count"),
                "null_count_processed": processed_row.get("null_count") if processed_row else None,
                "negative_values_count_original": original_row.get("negative_values_count"),
                "negative_values_count_processed": processed_row.get("negative_values_count")
                if processed_row
                else None,
                "changed_cells_count": change_row.get("changed_cells_count"),
                "changed_cells_percentage": change_row.get("changed_cells_percentage"),
            }
        )
    return pd.DataFrame(rows)


def create_key_variable_correlation_comparison(
    gold_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    gold_mapping_df: pd.DataFrame,
    processed_mapping_df: pd.DataFrame,
    key_variables: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    gold_map = variable_name_to_column_map(gold_mapping_df)
    processed_map = variable_name_to_column_map(processed_mapping_df)
    usable_variables = [
        variable
        for variable in key_variables
        if variable in gold_map and variable in processed_map
    ]
    if not usable_variables:
        return pd.DataFrame(), pd.DataFrame()

    gold_corr = gold_df[[gold_map[var] for var in usable_variables]].corr(method="pearson")
    processed_corr = processed_df[
        [processed_map[var] for var in usable_variables]
    ].corr(method="pearson")
    gold_corr.index = usable_variables
    gold_corr.columns = usable_variables
    processed_corr.index = usable_variables
    processed_corr.columns = usable_variables

    rows: list[dict[str, Any]] = []
    for i, var_1 in enumerate(usable_variables):
        for var_2 in usable_variables[i + 1 :]:
            original_corr = float(gold_corr.loc[var_1, var_2])
            processed_corr_value = float(processed_corr.loc[var_1, var_2])
            rows.append(
                {
                    "variable_name_1": var_1,
                    "variable_name_2": var_2,
                    "pearson_corr_original": original_corr,
                    "pearson_corr_processed": processed_corr_value,
                    "pearson_corr_delta_abs": abs(processed_corr_value - original_corr),
                }
            )

    delta_matrix = (processed_corr - gold_corr).abs()
    return pd.DataFrame(rows).sort_values(
        by="pearson_corr_delta_abs", ascending=False
    ).reset_index(drop=True), delta_matrix


def create_comparison_overview(
    original_overview_df: pd.DataFrame,
    processed_overview_df: pd.DataFrame,
    original_profile_df: pd.DataFrame,
    processed_profile_df: pd.DataFrame,
    sensor_change_summary: pd.DataFrame,
    excluded_variables_df: pd.DataFrame,
    main_log_df: pd.DataFrame,
) -> pd.DataFrame:
    original = original_overview_df.iloc[0]
    processed = processed_overview_df.iloc[0]
    main_log = main_log_df.iloc[-1]
    changed_cells_total = int(sensor_change_summary["changed_cells_count"].sum())
    total_shared_cells = int(processed["rows"]) * int(processed["sensor_count"])
    original_total_sensor_nulls = int(original_profile_df["null_count"].fillna(0).sum())
    processed_total_sensor_nulls = int(processed_profile_df["null_count"].fillna(0).sum())
    original_total_sensor_negatives = int(
        original_profile_df["negative_values_count"].fillna(0).sum()
    )
    processed_total_sensor_negatives = int(
        processed_profile_df["negative_values_count"].fillna(0).sum()
    )

    return pd.DataFrame(
        [
            {
                "original_rows": int(original["rows"]),
                "processed_rows": int(processed["rows"]),
                "rows_delta": int(processed["rows"]) - int(original["rows"]),
                "original_total_columns": int(original["columns"]),
                "processed_total_columns": int(processed["columns"]),
                "columns_delta": int(processed["columns"]) - int(original["columns"]),
                "original_sensor_count": int(original["sensor_count"]),
                "processed_sensor_count": int(processed["sensor_count"]),
                "sensor_count_delta": int(processed["sensor_count"]) - int(original["sensor_count"]),
                "excluded_variables_count": int(len(excluded_variables_df)),
                "excluded_variables_list": " | ".join(
                    excluded_variables_df["variable_name"].dropna().astype(str).tolist()
                ),
                "original_timestamp_min_utc": original["timestamp_min_utc"],
                "original_timestamp_max_utc": original["timestamp_max_utc"],
                "processed_timestamp_min_utc": processed["timestamp_min_utc"],
                "processed_timestamp_max_utc": processed["timestamp_max_utc"],
                "original_total_sensor_nulls": original_total_sensor_nulls,
                "processed_total_sensor_nulls": processed_total_sensor_nulls,
                "original_total_sensor_negatives": original_total_sensor_negatives,
                "processed_total_sensor_negatives": processed_total_sensor_negatives,
                "changed_cells_total": changed_cells_total,
                "changed_cells_percentage_over_shared": round(
                    (changed_cells_total / total_shared_cells) * 100, 6
                )
                if total_shared_cells
                else 0.0,
                "negative_values_set_to_nan_total": int(
                    main_log["negative_values_set_to_nan_total"]
                ),
                "negative_values_set_to_zero_total": int(
                    main_log["negative_values_set_to_zero_total"]
                ),
                "missing_values_before_total": int(main_log["missing_values_before_total"]),
                "missing_values_after_interpolation_total": int(
                    main_log["missing_values_after_interpolation_total"]
                ),
                "missing_values_after_fallback_total": int(
                    main_log["missing_values_after_fallback_total"]
                ),
                "processed_parquet_compression": main_log["parquet_compression_detected"],
                "processed_status": main_log["status"],
            }
        ]
    )


def save_figure_records_by_month_comparison(
    comparison_df: pd.DataFrame, output_path: Path
) -> None:
    plt.figure(figsize=(14, 6))
    x = np.arange(len(comparison_df))
    width = 0.38
    plt.bar(
        x - width / 2,
        comparison_df["original_actual_records"],
        width=width,
        label="Gold Clean",
        color="#4C78A8",
    )
    plt.bar(
        x + width / 2,
        comparison_df["processed_actual_records"],
        width=width,
        label="processed_v1",
        color="#F58518",
    )
    plt.xticks(x, comparison_df["year_month"], rotation=45, ha="right")
    plt.ylabel("Registros")
    plt.title("Registros por mes: Gold Clean vs processed_v1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_figure_monthly_coverage_comparison(
    comparison_df: pd.DataFrame, output_path: Path
) -> None:
    plt.figure(figsize=(14, 6))
    plt.plot(
        comparison_df["year_month"],
        comparison_df["coverage_percentage_original"],
        marker="o",
        label="Gold Clean",
        color="#4C78A8",
    )
    plt.plot(
        comparison_df["year_month"],
        comparison_df["coverage_percentage_processed"],
        marker="o",
        label="processed_v1",
        color="#F58518",
    )
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Cobertura (%)")
    plt.title("Cobertura temporal mensual: Gold Clean vs processed_v1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_figure_before_after_barh(
    comparison_df: pd.DataFrame,
    label_column: str,
    before_column: str,
    after_column: str,
    output_path: Path,
    title: str,
    xlabel: str,
    top_n: int,
) -> None:
    if comparison_df.empty:
        return
    frame = comparison_df.head(top_n).iloc[::-1]
    plt.figure(figsize=(12, max(6, min(14, len(frame) * 0.45))))
    y = np.arange(len(frame))
    height = 0.38
    plt.barh(y - height / 2, frame[before_column], height=height, label="Gold Clean", color="#4C78A8")
    plt.barh(y + height / 2, frame[after_column], height=height, label="processed_v1", color="#F58518")
    plt.yticks(y, frame[label_column])
    plt.xlabel(xlabel)
    plt.title(title)
    plt.legend()
    max_value = max(
        float(frame[before_column].fillna(0).max()),
        float(frame[after_column].fillna(0).max()),
        1.0,
    )
    plt.xlim(0, max_value * 1.08)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_figure_reduction_barh(
    comparison_df: pd.DataFrame,
    label_column: str,
    reduction_column: str,
    output_path: Path,
    title: str,
    xlabel: str,
    top_n: int,
) -> None:
    if comparison_df.empty:
        return
    frame = comparison_df[comparison_df[reduction_column].fillna(0) != 0].head(top_n).iloc[::-1]
    if frame.empty:
        return
    plt.figure(figsize=(12, max(6, min(14, len(frame) * 0.45))))
    plt.barh(frame[label_column], frame[reduction_column], color="#E45756")
    plt.xlabel(xlabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_figure_changed_cells_top20(
    change_df: pd.DataFrame, output_path: Path, top_n: int
) -> None:
    if change_df.empty:
        return
    frame = change_df.head(top_n).iloc[::-1]
    plt.figure(figsize=(12, max(6, min(14, len(frame) * 0.45))))
    plt.barh(frame["variable_name"], frame["changed_cells_count"], color="#54A24B")
    plt.xlabel("Celdas modificadas")
    plt.title("Variables con mayor numero de celdas modificadas en processed_v1")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_figure_changed_cells_percentage_top20(
    change_df: pd.DataFrame, output_path: Path, top_n: int
) -> None:
    if change_df.empty:
        return
    frame = change_df.head(top_n).iloc[::-1]
    plt.figure(figsize=(12, max(6, min(14, len(frame) * 0.45))))
    plt.barh(frame["variable_name"], frame["changed_cells_percentage"], color="#B279A2")
    plt.xlabel("Porcentaje de celdas modificadas")
    plt.title("Variables con mayor porcentaje de celdas modificadas en processed_v1")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_figure_key_variables_timeseries(
    gold_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    gold_mapping_df: pd.DataFrame,
    processed_mapping_df: pd.DataFrame,
    key_variables: list[str],
    timestamp_column: str,
    resample_rule: str,
    output_path: Path,
) -> None:
    gold_map = variable_name_to_column_map(gold_mapping_df)
    processed_map = variable_name_to_column_map(processed_mapping_df)
    usable_variables = [var for var in key_variables if var in gold_map and var in processed_map]
    if not usable_variables:
        return

    n = len(usable_variables)
    ncols = 2
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(16, 4.1 * nrows),
        squeeze=False,
        sharex=False,
    )
    axes_flat = axes.flatten()

    gold_indexed = gold_df.set_index(timestamp_column)
    processed_indexed = processed_df.set_index(timestamp_column)

    for ax, variable_name in zip(axes_flat, usable_variables):
        gold_series = gold_indexed[gold_map[variable_name]].resample(resample_rule).median()
        processed_series = processed_indexed[processed_map[variable_name]].resample(resample_rule).median()
        ax.plot(
            gold_series.index,
            gold_series.values,
            label="Gold Clean",
            color="#4C78A8",
            linewidth=1.6,
            alpha=0.85,
        )
        ax.plot(
            processed_series.index,
            processed_series.values,
            label="processed_v1",
            color="#F58518",
            linewidth=1.1,
            linestyle="--",
            alpha=0.95,
        )
        ax.set_title(variable_name)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(alpha=0.2)

    for ax in axes_flat[n:]:
        ax.axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2)
    fig.suptitle("Series temporales agregadas: Gold Clean vs processed_v1", y=0.999)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_figure_key_variables_delta_timeseries(
    gold_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    gold_mapping_df: pd.DataFrame,
    processed_mapping_df: pd.DataFrame,
    key_variables: list[str],
    timestamp_column: str,
    resample_rule: str,
    output_path: Path,
) -> None:
    gold_map = variable_name_to_column_map(gold_mapping_df)
    processed_map = variable_name_to_column_map(processed_mapping_df)
    usable_variables = [var for var in key_variables if var in gold_map and var in processed_map]
    if not usable_variables:
        return

    n = len(usable_variables)
    ncols = 2
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(16, 4.0 * nrows),
        squeeze=False,
        sharex=False,
    )
    axes_flat = axes.flatten()

    gold_indexed = gold_df.set_index(timestamp_column)
    processed_indexed = processed_df.set_index(timestamp_column)

    for ax, variable_name in zip(axes_flat, usable_variables):
        gold_series = gold_indexed[gold_map[variable_name]].resample(resample_rule).median()
        processed_series = processed_indexed[processed_map[variable_name]].resample(resample_rule).median()
        aligned = pd.concat(
            [gold_series.rename("gold"), processed_series.rename("processed")],
            axis=1,
        ).dropna()
        if aligned.empty:
            ax.axis("off")
            continue
        delta = aligned["processed"] - aligned["gold"]
        ax.plot(delta.index, delta.values, color="#E45756", linewidth=1.1)
        ax.axhline(0, color="#4C78A8", linestyle=":", linewidth=1)
        ax.set_title(variable_name)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(alpha=0.2)

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle("Delta temporal agregado: processed_v1 - Gold Clean", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_figure_correlation_delta(
    delta_matrix: pd.DataFrame, output_path: Path
) -> None:
    if delta_matrix.empty:
        return
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        delta_matrix,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        linewidths=0.5,
        cbar_kws={"label": "|delta correlacion|"},
    )
    plt.title("Diferencia absoluta de correlacion Pearson en variables clave")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_figure_correlation_top_pairs(
    correlation_df: pd.DataFrame, output_path: Path, top_n: int
) -> None:
    if correlation_df.empty:
        return
    frame = correlation_df.head(top_n).iloc[::-1].copy()
    frame["pair_label"] = (
        frame["variable_name_1"].astype(str) + " <-> " + frame["variable_name_2"].astype(str)
    )
    plt.figure(figsize=(13, max(6, min(14, len(frame) * 0.5))))
    plt.barh(frame["pair_label"], frame["pearson_corr_delta_abs"], color="#F58518")
    plt.xlabel("|delta correlacion Pearson|")
    plt.title("Pares de variables clave con mayor cambio de correlacion")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_figure_excluded_variables_summary(
    excluded_df: pd.DataFrame, output_path: Path
) -> None:
    if excluded_df.empty:
        return
    frame = excluded_df.copy()
    x = np.arange(len(frame))
    width = 0.38
    plt.figure(figsize=(10, 6))
    plt.bar(x - width / 2, frame["null_count"], width=width, color="#4C78A8", label="null_count")
    plt.bar(
        x + width / 2,
        frame["negative_values_count"],
        width=width,
        color="#E45756",
        label="negative_values_count",
    )
    plt.xticks(x, frame["variable_name"], rotation=20, ha="right")
    plt.ylabel("Conteo")
    plt.title("Variables excluidas y magnitud basica de su impacto en Gold Clean")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_figure_transformation_actions(
    actions_df: pd.DataFrame, output_path: Path
) -> None:
    if actions_df.empty:
        return
    plt.figure(figsize=(10, 6))
    ordered = actions_df.sort_values(by="impact_magnitude", ascending=True)
    plt.barh(
        ordered["action"],
        ordered["impact_magnitude"],
        color="#72B7B2",
    )
    plt.xlabel("Impacto registrado")
    plt.ylabel("Accion")
    plt.title("Resumen de acciones de transformacion en processed_v1")
    plt.xscale("log")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_figure_group_impact_summary(
    group_df: pd.DataFrame,
    output_path: Path,
    title_prefix: str,
    top_n: int,
) -> None:
    if group_df.empty:
        return
    frame = group_df.head(top_n).iloc[::-1].copy()
    fig, axes = plt.subplots(1, 2, figsize=(15, max(6, min(12, len(frame) * 0.5))), squeeze=False)
    ax1, ax2 = axes[0]
    ax1.barh(frame["group_name"], frame["null_count_reduction_total"], color="#4C78A8")
    ax1.set_title(f"{title_prefix}: reduccion total de nulos")
    ax1.set_xlabel("Nulos reducidos")

    ax2.barh(frame["group_name"], frame["changed_cells_total"], color="#54A24B")
    ax2.set_title(f"{title_prefix}: celdas modificadas")
    ax2.set_xlabel("Celdas modificadas")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    config = load_config(CONFIG_PATH)
    paths = resolve_paths(config)
    ensure_directories(paths)
    clear_directory_files(paths.results, "*.csv")
    clear_directory_files(paths.figures, "*.png")
    logger = setup_logger(paths.logs / config["files"]["execution_log"], config)
    logger.info("Inicio del EDA comparativo de processed_v1.")

    for required_path in (
        paths.gold_dataset,
        paths.processed_dataset,
        paths.sensor_dictionary,
        paths.original_eda_results / "dataset_overview.csv",
        paths.original_eda_results / "columns_profile.csv",
        paths.original_eda_results / "time_coverage_by_month.csv",
        paths.transformation_main_log,
        paths.transformation_detail_log,
    ):
        if not required_path.exists():
            raise FileNotFoundError(f"Falta un artefacto requerido para el EDA processed: {required_path}")

    gold_df = pd.read_parquet(paths.gold_dataset)
    processed_df = pd.read_parquet(paths.processed_dataset)
    sensor_dictionary = pd.read_csv(paths.sensor_dictionary)
    validate_dictionary(sensor_dictionary, config)

    original_overview_df = pd.read_csv(paths.original_eda_results / "dataset_overview.csv")
    original_profile_df = pd.read_csv(paths.original_eda_results / "columns_profile.csv")
    original_coverage_df = pd.read_csv(paths.original_eda_results / "time_coverage_by_month.csv")
    transformation_main_log_df = pd.read_csv(paths.transformation_main_log)
    transformation_detail_log_df = pd.read_csv(paths.transformation_detail_log)

    timestamp_column = config["eda"]["preferred_timestamp_column"]
    processed_dataset_copy_path = paths.data / config["files"]["processed_eda_dataset"]
    processed_df.to_parquet(
        processed_dataset_copy_path,
        index=False,
        compression="snappy",
    )

    gold_sensor_columns = [
        column for column in gold_df.columns if column not in {"timestamp_local", "timestamp_utc"}
    ]
    processed_sensor_columns = [
        column for column in processed_df.columns if column not in {"timestamp_local", "timestamp_utc"}
    ]

    gold_mapping_df, gold_unmapped_columns, _ = map_dataset_columns_to_dictionary(
        gold_sensor_columns, sensor_dictionary
    )
    processed_mapping_df, processed_unmapped_columns, unused_dictionary_variables = (
        map_dataset_columns_to_dictionary(processed_sensor_columns, sensor_dictionary)
    )

    if gold_unmapped_columns:
        logger.warning("Gold Clean tiene columnas no mapeadas: %s", gold_unmapped_columns)
    if processed_unmapped_columns:
        logger.warning("processed_v1 tiene columnas no mapeadas: %s", processed_unmapped_columns)

    processed_validation_df = create_processed_validation_dataframe(
        mapping_df=processed_mapping_df,
        unmapped_columns=processed_unmapped_columns,
        unused_dictionary_variables=unused_dictionary_variables,
    )
    write_csv(
        processed_validation_df,
        paths.results / config["files"]["processed_sensor_dictionary_validation"],
    )

    processed_profile_df = create_columns_profile(processed_df, processed_mapping_df)
    write_csv(
        processed_profile_df,
        paths.results / config["files"]["processed_columns_profile"],
    )

    processed_coverage_df = create_time_coverage_by_month(
        dataset=processed_df,
        timestamp_column=timestamp_column,
        timezone_name=config["project"]["timezone"],
        expected_frequency_minutes=int(config["eda"]["expected_frequency_minutes"]),
    )
    write_csv(
        processed_coverage_df,
        paths.results / config["files"]["processed_time_coverage_by_month"],
    )

    processed_overview_df = create_processed_dataset_overview(
        dataset=processed_df,
        mapping_df=processed_mapping_df,
        config=config,
        paths=paths,
        output_dataset_path=processed_dataset_copy_path,
    )
    write_csv(
        processed_overview_df,
        paths.results / config["files"]["processed_dataset_overview"],
    )

    records_by_month_df = create_records_by_month_comparison(
        original_coverage_df, processed_coverage_df
    )
    monthly_coverage_comparison_df = create_monthly_coverage_comparison(
        original_coverage_df, processed_coverage_df
    )
    nulls_comparison_df = create_nulls_comparison(
        original_profile_df, processed_profile_df
    )
    negatives_comparison_df = create_negatives_comparison(
        original_profile_df, processed_profile_df
    )
    sensor_change_summary_df = create_sensor_change_summary(
        gold_df=gold_df,
        processed_df=processed_df,
        original_profile=original_profile_df,
        processed_profile=processed_profile_df,
    )
    excluded_variables_df = create_excluded_variables_comparison(
        original_profile_df, processed_profile_df
    )
    transformation_actions_df = create_transformation_actions_summary(
        transformation_main_log_df, transformation_detail_log_df
    )
    family_change_summary_df = create_group_change_summary(
        sensor_change_summary=sensor_change_summary_df,
        original_profile=original_profile_df,
        processed_profile=processed_profile_df,
        excluded_variables_df=excluded_variables_df,
        group_column="operational_family",
    )
    quantity_change_summary_df = create_group_change_summary(
        sensor_change_summary=sensor_change_summary_df,
        original_profile=original_profile_df,
        processed_profile=processed_profile_df,
        excluded_variables_df=excluded_variables_df,
        group_column="physical_quantity",
    )
    key_variables_summary_df = create_key_variables_summary_comparison(
        original_profile=original_profile_df,
        processed_profile=processed_profile_df,
        sensor_change_summary=sensor_change_summary_df,
        key_variables=[normalize_variable_name(v) for v in config["figures"]["key_variables"]],
    )
    key_variable_correlation_df, correlation_delta_matrix = create_key_variable_correlation_comparison(
        gold_df=gold_df,
        processed_df=processed_df,
        gold_mapping_df=gold_mapping_df,
        processed_mapping_df=processed_mapping_df,
        key_variables=[normalize_variable_name(v) for v in config["figures"]["key_variables"]],
    )
    comparison_overview_df = create_comparison_overview(
        original_overview_df=original_overview_df,
        processed_overview_df=processed_overview_df,
        original_profile_df=original_profile_df,
        processed_profile_df=processed_profile_df,
        sensor_change_summary=sensor_change_summary_df,
        excluded_variables_df=excluded_variables_df,
        main_log_df=transformation_main_log_df,
    )

    write_csv(records_by_month_df, paths.results / config["files"]["records_by_month_comparison"])
    write_csv(
        monthly_coverage_comparison_df,
        paths.results / config["files"]["monthly_coverage_comparison"],
    )
    write_csv(nulls_comparison_df, paths.results / config["files"]["nulls_comparison"])
    write_csv(
        negatives_comparison_df,
        paths.results / config["files"]["negatives_comparison"],
    )
    write_csv(
        sensor_change_summary_df,
        paths.results / config["files"]["sensor_change_summary"],
    )
    write_csv(
        excluded_variables_df,
        paths.results / config["files"]["excluded_variables_comparison"],
    )
    write_csv(
        transformation_actions_df,
        paths.results / config["files"]["transformation_actions_summary"],
    )
    write_csv(
        family_change_summary_df,
        paths.results / config["files"]["family_change_summary"],
    )
    write_csv(
        quantity_change_summary_df,
        paths.results / config["files"]["quantity_change_summary"],
    )
    write_csv(
        key_variables_summary_df,
        paths.results / config["files"]["key_variables_summary_comparison"],
    )
    write_csv(
        key_variable_correlation_df,
        paths.results / config["files"]["key_variable_correlation_comparison"],
    )
    write_csv(
        comparison_overview_df,
        paths.results / config["files"]["comparison_overview"],
    )

    top_n = int(config["eda"]["comparison_top_n"])
    figures_cfg = config["figures"]
    save_figure_records_by_month_comparison(
        records_by_month_df,
        paths.figures / figures_cfg["records_by_month_comparison"],
    )
    save_figure_monthly_coverage_comparison(
        monthly_coverage_comparison_df,
        paths.figures / figures_cfg["monthly_coverage_comparison"],
    )
    save_figure_before_after_barh(
        comparison_df=nulls_comparison_df.sort_values(
            by=["null_count_original", "null_count_reduction"],
            ascending=[False, False],
        ),
        label_column="variable_name",
        before_column="null_count_original",
        after_column="null_count_processed",
        output_path=paths.figures / figures_cfg["nulls_before_after_top20"],
        title="Nulos por variable: Gold Clean vs processed_v1",
        xlabel="Numero de nulos",
        top_n=top_n,
    )
    save_figure_reduction_barh(
        comparison_df=nulls_comparison_df.sort_values(
            by=["null_count_reduction", "null_count_original"],
            ascending=[False, False],
        ),
        label_column="variable_name",
        reduction_column="null_count_reduction",
        output_path=paths.figures / figures_cfg["null_reduction_top20"],
        title="Reduccion de nulos por variable en processed_v1",
        xlabel="Nulos reducidos",
        top_n=top_n,
    )
    save_figure_before_after_barh(
        comparison_df=negatives_comparison_df.sort_values(
            by=["negative_values_count_original", "negative_values_reduction"],
            ascending=[False, False],
        ),
        label_column="variable_name",
        before_column="negative_values_count_original",
        after_column="negative_values_count_processed",
        output_path=paths.figures / figures_cfg["negatives_before_after_top20"],
        title="Valores negativos por variable: Gold Clean vs processed_v1",
        xlabel="Numero de valores negativos",
        top_n=top_n,
    )
    save_figure_reduction_barh(
        comparison_df=negatives_comparison_df.sort_values(
            by=["negative_values_reduction", "negative_values_count_original"],
            ascending=[False, False],
        ),
        label_column="variable_name",
        reduction_column="negative_values_reduction",
        output_path=paths.figures / figures_cfg["negative_reduction_top20"],
        title="Reduccion de valores negativos por variable en processed_v1",
        xlabel="Negativos reducidos",
        top_n=top_n,
    )
    save_figure_changed_cells_top20(
        sensor_change_summary_df,
        paths.figures / figures_cfg["changed_cells_top20"],
        top_n=top_n,
    )
    save_figure_changed_cells_percentage_top20(
        sensor_change_summary_df.sort_values(
            by=["changed_cells_percentage", "changed_cells_count"],
            ascending=[False, False],
        ),
        paths.figures / figures_cfg["changed_cells_percentage_top20"],
        top_n=top_n,
    )
    save_figure_key_variables_timeseries(
        gold_df=gold_df,
        processed_df=processed_df,
        gold_mapping_df=gold_mapping_df,
        processed_mapping_df=processed_mapping_df,
        key_variables=[normalize_variable_name(v) for v in config["figures"]["key_variables"]],
        timestamp_column=timestamp_column,
        resample_rule=config["eda"]["key_timeseries_resample"],
        output_path=paths.figures / figures_cfg["key_variables_timeseries_before_after"],
    )
    save_figure_key_variables_delta_timeseries(
        gold_df=gold_df,
        processed_df=processed_df,
        gold_mapping_df=gold_mapping_df,
        processed_mapping_df=processed_mapping_df,
        key_variables=[normalize_variable_name(v) for v in config["figures"]["key_variables"]],
        timestamp_column=timestamp_column,
        resample_rule=config["eda"]["key_timeseries_resample"],
        output_path=paths.figures / figures_cfg["key_variables_delta_timeseries"],
    )
    save_figure_correlation_delta(
        correlation_delta_matrix,
        paths.figures / figures_cfg["key_variable_correlation_delta"],
    )
    save_figure_correlation_top_pairs(
        key_variable_correlation_df,
        paths.figures / figures_cfg["key_variable_correlation_top_pairs"],
        top_n=top_n,
    )
    save_figure_excluded_variables_summary(
        excluded_variables_df,
        paths.figures / figures_cfg["excluded_variables_summary"],
    )
    save_figure_transformation_actions(
        transformation_actions_df,
        paths.figures / figures_cfg["transformation_actions_summary"],
    )
    save_figure_group_impact_summary(
        family_change_summary_df,
        paths.figures / figures_cfg["family_impact_summary"],
        title_prefix="Familias operativas",
        top_n=top_n,
    )
    save_figure_group_impact_summary(
        quantity_change_summary_df,
        paths.figures / figures_cfg["quantity_impact_summary"],
        title_prefix="Magnitudes fisicas",
        top_n=top_n,
    )

    logger.info("EDA comparativo de processed_v1 completado correctamente.")
    logger.info(
        "Comparacion estructural: %s filas originales vs %s filas processed | %s sensores originales vs %s sensores processed.",
        int(original_overview_df.iloc[0]["rows"]),
        int(processed_overview_df.iloc[0]["rows"]),
        int(original_overview_df.iloc[0]["sensor_count"]),
        int(processed_overview_df.iloc[0]["sensor_count"]),
    )
    logger.info(
        "Celdas modificadas entre Gold Clean y processed_v1: %s",
        int(sensor_change_summary_df["changed_cells_count"].sum()),
    )
    logger.info(
        "Resultados CSV en: %s", relative_project_path(paths.results)
    )
    logger.info(
        "Figuras generadas en: %s", relative_project_path(paths.figures)
    )


if __name__ == "__main__":
    main()
