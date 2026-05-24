from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "config" / "configEDA.yaml"
CSV_ENCODING = "utf-8-sig"


@dataclass
class Paths:
    root: Path
    dataset: Path
    dictionary: Path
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
            f"No existe la configuracion EDA requerida: {config_path}"
        )
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_project_paths(config: dict[str, Any]) -> Paths:
    paths_cfg = config["paths"]
    return Paths(
        root=PROJECT_ROOT,
        dataset=PROJECT_ROOT / paths_cfg["gold_clean_source"],
        dictionary=PROJECT_ROOT / paths_cfg["sensor_dictionary"],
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


def setup_logger(log_file: Path, config: dict[str, Any]) -> logging.Logger:
    logger = logging.getLogger("eda")
    logger.setLevel(getattr(logging, config["logging"]["level"], logging.INFO))
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    if config["logging"].get("file_output", True):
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


def bool_like(value: Any) -> bool | None:
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return value
    value_str = str(value).strip().lower()
    if value_str in {"true", "1", "yes", "si", "sí"}:
        return True
    if value_str in {"false", "0", "no"}:
        return False
    return None


def safe_numeric(value: Any) -> float | None:
    if pd.isna(value):
        return None
    return float(value)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding=CSV_ENCODING)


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


def min_max_scale(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    min_value = numeric.min(skipna=True)
    max_value = numeric.max(skipna=True)
    if pd.isna(min_value) or pd.isna(max_value) or min_value == max_value:
        return pd.Series(0.0, index=series.index)
    return (numeric - min_value) / (max_value - min_value)


def normalize_score(series: pd.Series) -> pd.Series:
    return min_max_scale(series).fillna(0.0)


def is_quantity_normally_non_negative(row: pd.Series) -> bool:
    variable_name = str(row.get("variable_name") or "").strip().lower()
    physical_quantity = str(row.get("physical_quantity") or "").strip().lower()
    description = str(row.get("description") or "").strip().lower()
    non_negative_variables = {
        "gen_act_pwr",
        "gen_freq",
        "sys_volt",
        "turb_disch_temp",
        "turb_speed",
        "diesel_inj_q",
        "air_q",
        "compr_ratio",
        "compr_ratio_limit",
        "gen_disch_press",
        "turb_proc_speed",
    }
    if variable_name in non_negative_variables:
        return True
    if physical_quantity in {
        "temperature",
        "frequency",
        "voltage",
        "speed",
        "flow",
        "pressure",
        "ratio",
        "power",
    }:
        if "ambient" in description:
            return False
        return True
    return False


def create_validation_dataframe(
    dataset_columns: list[str],
    sensor_dictionary: pd.DataFrame,
    required_metadata_fields: list[str],
) -> pd.DataFrame:
    dictionary = sensor_dictionary.copy()
    dictionary["normalized_key"] = dictionary["sensor_id"].map(normalize_sensor_id)
    dictionary["duplicated_sensor_id"] = dictionary["sensor_id"].duplicated(keep=False)
    dictionary["duplicated_variable_name"] = dictionary["variable_name"].duplicated(
        keep=False
    )
    dictionary["duplicated_normalized_key"] = dictionary["normalized_key"].duplicated(
        keep=False
    )

    dataset_map = pd.DataFrame(
        {
            "dataset_column": dataset_columns,
            "normalized_key": [normalize_dataset_column(col) for col in dataset_columns],
        }
    )

    merged = dataset_map.merge(dictionary, on="normalized_key", how="outer")
    merged["exists_in_dataset"] = merged["dataset_column"].notna()
    merged["exists_in_dictionary"] = merged["sensor_id"].notna()
    merged["missing_required_metadata"] = False

    for field in required_metadata_fields:
        if field in merged.columns:
            missing_field = merged[field].isna() | (
                merged[field].astype(str).str.strip() == ""
            )
            merged["missing_required_metadata"] = (
                merged["missing_required_metadata"] | missing_field
            )

    merged["notes"] = ""
    merged.loc[merged["duplicated_normalized_key"], "notes"] += (
        "Conflicto de clave normalizada. "
    )
    merged.loc[merged["missing_required_metadata"], "notes"] += (
        "Faltan metadatos obligatorios. "
    )

    def validation_status(row: pd.Series) -> str:
        if not row["exists_in_dictionary"]:
            return "MISSING_IN_DICTIONARY"
        if not row["exists_in_dataset"]:
            return "MISSING_IN_DATASET"
        if bool(row["duplicated_sensor_id"]) or bool(row["duplicated_normalized_key"]):
            return "DUPLICATED_SENSOR_ID"
        if bool(row["duplicated_variable_name"]):
            return "DUPLICATED_VARIABLE_NAME"
        if bool(row["missing_required_metadata"]):
            return "WARNING"
        return "OK"

    merged["status"] = merged.apply(validation_status, axis=1)
    merged = merged.sort_values(
        by=["exists_in_dataset", "status", "dataset_column", "sensor_id"],
        ascending=[False, True, True, True],
        na_position="last",
    ).reset_index(drop=True)

    columns = [
        "dataset_column",
        "sensor_id",
        "variable_name",
        "description",
        "operational_family",
        "physical_quantity",
        "unit",
        "variable_type",
        "is_calculated",
        "operational_importance",
        "use_in_eda",
        "use_in_modeling",
        "modeling_role",
        "exists_in_dataset",
        "exists_in_dictionary",
        "duplicated_sensor_id",
        "duplicated_variable_name",
        "missing_required_metadata",
        "status",
        "notes",
    ]
    return merged[columns]


def build_metadata_lookup(validation_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return validation_df.set_index("dataset_column").to_dict("index")


def select_sensor_columns(
    df: pd.DataFrame,
    timestamp_utc_column: str | None,
    timestamp_local_column: str | None,
    source_period_column: str | None,
) -> list[str]:
    excluded = {
        column
        for column in (
            timestamp_utc_column,
            timestamp_local_column,
            source_period_column,
            "_year_month",
            "_operational_state",
        )
        if column
    }
    return [column for column in df.columns if column not in excluded]


def determine_eda_filter_status(
    df: pd.DataFrame, timestamp_utc_column: str | None, config: dict[str, Any]
) -> tuple[bool, str]:
    if timestamp_utc_column is None:
        return False, "not_applicable_missing_timestamp_utc"

    target_period = config["eda"]["gold_ends_target_period"]
    max_timestamp = df[timestamp_utc_column].dropna().max()
    if pd.isna(max_timestamp):
        return False, "no_timestamp_data"

    last_period = max_timestamp.tz_convert("UTC").strftime("%Y-%m")
    if last_period == target_period:
        return False, "not_required_gold_already_ends_in_2026_04"
    return False, "not_applied"


def create_columns_profile(
    df: pd.DataFrame,
    sensor_columns: list[str],
    validation_lookup: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> pd.DataFrame:
    total_rows = len(df)
    outlier_iqr_multiplier = float(config["eda"]["outlier_iqr_multiplier"])
    extreme_ratio_threshold = float(config["eda"]["extreme_ratio_threshold"])
    std_iqr_warning_ratio = float(config["eda"]["std_iqr_warning_ratio"])

    profile_rows: list[dict[str, Any]] = []

    for column in sensor_columns:
        metadata = validation_lookup.get(column, {})
        series = df[column]
        non_null_count = int(series.notna().sum())
        null_count = int(series.isna().sum())
        unique_count = int(series.nunique(dropna=True))
        is_all_null = non_null_count == 0
        is_numeric = pd.api.types.is_numeric_dtype(series)
        is_constant = unique_count <= 1 and not is_all_null
        is_all_zero = bool(
            is_numeric and non_null_count > 0 and series.dropna().eq(0).all()
        )

        stats: dict[str, Any] = {
            "min": None,
            "p01": None,
            "p05": None,
            "p25": None,
            "mean": None,
            "median": None,
            "p75": None,
            "p95": None,
            "p99": None,
            "max": None,
            "std": None,
            "iqr": None,
            "p95_p05_range": None,
            "negative_values_count": 0,
            "negative_values_percentage": 0.0,
            "outlier_iqr_count": 0,
            "outlier_iqr_percentage": 0.0,
            "extreme_value_warning": False,
            "quality_warning": False,
        }

        notes: list[str] = []
        if is_all_null:
            notes.append("Columna completamente nula")
        if is_constant:
            notes.append("Columna constante")
        if is_all_zero:
            notes.append("Columna todo cero")

        if is_numeric and not is_all_null:
            clean = series.dropna()
            quantiles = clean.quantile([0.01, 0.05, 0.25, 0.75, 0.95, 0.99])
            q25 = safe_numeric(quantiles.loc[0.25])
            q75 = safe_numeric(quantiles.loc[0.75])
            iqr = (q75 - q25) if q25 is not None and q75 is not None else None
            p99 = safe_numeric(quantiles.loc[0.99])
            max_value = safe_numeric(clean.max())
            std_value = safe_numeric(clean.std())
            negative_values_count = int((clean < 0).sum())

            outlier_count = 0
            if iqr is not None and iqr > 0:
                lower = q25 - outlier_iqr_multiplier * iqr
                upper = q75 + outlier_iqr_multiplier * iqr
                outlier_count = int(((clean < lower) | (clean > upper)).sum())

            max_p99_ratio = None
            if max_value is not None and p99 is not None:
                denominator = max(abs(p99), 1e-9)
                max_p99_ratio = abs(max_value) / denominator

            extreme_value_warning = bool(
                (max_p99_ratio is not None and max_p99_ratio >= extreme_ratio_threshold)
                or (
                    std_value is not None
                    and iqr is not None
                    and iqr > 0
                    and std_value / iqr >= std_iqr_warning_ratio
                )
            )

            quality_warning = bool(
                extreme_value_warning
                or outlier_count > 0
                or negative_values_count > 0 and is_quantity_normally_non_negative(pd.Series(metadata))
            )

            if extreme_value_warning:
                notes.append("Valores extremos detectados")
            if negative_values_count > 0 and is_quantity_normally_non_negative(
                pd.Series(metadata)
            ):
                notes.append("Valores negativos potencialmente no fisicos")

            stats.update(
                {
                    "min": safe_numeric(clean.min()),
                    "p01": safe_numeric(quantiles.loc[0.01]),
                    "p05": safe_numeric(quantiles.loc[0.05]),
                    "p25": q25,
                    "mean": safe_numeric(clean.mean()),
                    "median": safe_numeric(clean.median()),
                    "p75": q75,
                    "p95": safe_numeric(quantiles.loc[0.95]),
                    "p99": p99,
                    "max": max_value,
                    "std": std_value,
                    "iqr": iqr,
                    "p95_p05_range": (
                        safe_numeric(quantiles.loc[0.95]) - safe_numeric(quantiles.loc[0.05])
                        if safe_numeric(quantiles.loc[0.95]) is not None
                        and safe_numeric(quantiles.loc[0.05]) is not None
                        else None
                    ),
                    "negative_values_count": negative_values_count,
                    "negative_values_percentage": round(
                        (negative_values_count / non_null_count) * 100, 6
                    )
                    if non_null_count
                    else 0.0,
                    "outlier_iqr_count": outlier_count,
                    "outlier_iqr_percentage": round(
                        (outlier_count / non_null_count) * 100, 6
                    )
                    if non_null_count
                    else 0.0,
                    "extreme_value_warning": extreme_value_warning,
                    "quality_warning": quality_warning,
                }
            )

        profile_rows.append(
            {
                "dataset_column": column,
                "sensor_id": metadata.get("sensor_id"),
                "variable_name": metadata.get("variable_name"),
                "description": metadata.get("description"),
                "operational_family": metadata.get("operational_family"),
                "physical_quantity": metadata.get("physical_quantity"),
                "unit": metadata.get("unit"),
                "variable_type": metadata.get("variable_type"),
                "is_calculated": metadata.get("is_calculated"),
                "operational_importance": metadata.get("operational_importance"),
                "use_in_eda": metadata.get("use_in_eda"),
                "use_in_modeling": metadata.get("use_in_modeling"),
                "modeling_role": metadata.get("modeling_role"),
                "dtype": str(series.dtype),
                "row_count": total_rows,
                "non_null_count": non_null_count,
                "null_count": null_count,
                "null_percentage": round((null_count / total_rows) * 100, 6)
                if total_rows
                else 0.0,
                "unique_count": unique_count,
                "is_constant": is_constant,
                "is_all_null": is_all_null,
                "is_all_zero": is_all_zero,
                **stats,
                "notes": " | ".join(notes),
            }
        )

    return pd.DataFrame(profile_rows)


def create_monthly_statistics(
    df: pd.DataFrame,
    sensor_columns: list[str],
    validation_lookup: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> pd.DataFrame:
    monthly_rows: list[dict[str, Any]] = []
    outlier_iqr_multiplier = float(config["eda"]["outlier_iqr_multiplier"])
    grouped = df.groupby("_year_month", sort=True)

    for column in sensor_columns:
        metadata = validation_lookup.get(column, {})
        for year_month, frame in grouped:
            series = frame[column]
            clean = series.dropna()
            total = int(len(series))
            non_null_count = int(clean.shape[0])
            null_count = total - non_null_count
            if clean.empty:
                monthly_rows.append(
                    {
                        "year_month": year_month,
                        "dataset_column": column,
                        "sensor_id": metadata.get("sensor_id"),
                        "variable_name": metadata.get("variable_name"),
                        "description": metadata.get("description"),
                        "operational_family": metadata.get("operational_family"),
                        "physical_quantity": metadata.get("physical_quantity"),
                        "unit": metadata.get("unit"),
                        "count": total,
                        "null_count": null_count,
                        "null_percentage": round((null_count / total) * 100, 6)
                        if total
                        else 0.0,
                        "min": None,
                        "p01": None,
                        "p05": None,
                        "mean": None,
                        "median": None,
                        "p95": None,
                        "p99": None,
                        "max": None,
                        "std": None,
                        "iqr": None,
                        "outlier_iqr_count": 0,
                        "negative_values_count": 0,
                    }
                )
                continue

            quantiles = clean.quantile([0.01, 0.05, 0.25, 0.75, 0.95, 0.99])
            q25 = safe_numeric(quantiles.loc[0.25])
            q75 = safe_numeric(quantiles.loc[0.75])
            iqr = (q75 - q25) if q25 is not None and q75 is not None else None
            outlier_count = 0
            if iqr is not None and iqr > 0:
                lower = q25 - outlier_iqr_multiplier * iqr
                upper = q75 + outlier_iqr_multiplier * iqr
                outlier_count = int(((clean < lower) | (clean > upper)).sum())

            monthly_rows.append(
                {
                    "year_month": year_month,
                    "dataset_column": column,
                    "sensor_id": metadata.get("sensor_id"),
                    "variable_name": metadata.get("variable_name"),
                    "description": metadata.get("description"),
                    "operational_family": metadata.get("operational_family"),
                    "physical_quantity": metadata.get("physical_quantity"),
                    "unit": metadata.get("unit"),
                    "count": total,
                    "null_count": null_count,
                    "null_percentage": round((null_count / total) * 100, 6)
                    if total
                    else 0.0,
                    "min": safe_numeric(clean.min()),
                    "p01": safe_numeric(quantiles.loc[0.01]),
                    "p05": safe_numeric(quantiles.loc[0.05]),
                    "mean": safe_numeric(clean.mean()),
                    "median": safe_numeric(clean.median()),
                    "p95": safe_numeric(quantiles.loc[0.95]),
                    "p99": safe_numeric(quantiles.loc[0.99]),
                    "max": safe_numeric(clean.max()),
                    "std": safe_numeric(clean.std()),
                    "iqr": iqr,
                    "outlier_iqr_count": outlier_count,
                    "negative_values_count": int((clean < 0).sum()),
                }
            )

    return pd.DataFrame(monthly_rows)


def create_gaps_profile(
    timestamp_utc: pd.Series,
    timezone_name: str,
    expected_frequency_minutes: int,
    gap_minor_max_minutes: int,
    gap_warning_max_minutes: int,
) -> pd.DataFrame:
    unique_ts = timestamp_utc.dropna().drop_duplicates().sort_values().reset_index(drop=True)
    gap_rows: list[dict[str, Any]] = []
    if len(unique_ts) < 2:
        return pd.DataFrame(
            columns=[
                "gap_start",
                "gap_end",
                "gap_duration_minutes",
                "year_month",
                "severity",
                "notes",
            ]
        )

    diffs = unique_ts.diff().dropna().dt.total_seconds().div(60)
    for idx, delta_minutes in diffs.items():
        if delta_minutes <= expected_frequency_minutes:
            continue
        previous_timestamp = unique_ts.iloc[idx - 1]
        current_timestamp = unique_ts.iloc[idx]
        missing_minutes = int(round(delta_minutes - expected_frequency_minutes))
        gap_start = previous_timestamp + pd.Timedelta(minutes=expected_frequency_minutes)
        gap_end = current_timestamp - pd.Timedelta(minutes=expected_frequency_minutes)

        if missing_minutes <= gap_minor_max_minutes:
            severity = "minor"
        elif missing_minutes <= gap_warning_max_minutes:
            severity = "warning"
        else:
            severity = "critical"

        gap_local = gap_start.tz_convert(timezone_name)
        gap_rows.append(
            {
                "gap_start": gap_start.isoformat(),
                "gap_end": gap_end.isoformat(),
                "gap_duration_minutes": missing_minutes,
                "year_month": gap_local.strftime("%Y-%m"),
                "severity": severity,
                "notes": "",
            }
        )

    return pd.DataFrame(gap_rows)


def create_time_coverage_by_month(
    df: pd.DataFrame,
    timestamp_utc_column: str,
    timezone_name: str,
    config: dict[str, Any],
    gaps_profile_df: pd.DataFrame,
) -> pd.DataFrame:
    expected_frequency_minutes = int(config["eda"]["expected_frequency_minutes"])
    coverage_ok_threshold = float(config["eda"]["coverage_ok_threshold"])
    coverage_incomplete_threshold = float(config["eda"]["coverage_incomplete_threshold"])
    coverage_critical_threshold = float(config["eda"]["coverage_critical_threshold"])

    gap_summary = (
        gaps_profile_df.groupby("year_month")
        .agg(
            gap_count=("gap_duration_minutes", "count"),
            largest_gap_minutes=("gap_duration_minutes", "max"),
        )
        .to_dict("index")
        if not gaps_profile_df.empty
        else {}
    )
    rows: list[dict[str, Any]] = []

    for year_month, frame in df.groupby("_year_month", sort=True):
        ts_month = frame[timestamp_utc_column].dropna().sort_values()
        actual_records = int(len(frame))
        expected_records = expected_records_for_month(
            year_month,
            timezone_name=timezone_name,
            expected_frequency_minutes=expected_frequency_minutes,
        )
        coverage_percentage = (
            round((actual_records / expected_records) * 100, 6)
            if expected_records
            else 0.0
        )
        missing_records = max(expected_records - actual_records, 0)
        month_frequency = compute_mode_frequency_minutes(ts_month)
        month_gap_count = int(gap_summary.get(year_month, {}).get("gap_count", 0))
        largest_gap_minutes = int(
            gap_summary.get(year_month, {}).get("largest_gap_minutes", 0)
        )

        notes: list[str] = []
        if month_gap_count:
            notes.append(f"Se detectaron {month_gap_count} gaps temporales.")
        if month_frequency is not None and month_frequency != expected_frequency_minutes:
            notes.append(
                f"Frecuencia dominante distinta de {expected_frequency_minutes} minuto(s)."
            )

        if actual_records == 0:
            status = "NO_DATA"
        elif coverage_percentage < coverage_critical_threshold:
            status = "CRITICAL"
        elif coverage_percentage < coverage_incomplete_threshold:
            status = "LOW_COVERAGE"
        elif coverage_percentage < coverage_ok_threshold:
            status = "INCOMPLETE"
        elif month_gap_count > 0:
            status = "WARNING"
        else:
            status = "OK"

        rows.append(
            {
                "year_month": year_month,
                "timestamp_min": ts_month.min().isoformat() if not ts_month.empty else None,
                "timestamp_max": ts_month.max().isoformat() if not ts_month.empty else None,
                "expected_records": expected_records,
                "actual_records": actual_records,
                "coverage_percentage": coverage_percentage,
                "missing_records_estimated": missing_records,
                "gap_count": month_gap_count,
                "largest_gap_minutes": largest_gap_minutes,
                "most_common_frequency_minutes": month_frequency,
                "status": status,
                "notes": " ".join(notes),
            }
        )

    return pd.DataFrame(rows)


def create_nulls_by_sensor(columns_profile_df: pd.DataFrame) -> pd.DataFrame:
    result = columns_profile_df[
        [
            "dataset_column",
            "sensor_id",
            "variable_name",
            "operational_family",
            "physical_quantity",
            "unit",
            "null_count",
            "null_percentage",
        ]
    ].copy()

    def quality_level(null_percentage: float) -> str:
        if null_percentage <= 1:
            return "good"
        if null_percentage <= 5:
            return "acceptable"
        if null_percentage <= 20:
            return "poor"
        return "critical"

    result["quality_level"] = result["null_percentage"].map(quality_level)
    return result.sort_values(by="null_percentage", ascending=False).reset_index(drop=True)


def create_sensor_quality_score(columns_profile_df: pd.DataFrame) -> pd.DataFrame:
    quality_rows: list[dict[str, Any]] = []
    for row in columns_profile_df.to_dict("records"):
        score = 100.0
        score -= min(float(row["null_percentage"]), 100.0) * 1.2
        score -= min(float(row["outlier_iqr_percentage"]), 100.0) * 0.8
        if is_quantity_normally_non_negative(pd.Series(row)):
            score -= min(float(row["negative_values_percentage"]), 100.0) * 0.6
        if bool(row["extreme_value_warning"]):
            score -= 15
        if bool(row["is_constant"]):
            score -= 35
        if bool(row["is_all_null"]):
            score -= 80
        score = max(0.0, min(100.0, score))

        if score >= 85:
            level = "good"
        elif score >= 70:
            level = "acceptable"
        elif score >= 55:
            level = "review"
        elif score >= 35:
            level = "poor"
        else:
            level = "critical"

        notes = []
        if row["null_percentage"] > 5:
            notes.append("Nulos relevantes")
        if row["outlier_iqr_percentage"] > 1:
            notes.append("Outliers relevantes")
        if row["negative_values_percentage"] > 0 and is_quantity_normally_non_negative(
            pd.Series(row)
        ):
            notes.append("Negativos potencialmente no fisicos")
        if row["is_constant"]:
            notes.append("Constante")
        if row["is_all_null"]:
            notes.append("Todo nulo")
        if row["extreme_value_warning"]:
            notes.append("Valores extremos")

        quality_rows.append(
            {
                "dataset_column": row["dataset_column"],
                "sensor_id": row["sensor_id"],
                "variable_name": row["variable_name"],
                "operational_family": row["operational_family"],
                "physical_quantity": row["physical_quantity"],
                "unit": row["unit"],
                "null_percentage": row["null_percentage"],
                "outlier_iqr_percentage": row["outlier_iqr_percentage"],
                "negative_values_percentage": row["negative_values_percentage"],
                "is_constant": row["is_constant"],
                "is_all_null": row["is_all_null"],
                "quality_score": round(score, 4),
                "quality_level": level,
                "quality_notes": " | ".join(notes),
            }
        )

    return pd.DataFrame(quality_rows).sort_values(
        by=["quality_score", "variable_name"], ascending=[False, True], ignore_index=True
    )


def create_outlier_summary(columns_profile_df: pd.DataFrame) -> pd.DataFrame:
    result = columns_profile_df[
        [
            "dataset_column",
            "sensor_id",
            "variable_name",
            "operational_family",
            "physical_quantity",
            "unit",
            "outlier_iqr_count",
            "outlier_iqr_percentage",
            "min",
            "p01",
            "p05",
            "median",
            "p95",
            "p99",
            "max",
            "notes",
        ]
    ].copy()
    return result.sort_values(
        by=["outlier_iqr_percentage", "variable_name"],
        ascending=[False, True],
        ignore_index=True,
    )


def family_or_quantity_summary(
    quality_df: pd.DataFrame, group_column: str, output_name: str
) -> pd.DataFrame:
    grouped = quality_df.groupby(group_column, dropna=False)
    rows: list[dict[str, Any]] = []
    for group_name, frame in grouped:
        rows.append(
            {
                "group_name": group_name,
                "sensor_count": int(len(frame)),
                "mean_null_percentage": round(frame["null_percentage"].mean(), 6),
                "mean_quality_score": round(frame["quality_score"].mean(), 6),
                "sensors_with_warning": int(
                    frame["quality_level"].isin(["review", "poor", "critical"]).sum()
                ),
                "notes": output_name,
            }
        )
    return pd.DataFrame(rows).sort_values(
        by=["mean_quality_score", "group_name"], ascending=[False, True], ignore_index=True
    )


def filter_numeric_columns_for_eda(
    columns_profile_df: pd.DataFrame, min_valid_ratio: float
) -> list[str]:
    profile = columns_profile_df.copy()
    profile["use_in_eda_bool"] = profile["use_in_eda"].map(bool_like)
    eligible = profile[
        profile["dtype"].str.contains("float|int", case=False, na=False)
        & (~profile["is_all_null"])
        & (~profile["is_constant"])
        & (
            profile["non_null_count"] / profile["row_count"].replace({0: np.nan})
            >= min_valid_ratio
        )
        & (profile["use_in_eda_bool"] != False)
    ]
    return eligible["dataset_column"].tolist()


def correlation_matrix_with_variable_names(
    df: pd.DataFrame,
    columns_profile_df: pd.DataFrame,
    method: str,
    eligible_columns: list[str],
) -> pd.DataFrame:
    if not eligible_columns:
        return pd.DataFrame()
    correlation = df[eligible_columns].corr(method=method)
    label_map = columns_profile_df.set_index("dataset_column")["variable_name"].to_dict()
    renamed = correlation.rename(index=label_map, columns=label_map)
    return renamed


def create_strong_pairs(
    correlation_matrix: pd.DataFrame,
    columns_profile_df: pd.DataFrame,
    threshold: float,
    method_name: str,
) -> pd.DataFrame:
    if correlation_matrix.empty:
        return pd.DataFrame(
            columns=[
                "sensor_1",
                "variable_name_1",
                "family_1",
                "quantity_1",
                "sensor_2",
                "variable_name_2",
                "family_2",
                "quantity_2",
                f"{method_name}_corr",
                "abs_corr",
            ]
        )

    lookup = columns_profile_df.set_index("variable_name").to_dict("index")
    columns = correlation_matrix.columns.tolist()
    rows: list[dict[str, Any]] = []
    for i, variable_1 in enumerate(columns):
        for j in range(i + 1, len(columns)):
            variable_2 = columns[j]
            corr = correlation_matrix.loc[variable_1, variable_2]
            if pd.isna(corr) or abs(corr) < threshold:
                continue
            meta_1 = lookup.get(variable_1, {})
            meta_2 = lookup.get(variable_2, {})
            rows.append(
                {
                    "sensor_1": meta_1.get("sensor_id"),
                    "variable_name_1": variable_1,
                    "family_1": meta_1.get("operational_family"),
                    "quantity_1": meta_1.get("physical_quantity"),
                    "sensor_2": meta_2.get("sensor_id"),
                    "variable_name_2": variable_2,
                    "family_2": meta_2.get("operational_family"),
                    "quantity_2": meta_2.get("physical_quantity"),
                    f"{method_name}_corr": float(corr),
                    "abs_corr": float(abs(corr)),
                }
            )
    return pd.DataFrame(rows).sort_values(
        by="abs_corr", ascending=False, ignore_index=True
    )


def create_correlation_metrics(
    pearson_matrix: pd.DataFrame,
    spearman_matrix: pd.DataFrame,
    threshold: float,
    columns_profile_df: pd.DataFrame,
) -> pd.DataFrame:
    variable_names = columns_profile_df["variable_name"].tolist()
    rows: list[dict[str, Any]] = []

    for variable_name in variable_names:
        pearson_mean = np.nan
        spearman_mean = np.nan
        strong_count = 0
        if not pearson_matrix.empty and variable_name in pearson_matrix.columns:
            pearson_values = pearson_matrix[variable_name].drop(labels=[variable_name], errors="ignore")
            pearson_mean = pearson_values.abs().mean()
            strong_count = int((pearson_values.abs() >= threshold).sum())
        if not spearman_matrix.empty and variable_name in spearman_matrix.columns:
            spearman_values = spearman_matrix[variable_name].drop(labels=[variable_name], errors="ignore")
            spearman_mean = spearman_values.abs().mean()
            strong_count = max(strong_count, int((spearman_values.abs() >= threshold).sum()))

        rows.append(
            {
                "variable_name": variable_name,
                "mean_abs_pearson_corr": safe_numeric(pearson_mean),
                "mean_abs_spearman_corr": safe_numeric(spearman_mean),
                "strong_corr_count": strong_count,
            }
        )

    return pd.DataFrame(rows)


def create_statistical_dominance_ranking(
    columns_profile_df: pd.DataFrame,
    correlation_metrics_df: pd.DataFrame,
) -> pd.DataFrame:
    ranking = columns_profile_df.merge(
        correlation_metrics_df, on="variable_name", how="left"
    )
    std_norm = normalize_score(ranking["std"])
    iqr_norm = normalize_score(ranking["iqr"])
    range_norm = normalize_score(ranking["p95_p05_range"])
    pearson_norm = normalize_score(ranking["mean_abs_pearson_corr"])
    spearman_norm = normalize_score(ranking["mean_abs_spearman_corr"])
    strong_norm = normalize_score(ranking["strong_corr_count"])
    outlier_penalty = ranking["outlier_iqr_percentage"].fillna(0).clip(upper=100) / 100.0
    null_penalty = ranking["null_percentage"].fillna(0).clip(upper=100) / 100.0
    extreme_penalty = ranking["extreme_value_warning"].fillna(False).astype(float) * 0.10

    ranking["outlier_warning"] = ranking["extreme_value_warning"] | (
        ranking["outlier_iqr_percentage"] > 1
    )
    ranking["statistical_dominance_score"] = (
        0.30 * iqr_norm
        + 0.25 * range_norm
        + 0.10 * std_norm
        + 0.15 * pearson_norm
        + 0.15 * spearman_norm
        + 0.05 * strong_norm
        - 0.12 * outlier_penalty
        - 0.08 * null_penalty
        - extreme_penalty
    )
    ranking["statistical_rank"] = (
        ranking["statistical_dominance_score"]
        .rank(ascending=False, method="dense")
        .astype(int)
    )
    ranking["notes"] = np.where(
        ranking["outlier_warning"],
        "Revisar influencia de outliers o escala.",
        "",
    )

    columns = [
        "dataset_column",
        "sensor_id",
        "variable_name",
        "description",
        "operational_family",
        "physical_quantity",
        "unit",
        "null_percentage",
        "iqr",
        "p95_p05_range",
        "std",
        "mean_abs_pearson_corr",
        "mean_abs_spearman_corr",
        "strong_corr_count",
        "outlier_warning",
        "statistical_dominance_score",
        "statistical_rank",
        "notes",
    ]
    return ranking[columns].sort_values(
        by=["statistical_dominance_score", "variable_name"],
        ascending=[False, True],
        ignore_index=True,
    )


def create_operational_priority_ranking(
    statistical_ranking_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    columns_profile_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    ranking = statistical_ranking_df.merge(
        quality_df[["dataset_column", "quality_score", "quality_level"]],
        on="dataset_column",
        how="left",
    )
    profile_lookup = columns_profile_df.set_index("dataset_column").to_dict("index")
    key_variables = set(config["figures"]["key_variables"])

    operational_importance_map = {"high": 1.0, "medium": 0.6, "low": 0.2}
    modeling_role_map = {
        "target_candidate": 1.0,
        "state_indicator": 0.9,
        "reference": 0.7,
        "feature": 0.8,
    }

    score_rows: list[dict[str, Any]] = []
    for row in ranking.to_dict("records"):
        profile = profile_lookup.get(row["dataset_column"], {})
        use_in_modeling = bool_like(profile.get("use_in_modeling"))
        importance_bonus = operational_importance_map.get(
            str(profile.get("operational_importance") or "").strip().lower(), 0.0
        )
        modeling_role_bonus = modeling_role_map.get(
            str(profile.get("modeling_role") or "").strip().lower(), 0.0
        )
        key_bonus = 0.15 if row.get("variable_name") in key_variables else 0.0
        use_in_modeling_bonus = 0.10 if use_in_modeling else 0.0
        statistical_component = 1 - (
            (row["statistical_rank"] - 1) / max(len(ranking) - 1, 1)
        )
        quality_component = float(row.get("quality_score") or 0.0) / 100.0
        null_penalty = min(float(row.get("null_percentage") or 0.0), 100.0) / 100.0

        score = (
            0.35 * statistical_component
            + 0.20 * quality_component
            + 0.15 * importance_bonus
            + 0.10 * modeling_role_bonus
            + key_bonus
            + use_in_modeling_bonus
            - 0.10 * null_penalty
        )
        row["operational_priority_score"] = score
        row["operational_importance"] = profile.get("operational_importance")
        row["modeling_role"] = profile.get("modeling_role")
        score_rows.append(row)

    result = pd.DataFrame(score_rows)
    result["operational_priority_rank"] = (
        result["operational_priority_score"].rank(ascending=False, method="dense").astype(int)
    )
    result["notes"] = "Prioridad operativa exploratoria para apoyar seleccion de variables."
    columns = [
        "dataset_column",
        "sensor_id",
        "variable_name",
        "description",
        "operational_family",
        "physical_quantity",
        "unit",
        "operational_importance",
        "modeling_role",
        "quality_level",
        "statistical_rank",
        "operational_priority_score",
        "operational_priority_rank",
        "notes",
    ]
    return result[columns].sort_values(
        by=["operational_priority_score", "variable_name"],
        ascending=[False, True],
        ignore_index=True,
    )


def build_graph_components(edges: list[tuple[str, str]]) -> list[set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for left, right in edges:
        adjacency[left].add(right)
        adjacency[right].add(left)

    visited: set[str] = set()
    components: list[set[str]] = []
    for node in adjacency:
        if node in visited:
            continue
        stack = [node]
        component: set[str] = set()
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            component.add(current)
            stack.extend(adjacency[current] - visited)
        components.append(component)
    return components


def create_variable_clusters(
    df: pd.DataFrame,
    columns_profile_df: pd.DataFrame,
    eligible_columns: list[str],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, np.ndarray | None, list[str]]:
    if len(eligible_columns) < 2:
        return (
            pd.DataFrame(
                columns=[
                    "sensor_id",
                    "variable_name",
                    "operational_family",
                    "physical_quantity",
                    "cluster_id",
                    "cluster_size",
                    "notes",
                ]
            ),
            None,
            [],
        )

    subset = df[eligible_columns]
    imputed = SimpleImputer(strategy="median").fit_transform(subset)
    imputed_df = pd.DataFrame(imputed, columns=eligible_columns)
    spearman_corr = imputed_df.corr(method="spearman")
    distance = (1 - spearman_corr.abs()).where(
        ~np.eye(len(spearman_corr), dtype=bool),
        other=0.0,
    )
    condensed = squareform(distance.values, checks=False)
    linkage_matrix = linkage(condensed, method="average")

    cluster_ids = fcluster(
        linkage_matrix,
        t=float(config["eda"]["dendrogram_distance_threshold"]),
        criterion="distance",
    )

    lookup = columns_profile_df.set_index("dataset_column").to_dict("index")
    variable_names = [
        lookup.get(column, {}).get("variable_name", column) for column in eligible_columns
    ]
    cluster_sizes = pd.Series(cluster_ids).value_counts().to_dict()
    rows = []
    for column, cluster_id, variable_name in zip(
        eligible_columns, cluster_ids, variable_names, strict=False
    ):
        meta = lookup.get(column, {})
        rows.append(
            {
                "sensor_id": meta.get("sensor_id"),
                "variable_name": variable_name,
                "operational_family": meta.get("operational_family"),
                "physical_quantity": meta.get("physical_quantity"),
                "cluster_id": int(cluster_id),
                "cluster_size": int(cluster_sizes.get(cluster_id, 1)),
                "notes": "Cluster exploratorio basado en distancia 1-abs(Spearman).",
            }
        )
    return pd.DataFrame(rows).sort_values(
        by=["cluster_id", "variable_name"], ignore_index=True
    ), linkage_matrix, variable_names


def create_redundancy_groups(
    strong_pairs_spearman_df: pd.DataFrame,
    operational_priority_df: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    if strong_pairs_spearman_df.empty:
        return pd.DataFrame(
            columns=[
                "group_id",
                "variables",
                "families",
                "quantities",
                "max_abs_corr",
                "representative_variable_candidate",
                "notes",
            ]
        )

    filtered = strong_pairs_spearman_df[
        strong_pairs_spearman_df["abs_corr"] >= threshold
    ]
    if filtered.empty:
        return pd.DataFrame(
            columns=[
                "group_id",
                "variables",
                "families",
                "quantities",
                "max_abs_corr",
                "representative_variable_candidate",
                "notes",
            ]
        )

    edges = list(
        zip(filtered["variable_name_1"], filtered["variable_name_2"], strict=False)
    )
    components = build_graph_components(edges)
    priority_lookup = (
        operational_priority_df.set_index("variable_name")
        .sort_values(by="operational_priority_rank")
        .to_dict("index")
    )

    rows = []
    for index, component in enumerate(components, start=1):
        comp_pairs = filtered[
            filtered["variable_name_1"].isin(component)
            & filtered["variable_name_2"].isin(component)
        ]
        variables = sorted(component)
        families = sorted(
            {
                str(priority_lookup.get(variable, {}).get("operational_family") or "")
                for variable in variables
            }
            - {""}
        )
        quantities = sorted(
            {
                str(priority_lookup.get(variable, {}).get("physical_quantity") or "")
                for variable in variables
            }
            - {""}
        )
        representative = min(
            variables,
            key=lambda variable: priority_lookup.get(variable, {}).get(
                "operational_priority_rank", 10_000
            ),
        )
        rows.append(
            {
                "group_id": f"RG_{index:03d}",
                "variables": " | ".join(variables),
                "families": " | ".join(families),
                "quantities": " | ".join(quantities),
                "max_abs_corr": float(comp_pairs["abs_corr"].max()),
                "representative_variable_candidate": representative,
                "notes": "Grupo de variables potencialmente redundantes segun Spearman.",
            }
        )

    return pd.DataFrame(rows).sort_values(by="group_id", ignore_index=True)


def classify_operational_states(
    df: pd.DataFrame,
    variable_map: dict[str, str],
    config: dict[str, Any],
) -> pd.Series:
    required = {"gen_act_pwr", "turb_speed", "gen_freq", "air_q", "diesel_inj_q"}
    if not required.intersection(variable_map):
        return pd.Series(["unknown"] * len(df), index=df.index)

    power = df[variable_map["gen_act_pwr"]] if "gen_act_pwr" in variable_map else pd.Series(np.nan, index=df.index)
    speed = df[variable_map["turb_speed"]] if "turb_speed" in variable_map else pd.Series(np.nan, index=df.index)
    freq = df[variable_map["gen_freq"]] if "gen_freq" in variable_map else pd.Series(np.nan, index=df.index)

    stopped_power_mw = float(config["operational_state"]["stopped_power_mw"])
    stopped_speed_rpm = float(config["operational_state"]["stopped_speed_rpm"])
    running_speed_rpm = float(config["operational_state"]["running_speed_rpm"])
    running_freq_hz = float(config["operational_state"]["running_freq_hz"])

    positive_power = power[power > stopped_power_mw]
    if positive_power.empty:
        p33 = 1.0
        p66 = 2.0
    else:
        p33, p66 = positive_power.quantile([0.33, 0.66]).tolist()

    power_delta = power.diff().abs().fillna(0)
    transient_delta = power_delta.quantile(
        float(config["operational_state"]["transient_power_delta_quantile"])
    )

    states = []
    for idx in df.index:
        p = power.loc[idx] if idx in power.index else np.nan
        s = speed.loc[idx] if idx in speed.index else np.nan
        f = freq.loc[idx] if idx in freq.index else np.nan

        if pd.isna(p) and pd.isna(s) and pd.isna(f):
            states.append("unknown")
            continue

        stopped = (
            (pd.isna(p) or p <= stopped_power_mw)
            and (pd.isna(s) or s <= stopped_speed_rpm)
        )
        running = bool(
            (not pd.isna(s) and s >= running_speed_rpm)
            or (not pd.isna(f) and f >= running_freq_hz)
        )
        transient = bool(power_delta.loc[idx] >= transient_delta)

        if stopped:
            states.append("stopped")
        elif transient or (not stopped and not running):
            states.append("startup_shutdown_or_transient")
        elif running and not pd.isna(p):
            if p <= p33:
                states.append("running_low_load")
            elif p <= p66:
                states.append("running_medium_load")
            else:
                states.append("running_high_load")
        else:
            states.append("unknown")

    return pd.Series(states, index=df.index)


def create_operational_state_outputs(
    df: pd.DataFrame,
    timestamp_utc_column: str,
    variable_map: dict[str, str],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    result_df = df.copy()
    result_df["_operational_state"] = classify_operational_states(result_df, variable_map, config)

    summary_rows = []
    total_records = len(result_df)
    for state, frame in result_df.groupby("_operational_state", dropna=False):
        summary_rows.append(
            {
                "operational_state": state,
                "records": int(len(frame)),
                "percentage": round((len(frame) / total_records) * 100, 6)
                if total_records
                else 0.0,
                "timestamp_min": frame[timestamp_utc_column].min().isoformat()
                if not frame.empty
                else None,
                "timestamp_max": frame[timestamp_utc_column].max().isoformat()
                if not frame.empty
                else None,
                "notes": "Segmentacion operativa preliminar basada en reglas configurables.",
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values(
        by="records", ascending=False, ignore_index=True
    )

    monthly_rows = []
    for (year_month, state), frame in result_df.groupby(
        ["_year_month", "_operational_state"], dropna=False, sort=True
    ):
        month_total = int((result_df["_year_month"] == year_month).sum())
        monthly_rows.append(
            {
                "year_month": year_month,
                "operational_state": state,
                "records": int(len(frame)),
                "percentage": round((len(frame) / month_total) * 100, 6)
                if month_total
                else 0.0,
            }
        )
    monthly_df = pd.DataFrame(monthly_rows).sort_values(
        by=["year_month", "records"], ascending=[True, False], ignore_index=True
    )

    sample_columns = [timestamp_utc_column]
    for variable_name in [
        "gen_act_pwr",
        "turb_speed",
        "gen_freq",
        "air_q",
        "diesel_inj_q",
    ]:
        if variable_name in variable_map:
            sample_columns.append(variable_map[variable_name])

    sample_df = result_df[[*sample_columns, "_operational_state"]].copy()
    rename_map = {
        variable_map.get("gen_act_pwr", ""): "gen_act_pwr",
        variable_map.get("turb_speed", ""): "turb_speed",
        variable_map.get("gen_freq", ""): "gen_freq",
        variable_map.get("air_q", ""): "air_q",
        variable_map.get("diesel_inj_q", ""): "diesel_inj_q",
        "_operational_state": "operational_state",
    }
    rename_map = {key: value for key, value in rename_map.items() if key}
    sample_df = sample_df.rename(columns=rename_map)
    if len(sample_df) > int(config["eda"]["state_sample_rows"]):
        sample_df = sample_df.iloc[
            np.linspace(
                0,
                len(sample_df) - 1,
                int(config["eda"]["state_sample_rows"]),
                dtype=int,
            )
        ]

    return summary_df, monthly_df, sample_df.reset_index(drop=True)


def create_monthly_drift_summary(
    monthly_statistics_df: pd.DataFrame, columns_profile_df: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    drift_relative_threshold = float(config["eda"]["drift_relative_threshold"])
    iqr_multiplier = float(config["eda"]["drift_iqr_threshold_multiplier"])
    lookup = columns_profile_df.set_index("dataset_column").to_dict("index")

    for column, frame in monthly_statistics_df.groupby("dataset_column", sort=True):
        frame = frame.sort_values("year_month").reset_index(drop=True)
        previous_mean = None
        previous_median = None
        previous_iqr = None
        for row in frame.to_dict("records"):
            delta_mean = None
            delta_median = None
            warning = False
            if previous_mean is not None and row.get("mean") is not None:
                delta_mean = float(row["mean"] - previous_mean)
            if previous_median is not None and row.get("median") is not None:
                delta_median = float(row["median"] - previous_median)
            if previous_iqr not in (None, 0) and delta_mean is not None and delta_median is not None:
                warning = bool(
                    abs(delta_mean) > previous_iqr * iqr_multiplier
                    or abs(delta_median) > previous_iqr * iqr_multiplier
                )
            elif previous_mean not in (None, 0) and delta_mean is not None:
                warning = bool(abs(delta_mean) > abs(previous_mean) * drift_relative_threshold)

            meta = lookup.get(column, {})
            rows.append(
                {
                    "sensor_id": meta.get("sensor_id"),
                    "dataset_column": column,
                    "variable_name": meta.get("variable_name"),
                    "year_month": row["year_month"],
                    "mean": row.get("mean"),
                    "median": row.get("median"),
                    "std": row.get("std"),
                    "p95": row.get("p95"),
                    "delta_mean_vs_previous_month": delta_mean,
                    "delta_median_vs_previous_month": delta_median,
                    "drift_warning": warning,
                }
            )
            previous_mean = row.get("mean")
            previous_median = row.get("median")
            previous_iqr = row.get("iqr")

    return pd.DataFrame(rows)


def create_modeling_recommendations(
    columns_profile_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    redundancy_groups_df: pd.DataFrame,
) -> pd.DataFrame:
    quality_lookup = quality_df.set_index("dataset_column").to_dict("index")
    redundant_variables: set[str] = set()
    if not redundancy_groups_df.empty:
        for variables in redundancy_groups_df["variables"].astype(str):
            redundant_variables.update(variables.split(" | "))

    recommendation_rows = []
    for row in columns_profile_df.to_dict("records"):
        quality = quality_lookup.get(row["dataset_column"], {})
        modeling_role = str(row.get("modeling_role") or "").strip().lower()
        use_in_modeling = row.get("use_in_modeling")
        use_in_modeling_bool = bool_like(use_in_modeling)
        action = "review"
        reason = "Revision manual recomendada."
        notes = []

        if row["is_all_null"]:
            action = "exclude"
            reason = "Columna completamente nula."
        elif row["is_constant"] or row["is_all_zero"]:
            action = "review"
            reason = "Columna constante o todo cero."
        elif row["null_percentage"] > 20:
            action = "review"
            reason = "Porcentaje de nulos superior al 20%."
        elif modeling_role == "target_candidate":
            action = "target_candidate"
            reason = "Marcada como candidata a variable objetivo."
        elif modeling_role == "state_indicator":
            action = "state_indicator"
            reason = "Marcada como indicador de estado operativo."
        elif modeling_role == "reference":
            action = "reference"
            reason = "Marcada como variable de referencia."
        elif use_in_modeling_bool is True:
            action = "keep"
            reason = "Apta preliminarmente para modelado."
        else:
            action = "review"
            reason = "No hay consenso automatico suficiente para incorporarla sin revision."

        if row["variable_name"] in redundant_variables:
            notes.append("Potencialmente redundante")
        if row["extreme_value_warning"]:
            notes.append("Outliers o extremos severos")
        if quality.get("quality_level") in {"poor", "critical"}:
            notes.append(f"Calidad {quality.get('quality_level')}")

        recommendation_rows.append(
            {
                "dataset_column": row["dataset_column"],
                "sensor_id": row["sensor_id"],
                "variable_name": row["variable_name"],
                "description": row["description"],
                "physical_quantity": row["physical_quantity"],
                "operational_importance": row["operational_importance"],
                "null_percentage": row["null_percentage"],
                "is_constant": row["is_constant"],
                "is_all_null": row["is_all_null"],
                "modeling_role_from_dictionary": row["modeling_role"],
                "recommended_action": action,
                "reason": reason,
                "notes": " | ".join(notes),
            }
        )

    return pd.DataFrame(recommendation_rows).sort_values(
        by=["recommended_action", "variable_name"], ignore_index=True
    )


def variable_name_to_column_map(columns_profile_df: pd.DataFrame) -> dict[str, str]:
    mapping = {}
    for row in columns_profile_df.to_dict("records"):
        if isinstance(row.get("variable_name"), str):
            mapping[row["variable_name"]] = row["dataset_column"]
    return mapping


def run_pca_analysis(
    df: pd.DataFrame,
    columns_profile_df: pd.DataFrame,
    eligible_columns: list[str],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if len(eligible_columns) < 2:
        empty = pd.DataFrame()
        return empty, empty, empty

    pca_max_rows = int(config["eda"]["pca_max_rows"])
    random_state = int(config["eda"]["pca_random_state"])
    sampled_df = df[eligible_columns].copy()
    if len(sampled_df) > pca_max_rows:
        sampled_df = sampled_df.sample(n=pca_max_rows, random_state=random_state)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    transformed = scaler.fit_transform(imputer.fit_transform(sampled_df))
    pca = PCA()
    scores = pca.fit_transform(transformed)

    explained_variance_df = pd.DataFrame(
        {
            "component": [f"PC{i+1}" for i in range(len(pca.explained_variance_ratio_))],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_),
        }
    )

    lookup = columns_profile_df.set_index("dataset_column").to_dict("index")
    loading_rows = []
    for component_index in range(pca.components_.shape[0]):
        for feature_index, column in enumerate(eligible_columns):
            meta = lookup.get(column, {})
            loading = float(pca.components_[component_index, feature_index])
            loading_rows.append(
                {
                    "component": f"PC{component_index + 1}",
                    "sensor_id": meta.get("sensor_id"),
                    "variable_name": meta.get("variable_name"),
                    "operational_family": meta.get("operational_family"),
                    "physical_quantity": meta.get("physical_quantity"),
                    "loading": loading,
                    "abs_loading": abs(loading),
                }
            )
    loadings_df = pd.DataFrame(loading_rows).sort_values(
        by=["component", "abs_loading"], ascending=[True, False], ignore_index=True
    )

    projection_df = pd.DataFrame(
        {
            "PC1": scores[:, 0],
            "PC2": scores[:, 1] if scores.shape[1] > 1 else np.zeros(scores.shape[0]),
        },
        index=sampled_df.index,
    )
    return explained_variance_df, loadings_df, projection_df


def save_figure_records_by_month(coverage_df: pd.DataFrame, figure_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(coverage_df["year_month"], coverage_df["actual_records"], color="#1f77b4")
    ax.set_title("Registros por mes")
    ax.set_xlabel("Mes")
    ax.set_ylabel("Registros")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_figure_coverage_by_month(coverage_df: pd.DataFrame, figure_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(coverage_df["year_month"], coverage_df["coverage_percentage"], color="#2ca02c")
    ax.axhline(100, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Cobertura temporal por mes")
    ax.set_xlabel("Mes")
    ax.set_ylabel("Cobertura (%)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_figure_nulls_top20(nulls_df: pd.DataFrame, figure_path: Path) -> None:
    top20 = nulls_df.head(20)
    labels = top20["variable_name"].fillna(top20["dataset_column"])
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(labels.iloc[::-1], top20["null_percentage"].iloc[::-1], color="#d62728")
    ax.set_title("Top 20 sensores con mayor porcentaje de nulos")
    ax.set_xlabel("Porcentaje de nulos")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_figure_dominant_sensors_timeseries(
    df: pd.DataFrame,
    timestamp_column: str,
    ranking_df: pd.DataFrame,
    figure_path: Path,
    top_n: int,
) -> None:
    top_variables = ranking_df.head(top_n)
    if top_variables.empty:
        return
    daily_df = (
        df.set_index(timestamp_column)[top_variables["dataset_column"].tolist()]
        .resample("D")
        .median()
    )
    fig, axes = plt.subplots(
        len(top_variables),
        1,
        figsize=(14, max(3 * len(top_variables), 6)),
        sharex=True,
    )
    if len(top_variables) == 1:
        axes = [axes]
    for ax, row in zip(axes, top_variables.to_dict("records"), strict=False):
        ax.plot(daily_df.index, daily_df[row["dataset_column"]], linewidth=1.0)
        ax.set_title(row.get("variable_name") or row["dataset_column"])
        ax.set_ylabel(row.get("unit") or "")
    axes[-1].set_xlabel("Fecha")
    fig.suptitle("Evolucion temporal de variables dominantes (mediana diaria)", y=0.995)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_figure_single_timeseries(
    df: pd.DataFrame,
    timestamp_column: str,
    dataset_column: str,
    title: str,
    ylabel: str,
    figure_path: Path,
) -> None:
    daily_series = df.set_index(timestamp_column)[dataset_column].resample("D").median()
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(daily_series.index, daily_series.values, linewidth=1.0)
    ax.set_title(title)
    ax.set_xlabel("Fecha")
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_figure_multiseries_subplots(
    df: pd.DataFrame,
    timestamp_column: str,
    series_map: list[tuple[str, str, str]],
    figure_path: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(
        len(series_map),
        1,
        figsize=(14, max(3 * len(series_map), 6)),
        sharex=True,
    )
    if len(series_map) == 1:
        axes = [axes]

    for ax, (dataset_column, label, ylabel) in zip(axes, series_map, strict=False):
        daily_series = df.set_index(timestamp_column)[dataset_column].resample("D").median()
        ax.plot(daily_series.index, daily_series.values, linewidth=1.0)
        ax.set_title(label)
        ax.set_ylabel(ylabel)

    axes[-1].set_xlabel("Fecha")
    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_figure_correlation_heatmap(
    correlation_matrix: pd.DataFrame, figure_path: Path, max_variables: int, title: str
) -> None:
    if correlation_matrix.empty:
        return
    ordered_columns = correlation_matrix.columns[:max_variables]
    plot_matrix = correlation_matrix.loc[ordered_columns, ordered_columns]
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(plot_matrix.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ordered_columns)))
    ax.set_yticks(range(len(ordered_columns)))
    ax.set_xticklabels(ordered_columns, rotation=90)
    ax.set_yticklabels(ordered_columns)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_figure_monthly_boxplots(
    df: pd.DataFrame,
    variable_map: dict[str, str],
    figure_path: Path,
    boxplot_variables: list[str],
) -> None:
    available = [name for name in boxplot_variables if name in variable_map]
    if not available:
        return
    months = sorted(df["_year_month"].dropna().unique().tolist())
    fig, axes = plt.subplots(
        len(available),
        1,
        figsize=(16, max(4 * len(available), 8)),
        sharex=True,
    )
    if len(available) == 1:
        axes = [axes]

    for ax, variable_name in zip(axes, available, strict=False):
        column = variable_map[variable_name]
        data = []
        valid_months = []
        for month in months:
            values = df.loc[df["_year_month"] == month, column].dropna().values
            if len(values) > 0:
                data.append(values)
                valid_months.append(month)
        if not data:
            continue
        ax.boxplot(data, showfliers=False)
        ax.set_title(variable_name)
        ax.set_ylabel("Valor")
        ax.set_xticks(range(1, len(valid_months) + 1))
        ax.set_xticklabels(valid_months, rotation=45)

    axes[-1].set_xlabel("Mes")
    fig.suptitle("Boxplots mensuales de variables clave", y=0.995)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_variable_dendrogram(
    linkage_matrix: np.ndarray | None, variable_names: list[str], figure_path: Path
) -> None:
    if linkage_matrix is None or not variable_names:
        return
    fig, ax = plt.subplots(figsize=(14, 8))
    dendrogram(linkage_matrix, labels=variable_names, leaf_rotation=90, ax=ax)
    ax.set_title("Dendrograma de variables")
    ax.set_ylabel("Distancia")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_clustered_correlation_heatmap(
    df: pd.DataFrame,
    columns_profile_df: pd.DataFrame,
    eligible_columns: list[str],
    linkage_matrix: np.ndarray | None,
    figure_path: Path,
) -> None:
    if linkage_matrix is None or len(eligible_columns) < 2:
        return
    lookup = columns_profile_df.set_index("dataset_column")["variable_name"].to_dict()
    subset = df[eligible_columns]
    imputed = SimpleImputer(strategy="median").fit_transform(subset)
    corr = pd.DataFrame(imputed, columns=eligible_columns).corr(method="spearman")
    order = dendrogram(linkage_matrix, no_plot=True)["leaves"]
    ordered_columns = [eligible_columns[index] for index in order]
    ordered_corr = corr.loc[ordered_columns, ordered_columns]
    labels = [lookup.get(column, column) for column in ordered_columns]
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(ordered_corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticklabels(labels)
    ax.set_title("Heatmap de correlacion Spearman ordenado por clustering")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_pca_explained_variance_figure(
    explained_variance_df: pd.DataFrame, figure_path: Path
) -> None:
    if explained_variance_df.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        explained_variance_df["component"],
        explained_variance_df["cumulative_explained_variance"],
        marker="o",
    )
    ax.bar(
        explained_variance_df["component"],
        explained_variance_df["explained_variance_ratio"],
        alpha=0.6,
    )
    ax.set_title("Varianza explicada por PCA")
    ax.set_ylabel("Proporcion de varianza")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_pca_projection_figure(
    projection_df: pd.DataFrame,
    state_series: pd.Series | None,
    config: dict[str, Any],
    figure_path: Path,
) -> None:
    if projection_df.empty:
        return
    plot_df = projection_df.copy()
    if state_series is not None:
        plot_df["operational_state"] = state_series.reindex(plot_df.index).fillna("unknown")
    else:
        plot_df["operational_state"] = "unknown"
    max_points = int(config["eda"]["pca_projection_max_points"])
    if len(plot_df) > max_points:
        plot_df = plot_df.sample(n=max_points, random_state=int(config["eda"]["pca_random_state"]))

    color_map = {
        "stopped": "#1f77b4",
        "startup_shutdown_or_transient": "#ff7f0e",
        "running_low_load": "#2ca02c",
        "running_medium_load": "#9467bd",
        "running_high_load": "#d62728",
        "unknown": "#7f7f7f",
    }
    fig, ax = plt.subplots(figsize=(10, 8))
    for state, frame in plot_df.groupby("operational_state"):
        ax.scatter(
            frame["PC1"],
            frame["PC2"],
            s=8,
            alpha=0.5,
            label=state,
            color=color_map.get(state, "#333333"),
        )
    ax.set_title("Proyeccion PCA coloreada por estado operativo preliminar")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_operational_state_distribution_figure(
    summary_df: pd.DataFrame, figure_path: Path
) -> None:
    if summary_df.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(summary_df["operational_state"], summary_df["percentage"], color="#1f77b4")
    ax.set_title("Distribucion de estados operativos preliminares")
    ax.set_ylabel("Porcentaje")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_operational_state_by_month_figure(
    monthly_df: pd.DataFrame, figure_path: Path
) -> None:
    if monthly_df.empty:
        return
    pivot = monthly_df.pivot(
        index="year_month", columns="operational_state", values="percentage"
    ).fillna(0)
    fig, ax = plt.subplots(figsize=(14, 6))
    bottom = np.zeros(len(pivot))
    for state in pivot.columns:
        values = pivot[state].values
        ax.bar(pivot.index, values, bottom=bottom, label=state)
        bottom += values
    ax.set_title("Distribucion mensual de estados operativos preliminares")
    ax.set_ylabel("Porcentaje")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_sensor_quality_top_review_figure(
    quality_df: pd.DataFrame, figure_path: Path
) -> None:
    plot_df = quality_df.sort_values(by="quality_score", ascending=True).head(20)
    labels = plot_df["variable_name"].fillna(plot_df["dataset_column"])
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(labels.iloc[::-1], plot_df["quality_score"].iloc[::-1], color="#ff7f0e")
    ax.set_title("Top 20 sensores con menor quality score")
    ax.set_xlabel("Quality score")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_outlier_summary_top20_figure(
    outlier_df: pd.DataFrame, figure_path: Path
) -> None:
    plot_df = outlier_df.head(20)
    labels = plot_df["variable_name"].fillna(plot_df["dataset_column"])
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(labels.iloc[::-1], plot_df["outlier_iqr_percentage"].iloc[::-1], color="#9467bd")
    ax.set_title("Top 20 sensores por porcentaje de outliers IQR")
    ax.set_xlabel("Outlier IQR (%)")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_monthly_drift_top_sensors_figure(
    drift_df: pd.DataFrame, figure_path: Path
) -> None:
    if drift_df.empty:
        return
    scored = drift_df.copy()
    scored["drift_score"] = (
        scored["delta_mean_vs_previous_month"].abs().fillna(0)
        + scored["delta_median_vs_previous_month"].abs().fillna(0)
    )
    top_variables = (
        scored.groupby("variable_name")["drift_score"].max().sort_values(ascending=False).head(6).index
    )
    plot_df = scored[scored["variable_name"].isin(top_variables)]
    fig, axes = plt.subplots(len(top_variables), 1, figsize=(14, max(3 * len(top_variables), 6)), sharex=True)
    if len(top_variables) == 1:
        axes = [axes]
    for ax, variable_name in zip(axes, top_variables, strict=False):
        subset = plot_df[plot_df["variable_name"] == variable_name]
        ax.plot(subset["year_month"], subset["mean"], marker="o")
        ax.set_title(variable_name)
        ax.tick_params(axis="x", rotation=45)
    axes[-1].set_xlabel("Mes")
    fig.suptitle("Evolucion mensual de sensores con mayor drift", y=0.995)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def main() -> None:
    config = load_config(CONFIG_PATH)
    paths = resolve_project_paths(config)
    ensure_directories(paths)
    logger = setup_logger(paths.logs / config["files"]["execution_log"], config)
    logger.info("Inicio de ejecucion del modulo EDA ampliado.")
    logger.info("Dataset fuente: %s", relative_project_path(paths.dataset))
    logger.info("Diccionario fuente: %s", relative_project_path(paths.dictionary))

    if not paths.dataset.exists():
        raise FileNotFoundError(f"No existe el dataset Gold Clean: {paths.dataset}")
    if not paths.dictionary.exists():
        raise FileNotFoundError(f"No existe el diccionario de sensores: {paths.dictionary}")

    df = pd.read_parquet(paths.dataset)
    sensor_dictionary = pd.read_csv(paths.dictionary)
    logger.info("Dataset leido con %s filas y %s columnas.", len(df), len(df.columns))
    logger.info(
        "Diccionario leido con %s filas y %s columnas.",
        len(sensor_dictionary),
        len(sensor_dictionary.columns),
    )

    preferred_ts = config["eda"]["preferred_timestamp_column"]
    secondary_ts = config["eda"]["secondary_timestamp_column"]
    source_period_column = config["eda"]["source_period_column"]
    timestamp_utc_column = preferred_ts if preferred_ts in df.columns else None
    timestamp_local_column = secondary_ts if secondary_ts in df.columns else None

    if timestamp_utc_column is None and timestamp_local_column is None:
        raise ValueError(
            "No existe una columna temporal valida. Se esperaba timestamp_utc o timestamp_local."
        )

    if timestamp_utc_column:
        df[timestamp_utc_column] = pd.to_datetime(df[timestamp_utc_column], utc=True)
    if timestamp_local_column:
        df[timestamp_local_column] = pd.to_datetime(df[timestamp_local_column], errors="coerce")

    filter_applied = False
    filter_status = "not_applied"
    if config["eda"].get("filter_max_date_enabled", False) and timestamp_utc_column:
        filter_cutoff = pd.Timestamp(config["eda"]["filter_max_date"], tz="UTC")
        rows_before = len(df)
        df = df[df[timestamp_utc_column] < filter_cutoff].copy()
        filter_applied = len(df) != rows_before
        filter_status = "applied" if filter_applied else "configured_but_not_effective"
    else:
        filter_applied, filter_status = determine_eda_filter_status(
            df, timestamp_utc_column, config
        )
    logger.info("Estado de filtro EDA: %s", filter_status)

    if source_period_column in df.columns:
        df["_year_month"] = df[source_period_column].astype(str)
    elif timestamp_local_column:
        df["_year_month"] = df[timestamp_local_column].dt.strftime("%Y-%m")
    else:
        df["_year_month"] = (
            df[timestamp_utc_column]
            .dt.tz_convert(config["project"]["timezone"])
            .dt.strftime("%Y-%m")
        )

    sensor_columns = select_sensor_columns(
        df=df,
        timestamp_utc_column=timestamp_utc_column,
        timestamp_local_column=timestamp_local_column,
        source_period_column=source_period_column if source_period_column in df.columns else None,
    )

    required_dictionary_columns = config["dictionary"]["required_columns"]
    missing_dict_columns = [
        column
        for column in required_dictionary_columns
        if column not in sensor_dictionary.columns
    ]
    if missing_dict_columns:
        raise ValueError(
            f"Faltan columnas obligatorias en el diccionario: {missing_dict_columns}"
        )

    validation_df = create_validation_dataframe(
        dataset_columns=sensor_columns,
        sensor_dictionary=sensor_dictionary,
        required_metadata_fields=config["dictionary"]["required_metadata_fields"],
    )
    write_csv(validation_df, paths.results / config["files"]["sensor_dictionary_validation"])
    logger.info("Validacion de diccionario generada.")

    validation_lookup = build_metadata_lookup(validation_df)

    eda_dataset_path = paths.data / config["files"]["eda_dataset"]
    df.drop(columns=["_year_month"], errors="ignore").to_parquet(
        eda_dataset_path,
        index=False,
        compression=config["eda"]["parquet_compression_codec"] or None,
    )
    logger.info("Copia EDA generada: %s", relative_project_path(eda_dataset_path))

    columns_profile_df = create_columns_profile(
        df=df,
        sensor_columns=sensor_columns,
        validation_lookup=validation_lookup,
        config=config,
    )
    write_csv(columns_profile_df, paths.results / config["files"]["columns_profile"])

    monthly_statistics_df = create_monthly_statistics(
        df=df,
        sensor_columns=sensor_columns,
        validation_lookup=validation_lookup,
        config=config,
    )
    write_csv(monthly_statistics_df, paths.results / config["files"]["monthly_statistics"])

    timestamp_reference = timestamp_utc_column or timestamp_local_column
    reference_timestamps = df[timestamp_reference]
    max_utc = df[timestamp_utc_column].dropna().max() if timestamp_utc_column else pd.NaT
    months_covered = sorted(df["_year_month"].dropna().unique().tolist())
    gold_ends_at_2026_04 = (
        bool(not pd.isna(max_utc) and max_utc.tz_convert("UTC").strftime("%Y-%m") == config["eda"]["gold_ends_target_period"])
        if timestamp_utc_column
        else False
    )
    may_2026_present = "2026-05" in months_covered
    dataset_overview_df = pd.DataFrame(
        [
            {
                "dataset_name": paths.dataset.name,
                "dataset_path": relative_project_path(paths.dataset)
                if config["eda"]["result_paths_relative_in_report"]
                else str(paths.dataset),
                "eda_dataset_path": relative_project_path(eda_dataset_path)
                if config["eda"]["result_paths_relative_in_report"]
                else str(eda_dataset_path),
                "sensor_dictionary_path": relative_project_path(paths.dictionary)
                if config["eda"]["result_paths_relative_in_report"]
                else str(paths.dictionary),
                "rows": len(df),
                "columns": len(df.columns) - 1,
                "sensor_count": len(sensor_columns),
                "timestamp_min_utc": df[timestamp_utc_column].dropna().min().isoformat()
                if timestamp_utc_column and not df[timestamp_utc_column].dropna().empty
                else None,
                "timestamp_max_utc": df[timestamp_utc_column].dropna().max().isoformat()
                if timestamp_utc_column and not df[timestamp_utc_column].dropna().empty
                else None,
                "months_covered": " | ".join(months_covered),
                "expected_frequency_minutes": config["eda"]["expected_frequency_minutes"],
                "dominant_frequency_minutes": compute_mode_frequency_minutes(
                    df[timestamp_utc_column] if timestamp_utc_column else df[timestamp_local_column]
                ),
                "duplicated_rows": int(df.drop(columns=["_year_month"]).duplicated().sum()),
                "dataframe_memory_mb": df.drop(columns=["_year_month"])
                .memory_usage(deep=True)
                .sum()
                / (1024**2),
                "gold_ends_at_2026_04": gold_ends_at_2026_04,
                "may_2026_present": may_2026_present,
                "eda_filter_applied": filter_status,
                "notes": "",
            }
        ]
    )
    write_csv(dataset_overview_df, paths.results / config["files"]["dataset_overview"])

    gaps_profile_df = (
        create_gaps_profile(
            timestamp_utc=df[timestamp_utc_column],
            timezone_name=config["project"]["timezone"],
            expected_frequency_minutes=int(config["eda"]["expected_frequency_minutes"]),
            gap_minor_max_minutes=int(config["eda"]["gap_minor_max_minutes"]),
            gap_warning_max_minutes=int(config["eda"]["gap_warning_max_minutes"]),
        )
        if timestamp_utc_column
        else pd.DataFrame(
            columns=[
                "gap_start",
                "gap_end",
                "gap_duration_minutes",
                "year_month",
                "severity",
                "notes",
            ]
        )
    )
    write_csv(gaps_profile_df, paths.results / config["files"]["gaps_profile"])

    coverage_df = create_time_coverage_by_month(
        df=df,
        timestamp_utc_column=timestamp_utc_column or timestamp_local_column,
        timezone_name=config["project"]["timezone"],
        config=config,
        gaps_profile_df=gaps_profile_df,
    )
    write_csv(coverage_df, paths.results / config["files"]["time_coverage_by_month"])

    nulls_df = create_nulls_by_sensor(columns_profile_df)
    write_csv(nulls_df, paths.results / config["files"]["nulls_by_sensor"])

    quality_df = create_sensor_quality_score(columns_profile_df)
    write_csv(quality_df, paths.results / config["files"]["sensor_quality_score"])

    outlier_summary_df = create_outlier_summary(columns_profile_df)
    write_csv(outlier_summary_df, paths.results / config["files"]["outlier_summary_by_sensor"])

    family_quality_df = family_or_quantity_summary(
        quality_df, "operational_family", "family_quality_summary"
    )
    quantity_quality_df = family_or_quantity_summary(
        quality_df, "physical_quantity", "quantity_quality_summary"
    )
    write_csv(family_quality_df, paths.results / config["files"]["family_quality_summary"])
    write_csv(quantity_quality_df, paths.results / config["files"]["quantity_quality_summary"])

    eligible_columns = filter_numeric_columns_for_eda(
        columns_profile_df, float(config["eda"]["min_valid_ratio_for_correlation"])
    )
    pearson_matrix = correlation_matrix_with_variable_names(
        df, columns_profile_df, "pearson", eligible_columns
    )
    spearman_matrix = correlation_matrix_with_variable_names(
        df, columns_profile_df, "spearman", eligible_columns
    )
    pearson_matrix.to_csv(
        paths.results / config["files"]["correlation_matrix_pearson"],
        encoding=CSV_ENCODING,
    )
    spearman_matrix.to_csv(
        paths.results / config["files"]["correlation_matrix_spearman"],
        encoding=CSV_ENCODING,
    )

    threshold = float(config["eda"]["strong_correlation_threshold"])
    strong_pairs_pearson_df = create_strong_pairs(
        pearson_matrix, columns_profile_df, threshold, "pearson"
    )
    strong_pairs_spearman_df = create_strong_pairs(
        spearman_matrix, columns_profile_df, threshold, "spearman"
    )
    write_csv(
        strong_pairs_pearson_df,
        paths.results / config["files"]["correlation_strong_pairs_pearson"],
    )
    write_csv(
        strong_pairs_spearman_df,
        paths.results / config["files"]["correlation_strong_pairs_spearman"],
    )

    family_correlation_rows = []
    for family, frame in strong_pairs_spearman_df.groupby("family_1", dropna=False):
        family_correlation_rows.append(
            {
                "group_name": family,
                "sensor_count": int(
                    len(
                        set(frame["variable_name_1"].dropna().tolist())
                        | set(frame["variable_name_2"].dropna().tolist())
                    )
                ),
                "mean_null_percentage": np.nan,
                "mean_quality_score": np.nan,
                "sensors_with_warning": int(len(frame)),
                "notes": "Conteo de pares Spearman fuertes por familia origen.",
            }
        )
    family_correlation_df = pd.DataFrame(family_correlation_rows)
    write_csv(family_correlation_df, paths.results / config["files"]["family_correlation_summary"])

    correlation_metrics_df = create_correlation_metrics(
        pearson_matrix, spearman_matrix, threshold, columns_profile_df
    )
    statistical_ranking_df = create_statistical_dominance_ranking(
        columns_profile_df, correlation_metrics_df
    )
    write_csv(
        statistical_ranking_df,
        paths.results / config["files"]["statistical_dominance_ranking"],
    )

    operational_priority_df = create_operational_priority_ranking(
        statistical_ranking_df, quality_df, columns_profile_df, config
    )
    write_csv(
        operational_priority_df,
        paths.results / config["files"]["operational_priority_ranking"],
    )

    clusters_df, linkage_matrix, cluster_variable_names = create_variable_clusters(
        df=df,
        columns_profile_df=columns_profile_df,
        eligible_columns=eligible_columns,
        config=config,
    )
    write_csv(clusters_df, paths.results / config["files"]["variable_clusters"])

    redundancy_groups_df = create_redundancy_groups(
        strong_pairs_spearman_df=strong_pairs_spearman_df,
        operational_priority_df=operational_priority_df,
        threshold=float(config["eda"]["redundancy_abs_corr_threshold"]),
    )
    write_csv(redundancy_groups_df, paths.results / config["files"]["redundancy_groups"])

    variable_map = variable_name_to_column_map(columns_profile_df)
    operational_state_summary_df, operational_state_by_month_df, operational_state_sample_df = (
        create_operational_state_outputs(
            df=df,
            timestamp_utc_column=timestamp_utc_column or timestamp_local_column,
            variable_map=variable_map,
            config=config,
        )
    )
    write_csv(
        operational_state_summary_df,
        paths.results / config["files"]["operational_state_summary"],
    )
    write_csv(
        operational_state_by_month_df,
        paths.results / config["files"]["operational_state_by_month"],
    )
    write_csv(
        operational_state_sample_df,
        paths.results / config["files"]["operational_state_timeseries_sample"],
    )
    df["_operational_state"] = classify_operational_states(df, variable_map, config)

    explained_variance_df, pca_loadings_df, pca_projection_df = run_pca_analysis(
        df=df,
        columns_profile_df=columns_profile_df,
        eligible_columns=eligible_columns,
        config=config,
    )
    write_csv(
        explained_variance_df,
        paths.results / config["files"]["pca_explained_variance"],
    )
    write_csv(pca_loadings_df, paths.results / config["files"]["pca_loadings"])

    drift_df = create_monthly_drift_summary(
        monthly_statistics_df=monthly_statistics_df,
        columns_profile_df=columns_profile_df,
        config=config,
    )
    write_csv(drift_df, paths.results / config["files"]["monthly_drift_summary"])

    modeling_recommendations_df = create_modeling_recommendations(
        columns_profile_df=columns_profile_df,
        quality_df=quality_df,
        redundancy_groups_df=redundancy_groups_df,
    )
    write_csv(
        modeling_recommendations_df,
        paths.results / config["files"]["modeling_recommendations"],
    )

    figure_cfg = config["figures"]
    figure_tasks = [
        (
            "01_records_by_month",
            lambda: save_figure_records_by_month(
                coverage_df, paths.figures / figure_cfg["records_by_month"]
            ),
        ),
        (
            "02_time_coverage_by_month",
            lambda: save_figure_coverage_by_month(
                coverage_df, paths.figures / figure_cfg["time_coverage_by_month"]
            ),
        ),
        (
            "03_nulls_top20",
            lambda: save_figure_nulls_top20(
                nulls_df, paths.figures / figure_cfg["nulls_top20"]
            ),
        ),
        (
            "04_dominant_sensors_timeseries",
            lambda: save_figure_dominant_sensors_timeseries(
                df=df,
                timestamp_column=timestamp_reference,
                ranking_df=statistical_ranking_df,
                figure_path=paths.figures / figure_cfg["dominant_sensors_timeseries"],
                top_n=int(config["eda"]["dominant_series_top_n"]),
            ),
        ),
        (
            "05_generator_active_power_timeseries",
            lambda: save_figure_single_timeseries(
                df=df,
                timestamp_column=timestamp_reference,
                dataset_column=variable_map["gen_act_pwr"],
                title="Potencia activa del generador (mediana diaria)",
                ylabel="MW",
                figure_path=paths.figures / figure_cfg["generator_active_power_timeseries"],
            )
            if "gen_act_pwr" in variable_map
            else (_ for _ in ()).throw(KeyError("Falta gen_act_pwr")),
        ),
        (
            "06_air_fuel_power_timeseries",
            lambda: save_figure_multiseries_subplots(
                df=df,
                timestamp_column=timestamp_reference,
                series_map=[
                    (variable_map["gen_act_pwr"], "gen_act_pwr", "MW"),
                    (variable_map["air_q"], "air_q", ""),
                    (variable_map["diesel_inj_q"], "diesel_inj_q", ""),
                ],
                figure_path=paths.figures / figure_cfg["air_fuel_power_timeseries"],
                title="Potencia, aire y combustible/inyeccion (medianas diarias)",
            )
            if {"gen_act_pwr", "air_q", "diesel_inj_q"}.issubset(variable_map.keys())
            else (_ for _ in ()).throw(KeyError("Faltan variables para la figura comparada")),
        ),
        (
            "07_correlation_heatmap_top_variables",
            lambda: save_figure_correlation_heatmap(
                correlation_matrix=pearson_matrix,
                figure_path=paths.figures / figure_cfg["correlation_heatmap_top_variables"],
                max_variables=int(config["eda"]["max_heatmap_variables"]),
                title="Heatmap de correlacion Pearson de variables principales",
            ),
        ),
        (
            "08_monthly_boxplots_key_variables",
            lambda: save_figure_monthly_boxplots(
                df=df,
                variable_map=variable_map,
                figure_path=paths.figures / figure_cfg["monthly_boxplots_key_variables"],
                boxplot_variables=[
                    "gen_act_pwr",
                    "turb_speed",
                    "air_q",
                    "diesel_inj_q",
                    "turb_disch_temp",
                ],
            ),
        ),
        (
            "09_spearman_correlation_heatmap_top_variables",
            lambda: save_figure_correlation_heatmap(
                correlation_matrix=spearman_matrix,
                figure_path=paths.figures / figure_cfg["spearman_correlation_heatmap_top_variables"],
                max_variables=int(config["eda"]["max_heatmap_variables"]),
                title="Heatmap de correlacion Spearman de variables principales",
            ),
        ),
        (
            "10_variable_dendrogram",
            lambda: save_variable_dendrogram(
                linkage_matrix, cluster_variable_names, paths.figures / figure_cfg["variable_dendrogram"]
            ),
        ),
        (
            "11_variable_clustered_correlation_heatmap",
            lambda: save_clustered_correlation_heatmap(
                df=df,
                columns_profile_df=columns_profile_df,
                eligible_columns=eligible_columns,
                linkage_matrix=linkage_matrix,
                figure_path=paths.figures / figure_cfg["variable_clustered_correlation_heatmap"],
            ),
        ),
        (
            "12_pca_explained_variance",
            lambda: save_pca_explained_variance_figure(
                explained_variance_df, paths.figures / figure_cfg["pca_explained_variance"]
            ),
        ),
        (
            "13_pca_projection_operational_state",
            lambda: save_pca_projection_figure(
                projection_df=pca_projection_df,
                state_series=df["_operational_state"],
                config=config,
                figure_path=paths.figures / figure_cfg["pca_projection_operational_state"],
            ),
        ),
        (
            "14_operational_state_distribution",
            lambda: save_operational_state_distribution_figure(
                operational_state_summary_df,
                paths.figures / figure_cfg["operational_state_distribution"],
            ),
        ),
        (
            "15_operational_state_by_month",
            lambda: save_operational_state_by_month_figure(
                operational_state_by_month_df,
                paths.figures / figure_cfg["operational_state_by_month"],
            ),
        ),
        (
            "16_sensor_quality_score_top_review",
            lambda: save_sensor_quality_top_review_figure(
                quality_df, paths.figures / figure_cfg["sensor_quality_score_top_review"]
            ),
        ),
        (
            "17_outlier_summary_top20",
            lambda: save_outlier_summary_top20_figure(
                outlier_summary_df,
                paths.figures / figure_cfg["outlier_summary_top20"],
            ),
        ),
        (
            "18_monthly_drift_top_sensors",
            lambda: save_monthly_drift_top_sensors_figure(
                drift_df, paths.figures / figure_cfg["monthly_drift_top_sensors"]
            ),
        ),
    ]

    generated_figures = 0
    for figure_name, figure_callable in figure_tasks:
        try:
            figure_callable()
            logger.info("Figura generada: %s", figure_name)
            generated_figures += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("No se pudo generar la figura %s: %s", figure_name, exc)

    logger.info("CSVs, figuras y artefactos EDA actualizados correctamente.")
    logger.info("Figuras generadas correctamente: %s", generated_figures)
    logger.info("Fin de ejecucion del modulo EDA ampliado.")


if __name__ == "__main__":
    main()
