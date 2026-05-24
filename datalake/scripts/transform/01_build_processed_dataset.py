from __future__ import annotations

import logging
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "configTRANS.yaml"
CSV_ENCODING = "utf-8-sig"


@dataclass
class ProjectPaths:
    gold_clean_input: Path
    sensor_dictionary: Path
    final_processed_root: Path
    current_dir: Path
    backup_dir: Path
    versions_dir: Path
    model_ready_dir: Path
    logs_dir: Path


@dataclass
class OutputNames:
    current_filename: str
    backup_filename: str
    version_prefix: str
    interval_suffix: str
    interval_minutes: int


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"No existe la configuracion requerida para transformacion: {config_path}"
        )
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def setup_logging(config: dict[str, Any]) -> logging.Logger:
    logger = logging.getLogger("transform_processed_v1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    if config.get("logging", {}).get("console_output", True):
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger


def relative_project_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def setup_paths(config: dict[str, Any]) -> ProjectPaths:
    cfg_paths = config["paths"]
    return ProjectPaths(
        gold_clean_input=PROJECT_ROOT / cfg_paths["gold_clean_input"],
        sensor_dictionary=PROJECT_ROOT / cfg_paths["sensor_dictionary"],
        final_processed_root=PROJECT_ROOT / cfg_paths["final_processed_root"],
        current_dir=PROJECT_ROOT / cfg_paths["current_dir"],
        backup_dir=PROJECT_ROOT / cfg_paths["backup_dir"],
        versions_dir=PROJECT_ROOT / cfg_paths["versions_dir"],
        model_ready_dir=PROJECT_ROOT / cfg_paths["model_ready_dir"],
        logs_dir=PROJECT_ROOT / cfg_paths["logs_dir"],
    )


def ensure_directories(paths: ProjectPaths) -> None:
    for directory in (
        paths.final_processed_root,
        paths.current_dir,
        paths.backup_dir,
        paths.versions_dir,
        paths.model_ready_dir,
        paths.logs_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def inject_interval_suffix(filename: str, suffix: str) -> str:
    if not suffix:
        return filename
    path = Path(filename)
    return f"{path.stem}{suffix}{path.suffix}"


def build_output_names(config: dict[str, Any]) -> OutputNames:
    interval_minutes = int(config["sampling"]["interval_minutes"])
    add_suffix = bool(config["sampling"].get("add_interval_to_filename_if_not_default", True))
    interval_suffix = ""
    if interval_minutes != 1 and add_suffix:
        interval_suffix = f"_{interval_minutes}min"

    return OutputNames(
        current_filename=inject_interval_suffix(
            config["files"]["output_current"], interval_suffix
        ),
        backup_filename=inject_interval_suffix(
            config["files"]["output_backup"], interval_suffix
        ),
        version_prefix=config["files"]["output_version_prefix"],
        interval_suffix=interval_suffix,
        interval_minutes=interval_minutes,
    )


def read_inputs(paths: ProjectPaths) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = pd.read_parquet(paths.gold_clean_input)
    dictionary = pd.read_csv(paths.sensor_dictionary)
    return dataset, dictionary


def validate_sensor_dictionary(
    sensor_dictionary: pd.DataFrame, config: dict[str, Any]
) -> None:
    required_columns = [
        config["columns"]["sensor_id_column"],
        config["columns"]["variable_name_column"],
        config["columns"]["physical_quantity_column"],
    ]
    missing = [column for column in required_columns if column not in sensor_dictionary.columns]
    if missing:
        raise ValueError(
            f"Faltan columnas obligatorias en el diccionario de sensores: {missing}"
        )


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


def timestamp_columns(config: dict[str, Any]) -> set[str]:
    return {
        config["columns"]["timestamp_column"],
        config["columns"]["local_timestamp_column"],
    }


def map_dataset_columns_to_dictionary(
    dataset: pd.DataFrame, sensor_dictionary: pd.DataFrame, config: dict[str, Any], logger: logging.Logger
) -> tuple[pd.DataFrame, list[str]]:
    dataset_timestamp_columns = timestamp_columns(config)
    sensor_columns = [
        column for column in dataset.columns if column not in dataset_timestamp_columns
    ]

    dictionary = sensor_dictionary.copy()
    sensor_id_column = config["columns"]["sensor_id_column"]
    variable_name_column = config["columns"]["variable_name_column"]
    physical_quantity_column = config["columns"]["physical_quantity_column"]

    dictionary["normalized_sensor_id"] = dictionary[sensor_id_column].map(normalize_sensor_id)
    dictionary["normalized_variable_name"] = dictionary[variable_name_column].map(
        normalize_variable_name
    )

    exact_variable_frame = dictionary.drop_duplicates(subset=[variable_name_column]).copy()
    exact_variable_frame["exact_variable_key"] = (
        exact_variable_frame[variable_name_column].astype(str).str.strip().str.lower()
    )
    variable_name_exact_map = exact_variable_frame.set_index("exact_variable_key").to_dict(
        "index"
    )
    normalized_variable_name_map = (
        dictionary.drop_duplicates(subset=["normalized_variable_name"])
        .set_index("normalized_variable_name")
        .to_dict("index")
    )
    normalized_sensor_id_map = (
        dictionary.drop_duplicates(subset=["normalized_sensor_id"])
        .set_index("normalized_sensor_id")
        .to_dict("index")
    )

    mapped_rows: list[dict[str, Any]] = []
    unmapped_columns: list[str] = []

    for dataset_column in sensor_columns:
        normalized_dataset = normalize_dataset_column(dataset_column)
        dataset_column_lower = str(dataset_column).strip().lower()
        mapped_metadata: dict[str, Any] | None = None
        mapping_method = ""

        if dataset_column_lower in variable_name_exact_map:
            mapped_metadata = variable_name_exact_map[dataset_column_lower]
            mapping_method = "variable_name_exact"
        elif normalized_dataset in normalized_variable_name_map:
            mapped_metadata = normalized_variable_name_map[normalized_dataset]
            mapping_method = "variable_name_normalized"
        elif normalized_dataset in normalized_sensor_id_map:
            mapped_metadata = normalized_sensor_id_map[normalized_dataset]
            mapping_method = "sensor_id_normalized"

        if mapped_metadata is None:
            unmapped_columns.append(dataset_column)
            logger.warning(
                "No se pudo mapear la columna del dataset contra el diccionario: %s",
                dataset_column,
            )
            continue

        mapped_rows.append(
            {
                "dataset_column": dataset_column,
                "variable_name": mapped_metadata[variable_name_column],
                "sensor_id": mapped_metadata[sensor_id_column],
                "physical_quantity": mapped_metadata[physical_quantity_column],
                "variable_type": mapped_metadata.get("variable_type"),
                "mapping_method": mapping_method,
            }
        )

    if not mapped_rows:
        raise ValueError(
            "No se ha podido mapear ninguna columna del dataset al diccionario de sensores."
        )

    mapping_df = pd.DataFrame(mapped_rows)
    return mapping_df, unmapped_columns


def append_csv_rows(rows: list[dict[str, Any]], output_path: Path) -> None:
    if not rows:
        return
    frame = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        output_path,
        mode="a",
        header=not output_path.exists(),
        index=False,
        encoding=CSV_ENCODING,
    )


def exclude_variables(
    dataset: pd.DataFrame,
    mapping_df: pd.DataFrame,
    config: dict[str, Any],
    execution_id: str,
    timestamp_execution: str,
    detail_rows: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], int]:
    excluded_names = [
        normalize_variable_name(value)
        for value in config["excluded_variables"]["variable_names"]
    ]
    result = dataset.copy()
    active_mapping = mapping_df.copy()
    removed_variables: list[str] = []
    removed_dataset_columns: list[str] = []
    removed_columns_total = 0

    for excluded_variable in excluded_names:
        matches = active_mapping[
            active_mapping["variable_name"].map(normalize_variable_name)
            == excluded_variable
        ]
        dataset_columns = matches["dataset_column"].tolist()
        column_count = len(dataset_columns)

        if dataset_columns:
            result = result.drop(columns=dataset_columns, errors="ignore")
            active_mapping = active_mapping[
                ~active_mapping["dataset_column"].isin(dataset_columns)
            ].copy()
            removed_variables.append(excluded_variable)
            removed_dataset_columns.extend(dataset_columns)
            removed_columns_total += column_count

        detail_rows.append(
            {
                "execution_id": execution_id,
                "timestamp_execution": timestamp_execution,
                "variable_name": excluded_variable,
                "sensor_id": "multiple_or_not_found",
                "physical_quantity": "n/a",
                "rule_type": "exclusion",
                "rule_applied": "remove_excluded_variable",
                "action": "excluded_variable",
                "affected_rows": len(result),
                "affected_columns_count": column_count,
                "values_before_count": column_count,
                "values_after_count": 0,
                "notes": (
                    "Variable derivada/problemática excluida de processed_v1."
                    if column_count
                    else "Variable solicitada para exclusion no encontrada en dataset."
                ),
            }
        )

    return (
        result,
        active_mapping,
        removed_variables,
        removed_dataset_columns,
        removed_columns_total,
    )


def apply_negative_value_rules(
    dataset: pd.DataFrame,
    mapping_df: pd.DataFrame,
    config: dict[str, Any],
    execution_id: str,
    timestamp_execution: str,
    detail_rows: list[dict[str, Any]],
) -> tuple[pd.DataFrame, int, int]:
    result = dataset.copy()
    rules_cfg = config["negative_value_rules"]
    set_negative_to_nan_quantities = {
        normalize_variable_name(value)
        for value in rules_cfg.get("set_negative_to_nan_quantities", [])
    }
    preserve_negative_quantities = {
        normalize_variable_name(value)
        for value in rules_cfg.get("preserve_negative_quantities", [])
    }
    preserve_negative_variable_names = {
        normalize_variable_name(value)
        for value in rules_cfg.get("preserve_negative_variable_names", [])
    }
    flow_variable_rules = {
        normalize_variable_name(key): value
        for key, value in rules_cfg.get("flow_variable_rules", {}).items()
    }

    total_set_to_nan = 0
    total_set_to_zero = 0

    for row in mapping_df.itertuples(index=False):
        column = row.dataset_column
        variable_name = normalize_variable_name(row.variable_name)
        sensor_id = row.sensor_id
        physical_quantity = normalize_variable_name(row.physical_quantity)
        series = result[column]

        if not pd.api.types.is_numeric_dtype(series):
            continue

        negative_mask = series.notna() & (series < 0)
        negative_count_before = int(negative_mask.sum())
        if negative_count_before == 0:
            continue

        if variable_name in flow_variable_rules:
            flow_rule = flow_variable_rules[variable_name]
            tolerance = float(flow_rule.get("tolerance", 0.001))
            small_negative_action = flow_rule.get("small_negative_action", "set_to_zero")
            large_negative_action = flow_rule.get("large_negative_action", "set_to_nan")
            small_negative_mask = series.notna() & (series < 0) & (series >= -tolerance)
            large_negative_mask = series.notna() & (series < -tolerance)
            small_negative_count = int(small_negative_mask.sum())
            large_negative_count = int(large_negative_mask.sum())

            if small_negative_count and small_negative_action == "set_to_zero":
                result.loc[small_negative_mask, column] = 0.0
                total_set_to_zero += small_negative_count
                detail_rows.append(
                    {
                        "execution_id": execution_id,
                        "timestamp_execution": timestamp_execution,
                        "variable_name": row.variable_name,
                        "sensor_id": sensor_id,
                        "physical_quantity": row.physical_quantity,
                        "rule_type": "negative_values",
                        "rule_applied": "flow_small_negative_rule",
                        "action": "set_small_negative_flow_to_zero",
                        "affected_rows": small_negative_count,
                        "affected_columns_count": 1,
                        "values_before_count": small_negative_count,
                        "values_after_count": 0,
                        "notes": f"Tolerancia de flujo aplicada: {tolerance}.",
                    }
                )

            if large_negative_count and large_negative_action == "set_to_nan":
                result.loc[large_negative_mask, column] = float("nan")
                total_set_to_nan += large_negative_count
                detail_rows.append(
                    {
                        "execution_id": execution_id,
                        "timestamp_execution": timestamp_execution,
                        "variable_name": row.variable_name,
                        "sensor_id": sensor_id,
                        "physical_quantity": row.physical_quantity,
                        "rule_type": "negative_values",
                        "rule_applied": "flow_large_negative_rule",
                        "action": "set_negative_to_nan",
                        "affected_rows": large_negative_count,
                        "affected_columns_count": 1,
                        "values_before_count": large_negative_count,
                        "values_after_count": 0,
                        "notes": f"Tolerancia de flujo aplicada: {tolerance}.",
                    }
                )

            continue

        if variable_name in preserve_negative_variable_names:
            detail_rows.append(
                {
                    "execution_id": execution_id,
                    "timestamp_execution": timestamp_execution,
                    "variable_name": row.variable_name,
                    "sensor_id": sensor_id,
                    "physical_quantity": row.physical_quantity,
                    "rule_type": "negative_values",
                    "rule_applied": "preserve_negative_variable_exception",
                    "action": "preserved_negative_values",
                    "affected_rows": negative_count_before,
                    "affected_columns_count": 1,
                    "values_before_count": negative_count_before,
                    "values_after_count": negative_count_before,
                    "notes": "Variable preservada por regla conservadora derivada del EDA.",
                }
            )
            continue

        if physical_quantity in preserve_negative_quantities:
            detail_rows.append(
                {
                    "execution_id": execution_id,
                    "timestamp_execution": timestamp_execution,
                    "variable_name": row.variable_name,
                    "sensor_id": sensor_id,
                    "physical_quantity": row.physical_quantity,
                    "rule_type": "negative_values",
                    "rule_applied": "preserve_negative_quantity",
                    "action": "preserved_negative_values",
                    "affected_rows": negative_count_before,
                    "affected_columns_count": 1,
                    "values_before_count": negative_count_before,
                    "values_after_count": negative_count_before,
                    "notes": "Magnitud preservada para no sobredistorsionar el dataset procesado.",
                }
            )
            continue

        if physical_quantity in set_negative_to_nan_quantities:
            result.loc[negative_mask, column] = float("nan")
            total_set_to_nan += negative_count_before
            detail_rows.append(
                {
                    "execution_id": execution_id,
                    "timestamp_execution": timestamp_execution,
                    "variable_name": row.variable_name,
                    "sensor_id": sensor_id,
                    "physical_quantity": row.physical_quantity,
                    "rule_type": "negative_values",
                    "rule_applied": "negative_quantity_to_nan",
                    "action": "set_negative_to_nan",
                    "affected_rows": negative_count_before,
                    "affected_columns_count": 1,
                    "values_before_count": negative_count_before,
                    "values_after_count": 0,
                    "notes": "Magnitud considerada fisicamente dudosa en negativo para processed_v1.",
                }
            )
            continue

        detail_rows.append(
            {
                "execution_id": execution_id,
                "timestamp_execution": timestamp_execution,
                "variable_name": row.variable_name,
                "sensor_id": sensor_id,
                "physical_quantity": row.physical_quantity,
                "rule_type": "negative_values",
                "rule_applied": "no_change_default",
                "action": "preserved_negative_values",
                "affected_rows": negative_count_before,
                "affected_columns_count": 1,
                "values_before_count": negative_count_before,
                "values_after_count": negative_count_before,
                "notes": "Negativos conservados por no existir una regla restrictiva especifica.",
            }
        )

    return result, total_set_to_nan, total_set_to_zero


def compute_frequency_minutes(timestamp_series: pd.Series) -> float:
    clean = timestamp_series.dropna().drop_duplicates().sort_values()
    if len(clean) < 2:
        return 1.0
    diffs = clean.diff().dropna().dt.total_seconds().div(60)
    diffs = diffs[diffs > 0]
    if diffs.empty:
        return 1.0
    mode = diffs.mode()
    if mode.empty:
        return float(diffs.iloc[0])
    return float(mode.iloc[0])


def impute_missing_values(
    dataset: pd.DataFrame,
    mapping_df: pd.DataFrame,
    config: dict[str, Any],
    execution_id: str,
    timestamp_execution: str,
    detail_rows: list[dict[str, Any]],
) -> tuple[pd.DataFrame, int, int]:
    timestamp_column = config["columns"]["timestamp_column"]
    local_timestamp_column = config["columns"]["local_timestamp_column"]
    missing_cfg = config["missing_values"]
    max_null_percentage = float(missing_cfg.get("max_null_percentage_for_imputation", 1.0))
    interpolation_limit_minutes = int(missing_cfg.get("interpolation_limit_minutes", 5))
    fallback_strategy = missing_cfg.get("fallback_strategy", "median")
    apply_median_only_if_nulls_remain = bool(
        missing_cfg.get("apply_median_only_if_nulls_remain", True)
    )
    limit_area = missing_cfg.get("limit_area", "inside")

    sorted_dataset = dataset.sort_values(timestamp_column).reset_index(drop=True).copy()
    sensor_columns = mapping_df["dataset_column"].tolist()
    frequency_minutes = max(
        compute_frequency_minutes(sorted_dataset[timestamp_column]),
        1.0,
    )
    interpolation_limit_rows = max(
        1, int(round(interpolation_limit_minutes / frequency_minutes))
    )

    indexed = sorted_dataset.set_index(timestamp_column)
    interpolated = indexed.copy()

    eligible_columns: list[str] = []
    for row in mapping_df.itertuples(index=False):
        column = row.dataset_column
        series = indexed[column]
        if not pd.api.types.is_numeric_dtype(series):
            continue
        null_percentage = float(series.isna().mean() * 100)
        if null_percentage <= max_null_percentage:
            eligible_columns.append(column)
        elif int(series.isna().sum()) > 0:
            detail_rows.append(
                {
                    "execution_id": execution_id,
                    "timestamp_execution": timestamp_execution,
                    "variable_name": row.variable_name,
                    "sensor_id": row.sensor_id,
                    "physical_quantity": row.physical_quantity,
                    "rule_type": "missing_values",
                    "rule_applied": "skip_imputation_high_null_percentage",
                    "action": "skipped_imputation",
                    "affected_rows": 0,
                    "affected_columns_count": 1,
                    "values_before_count": int(series.isna().sum()),
                    "values_after_count": int(series.isna().sum()),
                    "nulls_before": int(series.isna().sum()),
                    "nulls_after_interpolation": int(series.isna().sum()),
                    "nulls_after_fallback": int(series.isna().sum()),
                    "imputed_by_interpolation": 0,
                    "imputed_by_median": 0,
                    "notes": (
                        f"Variable omitida de la imputacion por superar el umbral "
                        f"de nulos ({null_percentage:.6f}% > {max_null_percentage:.6f}%)."
                    ),
                }
            )

    for column in eligible_columns:
        interpolated[column] = interpolated[column].interpolate(
            method="time",
            limit=interpolation_limit_rows,
            limit_area=limit_area,
        )

    total_nulls_after_interpolation = int(interpolated[sensor_columns].isna().sum().sum())
    final_indexed = interpolated.copy()

    for row in mapping_df.itertuples(index=False):
        column = row.dataset_column
        if column not in eligible_columns:
            continue

        base_series = indexed[column]
        interpolated_series = interpolated[column]
        nulls_before = int(base_series.isna().sum())
        nulls_after_interpolation = int(interpolated_series.isna().sum())
        imputed_by_interpolation = nulls_before - nulls_after_interpolation
        imputed_by_median = 0
        action = "interpolation_only"
        notes = (
            f"Imputacion conservadora con limite de {interpolation_limit_rows} pasos "
            f"({interpolation_limit_minutes} minutos)."
        )

        if (
            fallback_strategy == "median"
            and apply_median_only_if_nulls_remain
            and nulls_after_interpolation > 0
        ):
            median_value = interpolated_series.median(skipna=True)
            if pd.notna(median_value):
                final_indexed[column] = interpolated_series.fillna(median_value)
                nulls_after_fallback = int(final_indexed[column].isna().sum())
                imputed_by_median = nulls_after_interpolation - nulls_after_fallback
                action = "interpolated_and_median_fallback"
                notes = f"{notes} Fallback final con mediana de la variable."
            else:
                nulls_after_fallback = nulls_after_interpolation
                action = "interpolation_only_median_not_available"
                notes = f"{notes} No se aplico mediana por indisponibilidad."
        else:
            nulls_after_fallback = nulls_after_interpolation

        if nulls_before > 0:
            detail_rows.append(
                {
                    "execution_id": execution_id,
                    "timestamp_execution": timestamp_execution,
                    "variable_name": row.variable_name,
                    "sensor_id": row.sensor_id,
                    "physical_quantity": row.physical_quantity,
                    "rule_type": "missing_values",
                    "rule_applied": missing_cfg.get("method", "time_interpolation_then_median"),
                    "action": action,
                    "affected_rows": imputed_by_interpolation + imputed_by_median,
                    "affected_columns_count": 1,
                    "values_before_count": nulls_before,
                    "values_after_count": nulls_after_fallback,
                    "nulls_before": nulls_before,
                    "nulls_after_interpolation": nulls_after_interpolation,
                    "nulls_after_fallback": nulls_after_fallback,
                    "imputed_by_interpolation": imputed_by_interpolation,
                    "imputed_by_median": imputed_by_median,
                    "notes": notes,
                }
            )

    total_nulls_after_fallback = int(final_indexed[sensor_columns].isna().sum().sum())
    final_dataset = final_indexed.reset_index()

    ordered_columns = [local_timestamp_column, timestamp_column] + sensor_columns
    ordered_columns = [column for column in ordered_columns if column in final_dataset.columns]
    final_dataset = final_dataset[ordered_columns]
    return final_dataset, total_nulls_after_interpolation, total_nulls_after_fallback


def apply_sampling_if_needed(
    dataset: pd.DataFrame,
    mapping_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, bool]:
    interval_minutes = int(config["sampling"]["interval_minutes"])
    timestamp_column = config["columns"]["timestamp_column"]
    local_timestamp_column = config["columns"]["local_timestamp_column"]
    timezone_name = config["project"]["timezone"]
    sensor_columns = mapping_df["dataset_column"].tolist()

    if interval_minutes == 1:
        return dataset.copy(), False

    indexed = dataset.sort_values(timestamp_column).set_index(timestamp_column)
    resampled = indexed[sensor_columns].resample(f"{interval_minutes}min").mean()
    resampled = resampled.reset_index()
    resampled[local_timestamp_column] = (
        resampled[timestamp_column].dt.tz_convert(timezone_name).dt.tz_localize(None)
    )
    ordered_columns = [local_timestamp_column, timestamp_column] + sensor_columns
    resampled = resampled[ordered_columns]
    return resampled, True


def build_output_paths(paths: ProjectPaths, output_names: OutputNames) -> dict[str, Path]:
    version_suffix = output_names.interval_suffix
    return {
        "current": paths.current_dir / output_names.current_filename,
        "backup": paths.backup_dir / output_names.backup_filename,
        "current_temp": paths.current_dir
        / f"{Path(output_names.current_filename).stem}__tmp.parquet",
        "version_prefix_path": paths.versions_dir / output_names.version_prefix,
        "version_suffix": Path(f"{version_suffix}.parquet"),
    }


def write_parquet_output(
    dataset: pd.DataFrame, output_path: Path, config: dict[str, Any]
) -> None:
    compression = config["parquet"].get("compression")
    dataset.to_parquet(
        output_path,
        engine=config["parquet"].get("engine", "pyarrow"),
        compression=compression or None,
        index=False,
    )


def get_next_version_path(paths: ProjectPaths, output_names: OutputNames) -> Path:
    version_pattern = re.compile(
        rf"^{re.escape(output_names.version_prefix)}(?P<number>\d{{3}}){re.escape(output_names.interval_suffix)}\.parquet$",
        flags=re.IGNORECASE,
    )
    version_numbers = []
    for candidate in paths.versions_dir.glob("*.parquet"):
        match = version_pattern.match(candidate.name)
        if match:
            version_numbers.append(int(match.group("number")))

    next_number = max(version_numbers, default=0) + 1
    return (
        paths.versions_dir
        / f"{output_names.version_prefix}{next_number:03d}{output_names.interval_suffix}.parquet"
    )


def prune_old_versions(paths: ProjectPaths, output_names: OutputNames, max_versions_to_keep: int) -> None:
    version_pattern = re.compile(
        rf"^{re.escape(output_names.version_prefix)}(?P<number>\d{{3}}){re.escape(output_names.interval_suffix)}\.parquet$",
        flags=re.IGNORECASE,
    )
    matching_files = []
    for candidate in paths.versions_dir.glob("*.parquet"):
        match = version_pattern.match(candidate.name)
        if match:
            matching_files.append((int(match.group("number")), candidate))

    matching_files.sort(key=lambda item: item[0], reverse=True)
    for _, old_path in matching_files[max_versions_to_keep:]:
        old_path.unlink(missing_ok=True)


def get_parquet_compression_set(parquet_path: Path) -> set[str]:
    parquet_file = pq.ParquetFile(parquet_path)
    metadata = parquet_file.metadata
    compressions: set[str] = set()
    for row_group_index in range(metadata.num_row_groups):
        row_group = metadata.row_group(row_group_index)
        for column_index in range(row_group.num_columns):
            compressions.add(str(row_group.column(column_index).compression).upper())
    return compressions


def validate_output(
    output_path: Path,
    dataset: pd.DataFrame,
    mapping_df: pd.DataFrame,
    removed_dataset_columns: list[str],
    output_names: OutputNames,
    config: dict[str, Any],
) -> pd.DataFrame:
    if not output_path.exists():
        raise FileNotFoundError(f"No existe el parquet generado: {output_path}")
    if output_path.stat().st_size <= 0:
        raise ValueError(f"El parquet generado esta vacio o tiene tamano cero: {output_path}")

    readback = pd.read_parquet(output_path)
    if readback.empty and config["validation"].get("require_non_empty_dataset", True):
        raise ValueError("El parquet generado se ha podido leer pero esta vacio.")

    timestamp_column = config["columns"]["timestamp_column"]
    if timestamp_column not in readback.columns:
        raise ValueError(
            f"Falta la columna temporal obligatoria en el dataset procesado: {timestamp_column}"
        )
    if config["validation"].get("require_timestamp_sorted", True):
        if not readback[timestamp_column].is_monotonic_increasing:
            raise ValueError("La columna timestamp_utc no esta ordenada en el parquet final.")

    remaining_excluded_columns = [
        column for column in removed_dataset_columns if column in readback.columns
    ]
    if (
        config["validation"].get("check_excluded_columns_removed", True)
        and remaining_excluded_columns
    ):
        raise ValueError(
            "Las columnas excluidas siguen presentes en el dataset procesado: "
            f"{remaining_excluded_columns}"
        )

    if config["validation"].get("preserve_row_count", True) and output_names.interval_minutes == 1:
        if len(readback) != len(dataset):
            raise ValueError(
                "El numero de filas del dataset procesado no coincide con el esperado para sampling=1."
            )

    if config["validation"].get("check_parquet_compression_metadata", True):
        expected = str(config["parquet"].get("compression", "")).upper()
        compression_set = get_parquet_compression_set(output_path)
        if expected and compression_set != {expected}:
            raise ValueError(
                f"Compresion Parquet inesperada. Esperada: {expected}. Obtenida: {sorted(compression_set)}"
            )

    return readback


def create_backup_and_version(
    paths: ProjectPaths,
    output_paths: dict[str, Path],
    output_names: OutputNames,
    config: dict[str, Any],
    logger: logging.Logger,
) -> tuple[bool, bool, Path | None]:
    current_path = output_paths["current"]
    backup_path = output_paths["backup"]
    temp_path = output_paths["current_temp"]
    previous_current_exists = current_path.exists()
    backup_created = False
    version_created = False
    version_path: Path | None = None

    if previous_current_exists and config["backup"].get("create_backup", True):
        shutil.copy2(current_path, backup_path)
        backup_created = True
        logger.info("Backup previo conservado en: %s", relative_project_path(backup_path))

    shutil.move(str(temp_path), str(current_path))
    logger.info("Dataset procesado actualizado en current: %s", relative_project_path(current_path))

    if not previous_current_exists and config["backup"].get("create_backup", True):
        shutil.copy2(current_path, backup_path)
        backup_created = True
        logger.info("Backup inicial creado desde current: %s", relative_project_path(backup_path))

    if config["backup"].get("create_version", True):
        version_path = get_next_version_path(paths, output_names)
        shutil.copy2(current_path, version_path)
        version_created = True
        logger.info("Version historica creada: %s", relative_project_path(version_path))
        prune_old_versions(
            paths,
            output_names,
            int(config["backup"].get("max_versions_to_keep", 3)),
        )

    return backup_created, version_created, version_path


def main() -> None:
    config = load_config(CONFIG_PATH)
    logger = setup_logging(config)
    paths = setup_paths(config)
    output_names = build_output_names(config)
    ensure_directories(paths)

    execution_timestamp = pd.Timestamp.now(tz=config["project"]["timezone"])
    timestamp_execution = execution_timestamp.isoformat()
    execution_id = f"TRANS_{execution_timestamp.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    logger.info("Inicio de transformacion general del dataset Gold Clean.")
    logger.info("Execution ID: %s", execution_id)

    if config["validation"].get("validate_input_exists", True) and not paths.gold_clean_input.exists():
        raise FileNotFoundError(
            f"No existe el dataset Gold Clean de entrada: {paths.gold_clean_input}"
        )
    if config["validation"].get("validate_dictionary_exists", True) and not paths.sensor_dictionary.exists():
        raise FileNotFoundError(
            f"No existe el diccionario de sensores requerido: {paths.sensor_dictionary}"
        )

    dataset, sensor_dictionary = read_inputs(paths)
    validate_sensor_dictionary(sensor_dictionary, config)
    mapping_df, unmapped_columns = map_dataset_columns_to_dictionary(
        dataset, sensor_dictionary, config, logger
    )

    input_rows = len(dataset)
    input_columns = len(dataset.columns)
    logger.info(
        "Dataset Gold Clean cargado: %s filas, %s columnas, %s columnas de sensores mapeadas.",
        input_rows,
        input_columns,
        len(mapping_df),
    )

    detail_rows: list[dict[str, Any]] = []

    (
        transformed,
        active_mapping,
        removed_variables,
        removed_dataset_columns,
        removed_columns_total,
    ) = exclude_variables(
        dataset=dataset,
        mapping_df=mapping_df,
        config=config,
        execution_id=execution_id,
        timestamp_execution=timestamp_execution,
        detail_rows=detail_rows,
    )
    logger.info(
        "Variables excluidas del dataset procesado: %s (columnas eliminadas: %s).",
        removed_variables if removed_variables else "ninguna",
        removed_columns_total,
    )

    transformed = transformed.sort_values(config["columns"]["timestamp_column"]).reset_index(
        drop=True
    )

    transformed, negative_to_nan_total, negative_to_zero_total = apply_negative_value_rules(
        dataset=transformed,
        mapping_df=active_mapping,
        config=config,
        execution_id=execution_id,
        timestamp_execution=timestamp_execution,
        detail_rows=detail_rows,
    )
    logger.info(
        "Reglas de negativos aplicadas. Convertidos a NaN: %s | convertidos a 0: %s",
        negative_to_nan_total,
        negative_to_zero_total,
    )

    active_sensor_columns = active_mapping["dataset_column"].tolist()
    missing_values_before_total = int(transformed[active_sensor_columns].isna().sum().sum())

    transformed, missing_after_interpolation_total, missing_after_fallback_total = (
        impute_missing_values(
            dataset=transformed,
            mapping_df=active_mapping,
            config=config,
            execution_id=execution_id,
            timestamp_execution=timestamp_execution,
            detail_rows=detail_rows,
        )
    )
    logger.info(
        "Imputacion completada. Nulos antes: %s | despues de interpolacion: %s | despues de fallback: %s",
        missing_values_before_total,
        missing_after_interpolation_total,
        missing_after_fallback_total,
    )

    transformed, sampling_applied = apply_sampling_if_needed(
        dataset=transformed,
        mapping_df=active_mapping,
        config=config,
    )
    output_rows = len(transformed)
    output_columns = len(transformed.columns)
    logger.info(
        "Sampling aplicado: %s | filas de salida: %s | columnas de salida: %s",
        sampling_applied,
        output_rows,
        output_columns,
    )

    output_paths = build_output_paths(paths, output_names)
    if output_paths["current_temp"].exists():
        output_paths["current_temp"].unlink()

    write_parquet_output(transformed, output_paths["current_temp"], config)
    _ = validate_output(
        output_path=output_paths["current_temp"],
        dataset=transformed,
        mapping_df=active_mapping,
        removed_dataset_columns=removed_dataset_columns,
        output_names=output_names,
        config=config,
    )
    backup_created, version_created, version_path = create_backup_and_version(
        paths=paths,
        output_paths=output_paths,
        output_names=output_names,
        config=config,
        logger=logger,
    )
    readback = validate_output(
        output_path=output_paths["current"],
        dataset=transformed,
        mapping_df=active_mapping,
        removed_dataset_columns=removed_dataset_columns,
        output_names=output_names,
        config=config,
    )

    compression_set = get_parquet_compression_set(output_paths["current"])
    notes_parts = []
    if unmapped_columns:
        notes_parts.append(f"unmapped_columns={len(unmapped_columns)}")
    if removed_variables:
        notes_parts.append(f"excluded_variables={'|'.join(removed_variables)}")
    if sampling_applied:
        notes_parts.append(
            f"sampling_interval_minutes={output_names.interval_minutes}"
        )
    else:
        notes_parts.append("sampling_interval_minutes=1_no_resample")

    main_log_row = [
        {
            "execution_id": execution_id,
            "timestamp_execution": timestamp_execution,
            "input_path": relative_project_path(paths.gold_clean_input),
            "output_path": relative_project_path(output_paths["current"]),
            "sampling_interval_minutes": output_names.interval_minutes,
            "input_rows": input_rows,
            "output_rows": output_rows,
            "input_columns": input_columns,
            "output_columns": output_columns,
            "excluded_variables_count": len(removed_variables),
            "excluded_variables_list": " | ".join(removed_variables),
            "excluded_columns_total": removed_columns_total,
            "negative_values_set_to_nan_total": negative_to_nan_total,
            "negative_values_set_to_zero_total": negative_to_zero_total,
            "missing_values_before_total": missing_values_before_total,
            "missing_values_after_interpolation_total": missing_after_interpolation_total,
            "missing_values_after_fallback_total": missing_after_fallback_total,
            "positive_outlier_policy": config["positive_outliers"]["policy"],
            "parquet_engine": config["parquet"]["engine"],
            "parquet_compression": config["parquet"]["compression"],
            "parquet_compression_detected": " | ".join(sorted(compression_set)),
            "backup_created": backup_created,
            "version_created": version_created,
            "version_path": relative_project_path(version_path)
            if version_path is not None
            else "",
            "readback_rows": len(readback),
            "readback_columns": len(readback.columns),
            "status": "OK",
            "notes": " | ".join(notes_parts),
        }
    ]

    main_log_path = paths.logs_dir / config["files"]["main_log"]
    detail_log_path = paths.logs_dir / config["files"]["detail_log"]
    if config["logging"].get("save_main_log", True):
        append_csv_rows(main_log_row, main_log_path)
    if config["logging"].get("save_detail_log", True):
        append_csv_rows(detail_rows, detail_log_path)

    logger.info("Transformacion general completada correctamente.")
    logger.info("Columnas mapeadas sin modificar por conservacion EDA: %s", len(active_mapping))

    print("Processed dataset generated successfully:")
    print(relative_project_path(output_paths["current"]))
    print()
    print("Main log:")
    print(relative_project_path(main_log_path))
    print()
    print("Detail log:")
    print(relative_project_path(detail_log_path))


if __name__ == "__main__":
    main()
