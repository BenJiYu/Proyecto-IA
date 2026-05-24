from __future__ import annotations

import logging
import pickle
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


matplotlib.use("Agg")
from matplotlib import pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "configMODEL_DATASETS.yaml"
CSV_ENCODING = "utf-8-sig"


@dataclass
class ModelPaths:
    processed_v1_path: Path
    sensor_dictionary_path: Path
    final_models_root: Path
    operational_core_dir: Path
    broad_monitoring_dir: Path
    digital_twin_dir: Path
    logs_root: Path
    operational_core_logs_dir: Path
    broad_monitoring_logs_dir: Path
    digital_twin_logs_dir: Path
    creation_log: Path
    detail_log: Path
    analysis_root: Path
    reports_dir: Path
    figures_dir: Path
    results_dir: Path
    model_artifacts_dir: Path


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"No existe la configuracion requerida para final model datasets: {config_path}"
        )
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def setup_logging(config: dict[str, Any]) -> logging.Logger:
    logger = logging.getLogger("final_model_datasets")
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


def setup_paths(config: dict[str, Any]) -> ModelPaths:
    return ModelPaths(
        processed_v1_path=PROJECT_ROOT / config["input"]["processed_v1_path"],
        sensor_dictionary_path=PROJECT_ROOT / config["input"]["sensor_dictionary_path"],
        final_models_root=PROJECT_ROOT / config["output"]["final_models_root"],
        operational_core_dir=PROJECT_ROOT / config["output"]["operational_core_dir"],
        broad_monitoring_dir=PROJECT_ROOT / config["output"]["broad_monitoring_dir"],
        digital_twin_dir=PROJECT_ROOT / config["output"]["digital_twin_dir"],
        logs_root=PROJECT_ROOT / config["logs"]["root"],
        operational_core_logs_dir=PROJECT_ROOT / config["logs"]["operational_core_dir"],
        broad_monitoring_logs_dir=PROJECT_ROOT / config["logs"]["broad_monitoring_dir"],
        digital_twin_logs_dir=PROJECT_ROOT / config["logs"]["digital_twin_dir"],
        creation_log=PROJECT_ROOT / config["logs"]["creation_log"],
        detail_log=PROJECT_ROOT / config["logs"]["detail_log"],
        analysis_root=PROJECT_ROOT / config["analysis"]["root"],
        reports_dir=PROJECT_ROOT / config["analysis"]["reports_dir"],
        figures_dir=PROJECT_ROOT / config["analysis"]["figures_dir"],
        results_dir=PROJECT_ROOT / config["analysis"]["results_dir"],
        model_artifacts_dir=PROJECT_ROOT / config["analysis"]["model_artifacts_dir"],
    )


def ensure_directories(paths: ModelPaths) -> None:
    for directory in (
        paths.final_models_root,
        paths.operational_core_dir,
        paths.broad_monitoring_dir,
        paths.digital_twin_dir,
        paths.logs_root,
        paths.operational_core_logs_dir,
        paths.broad_monitoring_logs_dir,
        paths.digital_twin_logs_dir,
        paths.analysis_root,
        paths.reports_dir,
        paths.figures_dir,
        paths.results_dir,
        paths.model_artifacts_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def read_inputs(paths: ModelPaths) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = pd.read_parquet(paths.processed_v1_path)
    sensor_dictionary = pd.read_csv(paths.sensor_dictionary_path)
    return dataset, sensor_dictionary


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


def validate_sensor_dictionary(sensor_dictionary: pd.DataFrame, config: dict[str, Any]) -> None:
    required_columns = [
        config["columns"]["sensor_id"],
        config["columns"]["variable_name"],
        config["columns"]["physical_quantity"],
    ]
    missing = [column for column in required_columns if column not in sensor_dictionary.columns]
    if missing:
        raise ValueError(
            f"Faltan columnas obligatorias en el diccionario de sensores: {missing}"
        )


def map_dataset_columns_to_dictionary(
    dataset: pd.DataFrame,
    sensor_dictionary: pd.DataFrame,
    config: dict[str, Any],
    logger: logging.Logger,
) -> tuple[pd.DataFrame, list[str]]:
    timestamp_utc = config["columns"]["timestamp_utc"]
    timestamp_local = config["columns"]["timestamp_local"]
    sensor_columns = [
        column
        for column in dataset.columns
        if column not in {timestamp_utc, timestamp_local}
    ]

    sensor_id_column = config["columns"]["sensor_id"]
    variable_name_column = config["columns"]["variable_name"]
    physical_quantity_column = config["columns"]["physical_quantity"]

    dictionary = sensor_dictionary.copy()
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

        row = {
            "dataset_column": dataset_column,
            "variable_name": mapped_metadata[variable_name_column],
            "sensor_id": mapped_metadata[sensor_id_column],
            "physical_quantity": mapped_metadata[physical_quantity_column],
            "mapping_method": mapping_method,
        }
        for extra_column in sensor_dictionary.columns:
            if extra_column not in row:
                row[extra_column] = mapped_metadata.get(extra_column)
        mapped_rows.append(row)

    if not mapped_rows:
        raise ValueError(
            "No se ha podido mapear ninguna columna del dataset processed_v1 al diccionario."
        )

    mapping_df = pd.DataFrame(mapped_rows)
    return mapping_df, unmapped_columns


def build_semantic_dataset(
    dataset: pd.DataFrame,
    mapping_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    timestamp_utc = config["columns"]["timestamp_utc"]
    timestamp_local = config["columns"]["timestamp_local"]

    renamed_columns: dict[str, str] = {}
    ordered_feature_names: list[str] = []
    seen_feature_names: set[str] = set()

    for dataset_column in dataset.columns:
        if dataset_column in {timestamp_utc, timestamp_local}:
            continue
        row = mapping_df[mapping_df["dataset_column"] == dataset_column]
        if row.empty:
            continue
        variable_name = str(row.iloc[0]["variable_name"])
        normalized = normalize_variable_name(variable_name)
        if normalized in seen_feature_names:
            raise ValueError(
                f"Variable duplicada tras el renombrado semantico: {variable_name}"
            )
        renamed_columns[dataset_column] = variable_name
        ordered_feature_names.append(variable_name)
        seen_feature_names.add(normalized)

    semantic_df = dataset.rename(columns=renamed_columns).copy()
    ordered_columns = [column for column in [timestamp_local, timestamp_utc] if column in semantic_df.columns]
    ordered_columns.extend(ordered_feature_names)
    semantic_df = semantic_df[ordered_columns]

    semantic_mapping = mapping_df.copy()
    semantic_mapping["feature_name"] = semantic_mapping["variable_name"].astype(str)
    return semantic_df, semantic_mapping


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


def write_csv(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding=CSV_ENCODING)


def write_pickle_artifact(obj: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(obj, handle)


def write_parquet_output(dataset: pd.DataFrame, output_path: Path, config: dict[str, Any]) -> None:
    compression = config["parquet"].get("compression")
    dataset.to_parquet(
        output_path,
        engine=config["parquet"].get("engine", "pyarrow"),
        compression=compression or None,
        index=False,
    )


def get_parquet_compression_set(parquet_path: Path) -> set[str]:
    parquet_file = pq.ParquetFile(parquet_path)
    metadata = parquet_file.metadata
    compressions: set[str] = set()
    for row_group_index in range(metadata.num_row_groups):
        row_group = metadata.row_group(row_group_index)
        for column_index in range(row_group.num_columns):
            compressions.add(str(row_group.column(column_index).compression).upper())
    return compressions


def replace_output_with_validation(
    dataset: pd.DataFrame,
    output_path: Path,
    excluded_variables: list[str],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, set[str]]:
    temp_path = output_path.with_name(f"{output_path.stem}__tmp{output_path.suffix}")
    if temp_path.exists():
        temp_path.unlink()

    write_parquet_output(dataset, temp_path, config)
    readback = pd.read_parquet(temp_path)
    if readback.empty and config["validation"].get("require_non_empty_outputs", True):
        raise ValueError(f"El parquet temporal generado esta vacio: {temp_path}")

    temp_path.replace(output_path)
    if output_path.stat().st_size <= 0:
        raise ValueError(f"El parquet generado tiene tamano cero: {output_path}")
    final_readback = pd.read_parquet(output_path)
    compression_set = get_parquet_compression_set(output_path)

    timestamp_utc = config["columns"]["timestamp_utc"]
    if config["validation"].get("check_timestamp_utc_exists", True) and timestamp_utc not in final_readback.columns:
        raise ValueError(f"Falta la columna {timestamp_utc} en {output_path.name}")
    if config["validation"].get("require_timestamp_sorted", True):
        if not final_readback[timestamp_utc].is_monotonic_increasing:
            raise ValueError(f"La columna {timestamp_utc} no esta ordenada en {output_path.name}")
    if config["validation"].get("check_duplicate_columns", True):
        if final_readback.columns.duplicated().any():
            raise ValueError(f"Existen columnas duplicadas en {output_path.name}")
    if config["validation"].get("require_row_count_preserved", True):
        if len(final_readback) != len(dataset):
            raise ValueError(
                f"El numero de filas no coincide tras la escritura de {output_path.name}."
            )
    if config["validation"].get("check_excluded_columns_absent", True):
        forbidden = [column for column in excluded_variables if column in final_readback.columns]
        if forbidden:
            raise ValueError(
                f"Persisten variables excluidas en {output_path.name}: {forbidden}"
            )
    if config["validation"].get("check_parquet_compression_metadata", True):
        expected = str(config["parquet"].get("compression", "")).upper()
        if expected and compression_set != {expected}:
            raise ValueError(
                f"Compresion Parquet inesperada en {output_path.name}. Esperada: {expected}. "
                f"Obtenida: {sorted(compression_set)}"
            )

    return final_readback, compression_set


def validate_required_features(
    semantic_df: pd.DataFrame,
    features: list[str],
    dataset_label: str,
) -> None:
    missing = [feature for feature in features if feature not in semantic_df.columns]
    if missing:
        raise ValueError(
            f"Faltan variables requeridas para {dataset_label}: {missing}"
        )


def create_scaled_dataset(
    dataset_name: str,
    source_df: pd.DataFrame,
    feature_columns: list[str],
    timestamp_column: str,
    scaler_name: str,
    timestamp_execution: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(source_df[feature_columns])
    scaled_df = pd.DataFrame(
        scaled_values,
        columns=feature_columns,
        index=source_df.index,
    )
    scaled_df.insert(0, timestamp_column, source_df[timestamp_column].copy())

    metadata_df = pd.DataFrame(
        [
            {
                "dataset_name": dataset_name,
                "scaler": scaler_name,
                "features_scaled": len(feature_columns),
                "features_scaled_list": " | ".join(feature_columns),
                "n_rows": len(source_df),
                "n_features": len(feature_columns),
                "timestamp_execution": timestamp_execution,
            }
        ]
    )
    params_df = pd.DataFrame(
        {
            "dataset_name": dataset_name,
            "feature": feature_columns,
            "mean": scaler.mean_,
            "scale": scaler.scale_,
            "variance": scaler.var_,
            "n_samples_seen": [int(scaler.n_samples_seen_)] * len(feature_columns),
            "timestamp_execution": [timestamp_execution] * len(feature_columns),
        }
    )
    return scaled_df, metadata_df, params_df, scaler


def apply_pca_to_dataset(
    input_dataset_name: str,
    output_dataset_name: str,
    scaled_df: pd.DataFrame,
    feature_columns: list[str],
    timestamp_column: str,
    variance_threshold: float,
    random_state: int,
    timestamp_execution: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, PCA]:
    feature_matrix = scaled_df[feature_columns].to_numpy()
    full_pca = PCA(random_state=random_state)
    full_pca.fit(feature_matrix)

    cumulative = np.cumsum(full_pca.explained_variance_ratio_)
    n_components_selected = int(np.searchsorted(cumulative, variance_threshold) + 1)

    selected_pca = PCA(n_components=n_components_selected, random_state=random_state)
    component_values = selected_pca.fit_transform(feature_matrix)
    component_columns = [f"PC{index + 1}" for index in range(n_components_selected)]

    pca_df = pd.DataFrame(component_values, columns=component_columns, index=scaled_df.index)
    pca_df.insert(0, timestamp_column, scaled_df[timestamp_column].copy())

    explained_variance_df = pd.DataFrame(
        {
            "component": [f"PC{index + 1}" for index in range(len(full_pca.explained_variance_ratio_))],
            "explained_variance_ratio": full_pca.explained_variance_ratio_,
            "cumulative_explained_variance": cumulative,
        }
    )
    loadings_df = (
        pd.DataFrame(selected_pca.components_, columns=feature_columns, index=component_columns)
        .reset_index()
        .rename(columns={"index": "component"})
        .melt(id_vars="component", var_name="variable_name", value_name="loading")
    )
    loadings_df["abs_loading"] = loadings_df["loading"].abs()
    metadata_df = pd.DataFrame(
        [
            {
                "input_dataset": input_dataset_name,
                "output_dataset": output_dataset_name,
                "pca_variance_threshold": variance_threshold,
                "n_components_selected": n_components_selected,
                "total_input_features": len(feature_columns),
                "total_rows": len(scaled_df),
                "timestamp_execution": timestamp_execution,
            }
        ]
    )
    return pca_df, explained_variance_df, loadings_df, metadata_df, selected_pca


def save_pca_figures(
    explained_variance_df: pd.DataFrame,
    pca_df: pd.DataFrame,
    figures_dir: Path,
    config: dict[str, Any],
) -> list[str]:
    files_cfg = config["files"]
    created_figures: list[str] = []

    bar_path = figures_dir / files_cfg["broad_monitoring_pca_explained_variance_figure"]
    plt.figure(figsize=(12, 5))
    plt.bar(explained_variance_df["component"], explained_variance_df["explained_variance_ratio"], color="#1f77b4")
    plt.xticks(rotation=90)
    plt.ylabel("Explained variance ratio")
    plt.xlabel("Component")
    plt.title("Broad Monitoring PCA Explained Variance")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=150)
    plt.close()
    created_figures.append(relative_project_path(bar_path))

    cumulative_path = figures_dir / files_cfg["broad_monitoring_pca_cumulative_variance_figure"]
    plt.figure(figsize=(12, 5))
    plt.plot(
        explained_variance_df["component"],
        explained_variance_df["cumulative_explained_variance"],
        marker="o",
        color="#ff7f0e",
    )
    plt.xticks(rotation=90)
    plt.ylabel("Cumulative explained variance")
    plt.xlabel("Component")
    plt.title("Broad Monitoring PCA Cumulative Variance")
    plt.tight_layout()
    plt.savefig(cumulative_path, dpi=150)
    plt.close()
    created_figures.append(relative_project_path(cumulative_path))

    if (
        config["pca"].get("create_pc1_pc2_projection", True)
        and {"PC1", "PC2"}.issubset(pca_df.columns)
    ):
        projection_path = figures_dir / files_cfg["broad_monitoring_pca_pc1_pc2_projection_figure"]
        sample_size = int(config["pca"].get("pc1_pc2_projection_sample_size", 20000))
        projection_df = pca_df[["PC1", "PC2"]].copy()
        if len(projection_df) > sample_size:
            projection_df = projection_df.sample(n=sample_size, random_state=42)

        plt.figure(figsize=(8, 6))
        plt.hexbin(projection_df["PC1"], projection_df["PC2"], gridsize=60, cmap="viridis", mincnt=1)
        plt.colorbar(label="Density")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title("Broad Monitoring PCA PC1 vs PC2")
        plt.tight_layout()
        plt.savefig(projection_path, dpi=150)
        plt.close()
        created_figures.append(relative_project_path(projection_path))

    return created_figures


def classify_operational_states(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.Series, dict[str, float]]:
    required = {"gen_act_pwr", "turb_speed", "gen_freq"}
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            "No es posible calcular operational_state_rule_based; faltan variables: "
            f"{missing}"
        )

    power = df["gen_act_pwr"]
    speed = df["turb_speed"]
    freq = df["gen_freq"]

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
    transient_power_delta_quantile = float(
        config["operational_state"]["transient_power_delta_quantile"]
    )
    transient_delta = float(power_delta.quantile(transient_power_delta_quantile))

    states: list[str] = []
    for idx in df.index:
        p = power.loc[idx]
        s = speed.loc[idx]
        f = freq.loc[idx]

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

    thresholds = {
        "stopped_power_mw": stopped_power_mw,
        "stopped_speed_rpm": stopped_speed_rpm,
        "running_speed_rpm": running_speed_rpm,
        "running_freq_hz": running_freq_hz,
        "transient_power_delta_quantile": transient_power_delta_quantile,
        "transient_power_delta_threshold": transient_delta,
        "running_low_load_upper_p33_mw": float(p33),
        "running_medium_load_upper_p66_mw": float(p66),
    }
    return pd.Series(states, index=df.index), thresholds


def derive_load_level(states: pd.Series) -> pd.Series:
    mapping = {
        "stopped": "stopped",
        "running_low_load": "low",
        "running_medium_load": "medium",
        "running_high_load": "high",
        "startup_shutdown_or_transient": "transient",
        "unknown": "unknown",
    }
    return states.map(mapping).fillna("unknown")


def summarize_categorical_column(series: pd.Series, column_name: str) -> pd.DataFrame:
    counts = series.value_counts(dropna=False).rename_axis(column_name).reset_index(name="records")
    total = int(counts["records"].sum())
    counts["percentage"] = counts["records"].div(total).mul(100).round(6)
    return counts


def create_digital_twin_dataset(
    semantic_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    digital_cfg = config["digital_twin"]
    timestamp_utc = config["columns"]["timestamp_utc"]
    timestamp_local = config["columns"]["timestamp_local"]

    keep_variables = list(digital_cfg["keep_variables"])
    validate_required_features(semantic_df, keep_variables, "digital_twin")

    selected_columns: list[str] = []
    if digital_cfg.get("include_timestamp_local", False) and timestamp_local in semantic_df.columns:
        selected_columns.append(timestamp_local)
    if digital_cfg.get("include_timestamp_utc", True):
        selected_columns.append(timestamp_utc)
    selected_columns.extend(keep_variables)

    digital_twin_df = semantic_df[selected_columns].copy()

    for group_name, group_cfg in digital_cfg["aggregate_groups"].items():
        input_columns = list(group_cfg["inputs"])
        validate_required_features(semantic_df, input_columns, f"aggregate_group:{group_name}")
        group_frame = semantic_df[input_columns]
        digital_twin_df[f"{group_name}_mean"] = group_frame.mean(axis=1)
        digital_twin_df[f"{group_name}_max"] = group_frame.max(axis=1)
        digital_twin_df[f"{group_name}_std"] = group_frame.std(axis=1, ddof=0)

    thresholds_df = pd.DataFrame()
    if digital_cfg.get("include_operational_state_rule_based", True):
        state_series, thresholds = classify_operational_states(semantic_df, config)
        digital_twin_df["operational_state_rule_based"] = state_series
        thresholds_df = pd.DataFrame([thresholds])

        if digital_cfg.get("include_load_level_rule_based", True):
            digital_twin_df["load_level_rule_based"] = derive_load_level(state_series)
    elif digital_cfg.get("include_load_level_rule_based", True):
        digital_twin_df["load_level_rule_based"] = "unknown"

    return digital_twin_df, thresholds_df, summarize_categorical_column(
        digital_twin_df.get("operational_state_rule_based", pd.Series(dtype="object")),
        "operational_state_rule_based",
    )


def count_features(dataset: pd.DataFrame, timestamp_columns: set[str]) -> int:
    return len([column for column in dataset.columns if column not in timestamp_columns])


def main() -> None:
    config = load_config(CONFIG_PATH)
    logger = setup_logging(config)
    paths = setup_paths(config)
    ensure_directories(paths)

    execution_timestamp = pd.Timestamp.now(tz=config["project"]["timezone"])
    timestamp_execution = execution_timestamp.isoformat()
    execution_id = (
        f"MODEL_{execution_timestamp.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )

    logger.info("Inicio de generacion de final model datasets.")
    logger.info("Execution ID: %s", execution_id)

    if not paths.processed_v1_path.exists():
        raise FileNotFoundError(
            f"No existe el dataset processed_v1 requerido: {paths.processed_v1_path}"
        )
    if not paths.sensor_dictionary_path.exists():
        raise FileNotFoundError(
            f"No existe el diccionario de sensores requerido: {paths.sensor_dictionary_path}"
        )

    processed_df, sensor_dictionary = read_inputs(paths)
    if processed_df.empty and config["validation"].get("require_non_empty_input", True):
        raise ValueError("processed_v1 esta vacio; no se pueden generar datasets finales.")

    validate_sensor_dictionary(sensor_dictionary, config)
    mapping_df, unmapped_columns = map_dataset_columns_to_dictionary(
        processed_df, sensor_dictionary, config, logger
    )
    semantic_df, semantic_mapping = build_semantic_dataset(processed_df, mapping_df, config)

    logger.info(
        "processed_v1 cargado: %s filas, %s columnas, %s sensores semanticos mapeados.",
        len(processed_df),
        len(processed_df.columns),
        len(semantic_mapping),
    )

    timestamp_utc = config["columns"]["timestamp_utc"]
    timestamp_local = config["columns"]["timestamp_local"]
    timestamp_columns = {timestamp_utc, timestamp_local}
    excluded_variables = [
        normalize_variable_name(value)
        for value in config["excluded_variables"]["variable_names"]
    ]

    creation_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []

    def log_detail(
        dataset_name: str,
        operation: str,
        input_columns: list[str],
        output_columns: list[str],
        details: str,
        status: str = "OK",
        n_rows: int | None = None,
    ) -> None:
        detail_rows.append(
            {
                "execution_id": execution_id,
                "timestamp_execution": timestamp_execution,
                "dataset_name": dataset_name,
                "operation": operation,
                "input_columns": " | ".join(input_columns),
                "output_columns": " | ".join(output_columns),
                "n_rows": int(n_rows if n_rows is not None else len(processed_df)),
                "details": details,
                "status": status,
            }
        )

    def log_creation(
        dataset_name: str,
        output_path: Path,
        source_path: Path,
        dataset_df: pd.DataFrame,
        compression_set: set[str],
        notes: str,
        status: str = "OK",
    ) -> None:
        creation_rows.append(
            {
                "execution_id": execution_id,
                "timestamp_execution": timestamp_execution,
                "dataset_name": dataset_name,
                "output_path": relative_project_path(output_path),
                "source_path": relative_project_path(source_path),
                "n_rows": len(dataset_df),
                "n_columns": len(dataset_df.columns),
                "n_features": count_features(dataset_df, timestamp_columns),
                "parquet_compression": " | ".join(sorted(compression_set)),
                "status": status,
                "notes": notes,
            }
        )

    # operational_core_raw
    operational_core_features = list(config["operational_core"]["features"])
    validate_required_features(semantic_df, operational_core_features, "operational_core")
    operational_core_raw = semantic_df[[timestamp_utc, *operational_core_features]].copy()
    operational_core_raw_path = PROJECT_ROOT / config["operational_core"]["output_raw"]
    raw_readback, raw_compression = replace_output_with_validation(
        operational_core_raw,
        operational_core_raw_path,
        excluded_variables,
        config,
    )
    log_detail(
        "operational_core_raw",
        "create_operational_core_raw",
        [timestamp_utc, *operational_core_features],
        list(operational_core_raw.columns),
        "Vista operativa principal en escala original y nombres semanticos.",
    )
    log_detail(
        "operational_core_raw",
        "validate_output_parquet",
        list(operational_core_raw.columns),
        list(raw_readback.columns),
        "Lectura posterior validada y compresion Snappy comprobada.",
    )
    log_creation(
        "operational_core_raw",
        operational_core_raw_path,
        paths.processed_v1_path,
        raw_readback,
        raw_compression,
        "Variables operativas principales sin escalar.",
    )

    # operational_core_scaled_zscore
    (
        operational_core_scaled,
        operational_core_scaler_metadata,
        operational_core_scaler_params,
        operational_core_scaler,
    ) = create_scaled_dataset(
        dataset_name="operational_core_scaled_zscore",
        source_df=operational_core_raw,
        feature_columns=operational_core_features,
        timestamp_column=timestamp_utc,
        scaler_name=config["scaling"]["scaler_name"],
        timestamp_execution=timestamp_execution,
    )
    write_csv(
        operational_core_scaler_metadata,
        paths.results_dir / config["files"]["operational_core_scaler_metadata"],
    )
    write_csv(
        operational_core_scaler_params,
        paths.results_dir / config["files"]["operational_core_scaler_params"],
    )
    operational_core_scaler_artifact_path = (
        paths.model_artifacts_dir / config["files"]["operational_core_scaler_artifact"]
    )
    write_pickle_artifact(operational_core_scaler, operational_core_scaler_artifact_path)
    operational_core_scaled_path = PROJECT_ROOT / config["operational_core"]["output_scaled"]
    scaled_readback, scaled_compression = replace_output_with_validation(
        operational_core_scaled,
        operational_core_scaled_path,
        excluded_variables,
        config,
    )
    log_detail(
        "operational_core_scaled_zscore",
        "scale_operational_core_zscore",
        [timestamp_utc, *operational_core_features],
        list(operational_core_scaled.columns),
        "Escalado con StandardScaler sin afectar timestamp_utc.",
    )
    log_detail(
        "operational_core_scaled_zscore",
        "serialize_scaler_artifact",
        operational_core_features,
        [relative_project_path(operational_core_scaler_artifact_path)],
        "Scaler entrenado guardado para reproducibilidad de transformaciones futuras.",
    )
    log_detail(
        "operational_core_scaled_zscore",
        "validate_output_parquet",
        list(operational_core_scaled.columns),
        list(scaled_readback.columns),
        "Lectura posterior validada y compresion Snappy comprobada.",
    )
    log_creation(
        "operational_core_scaled_zscore",
        operational_core_scaled_path,
        operational_core_raw_path,
        scaled_readback,
        scaled_compression,
        "Vista operativa principal escalada con StandardScaler.",
    )

    # broad_monitoring_scaled_zscore
    broad_exclude = {
        normalize_variable_name(value) for value in config["broad_monitoring"]["exclude_columns"]
    }
    broad_features = [
        column
        for column in semantic_df.columns
        if column not in {timestamp_utc, timestamp_local}
        and normalize_variable_name(column) not in broad_exclude
        and pd.api.types.is_numeric_dtype(semantic_df[column])
    ]
    validate_required_features(semantic_df, broad_features, "broad_monitoring")
    broad_monitoring_source = semantic_df[[timestamp_utc, *broad_features]].copy()
    (
        broad_monitoring_scaled,
        broad_scaler_metadata,
        broad_scaler_params,
        broad_scaler,
    ) = create_scaled_dataset(
        dataset_name="broad_monitoring_scaled_zscore",
        source_df=broad_monitoring_source,
        feature_columns=broad_features,
        timestamp_column=timestamp_utc,
        scaler_name=config["scaling"]["scaler_name"],
        timestamp_execution=timestamp_execution,
    )
    write_csv(
        broad_scaler_metadata,
        paths.results_dir / config["files"]["broad_monitoring_scaler_metadata"],
    )
    write_csv(
        broad_scaler_params,
        paths.results_dir / config["files"]["broad_monitoring_scaler_params"],
    )
    broad_scaler_artifact_path = (
        paths.model_artifacts_dir / config["files"]["broad_monitoring_scaler_artifact"]
    )
    write_pickle_artifact(broad_scaler, broad_scaler_artifact_path)
    broad_monitoring_scaled_path = PROJECT_ROOT / config["broad_monitoring"]["output_scaled"]
    broad_scaled_readback, broad_scaled_compression = replace_output_with_validation(
        broad_monitoring_scaled,
        broad_monitoring_scaled_path,
        excluded_variables,
        config,
    )
    log_detail(
        "broad_monitoring_scaled_zscore",
        "create_broad_monitoring_scaled_zscore",
        [timestamp_utc, *broad_features],
        list(broad_monitoring_scaled.columns),
        "Escalado amplio sobre todos los sensores fisicos disponibles en processed_v1.",
    )
    log_detail(
        "broad_monitoring_scaled_zscore",
        "serialize_scaler_artifact",
        broad_features,
        [relative_project_path(broad_scaler_artifact_path)],
        "Scaler entrenado guardado para reproducibilidad de transformaciones futuras.",
    )
    log_detail(
        "broad_monitoring_scaled_zscore",
        "validate_output_parquet",
        list(broad_monitoring_scaled.columns),
        list(broad_scaled_readback.columns),
        "Lectura posterior validada y compresion Snappy comprobada.",
    )
    log_creation(
        "broad_monitoring_scaled_zscore",
        broad_monitoring_scaled_path,
        paths.processed_v1_path,
        broad_scaled_readback,
        broad_scaled_compression,
        "Vista amplia de sensores fisicos escalados para anomalias y PCA.",
    )

    # broad_monitoring_pca95
    (
        broad_monitoring_pca,
        explained_variance_df,
        loadings_df,
        pca_metadata_df,
        broad_pca_model,
    ) = apply_pca_to_dataset(
        input_dataset_name="broad_monitoring_scaled_zscore",
        output_dataset_name="broad_monitoring_pca95",
        scaled_df=broad_monitoring_scaled,
        feature_columns=broad_features,
        timestamp_column=timestamp_utc,
        variance_threshold=float(config["pca"]["variance_threshold"]),
        random_state=int(config["pca"]["random_state"]),
        timestamp_execution=timestamp_execution,
    )
    write_csv(
        explained_variance_df,
        paths.results_dir / config["files"]["broad_monitoring_pca_explained_variance"],
    )
    write_csv(
        loadings_df,
        paths.results_dir / config["files"]["broad_monitoring_pca_loadings"],
    )
    write_csv(
        pca_metadata_df,
        paths.results_dir / config["files"]["broad_monitoring_pca_metadata"],
    )
    broad_pca_artifact_path = (
        paths.model_artifacts_dir / config["files"]["broad_monitoring_pca_artifact"]
    )
    write_pickle_artifact(broad_pca_model, broad_pca_artifact_path)
    created_figures = save_pca_figures(
        explained_variance_df=explained_variance_df,
        pca_df=broad_monitoring_pca,
        figures_dir=paths.figures_dir,
        config=config,
    )
    broad_monitoring_pca_path = PROJECT_ROOT / config["broad_monitoring"]["output_pca95"]
    pca_readback, pca_compression = replace_output_with_validation(
        broad_monitoring_pca,
        broad_monitoring_pca_path,
        excluded_variables,
        config,
    )
    log_detail(
        "broad_monitoring_pca95",
        "apply_pca95_broad_monitoring",
        [timestamp_utc, *broad_features],
        list(broad_monitoring_pca.columns),
        (
            "PCA aplicado sobre broad_monitoring_scaled_zscore con threshold "
            f"{config['pca']['variance_threshold']} y {len(broad_monitoring_pca.columns) - 1} componentes."
        ),
    )
    log_detail(
        "broad_monitoring_pca95",
        "serialize_pca_artifact",
        broad_features,
        [relative_project_path(broad_pca_artifact_path)],
        "Modelo PCA entrenado guardado para trazabilidad de componentes y reutilizacion futura.",
    )
    log_detail(
        "broad_monitoring_pca95",
        "validate_output_parquet",
        list(broad_monitoring_pca.columns),
        list(pca_readback.columns),
        "Lectura posterior validada y compresion Snappy comprobada.",
    )
    log_creation(
        "broad_monitoring_pca95",
        broad_monitoring_pca_path,
        broad_monitoring_scaled_path,
        pca_readback,
        pca_compression,
        f"Dataset PCA con figuras generadas: {' | '.join(created_figures)}",
    )

    # digital_twin
    digital_twin_df, digital_twin_thresholds_df, operational_state_summary_df = (
        create_digital_twin_dataset(semantic_df, config)
    )
    if "load_level_rule_based" in digital_twin_df.columns:
        load_level_summary_df = summarize_categorical_column(
            digital_twin_df["load_level_rule_based"], "load_level_rule_based"
        )
    else:
        load_level_summary_df = pd.DataFrame(
            columns=["load_level_rule_based", "records", "percentage"]
        )

    if not digital_twin_thresholds_df.empty:
        digital_twin_thresholds_df.insert(0, "timestamp_execution", timestamp_execution)
        write_csv(
            digital_twin_thresholds_df,
            paths.results_dir / config["files"]["digital_twin_rule_thresholds"],
        )
    write_csv(
        operational_state_summary_df,
        paths.results_dir / config["files"]["digital_twin_operational_state_summary"],
    )
    write_csv(
        load_level_summary_df,
        paths.results_dir / config["files"]["digital_twin_load_level_summary"],
    )

    digital_twin_path = PROJECT_ROOT / config["digital_twin"]["output"]
    digital_twin_readback, digital_twin_compression = replace_output_with_validation(
        digital_twin_df,
        digital_twin_path,
        excluded_variables,
        config,
    )
    aggregate_output_columns: list[str] = []
    for group_name in config["digital_twin"]["aggregate_groups"]:
        aggregate_output_columns.extend(
            [f"{group_name}_mean", f"{group_name}_max", f"{group_name}_std"]
        )

    log_detail(
        "digital_twin",
        "create_digital_twin_aggregates",
        list(config["digital_twin"]["keep_variables"]),
        aggregate_output_columns,
        "Agregados por familias de sensores para una vista compacta e interpretable.",
    )
    if "operational_state_rule_based" in digital_twin_df.columns:
        log_detail(
            "digital_twin",
            "create_operational_state_rule_based",
            ["gen_act_pwr", "turb_speed", "gen_freq"],
            ["operational_state_rule_based", "load_level_rule_based"],
            "Clasificacion rule-based reutilizando la logica de estados del EDA, con umbrales autonomos en configMODEL_DATASETS.yaml.",
        )
    log_detail(
        "digital_twin",
        "create_digital_twin",
        list(digital_twin_df.columns),
        list(digital_twin_df.columns),
        "Dataset interpretable con unidades fisicas reales, variables principales y agregados.",
    )
    log_detail(
        "digital_twin",
        "validate_output_parquet",
        list(digital_twin_df.columns),
        list(digital_twin_readback.columns),
        "Lectura posterior validada y compresion Snappy comprobada.",
    )
    log_creation(
        "digital_twin",
        digital_twin_path,
        paths.processed_v1_path,
        digital_twin_readback,
        digital_twin_compression,
        "Vista compacta para futura app o gemelo digital conceptual.",
    )

    inventory_df = pd.DataFrame(creation_rows)
    write_csv(inventory_df, paths.results_dir / config["files"]["final_models_inventory"])

    if config["logging"].get("save_creation_log", True):
        append_csv_rows(creation_rows, paths.creation_log)
    if config["logging"].get("save_detail_log", True):
        append_csv_rows(detail_rows, paths.detail_log)

    logger.info("Generacion de final model datasets completada correctamente.")
    logger.info("Operational core features: %s", len(operational_core_features))
    logger.info("Broad monitoring features: %s", len(broad_features))
    logger.info(
        "Broad monitoring PCA components seleccionadas: %s",
        len(broad_monitoring_pca.columns) - 1,
    )
    logger.info("Digital twin columnas finales: %s", len(digital_twin_df.columns))

    print("Final model datasets generated successfully:")
    print(relative_project_path(operational_core_raw_path))
    print(relative_project_path(operational_core_scaled_path))
    print(relative_project_path(broad_monitoring_scaled_path))
    print(relative_project_path(broad_monitoring_pca_path))
    print(relative_project_path(digital_twin_path))
    print()
    print("Creation log:")
    print(relative_project_path(paths.creation_log))
    print()
    print("Detail log:")
    print(relative_project_path(paths.detail_log))
    print()
    print("Reusable transformation artifacts:")
    print(relative_project_path(paths.model_artifacts_dir))


if __name__ == "__main__":
    main()
