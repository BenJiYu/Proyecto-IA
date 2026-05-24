from __future__ import annotations

import json
import logging
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml


matplotlib.use("Agg")
from matplotlib import pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "configOP_LABELS.yaml"
CSV_ENCODING = "utf-8-sig"


@dataclass(frozen=True)
class LabelingPaths:
    input_path: Path
    output_path: Path
    analysis_root: Path
    data_dir: Path
    metrics_dir: Path
    figures_dir: Path
    logs_dir: Path
    reports_dir: Path


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"No existe la configuracion de etiquetado: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def setup_paths(config: dict[str, Any]) -> LabelingPaths:
    return LabelingPaths(
        input_path=PROJECT_ROOT / config["input"]["operational_core_raw_path"],
        output_path=PROJECT_ROOT / config["output"]["labeled_dataset_path"],
        analysis_root=PROJECT_ROOT / config["analysis"]["root"],
        data_dir=PROJECT_ROOT / config["analysis"]["data_dir"],
        metrics_dir=PROJECT_ROOT / config["analysis"]["metrics_dir"],
        figures_dir=PROJECT_ROOT / config["analysis"]["figures_dir"],
        logs_dir=PROJECT_ROOT / config["analysis"]["logs_dir"],
        reports_dir=PROJECT_ROOT / config["analysis"]["reports_dir"],
    )


def ensure_directories(paths: LabelingPaths) -> None:
    for directory in (
        paths.output_path.parent,
        paths.analysis_root,
        paths.data_dir,
        paths.metrics_dir,
        paths.figures_dir,
        paths.logs_dir,
        paths.reports_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(config: dict[str, Any]) -> logging.Logger:
    logger = logging.getLogger("operational_labeling")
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


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding=CSV_ENCODING)


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)


def load_dataset(paths: LabelingPaths, config: dict[str, Any]) -> pd.DataFrame:
    if not paths.input_path.exists():
        raise FileNotFoundError(f"No existe el dataset operational_core_raw: {paths.input_path}")
    df = pd.read_parquet(paths.input_path)
    if df.empty and config["validation"].get("require_non_empty_input", True):
        raise ValueError("El dataset operational_core_raw esta vacio.")
    return df


def validate_required_columns(df: pd.DataFrame, config: dict[str, Any]) -> None:
    required_columns = list(config["columns"]["required"])
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas obligatorias para etiquetado operacional: {missing}")


def prepare_dataset(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    timestamp_column = config["columns"]["timestamp_utc"]
    prepared_df = df.copy()
    prepared_df[timestamp_column] = pd.to_datetime(prepared_df[timestamp_column], utc=True, errors="coerce")
    if prepared_df[timestamp_column].isna().any():
        raise ValueError(f"Existen valores no validos en {timestamp_column}.")
    prepared_df = prepared_df.sort_values(timestamp_column, kind="mergesort").reset_index(drop=True)
    return prepared_df


def compute_descriptive_stats(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    features = list(config["columns"]["labeling_features"])
    percentiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    stats = df[features].describe(percentiles=percentiles).T.reset_index()
    stats = stats.rename(columns={"index": "feature"})
    return stats


def quantile_or_fallback(series: pd.Series, quantile: float, fallback: float) -> float:
    clean_series = pd.to_numeric(series, errors="coerce").dropna()
    if clean_series.empty:
        return float(fallback)
    return float(clean_series.quantile(quantile))


def define_operational_thresholds(df: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    cfg = config["labeling"]
    power = df["gen_act_pwr"]
    speed = df["turb_speed"]
    freq = df["gen_freq"]
    air = df["air_q"]
    fuel = df["diesel_inj_q"]

    stopped_power = float(cfg["stopped_power_threshold_mw"])
    stopped_speed = float(cfg["stopped_speed_threshold_rpm"])
    stopped_freq = float(cfg["stopped_freq_threshold_hz"])
    running_speed = float(cfg["running_speed_threshold_rpm"])
    running_freq_min = float(cfg["running_freq_min_hz"])
    running_freq_max = float(cfg["running_freq_max_hz"])

    preliminary_stopped = (power <= stopped_power) & (speed <= stopped_speed)
    preliminary_running = (
        (power > stopped_power)
        & (speed >= running_speed)
        & freq.between(running_freq_min, running_freq_max)
    )

    stopped_air = quantile_or_fallback(
        air[preliminary_stopped],
        float(cfg["stopped_air_quantile_from_preliminary_stopped"]),
        quantile_or_fallback(air, 0.10, 0.0),
    )
    stopped_fuel = max(
        quantile_or_fallback(
            fuel[preliminary_stopped],
            float(cfg["stopped_fuel_quantile_from_preliminary_stopped"]),
            0.0,
        ),
        float(cfg["stopped_fuel_min_threshold"]),
    )
    running_air = quantile_or_fallback(
        air[preliminary_running],
        float(cfg["running_air_quantile_from_preliminary_running"]),
        quantile_or_fallback(air, 0.25, 0.0),
    )
    running_fuel = quantile_or_fallback(
        fuel[preliminary_running],
        float(cfg["running_fuel_quantile_from_preliminary_running"]),
        quantile_or_fallback(fuel, 0.25, 0.0),
    )

    power_delta = power.diff().abs().fillna(0)
    transient_delta = quantile_or_fallback(
        power_delta,
        float(cfg["transient_power_delta_quantile"]),
        0.0,
    )

    return {
        "methodology": (
            "Rule-based academic labeling from operational_core_raw. Stopped thresholds use "
            "engineering guardrails and observed low-speed/low-power distributions. Running thresholds "
            "use speed/frequency regime plus low-tail air/fuel compatibility. Load levels are calculated "
            "from gen_act_pwr quantiles inside stable running records."
        ),
        "temporal_resolution": cfg["temporal_resolution"],
        "stopped_min_indicators": int(cfg["stopped_min_indicators"]),
        "stopped_power_threshold_mw": stopped_power,
        "stopped_speed_threshold_rpm": stopped_speed,
        "stopped_freq_threshold_hz": stopped_freq,
        "stopped_air_threshold": stopped_air,
        "stopped_fuel_threshold": stopped_fuel,
        "running_speed_threshold_rpm": running_speed,
        "running_freq_min_hz": running_freq_min,
        "running_freq_max_hz": running_freq_max,
        "running_air_threshold": running_air,
        "running_fuel_threshold": running_fuel,
        "transient_power_delta_quantile": float(cfg["transient_power_delta_quantile"]),
        "transient_power_delta_threshold": transient_delta,
        "running_low_load_quantile": float(cfg["running_low_load_quantile"]),
        "running_medium_load_quantile": float(cfg["running_medium_load_quantile"]),
        "preliminary_stopped_records": int(preliminary_stopped.sum()),
        "preliminary_running_records": int(preliminary_running.sum()),
    }


def assign_operational_state(
    df: pd.DataFrame,
    thresholds: dict[str, Any],
    config: dict[str, Any],
) -> tuple[pd.Series, dict[str, Any]]:
    features = list(config["columns"]["labeling_features"])
    critical_nulls = df[features].isna().any(axis=1)
    power_delta = df["gen_act_pwr"].diff().abs().fillna(0)

    stopped_indicators = pd.DataFrame(
        {
            "power": df["gen_act_pwr"] <= thresholds["stopped_power_threshold_mw"],
            "speed": df["turb_speed"] <= thresholds["stopped_speed_threshold_rpm"],
            "freq": df["gen_freq"] <= thresholds["stopped_freq_threshold_hz"],
            "air": df["air_q"] <= thresholds["stopped_air_threshold"],
            "fuel": df["diesel_inj_q"] <= thresholds["stopped_fuel_threshold"],
        }
    )
    stopped = (
        stopped_indicators["power"]
        & (stopped_indicators.sum(axis=1) >= int(thresholds["stopped_min_indicators"]))
    ) & ~critical_nulls

    running_candidate = (
        ~stopped
        & ~critical_nulls
        & (df["gen_act_pwr"] > thresholds["stopped_power_threshold_mw"])
        & (df["turb_speed"] >= thresholds["running_speed_threshold_rpm"])
        & df["gen_freq"].between(thresholds["running_freq_min_hz"], thresholds["running_freq_max_hz"])
        & (df["air_q"] >= thresholds["running_air_threshold"])
        & (df["diesel_inj_q"] >= thresholds["running_fuel_threshold"])
    )
    transient = (
        ~stopped
        & ~critical_nulls
        & (
            ~running_candidate
            | (power_delta >= thresholds["transient_power_delta_threshold"])
        )
    )
    stable_running = running_candidate & ~transient

    low_quantile = float(thresholds["running_low_load_quantile"])
    medium_quantile = float(thresholds["running_medium_load_quantile"])
    if stable_running.any():
        low_upper = float(df.loc[stable_running, "gen_act_pwr"].quantile(low_quantile))
        medium_upper = float(df.loc[stable_running, "gen_act_pwr"].quantile(medium_quantile))
    else:
        low_upper = float("nan")
        medium_upper = float("nan")

    states = pd.Series("unknown", index=df.index, dtype="object")
    states.loc[stopped] = "stopped"
    states.loc[transient] = "transient"

    low_running = stable_running & (df["gen_act_pwr"] <= low_upper)
    medium_running = stable_running & (df["gen_act_pwr"] > low_upper) & (df["gen_act_pwr"] <= medium_upper)
    high_running = stable_running & (df["gen_act_pwr"] > medium_upper)

    states.loc[low_running] = "running_low_load"
    states.loc[medium_running] = "running_medium_load"
    states.loc[high_running] = "running_high_load"

    updated_thresholds = dict(thresholds)
    updated_thresholds.update(
        {
            "running_low_load_upper_mw": low_upper,
            "running_medium_load_upper_mw": medium_upper,
            "stable_running_records_before_load_split": int(stable_running.sum()),
            "critical_null_records": int(critical_nulls.sum()),
        }
    )
    return states, updated_thresholds


def assign_load_level(states: pd.Series) -> pd.Series:
    mapping = {
        "running_low_load": "low",
        "running_medium_load": "medium",
        "running_high_load": "high",
        "stopped": "none",
        "transient": "none",
        "unknown": "unknown",
    }
    return states.map(mapping).fillna("unknown")


def summarize_distribution(series: pd.Series, column_name: str) -> pd.DataFrame:
    counts = series.value_counts(dropna=False).rename_axis(column_name).reset_index(name="records")
    total = int(counts["records"].sum())
    counts["percentage"] = counts["records"].div(total).mul(100).round(6)
    return counts


def build_feature_summary(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    state_column = config["columns"]["operational_state"]
    features = list(config["columns"]["labeling_features"])
    rows: list[dict[str, Any]] = []
    for state, state_df in df.groupby(state_column, dropna=False):
        for feature in features:
            series = pd.to_numeric(state_df[feature], errors="coerce")
            rows.append(
                {
                    "operational_state_rule_based": state,
                    "feature": feature,
                    "records": len(series),
                    "non_null_records": int(series.notna().sum()),
                    "min": series.min(),
                    "mean": series.mean(),
                    "median": series.median(),
                    "std": series.std(),
                    "max": series.max(),
                    "p01": series.quantile(0.01),
                    "p05": series.quantile(0.05),
                    "p25": series.quantile(0.25),
                    "p75": series.quantile(0.75),
                    "p95": series.quantile(0.95),
                    "p99": series.quantile(0.99),
                }
            )
    return pd.DataFrame(rows)


def get_parquet_compression_set(path: Path) -> set[str]:
    parquet_file = pq.ParquetFile(path)
    compressions: set[str] = set()
    for row_group_index in range(parquet_file.metadata.num_row_groups):
        row_group = parquet_file.metadata.row_group(row_group_index)
        for column_index in range(row_group.num_columns):
            compressions.add(str(row_group.column(column_index).compression).upper())
    return compressions


def validate_labels(
    labeled_df: pd.DataFrame,
    source_rows: int,
    thresholds: dict[str, Any],
    config: dict[str, Any],
    output_path: Path,
) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    timestamp_column = config["columns"]["timestamp_utc"]
    state_column = config["columns"]["operational_state"]
    unknown_pct = float(labeled_df[state_column].eq("unknown").mean() * 100)
    unknown_warning_percentage = float(config["labeling"]["unknown_warning_percentage"])
    if unknown_pct > unknown_warning_percentage:
        warnings.append(
            f"UNKNOWN_PERCENTAGE_ABOVE_THRESHOLD:{unknown_pct:.6f}>{unknown_warning_percentage:.6f}"
        )

    validation = {
        "rows_preserved": len(labeled_df) == source_rows,
        "timestamp_utc_exists": timestamp_column in labeled_df.columns,
        "timestamp_sorted": bool(labeled_df[timestamp_column].is_monotonic_increasing),
        "duplicated_timestamp_utc": int(labeled_df[timestamp_column].duplicated().sum()),
        "null_operational_state": int(labeled_df[state_column].isna().sum()),
        "unknown_records": int(labeled_df[state_column].eq("unknown").sum()),
        "unknown_percentage": round(unknown_pct, 6),
        "stopped_with_power_above_threshold": int(
            (
                labeled_df[state_column].eq("stopped")
                & (labeled_df["gen_act_pwr"] > thresholds["stopped_power_threshold_mw"])
            ).sum()
        ),
        "running_with_non_positive_power": int(
            (
                labeled_df[state_column].isin(
                    ["running_low_load", "running_medium_load", "running_high_load"]
                )
                & (labeled_df["gen_act_pwr"] <= thresholds["stopped_power_threshold_mw"])
            ).sum()
        ),
        "output_exists": output_path.exists(),
        "output_size_bytes": output_path.stat().st_size if output_path.exists() else 0,
    }
    if output_path.exists() and config["validation"].get("check_parquet_compression_metadata", True):
        validation["parquet_compression_detected"] = " | ".join(sorted(get_parquet_compression_set(output_path)))
    else:
        validation["parquet_compression_detected"] = ""

    for key in [
        "rows_preserved",
        "timestamp_utc_exists",
        "timestamp_sorted",
        "output_exists",
    ]:
        if not validation[key]:
            warnings.append(f"VALIDATION_FAILED:{key}")
    if validation["null_operational_state"] > 0:
        warnings.append("VALIDATION_FAILED:null_operational_state")
    if validation["duplicated_timestamp_utc"] > 0:
        warnings.append("VALIDATION_WARNING:duplicated_timestamp_utc")
    if validation["stopped_with_power_above_threshold"] > 0:
        warnings.append("VALIDATION_WARNING:stopped_with_power_above_threshold")
    if validation["running_with_non_positive_power"] > 0:
        warnings.append("VALIDATION_WARNING:running_with_non_positive_power")

    validation_df = pd.DataFrame(
        [{"metric": key, "value": value} for key, value in validation.items()]
    )
    return validation_df, warnings


def save_figures(labeled_df: pd.DataFrame, paths: LabelingPaths, config: dict[str, Any]) -> list[str]:
    state_column = config["columns"]["operational_state"]
    created: list[str] = []

    distribution = summarize_distribution(labeled_df[state_column], state_column)
    plt.figure(figsize=(9, 5))
    plt.bar(distribution[state_column], distribution["percentage"], color="#2f6f73")
    plt.ylabel("Percentage")
    plt.xlabel("Operational state")
    plt.title("Operational State Distribution")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    distribution_path = paths.figures_dir / config["figures"]["operational_state_distribution"]
    plt.savefig(distribution_path, dpi=150)
    plt.close()
    created.append(relative_project_path(distribution_path))

    state_order = [
        "stopped",
        "transient",
        "running_low_load",
        "running_medium_load",
        "running_high_load",
        "unknown",
    ]
    for feature, file_name in config["figures"]["variables_by_state"].items():
        data = [
            labeled_df.loc[labeled_df[state_column].eq(state), feature].dropna().to_numpy()
            for state in state_order
            if labeled_df[state_column].eq(state).any()
        ]
        labels = [state for state in state_order if labeled_df[state_column].eq(state).any()]
        plt.figure(figsize=(10, 5))
        plt.boxplot(data, tick_labels=labels, showfliers=False)
        plt.ylabel(feature)
        plt.xlabel("Operational state")
        plt.title(f"{feature} by Operational State")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        figure_path = paths.figures_dir / file_name
        plt.savefig(figure_path, dpi=150)
        plt.close()
        created.append(relative_project_path(figure_path))

    return created


def environment_info(paths: LabelingPaths) -> dict[str, Any]:
    return {
        "timestamp_execution": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "project_root": str(PROJECT_ROOT),
        "input_path": relative_project_path(paths.input_path),
        "output_path": relative_project_path(paths.output_path),
    }


def build_rules_report(thresholds: dict[str, Any]) -> str:
    lines = [
        "REGLAS DE ETIQUETADO OPERACIONAL RULE-BASED",
        "",
        "Las etiquetas generadas son academicas/metodologicas. No proceden del sistema de control real.",
        "",
        "Estados definidos:",
        "- stopped",
        "- transient",
        "- running_low_load",
        "- running_medium_load",
        "- running_high_load",
        "- unknown",
        "",
        "Regla stopped:",
        (
            "Un registro se etiqueta como stopped cuando al menos "
            f"{thresholds['stopped_min_indicators']} indicadores de parada son verdaderos "
            "entre potencia baja, velocidad baja, frecuencia baja, aire bajo y combustible bajo."
        ),
        "",
        "Regla transient:",
        (
            "Un registro no parado se etiqueta como transient cuando no cumple las condiciones de "
            "funcionamiento estable o cuando el cambio absoluto de potencia supera el umbral "
            f"{thresholds['transient_power_delta_threshold']:.6f} MW."
        ),
        "",
        "Reglas running:",
        (
            "Un registro running debe superar los umbrales de potencia, velocidad, frecuencia, aire y "
            "combustible. Dentro de los running estables, la carga se divide por cuantiles de gen_act_pwr."
        ),
        f"- running_low_load: gen_act_pwr <= {thresholds['running_low_load_upper_mw']:.6f} MW",
        (
            "- running_medium_load: "
            f"{thresholds['running_low_load_upper_mw']:.6f} MW < gen_act_pwr <= "
            f"{thresholds['running_medium_load_upper_mw']:.6f} MW"
        ),
        f"- running_high_load: gen_act_pwr > {thresholds['running_medium_load_upper_mw']:.6f} MW",
        "",
        "Umbrales principales:",
        f"- stopped_power_threshold_mw: {thresholds['stopped_power_threshold_mw']}",
        f"- stopped_speed_threshold_rpm: {thresholds['stopped_speed_threshold_rpm']}",
        f"- stopped_freq_threshold_hz: {thresholds['stopped_freq_threshold_hz']}",
        f"- stopped_air_threshold: {thresholds['stopped_air_threshold']}",
        f"- stopped_fuel_threshold: {thresholds['stopped_fuel_threshold']}",
        f"- running_speed_threshold_rpm: {thresholds['running_speed_threshold_rpm']}",
        f"- running_freq_min_hz: {thresholds['running_freq_min_hz']}",
        f"- running_freq_max_hz: {thresholds['running_freq_max_hz']}",
        f"- running_air_threshold: {thresholds['running_air_threshold']}",
        f"- running_fuel_threshold: {thresholds['running_fuel_threshold']}",
    ]
    return "\n".join(lines) + "\n"


def build_summary_report(
    labeled_df: pd.DataFrame,
    thresholds: dict[str, Any],
    state_distribution: pd.DataFrame,
    load_distribution: pd.DataFrame,
    validation_df: pd.DataFrame,
    warnings: list[str],
    created_figures: list[str],
    paths: LabelingPaths,
) -> str:
    lines = [
        "RESUMEN DE GENERACION DEL DATASET OPERACIONAL ETIQUETADO",
        "",
        "Objetivo:",
        (
            "Generar un dataset derivado de operational_core_raw con etiquetas academicas "
            "rule-based para preparar la Fase 2 sin entrenar modelos."
        ),
        "",
        f"Dataset de entrada: {relative_project_path(paths.input_path)}",
        f"Dataset de salida: {relative_project_path(paths.output_path)}",
        f"Filas generadas: {len(labeled_df)}",
        f"Columnas generadas: {len(labeled_df.columns)}",
        f"Compresion Parquet: SNAPPY",
        "",
        "Distribucion de operational_state_rule_based:",
    ]
    for row in state_distribution.itertuples(index=False):
        lines.append(f"- {getattr(row, 'operational_state_rule_based')}: {row.records} registros ({row.percentage}%).")

    lines.extend(["", "Distribucion de load_level_rule_based:"])
    for row in load_distribution.itertuples(index=False):
        lines.append(f"- {getattr(row, 'load_level_rule_based')}: {row.records} registros ({row.percentage}%).")

    lines.extend(
        [
            "",
            "Umbrales de carga:",
            f"- running_low_load_upper_mw: {thresholds['running_low_load_upper_mw']:.6f}",
            f"- running_medium_load_upper_mw: {thresholds['running_medium_load_upper_mw']:.6f}",
            "",
            "Validaciones principales:",
        ]
    )
    for row in validation_df.itertuples(index=False):
        lines.append(f"- {row.metric}: {row.value}")

    if warnings:
        lines.append("")
        lines.append("Advertencias:")
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("")
        lines.append("Advertencias: no se han detectado advertencias criticas.")

    lines.extend(["", "Figuras generadas:"])
    lines.extend(f"- {figure}" for figure in created_figures)
    lines.extend(
        [
            "",
            "Nota metodologica:",
            (
                "Las etiquetas no representan una verdad certificada del sistema de control. "
                "Son etiquetas derivadas mediante reglas fisicas simples y documentadas, utiles "
                "para clasificacion supervisada, contraste con clustering y preparacion de Fase 2."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    process_start = time.perf_counter()
    config = load_config(CONFIG_PATH)
    paths = setup_paths(config)
    ensure_directories(paths)
    logger = setup_logging(config)

    execution_timestamp = datetime.now().isoformat(timespec="seconds")
    logger.info("Inicio de generacion de dataset operacional etiquetado.")
    logger.info("Entrada: %s", relative_project_path(paths.input_path))

    env_info = environment_info(paths)
    write_json(env_info, paths.logs_dir / config["files"]["environment_info_json"])

    source_df = load_dataset(paths, config)
    source_rows = len(source_df)
    validate_required_columns(source_df, config)
    prepared_df = prepare_dataset(source_df, config)

    descriptive_stats = compute_descriptive_stats(prepared_df, config)
    write_csv(descriptive_stats, paths.metrics_dir / config["files"]["descriptive_stats"])

    thresholds = define_operational_thresholds(prepared_df, config)
    state_series, thresholds = assign_operational_state(prepared_df, thresholds, config)

    labeled_df = prepared_df.copy()
    state_column = config["columns"]["operational_state"]
    load_column = config["columns"]["load_level"]
    labeled_df[state_column] = state_series
    labeled_df[load_column] = assign_load_level(state_series)

    state_distribution = summarize_distribution(labeled_df[state_column], state_column)
    load_distribution = summarize_distribution(labeled_df[load_column], load_column)
    feature_summary = build_feature_summary(labeled_df, config)

    write_csv(state_distribution, paths.metrics_dir / config["files"]["operational_state_distribution"])
    write_csv(load_distribution, paths.metrics_dir / config["files"]["load_level_distribution"])
    write_csv(feature_summary, paths.metrics_dir / config["files"]["operational_state_feature_summary"])

    labeled_df.to_parquet(
        paths.output_path,
        engine=config["parquet"].get("engine", "pyarrow"),
        compression=config["parquet"].get("compression", "snappy"),
        index=False,
    )

    validation_df, warnings = validate_labels(
        labeled_df=labeled_df,
        source_rows=source_rows,
        thresholds=thresholds,
        config=config,
        output_path=paths.output_path,
    )
    write_csv(validation_df, paths.metrics_dir / config["files"]["validation_summary"])

    thresholds_payload = {
        "timestamp_execution": execution_timestamp,
        "thresholds": thresholds,
    }
    write_json(thresholds_payload, paths.logs_dir / config["files"]["thresholds_json"])

    created_figures = save_figures(labeled_df, paths, config)

    execution_log = {
        "timestamp_execution": execution_timestamp,
        "input_path": relative_project_path(paths.input_path),
        "output_path": relative_project_path(paths.output_path),
        "input_rows": source_rows,
        "output_rows": len(labeled_df),
        "input_columns": len(source_df.columns),
        "output_columns": len(labeled_df.columns),
        "warnings": warnings,
        "processing_time_seconds": round(time.perf_counter() - process_start, 4),
        "status": "OK" if not any(warning.startswith("VALIDATION_FAILED") for warning in warnings) else "REVIEW",
    }
    write_json(execution_log, paths.logs_dir / config["files"]["execution_log_json"])

    rules_report = build_rules_report(thresholds)
    (paths.reports_dir / config["files"]["rules_report"]).write_text(rules_report, encoding="utf-8")

    summary_report = build_summary_report(
        labeled_df=labeled_df,
        thresholds=thresholds,
        state_distribution=state_distribution,
        load_distribution=load_distribution,
        validation_df=validation_df,
        warnings=warnings,
        created_figures=created_figures,
        paths=paths,
    )
    (paths.reports_dir / config["files"]["summary_report"]).write_text(summary_report, encoding="utf-8")

    logger.info("Dataset etiquetado generado: %s", relative_project_path(paths.output_path))
    logger.info("Filas: %s | Columnas: %s", len(labeled_df), len(labeled_df.columns))
    logger.info("Estados generados: %s", " | ".join(state_distribution[state_column].astype(str)))

    print("Operational labeled dataset generated successfully:")
    print(relative_project_path(paths.output_path))
    print()
    print("Operational state distribution:")
    for row in state_distribution.itertuples(index=False):
        print(f"- {getattr(row, state_column)}: {row.records} ({row.percentage}%)")
    print()
    print("Reports:")
    print(relative_project_path(paths.reports_dir / config["files"]["summary_report"]))
    print(relative_project_path(paths.reports_dir / config["files"]["rules_report"]))


if __name__ == "__main__":
    main()
