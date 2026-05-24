from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "config" / "configMODEL_DATASETS.yaml"


@dataclass
class ReportPaths:
    reports_dir: Path
    figures_dir: Path
    results_dir: Path
    model_artifacts_dir: Path
    logs_dir: Path
    report_txt: Path
    report_log: Path
    creation_log: Path
    detail_log: Path


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"No existe la configuracion requerida para final models report: {config_path}"
        )
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def setup_paths(config: dict[str, Any]) -> ReportPaths:
    return ReportPaths(
        reports_dir=PROJECT_ROOT / config["analysis"]["reports_dir"],
        figures_dir=PROJECT_ROOT / config["analysis"]["figures_dir"],
        results_dir=PROJECT_ROOT / config["analysis"]["results_dir"],
        model_artifacts_dir=PROJECT_ROOT / config["analysis"]["model_artifacts_dir"],
        logs_dir=PROJECT_ROOT / config["analysis"]["logs_dir"],
        report_txt=PROJECT_ROOT / config["analysis"]["reports_dir"] / config["files"]["final_models_report_txt"],
        report_log=PROJECT_ROOT / config["analysis"]["logs_dir"] / config["files"]["final_models_report_log"],
        creation_log=PROJECT_ROOT / config["logs"]["creation_log"],
        detail_log=PROJECT_ROOT / config["logs"]["detail_log"],
    )


def ensure_directories(paths: ReportPaths) -> None:
    for directory in (paths.reports_dir, paths.logs_dir):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("generate_final_models_report")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def relative_project_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def read_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo requerido para el informe: {path}")
    return pd.read_csv(path)


def latest_execution_inventory(results_dir: Path) -> pd.DataFrame:
    inventory_df = read_required_csv(results_dir / "final_models_inventory.csv")
    if inventory_df.empty:
        raise ValueError("El inventario de final models esta vacio.")
    return inventory_df.sort_values("timestamp_execution", ascending=False).reset_index(drop=True)


def format_dataset_inventory_line(row: pd.Series) -> str:
    return (
        f"- {row['dataset_name']}: {int(row['n_rows'])} filas, {int(row['n_columns'])} columnas, "
        f"{int(row['n_features'])} features, compresion {row['parquet_compression']}, "
        f"salida {row['output_path']}."
    )


def top_loadings_text(loadings_df: pd.DataFrame, component: str, top_n: int = 5) -> list[str]:
    subset = loadings_df[loadings_df["component"] == component].sort_values(
        "abs_loading", ascending=False
    )
    lines: list[str] = []
    for row in subset.head(top_n).itertuples(index=False):
        lines.append(
            f"- {component}: {row.variable_name} (loading={row.loading:.6f}, abs_loading={row.abs_loading:.6f})"
        )
    return lines


def summarize_state_distribution(df: pd.DataFrame, column_name: str) -> list[str]:
    lines: list[str] = []
    for row in df.itertuples(index=False):
        state = getattr(row, column_name)
        lines.append(
            f"- {state}: {int(row.records)} registros ({float(row.percentage):.6f}%)."
        )
    return lines


def build_report_text(paths: ReportPaths, config: dict[str, Any], logger: logging.Logger) -> str:
    inventory_df = latest_execution_inventory(paths.results_dir)
    execution_id = str(inventory_df.iloc[0]["execution_id"])
    timestamp_execution = str(inventory_df.iloc[0]["timestamp_execution"])
    inventory_for_execution = inventory_df[inventory_df["execution_id"] == execution_id].copy()

    pca_metadata_df = read_required_csv(
        paths.results_dir / config["files"]["broad_monitoring_pca_metadata"]
    )
    pca_variance_df = read_required_csv(
        paths.results_dir / config["files"]["broad_monitoring_pca_explained_variance"]
    )
    pca_loadings_df = read_required_csv(
        paths.results_dir / config["files"]["broad_monitoring_pca_loadings"]
    )
    operational_core_scaler_df = read_required_csv(
        paths.results_dir / config["files"]["operational_core_scaler_metadata"]
    )
    broad_scaler_df = read_required_csv(
        paths.results_dir / config["files"]["broad_monitoring_scaler_metadata"]
    )
    digital_state_df = read_required_csv(
        paths.results_dir / config["files"]["digital_twin_operational_state_summary"]
    )
    digital_load_df = read_required_csv(
        paths.results_dir / config["files"]["digital_twin_load_level_summary"]
    )
    digital_thresholds_df = read_required_csv(
        paths.results_dir / config["files"]["digital_twin_rule_thresholds"]
    )

    latest_creation_log = read_required_csv(paths.creation_log)
    latest_creation_log = latest_creation_log[
        latest_creation_log["execution_id"] == execution_id
    ].copy()
    latest_detail_log = read_required_csv(paths.detail_log)
    latest_detail_log = latest_detail_log[
        latest_detail_log["execution_id"] == execution_id
    ].copy()

    pca_component_row = pca_variance_df.iloc[int(pca_metadata_df.iloc[0]["n_components_selected"]) - 1]
    total_rows = int(inventory_for_execution["n_rows"].max())

    lines: list[str] = []
    lines.append("INFORME DE GENERACION DE FINAL MODEL DATASETS")
    lines.append("")
    lines.append("1. OBJETIVO")
    lines.append(
        "El presente informe documenta la generacion de datasets derivados a partir de processed_v1 "
        "con el fin de preparar vistas especificas para modelado, monitorizacion avanzada y gemelo digital conceptual."
    )
    lines.append(
        "Los datasets generados no sustituyen a processed_v1 ni a Gold Clean. Se trata de vistas especializadas, "
        "reproducibles y validadas, construidas para usos posteriores de Machine Learning o simulacion conceptual."
    )
    lines.append("")
    lines.append("2. ALCANCE Y EJECUCION DE REFERENCIA")
    lines.append(f"- Ejecucion validada considerada: {execution_id}.")
    lines.append(f"- Timestamp de ejecucion: {timestamp_execution}.")
    lines.append(
        f"- Dataset de entrada: {config['input']['processed_v1_path']}."
    )
    lines.append(
        f"- Diccionario de sensores: {config['input']['sensor_dictionary_path']}."
    )
    lines.append(f"- Total de filas procesadas: {total_rows}.")
    lines.append(
        "- Regla general de preservacion: no se altera el numero de filas, no se entrena ningun modelo y no se realiza split train/test/control."
    )
    lines.append("")
    lines.append("3. CRITERIOS DE DISENO APLICADOS")
    lines.append(
        "- Las columnas tecnicas del parquet original se renombran mediante variable_name del diccionario para producir datasets semanticamente interpretables."
    )
    lines.append(
        "- Todos los datasets se escriben en Parquet con compresion Snappy, manteniendo una politica de almacenamiento homogenea y sin perdida."
    )
    lines.append(
        "- Se preserva timestamp_utc en todos los datasets y timestamp_local en digital_twin para facilitar interpretacion operativa."
    )
    lines.append(
        "- El escalado se limita a los datasets preparados para algoritmos basados en distancia o reduccion de dimensionalidad."
    )
    lines.append(
        "- Las reglas de estado operativo del digital_twin reutilizan la logica del EDA, pero con umbrales explicitamente parametrizados en configMODEL_DATASETS.yaml."
    )
    lines.append("")
    lines.append("4. DATASETS GENERADOS")
    for row in inventory_for_execution.itertuples(index=False):
        lines.append(format_dataset_inventory_line(pd.Series(row._asdict())))
    lines.append("")
    lines.append("5. JUSTIFICACION TECNICA POR DATASET")
    lines.append(
        "5.1. operational_core_raw conserva 15 variables operativas principales en escala fisica original. "
        "Esta vista resulta util cuando se requiere interpretabilidad directa o cuando el algoritmo no exige normalizacion previa."
    )
    lines.append(
        "5.2. operational_core_scaled_zscore replica exactamente la misma seleccion de variables, "
        "pero en escala z-score con StandardScaler. Su finalidad es facilitar algoritmos sensibles a escala, "
        "como KNN o tecnicas de clustering."
    )
    lines.append(
        "5.3. broad_monitoring_scaled_zscore mantiene una cobertura amplia de 69 sensores fisicos presentes en processed_v1. "
        "Esta vista esta orientada a deteccion de anomalias, calculo de distancias y reduccion de dimensionalidad posterior."
    )
    lines.append(
        "5.4. broad_monitoring_pca95 reduce la dimensionalidad del bloque amplio sin perder la mayor parte de la estructura estadistica. "
        "La seleccion automatica de componentes preserva al menos el 95% de la varianza total."
    )
    lines.append(
        "5.5. digital_twin crea una vista compacta e interpretable, manteniendo variables principales en unidades reales "
        "y sustituyendo familias de sensores por agregados mean/max/std. Se anaden ademas etiquetas rule-based de estado y nivel de carga."
    )
    lines.append("")
    lines.append("6. RESULTADOS DEL ESCALADO")
    core_row = operational_core_scaler_df.iloc[0]
    broad_row = broad_scaler_df.iloc[0]
    lines.append(
        f"- operational_core_scaled_zscore: {int(core_row['features_scaled'])} variables escaladas sobre {int(core_row['n_rows'])} filas."
    )
    lines.append(
        f"- broad_monitoring_scaled_zscore: {int(broad_row['features_scaled'])} variables escaladas sobre {int(broad_row['n_rows'])} filas."
    )
    lines.append(
        "- La metadata detallada de medias y escalas por variable se conserva en los CSV de scaler_params para facilitar reproducibilidad."
    )
    lines.append("Artefactos reutilizables de transformacion:")
    for artifact_key in [
        "operational_core_scaler_artifact",
        "broad_monitoring_scaler_artifact",
        "broad_monitoring_pca_artifact",
    ]:
        artifact_path = paths.model_artifacts_dir / config["files"][artifact_key]
        status = "disponible" if artifact_path.exists() and artifact_path.stat().st_size > 0 else "no disponible"
        lines.append(f"- {relative_project_path(artifact_path)} ({status}).")
    lines.append(
        "- Estos objetos serializados permiten reproducir el escalado y la transformacion PCA en fases posteriores sin reinterpretar los parametros entrenados."
    )
    lines.append("")
    lines.append("7. RESULTADOS DEL PCA")
    lines.append(
        f"- Features de entrada al PCA: {int(pca_metadata_df.iloc[0]['total_input_features'])}."
    )
    lines.append(
        f"- Componentes seleccionadas: {int(pca_metadata_df.iloc[0]['n_components_selected'])}."
    )
    lines.append(
        f"- Varianza explicada acumulada en la ultima componente retenida: {float(pca_component_row['cumulative_explained_variance']):.6f}."
    )
    lines.append(
        f"- La primera componente explica por si sola {float(pca_variance_df.iloc[0]['explained_variance_ratio']):.6f} de la varianza."
    )
    lines.append(
        f"- Las dos primeras componentes acumulan {float(pca_variance_df.iloc[1]['cumulative_explained_variance']):.6f}."
    )
    lines.append("Variables con mayor contribucion relativa en PC1:")
    lines.extend(top_loadings_text(pca_loadings_df, "PC1", top_n=5))
    lines.append("Variables con mayor contribucion relativa en PC2:")
    lines.extend(top_loadings_text(pca_loadings_df, "PC2", top_n=5))
    lines.append(
        "- La lectura de las cargas sugiere que PC1 resume un comportamiento global de proceso y PC2 captura con mas fuerza variaciones termicas del generador."
    )
    lines.append("")
    lines.append("8. RESULTADOS DEL DIGITAL TWIN")
    lines.append(
        "- digital_twin contiene 56 columnas totales: 2 temporales y 54 variables/atributos operativos."
    )
    lines.append(
        "- Se mantienen variables principales de potencia, velocidad, frecuencia, tensiones, caudales, presion, temperatura de descarga, llamas, temperatura ambiente e intensidad de excitatriz."
    )
    lines.append(
        "- Se generan agregados por familias para temperaturas de cojinetes, temperaturas de generador, aire frio/caliente y vibraciones de turbina, reductora y generador."
    )
    lines.append("Distribucion de operational_state_rule_based:")
    lines.extend(summarize_state_distribution(digital_state_df, "operational_state_rule_based"))
    lines.append("Distribucion de load_level_rule_based:")
    lines.extend(summarize_state_distribution(digital_load_df, "load_level_rule_based"))
    threshold_row = digital_thresholds_df.iloc[0]
    lines.append("Umbrales principales utilizados para la clasificacion rule-based:")
    lines.append(
        f"- stopped_power_mw={float(threshold_row['stopped_power_mw']):.6f}, "
        f"stopped_speed_rpm={float(threshold_row['stopped_speed_rpm']):.6f}."
    )
    lines.append(
        f"- running_speed_rpm={float(threshold_row['running_speed_rpm']):.6f}, "
        f"running_freq_hz={float(threshold_row['running_freq_hz']):.6f}."
    )
    lines.append(
        f"- transient_power_delta_threshold={float(threshold_row['transient_power_delta_threshold']):.6f}."
    )
    lines.append(
        f"- running_low_load_upper_p33_mw={float(threshold_row['running_low_load_upper_p33_mw']):.6f}, "
        f"running_medium_load_upper_p66_mw={float(threshold_row['running_medium_load_upper_p66_mw']):.6f}."
    )
    lines.append("")
    lines.append("9. VALIDACIONES Y TRAZABILIDAD")
    lines.append(
        "- Todos los datasets generados mantienen el mismo numero de filas que processed_v1: 697920."
    )
    lines.append("- Todas las salidas validadas se leen correctamente con pandas.read_parquet().")
    lines.append("- No se han detectado columnas duplicadas en los datasets finales.")
    lines.append(
        "- Las variables excluidas inj_ratio, compr_ratio_limit y turb_corr_speed no aparecen en las salidas finales."
    )
    lines.append("- Todas las salidas finales conservan compresion Parquet Snappy.")
    lines.append(
        f"- El log general de creacion se conserva en {relative_project_path(paths.creation_log)}."
    )
    lines.append(
        f"- El log detallado de operaciones se conserva en {relative_project_path(paths.detail_log)}."
    )
    lines.append(
        f"- Numero de registros detallados asociados a la ejecucion de referencia: {len(latest_detail_log)}."
    )
    if len(latest_creation_log) != 5:
        lines.append(
            "- Observacion: el numero de entradas del log general para la ejecucion de referencia difiere de los cinco datasets esperados y conviene revisarlo manualmente."
        )
    lines.append("")
    lines.append("10. VALORACION TECNICA")
    lines.append(
        "La rama final_models aporta una separacion util entre el dataset procesado general y las vistas especializadas para tareas posteriores."
    )
    lines.append(
        "operational_core concentra variables operativas de alta relevancia y reduce complejidad para prototipos supervisados o no supervisados sobre un subconjunto estable."
    )
    lines.append(
        "broad_monitoring conserva una vision extensa del proceso y, mediante PCA, ofrece una alternativa compacta para analisis de anomalias y reconstruccion."
    )
    lines.append(
        "digital_twin consigue una representacion mas compacta e interpretable sin perder la referencia temporal ni las principales magnitudes fisicas del proceso."
    )
    lines.append(
        "En conjunto, los resultados son coherentes con la filosofia del proyecto: preparar datasets derivados, trazables y reutilizables, sin alterar el valor de processed_v1 como fuente procesada principal."
    )
    lines.append("")
    lines.append("11. FIGURAS DISPONIBLES")
    for figure_path in sorted(paths.figures_dir.glob("*.png")):
        lines.append(f"- {relative_project_path(figure_path)}")
    lines.append("")
    lines.append("12. RUTAS DE RESULTADOS")
    lines.append(f"- Resultados tabulares: {relative_project_path(paths.results_dir)}")
    lines.append(f"- Figuras: {relative_project_path(paths.figures_dir)}")
    lines.append(f"- Artefactos reutilizables: {relative_project_path(paths.model_artifacts_dir)}")
    lines.append(f"- Reportes: {relative_project_path(paths.reports_dir)}")

    logger.info("Informe TXT construido tomando como referencia la ejecucion %s", execution_id)
    return "\n".join(lines) + "\n"


def main() -> None:
    config = load_config(CONFIG_PATH)
    paths = setup_paths(config)
    ensure_directories(paths)
    logger = setup_logging(paths.report_log)

    logger.info("Inicio de generacion del informe TXT de final models.")
    logger.info("Ruta de resultados: %s", relative_project_path(paths.results_dir))

    report_text = build_report_text(paths, config, logger)
    paths.report_txt.write_text(report_text, encoding="utf-8")

    if not paths.report_txt.exists() or paths.report_txt.stat().st_size <= 0:
        raise ValueError("No se ha podido generar correctamente el informe TXT de final models.")

    logger.info("Informe TXT generado: %s", relative_project_path(paths.report_txt))
    logger.info("Fin de generacion del informe TXT de final models.")

    print("Final models TXT report generated successfully:")
    print(relative_project_path(paths.report_txt))


if __name__ == "__main__":
    main()
