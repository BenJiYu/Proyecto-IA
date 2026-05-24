from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "config" / "configEDA.yaml"


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"No existe la configuracion EDA requerida: {config_path}"
        )
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def relative_project_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def resolve_paths(config: dict[str, Any]) -> dict[str, Path]:
    paths_cfg = config["paths"]
    files_cfg = config["files"]
    results_dir = PROJECT_ROOT / paths_cfg["results"]
    reports_dir = PROJECT_ROOT / paths_cfg["reports"]
    logs_dir = PROJECT_ROOT / paths_cfg["logs"]
    figures_dir = PROJECT_ROOT / paths_cfg["figures"]
    return {
        "results_dir": results_dir,
        "reports_dir": reports_dir,
        "logs_dir": logs_dir,
        "figures_dir": figures_dir,
        "report_txt": reports_dir / files_cfg["eda_report"],
        "log_file": logs_dir / files_cfg["generate_report_log"],
    }


def setup_logging(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("generate_eda_report")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger


def read_csv(results_dir: Path, file_name: str) -> pd.DataFrame:
    path = results_dir / file_name
    if not path.exists():
        raise FileNotFoundError(f"Falta el CSV requerido para el informe EDA: {path}")
    return pd.read_csv(path)


def stringify_records(records: list[dict[str, Any]], fields: list[str]) -> list[str]:
    lines = []
    for record in records:
        parts = []
        for field in fields:
            value = record.get(field)
            if pd.isna(value):
                continue
            parts.append(f"{field}={value}")
        if parts:
            lines.append("- " + " | ".join(parts))
    return lines


def describe_filter_status(overview: pd.Series) -> str:
    status = str(overview.get("eda_filter_applied") or "")
    if status == "not_required_gold_already_ends_in_2026_04":
        return (
            "No ha sido necesario aplicar un filtro adicional, porque el Gold Clean "
            "ya termina en abril de 2026."
        )
    if status == "applied":
        return "Se ha aplicado un filtro adicional para excluir periodos posteriores al horizonte oficial."
    if status == "configured_but_not_effective":
        return "El filtro estaba configurado, pero no ha alterado el rango efectivo del dataset."
    return "No se ha aplicado un filtro adicional sobre el dataset EDA."


def main() -> None:
    config = load_config(CONFIG_PATH)
    paths = resolve_paths(config)
    paths["reports_dir"].mkdir(parents=True, exist_ok=True)
    paths["logs_dir"].mkdir(parents=True, exist_ok=True)
    logger = setup_logging(paths["log_file"])
    logger.info("Inicio de generacion del informe TXT EDA.")

    files_cfg = config["files"]
    overview_df = read_csv(paths["results_dir"], files_cfg["dataset_overview"])
    validation_df = read_csv(paths["results_dir"], files_cfg["sensor_dictionary_validation"])
    columns_profile_df = read_csv(paths["results_dir"], files_cfg["columns_profile"])
    monthly_statistics_df = read_csv(paths["results_dir"], files_cfg["monthly_statistics"])
    coverage_df = read_csv(paths["results_dir"], files_cfg["time_coverage_by_month"])
    gaps_df = read_csv(paths["results_dir"], files_cfg["gaps_profile"])
    nulls_df = read_csv(paths["results_dir"], files_cfg["nulls_by_sensor"])
    quality_df = read_csv(paths["results_dir"], files_cfg["sensor_quality_score"])
    stat_rank_df = read_csv(paths["results_dir"], files_cfg["statistical_dominance_ranking"])
    op_rank_df = read_csv(paths["results_dir"], files_cfg["operational_priority_ranking"])
    strong_pearson_df = read_csv(paths["results_dir"], files_cfg["correlation_strong_pairs_pearson"])
    strong_spearman_df = read_csv(paths["results_dir"], files_cfg["correlation_strong_pairs_spearman"])
    clusters_df = read_csv(paths["results_dir"], files_cfg["variable_clusters"])
    redundancy_df = read_csv(paths["results_dir"], files_cfg["redundancy_groups"])
    pca_variance_df = read_csv(paths["results_dir"], files_cfg["pca_explained_variance"])
    pca_loadings_df = read_csv(paths["results_dir"], files_cfg["pca_loadings"])
    operational_state_summary_df = read_csv(
        paths["results_dir"], files_cfg["operational_state_summary"]
    )
    outlier_summary_df = read_csv(paths["results_dir"], files_cfg["outlier_summary_by_sensor"])
    drift_df = read_csv(paths["results_dir"], files_cfg["monthly_drift_summary"])
    family_quality_df = read_csv(paths["results_dir"], files_cfg["family_quality_summary"])
    quantity_quality_df = read_csv(paths["results_dir"], files_cfg["quantity_quality_summary"])
    recommendations_df = read_csv(paths["results_dir"], files_cfg["modeling_recommendations"])

    overview = overview_df.iloc[0]
    validation_counts = validation_df["status"].value_counts().to_dict()
    coverage_non_ok = coverage_df[coverage_df["status"] != "OK"][
        ["year_month", "coverage_percentage", "status", "notes"]
    ]
    top_nulls = nulls_df.head(10)
    low_quality = quality_df.sort_values(by="quality_score").head(10)
    top_dominant = stat_rank_df.head(10)
    top_operational = op_rank_df.head(10)
    outlier_focus = outlier_summary_df.head(10)
    top_drift = (
        drift_df.assign(
            drift_score=drift_df["delta_mean_vs_previous_month"].abs().fillna(0)
            + drift_df["delta_median_vs_previous_month"].abs().fillna(0)
        )
        .sort_values(by="drift_score", ascending=False)
        .head(10)
    )
    key_variables = config["figures"]["key_variables"]
    key_rows = columns_profile_df[columns_profile_df["variable_name"].isin(key_variables)].copy()
    figures_generated = sorted([path.name for path in paths["figures_dir"].glob("*.png")])

    report_lines: list[str] = []
    report_lines.append("1. OBJETIVO DEL ANALISIS")
    report_lines.append(
        "El presente analisis exploratorio tiene como finalidad revisar el dataset Gold Clean y el diccionario de sensores para orientar la siguiente fase del proyecto sin modificar el Data Lake, sin entrenar modelos y sin generar todavia un dataset model-ready."
    )
    report_lines.append("")
    report_lines.append("2. DATASET ANALIZADO")
    report_lines.append(f"Ruta del dataset: {overview['dataset_path']}")
    report_lines.append(f"Ruta de la copia EDA: {overview['eda_dataset_path']}")
    report_lines.append(f"Numero de filas: {int(overview['rows'])}")
    report_lines.append(f"Numero de columnas: {int(overview['columns'])}")
    report_lines.append(f"Numero de sensores analizados: {int(overview['sensor_count'])}")
    report_lines.append(
        f"Rango temporal UTC: {overview['timestamp_min_utc']} -> {overview['timestamp_max_utc']}"
    )
    report_lines.append(f"Meses cubiertos: {overview['months_covered']}")
    report_lines.append(
        f"Frecuencia dominante: {overview['dominant_frequency_minutes']} minuto(s)"
    )
    report_lines.append(
        f"Memoria aproximada del dataframe: {float(overview['dataframe_memory_mb']):.2f} MB"
    )
    report_lines.append(describe_filter_status(overview))
    report_lines.append(
        f"Gold termina en abril de 2026: {'si' if bool(overview['gold_ends_at_2026_04']) else 'no'}"
    )
    report_lines.append(
        f"Presencia de mayo de 2026 en el dataset oficial: {'si' if bool(overview['may_2026_present']) else 'no'}"
    )
    report_lines.append("")
    report_lines.append("3. DICCIONARIO DE SENSORES Y VALIDACION")
    report_lines.append(f"Ruta del diccionario: {overview['sensor_dictionary_path']}")
    report_lines.append(f"Resultado de validacion: {validation_counts}")
    if all(status == "OK" for status in validation_counts):
        report_lines.append(
            "La validacion del diccionario es consistente con el dataset. No se observan sensores faltantes ni duplicidades activas."
        )
    else:
        report_lines.append(
            "Se han detectado incidencias en la validacion del diccionario y deben revisarse manualmente antes de avanzar a fases posteriores."
        )
    report_lines.append("")
    report_lines.append("4. COBERTURA TEMPORAL Y GAPS")
    report_lines.append(
        f"Numero total de gaps detectados: {len(gaps_df)}"
    )
    if coverage_non_ok.empty:
        report_lines.append("La cobertura mensual es coherente en todos los meses analizados.")
    else:
        report_lines.append(
            "Existen meses con incidencias de cobertura o warnings heredados del pipeline."
        )
        report_lines.extend(
            stringify_records(
                coverage_non_ok.head(10).to_dict("records"),
                ["year_month", "coverage_percentage", "status", "notes"],
            )
        )
    report_lines.append(
        "Este resultado sugiere que la serie temporal es operativamente usable, aunque algunos meses requieren interpretacion prudente por incidencias conocidas."
    )
    report_lines.append("")
    report_lines.append("5. CALIDAD GENERAL DEL DATASET")
    report_lines.append(
        f"Filas duplicadas exactas: {int(overview['duplicated_rows'])}"
    )
    report_lines.append(
        f"Columnas completamente nulas: {int(columns_profile_df['is_all_null'].sum())}"
    )
    report_lines.append(
        f"Columnas constantes: {int(columns_profile_df['is_constant'].sum())}"
    )
    report_lines.append("Sensores con mayor porcentaje de nulos:")
    report_lines.extend(
        stringify_records(
            top_nulls.to_dict("records"),
            ["variable_name", "null_percentage", "quality_level"],
        )
    )
    report_lines.append("Sensores con peor quality score:")
    report_lines.extend(
        stringify_records(
            low_quality.to_dict("records"),
            ["variable_name", "quality_score", "quality_level", "quality_notes"],
        )
    )
    report_lines.append(
        "Que se observa: la calidad global es buena, pero algunos sensores presentan valores extremos o trazas de nulos que deben vigilarse."
    )
    report_lines.append(
        "Como afecta a modelado: no bloquea el avance, pero conviene definir reglas de revision antes de seleccionar variables finales."
    )
    report_lines.append("")
    report_lines.append("6. ANALISIS POR FAMILIA OPERATIVA")
    report_lines.extend(
        stringify_records(
            family_quality_df.head(10).to_dict("records"),
            ["group_name", "sensor_count", "mean_null_percentage", "mean_quality_score", "sensors_with_warning"],
        )
    )
    report_lines.append(
        "La agrupacion por familia mejora la lectura tecnica del sistema y ayuda a detectar si las incidencias se concentran en determinadas areas funcionales."
    )
    report_lines.append("")
    report_lines.append("7. ANALISIS POR MAGNITUD FISICA")
    report_lines.extend(
        stringify_records(
            quantity_quality_df.head(10).to_dict("records"),
            ["group_name", "sensor_count", "mean_null_percentage", "mean_quality_score", "sensors_with_warning"],
        )
    )
    report_lines.append(
        "Este resultado ayuda a revisar si ciertas magnitudes fisicas muestran mas sensibilidad a nulos, extremos o baja calidad."
    )
    report_lines.append("")
    report_lines.append("8. ESTADISTICOS GLOBALES")
    report_lines.append(
        "Los estadisticos completos se encuentran en analysis/eda/results/columns_profile.csv. A continuacion se resumen variables especialmente relevantes:"
    )
    for row in key_rows.sort_values("variable_name").to_dict("records"):
        report_lines.append(
            f"- {row.get('variable_name')}: rango=[{row.get('min')}, {row.get('max')}] | p95-p05={row.get('p95_p05_range')} | nulos={row.get('null_percentage'):.4f}% | negativos={row.get('negative_values_percentage'):.4f}%"
        )
    report_lines.append("")
    report_lines.append("9. ESTADISTICOS MENSUALES")
    report_lines.append(
        "Los estadisticos mensuales completos se encuentran en analysis/eda/results/monthly_statistics.csv."
    )
    if not top_drift.empty:
        report_lines.append("Sensores con mayor drift mensual preliminar:")
        report_lines.extend(
            stringify_records(
                top_drift.to_dict("records"),
                ["variable_name", "year_month", "delta_mean_vs_previous_month", "delta_median_vs_previous_month", "drift_warning"],
            )
        )
    report_lines.append(
        "Debe revisarse manualmente si los cambios mensuales reflejan comportamiento operativo real o incidencias de calidad de datos."
    )
    report_lines.append("")
    report_lines.append("10. OUTLIERS Y VALORES EXTREMOS")
    report_lines.append(
        "Se ha incorporado deteccion por IQR y comparativa entre maximo y percentiles altos para evitar que los extremos distorsionen la interpretacion del EDA."
    )
    report_lines.extend(
        stringify_records(
            outlier_focus.to_dict("records"),
            ["variable_name", "outlier_iqr_percentage", "min", "p99", "max", "notes"],
        )
    )
    report_lines.append(
        "Este resultado sugiere que variables como inj_ratio o diesel_inj_q deben interpretarse con especial prudencia si presentan colas extremas o maximos desproporcionados."
    )
    report_lines.append("")
    report_lines.append("11. VARIABLES OPERATIVAS PRINCIPALES")
    for row in key_rows.sort_values("variable_name").to_dict("records"):
        report_lines.append(
            f"- {row.get('variable_name')}: {row.get('description')} | importancia={row.get('operational_importance')} | quality_warning={row.get('quality_warning')}"
        )
    report_lines.append(
        "Estas variables son especialmente utiles para describir carga, velocidad, frecuencia, aire, combustible y temperatura de descarga."
    )
    report_lines.append("")
    report_lines.append("12. VARIABLES DOMINANTES")
    report_lines.append(
        "Se ha sustituido el ranking unico anterior por un ranking estadistico mas robusto y un ranking de prioridad operativa."
    )
    report_lines.append("Top del ranking estadistico:")
    report_lines.extend(
        stringify_records(
            top_dominant.to_dict("records"),
            ["variable_name", "statistical_dominance_score", "statistical_rank", "outlier_warning"],
        )
    )
    report_lines.append("Top del ranking operativo:")
    report_lines.extend(
        stringify_records(
            top_operational.to_dict("records"),
            ["variable_name", "operational_priority_score", "operational_priority_rank"],
        )
    )
    report_lines.append(
        "No debe interpretarse como verdad absoluta: el ranking sirve para priorizar revision y no para decidir automaticamente el conjunto final de modelado."
    )
    report_lines.append("")
    report_lines.append("13. CORRELACIONES PEARSON")
    report_lines.append(
        f"Numero de pares fuertes Pearson: {len(strong_pearson_df)}"
    )
    report_lines.extend(
        stringify_records(
            strong_pearson_df.head(12).to_dict("records"),
            ["variable_name_1", "variable_name_2", "pearson_corr"],
        )
    )
    report_lines.append(
        "Que se observa: Pearson resume relaciones lineales fuertes y confirma varias asociaciones fisicamente esperables."
    )
    report_lines.append("")
    report_lines.append("14. CORRELACIONES SPEARMAN")
    report_lines.append(
        f"Numero de pares fuertes Spearman: {len(strong_spearman_df)}"
    )
    report_lines.extend(
        stringify_records(
            strong_spearman_df.head(12).to_dict("records"),
            ["variable_name_1", "variable_name_2", "spearman_corr"],
        )
    )
    report_lines.append(
        "Spearman es util para detectar relaciones monotónicas robustas incluso cuando la relacion no es estrictamente lineal."
    )
    report_lines.append("")
    report_lines.append("15. DENDROGRAMA Y CLUSTERS DE VARIABLES")
    report_lines.append(f"Variables clusterizadas: {len(clusters_df)}")
    if not clusters_df.empty:
        cluster_sizes = clusters_df["cluster_size"].value_counts().sort_index().to_dict()
        report_lines.append(f"Tamano de clusters observado: {cluster_sizes}")
    report_lines.append(
        "El dendrograma agrupa variables por similitud estadistica y no debe interpretarse como una estructura causal del proceso."
    )
    report_lines.append("")
    report_lines.append("16. REDUNDANCIA ENTRE VARIABLES")
    report_lines.append(f"Grupos de redundancia detectados: {len(redundancy_df)}")
    report_lines.extend(
        stringify_records(
            redundancy_df.head(10).to_dict("records"),
            ["group_id", "representative_variable_candidate", "max_abs_corr", "variables"],
        )
    )
    report_lines.append(
        "Este resultado sugiere que algunas variables podrian revisarse como candidatas a simplificacion, aunque todavia no se elimina ninguna."
    )
    report_lines.append("")
    report_lines.append("17. PCA EXPLORATORIO")
    if pca_variance_df.empty:
        report_lines.append("No se ha podido generar PCA exploratorio con el conjunto actual de variables elegibles.")
    else:
        first_components = pca_variance_df.head(5).to_dict("records")
        report_lines.extend(
            stringify_records(
                first_components,
                ["component", "explained_variance_ratio", "cumulative_explained_variance"],
            )
        )
        report_lines.append(
            "El PCA se ha usado solo para analisis exploratorio y visualizacion, no como transformacion definitiva del dataset."
        )
        top_loadings = pca_loadings_df.groupby("component").head(3)
        report_lines.append("Variables con mayores cargas por componente principal:")
        report_lines.extend(
            stringify_records(
                top_loadings.to_dict("records"),
                ["component", "variable_name", "loading"],
            )
        )
    report_lines.append("")
    report_lines.append("18. ESTADOS OPERATIVOS PRELIMINARES")
    report_lines.extend(
        stringify_records(
            operational_state_summary_df.to_dict("records"),
            ["operational_state", "records", "percentage"],
        )
    )
    report_lines.append(
        "La segmentacion operativa es preliminar y se basa en reglas configurables. Debe revisarse antes de usarla como verdad operacional."
    )
    report_lines.append("")
    report_lines.append("19. CANDIDATAS PARA MODELADO")
    recommendation_counts = recommendations_df["recommended_action"].value_counts().to_dict()
    report_lines.append(f"Resumen de recomendaciones: {recommendation_counts}")
    report_lines.extend(
        stringify_records(
            recommendations_df.head(20).to_dict("records"),
            ["variable_name", "recommended_action", "reason", "notes"],
        )
    )
    report_lines.append(
        "Que implica: ya es posible perfilar candidatos a feature, target, referencia y estado operativo, pero aun conviene revisar redundancia y calidad antes de consolidar el dataset model-ready."
    )
    report_lines.append("")
    report_lines.append("20. LIMITACIONES DEL ANALISIS")
    report_lines.append("- El EDA no modifica el dataset Gold Clean ni corrige datos de origen.")
    report_lines.append("- Las correlaciones no deben interpretarse como causalidad.")
    report_lines.append("- La segmentacion operativa es exploratoria, no un etiquetado definitivo.")
    report_lines.append("- El PCA y el clustering se usan como apoyo visual y estructural, no como transformacion final.")
    report_lines.append("- Las recomendaciones automaticas deben validarse tecnicamente.")
    report_lines.append("")
    report_lines.append("21. RECOMENDACIONES PARA LA SIGUIENTE FASE")
    report_lines.append("- Revisar sensores con peor quality score y outliers severos.")
    report_lines.append("- Confirmar el criterio para variables negativas o fisicamente dudosas.")
    report_lines.append("- Decidir si la siguiente fase se orientara a clustering, anomalias, prediccion o combinacion.")
    report_lines.append("- Validar la segmentacion operativa preliminar con criterio de proceso.")
    report_lines.append("- Definir un dataset model-ready solo despues de cerrar reglas de limpieza y seleccion.")
    report_lines.append("")
    report_lines.append("22. FIGURAS GENERADAS")
    for figure_name in figures_generated:
        report_lines.append(f"- {figure_name}")
    report_lines.append("")
    report_lines.append("23. RUTAS DE RESULTADOS")
    report_lines.append("Los resultados tabulares completos del analisis se encuentran en analysis/eda/results/.")
    report_lines.append("Las figuras generadas se encuentran en analysis/eda/figures/.")
    report_lines.append("El log de ejecucion del EDA se encuentra en analysis/eda/logs/eda_execution.log.")

    report_text = "\n".join(report_lines)
    paths["report_txt"].write_text(report_text, encoding="utf-8")
    logger.info("Informe TXT generado: %s", relative_project_path(paths["report_txt"]))
    logger.info("Fin de generacion del informe TXT EDA.")


if __name__ == "__main__":
    main()
