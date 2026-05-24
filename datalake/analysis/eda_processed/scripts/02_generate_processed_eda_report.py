from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "config" / "configEDA_processed.yaml"


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"No existe la configuracion EDA processed requerida: {config_path}"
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
    logger = logging.getLogger("generate_processed_eda_report")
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
        raise FileNotFoundError(
            f"Falta un CSV requerido para el informe EDA processed: {path}"
        )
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


def main() -> None:
    config = load_config(CONFIG_PATH)
    paths = resolve_paths(config)
    paths["reports_dir"].mkdir(parents=True, exist_ok=True)
    paths["logs_dir"].mkdir(parents=True, exist_ok=True)
    logger = setup_logging(paths["log_file"])
    logger.info("Inicio de generacion del informe TXT EDA processed.")

    files_cfg = config["files"]
    comparison_overview_df = read_csv(paths["results_dir"], files_cfg["comparison_overview"])
    processed_overview_df = read_csv(paths["results_dir"], files_cfg["processed_dataset_overview"])
    validation_df = read_csv(
        paths["results_dir"], files_cfg["processed_sensor_dictionary_validation"]
    )
    nulls_comparison_df = read_csv(paths["results_dir"], files_cfg["nulls_comparison"])
    negatives_comparison_df = read_csv(paths["results_dir"], files_cfg["negatives_comparison"])
    change_summary_df = read_csv(paths["results_dir"], files_cfg["sensor_change_summary"])
    excluded_df = read_csv(paths["results_dir"], files_cfg["excluded_variables_comparison"])
    coverage_df = read_csv(paths["results_dir"], files_cfg["monthly_coverage_comparison"])
    key_corr_df = read_csv(
        paths["results_dir"], files_cfg["key_variable_correlation_comparison"]
    )
    key_summary_df = read_csv(
        paths["results_dir"], files_cfg["key_variables_summary_comparison"]
    )
    transformation_actions_df = read_csv(
        paths["results_dir"], files_cfg["transformation_actions_summary"]
    )
    family_change_df = read_csv(paths["results_dir"], files_cfg["family_change_summary"])
    quantity_change_df = read_csv(paths["results_dir"], files_cfg["quantity_change_summary"])

    overview = comparison_overview_df.iloc[0]
    processed_overview = processed_overview_df.iloc[0]
    validation_counts = validation_df["status"].value_counts().to_dict()
    top_null_reduction = nulls_comparison_df.head(10)
    top_negative_reduction = negatives_comparison_df[
        negatives_comparison_df["negative_values_reduction"] > 0
    ].head(10)
    top_changed = change_summary_df.head(10)
    coverage_deltas = coverage_df[coverage_df["coverage_delta"].fillna(0) != 0].copy()
    corr_changes = key_corr_df.head(10)
    action_summary = transformation_actions_df.to_dict("records")
    top_family_change = family_change_df.head(10)
    top_quantity_change = quantity_change_df.head(10)
    figures_generated = sorted(path.name for path in paths["figures_dir"].glob("*.png"))

    report_lines: list[str] = []
    report_lines.append("1. OBJETIVO DEL ANALISIS COMPARATIVO")
    report_lines.append(
        "El presente analisis tiene como finalidad medir el dataset processed_v1 y compararlo con el dataset Gold Clean original para verificar si la transformacion aplicada mejora la preparacion general del dataset sin modificarlo en exceso."
    )
    report_lines.append("")
    report_lines.append("2. DATASETS Y FUENTES UTILIZADAS")
    report_lines.append(f"Gold Clean original: {overview['original_timestamp_min_utc']} -> {overview['original_timestamp_max_utc']}")
    report_lines.append(f"processed_v1: {overview['processed_timestamp_min_utc']} -> {overview['processed_timestamp_max_utc']}")
    report_lines.append(f"Ruta processed_v1: {processed_overview['dataset_path']}")
    report_lines.append(f"Ruta copia EDA processed: {processed_overview['eda_dataset_path']}")
    report_lines.append(f"Ruta diccionario de sensores: {processed_overview['sensor_dictionary_path']}")
    report_lines.append("Este modulo reutiliza como baseline los resultados del EDA original de Gold Clean y los contrasta con el dataset transformado.")
    report_lines.append("")
    report_lines.append("3. RESUMEN ESTRUCTURAL DE LA TRANSFORMACION")
    report_lines.append(f"Filas originales: {int(overview['original_rows'])}")
    report_lines.append(f"Filas processed: {int(overview['processed_rows'])}")
    report_lines.append(f"Columnas totales originales: {int(overview['original_total_columns'])}")
    report_lines.append(f"Columnas totales processed: {int(overview['processed_total_columns'])}")
    report_lines.append(f"Sensores originales: {int(overview['original_sensor_count'])}")
    report_lines.append(f"Sensores processed: {int(overview['processed_sensor_count'])}")
    report_lines.append(f"Variables excluidas: {int(overview['excluded_variables_count'])}")
    report_lines.append(f"Listado de variables excluidas: {overview['excluded_variables_list']}")
    report_lines.append(f"Compresion parquet de processed_v1: {overview['processed_parquet_compression']}")
    report_lines.append(f"Estado de la transformacion: {overview['processed_status']}")
    report_lines.append("")
    report_lines.append("4. VALIDACION DEL DICCIONARIO EN processed_v1")
    report_lines.append(f"Resultado de validacion: {validation_counts}")
    report_lines.append(
        "En este modulo la validacion se realiza desde el dataset procesado hacia el diccionario maestro. Los tags no presentes en processed_v1 no se interpretan como error si fueron excluidos deliberadamente."
    )
    report_lines.append("")
    report_lines.append("5. IMPACTO GLOBAL SOBRE NULOS, NEGATIVOS Y CELDAS MODIFICADAS")
    report_lines.append(
        f"Nulos totales en Gold Clean: {int(overview['original_total_sensor_nulls'])}"
    )
    report_lines.append(
        f"Nulos totales en processed_v1: {int(overview['processed_total_sensor_nulls'])}"
    )
    report_lines.append(
        f"Negativos totales en Gold Clean: {int(overview['original_total_sensor_negatives'])}"
    )
    report_lines.append(
        f"Negativos totales en processed_v1: {int(overview['processed_total_sensor_negatives'])}"
    )
    report_lines.append(
        f"Celdas modificadas entre ambos datasets: {int(overview['changed_cells_total'])}"
    )
    report_lines.append(
        f"Porcentaje de celdas modificadas sobre sensores compartidos: {float(overview['changed_cells_percentage_over_shared']):.6f}%"
    )
    report_lines.append(
        f"Negativos convertidos a NaN por transformacion: {int(overview['negative_values_set_to_nan_total'])}"
    )
    report_lines.append(
        f"Negativos convertidos a cero por transformacion: {int(overview['negative_values_set_to_zero_total'])}"
    )
    report_lines.append(
        f"Nulos tras interpolacion: {int(overview['missing_values_after_interpolation_total'])} | nulos finales tras fallback: {int(overview['missing_values_after_fallback_total'])}"
    )
    report_lines.append("")
    report_lines.append("6. VARIABLES EXCLUIDAS")
    if excluded_df.empty:
        report_lines.append("No se han detectado variables excluidas respecto a Gold Clean.")
    else:
        report_lines.extend(
            stringify_records(
                excluded_df.to_dict("records"),
                ["variable_name", "physical_quantity", "null_count", "negative_values_count", "notes"],
            )
        )
    report_lines.append("")
    report_lines.append("7. COMPARATIVA DE NULOS")
    report_lines.append("Variables con mayor reduccion de nulos:")
    report_lines.extend(
        stringify_records(
            top_null_reduction.to_dict("records"),
            [
                "variable_name",
                "null_count_original",
                "null_count_processed",
                "null_count_reduction",
            ],
        )
    )
    report_lines.append(
        "Este bloque permite comprobar si el procesado ha reducido nulos de forma efectiva y si la mejora se concentra en variables concretas."
    )
    report_lines.append("")
    report_lines.append("8. COMPARATIVA DE VALORES NEGATIVOS")
    if top_negative_reduction.empty:
        report_lines.append(
            "No se observan reducciones relevantes de negativos, lo que indica una preservacion casi total de la senal original en este aspecto."
        )
    else:
        report_lines.extend(
            stringify_records(
                top_negative_reduction.to_dict("records"),
                [
                    "variable_name",
                    "physical_quantity",
                    "negative_values_count_original",
                    "negative_values_count_processed",
                    "negative_values_reduction",
                ],
            )
        )
    report_lines.append(
        "Las reducciones de negativos deben leerse junto con las reglas conservadoras definidas para processed_v1."
    )
    report_lines.append("")
    report_lines.append("9. VARIABLES CON MAYOR CAMBIO")
    report_lines.extend(
        stringify_records(
            top_changed.to_dict("records"),
            [
                "variable_name",
                "changed_cells_count",
                "changed_cells_percentage",
                "null_count_original",
                "null_count_processed",
                "negative_values_count_original",
                "negative_values_count_processed",
            ],
        )
    )
    report_lines.append(
        "Este bloque muestra donde se ha concentrado el impacto real del procesado y permite comprobar si las modificaciones siguen siendo limitadas y defendibles."
    )
    report_lines.append("")
    report_lines.append("10. CAMBIO RELATIVO POR VARIABLE")
    report_lines.append(
        "El porcentaje de celdas modificadas permite interpretar el impacto del procesado en terminos relativos y no solo absolutos."
    )
    report_lines.extend(
        stringify_records(
            change_summary_df.sort_values(
                by=["changed_cells_percentage", "changed_cells_count"],
                ascending=[False, False],
            ).head(10).to_dict("records"),
            [
                "variable_name",
                "changed_cells_percentage",
                "changed_cells_count",
                "mean_original",
                "mean_processed",
            ],
        )
    )
    report_lines.append("")
    report_lines.append("11. COBERTURA TEMPORAL E INTEGRIDAD DE LA SERIE")
    if coverage_deltas.empty:
        report_lines.append(
            "La cobertura temporal mensual de processed_v1 coincide con la del Gold Clean original. No se observan alteraciones de integridad temporal."
        )
    else:
        report_lines.append(
            "Se han detectado diferencias de cobertura mensual entre Gold Clean y processed_v1:"
        )
        report_lines.extend(
            stringify_records(
                coverage_deltas.to_dict("records"),
                [
                    "year_month",
                    "coverage_percentage_original",
                    "coverage_percentage_processed",
                    "coverage_delta",
                ],
            )
        )
    report_lines.append("")
    report_lines.append("12. VARIABLES CLAVE ANTES Y DESPUES")
    report_lines.extend(
        stringify_records(
            key_summary_df.to_dict("records"),
            [
                "variable_name",
                "exists_in_processed",
                "null_count_original",
                "null_count_processed",
                "negative_values_count_original",
                "negative_values_count_processed",
                "changed_cells_count",
            ],
        )
    )
    report_lines.append(
        "Estas variables sirven como referencia operativa para comprobar si el procesado conserva el comportamiento general de potencia, frecuencia, tension, aire, combustible, velocidad y temperatura."
    )
    report_lines.append("")
    report_lines.append("13. CORRELACIONES EN VARIABLES CLAVE")
    if corr_changes.empty:
        report_lines.append("No se han podido comparar correlaciones en variables clave.")
    else:
        report_lines.extend(
            stringify_records(
                corr_changes.to_dict("records"),
                [
                    "variable_name_1",
                    "variable_name_2",
                    "pearson_corr_original",
                    "pearson_corr_processed",
                    "pearson_corr_delta_abs",
                ],
            )
        )
    report_lines.append(
        "Este bloque ayuda a verificar si la transformacion altera o no las relaciones lineales mas importantes entre variables operativas relevantes."
    )
    report_lines.append("")
    report_lines.append("14. IMPACTO POR FAMILIA OPERATIVA")
    report_lines.extend(
        stringify_records(
            top_family_change.to_dict("records"),
            [
                "group_name",
                "sensor_count",
                "null_count_reduction_total",
                "negative_values_reduction_total",
                "changed_cells_total",
                "excluded_variables_count",
            ],
        )
    )
    report_lines.append(
        "Este bloque ayuda a identificar si la mejora o el impacto del procesado se concentra en determinadas familias funcionales."
    )
    report_lines.append("")
    report_lines.append("15. IMPACTO POR MAGNITUD FISICA")
    report_lines.extend(
        stringify_records(
            top_quantity_change.to_dict("records"),
            [
                "group_name",
                "sensor_count",
                "null_count_reduction_total",
                "negative_values_reduction_total",
                "changed_cells_total",
                "excluded_variables_count",
            ],
        )
    )
    report_lines.append(
        "Este bloque facilita una lectura tecnica de la transformacion segun la naturaleza fisica de las variables."
    )
    report_lines.append("")
    report_lines.append("16. RESUMEN DE ACCIONES DE TRANSFORMACION")
    report_lines.extend(
        stringify_records(
            action_summary,
            ["action", "metric_type", "impact_magnitude", "variable_events"],
        )
    )
    report_lines.append(
        "Este resumen se alimenta directamente de los logs de transformacion y sirve para justificar de manera trazable que cambios se aplicaron realmente sobre processed_v1."
    )
    report_lines.append("")
    report_lines.append("17. VALORACION SINTETICA DE LAS FIGURAS")
    report_lines.append(
        "Las figuras del modulo comparativo cubren ya no solo el antes/despues basico, sino tambien las reducciones netas, el cambio relativo por variable, la estabilidad temporal de variables clave, la variacion de correlaciones y el reparto del impacto por familias y magnitudes."
    )
    report_lines.append(
        "Esto permite interpretar mejor el procesado incluso cuando las dos series se solapan visualmente o cuando una de las dos magnitudes queda en cero."
    )
    report_lines.append("")
    report_lines.append("18. CONCLUSION TECNICA")
    report_lines.append(
        "processed_v1 conserva la estructura temporal del Gold Clean, reduce nulos y aplica correcciones controladas sin alterar en exceso el dataset. La comparativa indica si la transformacion mejora la preparacion del dato y permite medir el impacto real sobre cada variable."
    )
    report_lines.append("")
    report_lines.append("19. LIMITACIONES")
    report_lines.append("- Este modulo no sustituye al EDA original de Gold Clean, sino que lo complementa.")
    report_lines.append("- La comparativa se centra en cambios estructurales y estadisticos principales, no en todo el espacio analitico completo.")
    report_lines.append("- Las conclusiones sobre mejora o no del procesado deben contextualizarse con los objetivos de la fase posterior.")
    report_lines.append("")
    report_lines.append("20. FIGURAS GENERADAS")
    for figure_name in figures_generated:
        report_lines.append(f"- {figure_name}")
    report_lines.append("")
    report_lines.append("21. RUTAS DE RESULTADOS")
    report_lines.append(
        "Los resultados tabulares completos del analisis se encuentran en analysis/eda_processed/results/."
    )
    report_lines.append(
        "Las figuras generadas se encuentran en analysis/eda_processed/figures/."
    )
    report_lines.append(
        "Los logs del modulo se encuentran en analysis/eda_processed/logs/."
    )

    report_text = "\n".join(report_lines)
    paths["report_txt"].write_text(report_text, encoding="utf-8")
    logger.info("Informe TXT generated: %s", relative_project_path(paths["report_txt"]))
    logger.info("Fin de generacion del informe TXT EDA processed.")


if __name__ == "__main__":
    main()
