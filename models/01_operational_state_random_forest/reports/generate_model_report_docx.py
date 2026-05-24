from datetime import datetime
from pathlib import Path
import json

import pandas as pd
from docx import Document
from docx.shared import Inches


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_TYPE = "classification"
REPORT_TITLE = "Informe de resultados - Random Forest operacional"
OUTPUT_DOCX = "informe_resultados_random_forest.docx"


def load_json(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_text(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    return path.read_text(encoding="utf-8", errors="replace")


def list_files(subdir):
    folder = PROJECT_DIR / subdir
    if not folder.exists():
        return []
    return sorted([p for p in folder.rglob("*") if p.is_file()])


def add_kv_table(doc, rows):
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "Campo"
    table.rows[0].cells[1].text = "Valor"
    for key, value in rows:
        cells = table.add_row().cells
        cells[0].text = str(key)
        cells[1].text = "No disponible" if value is None else str(value)


def add_dataframe_table(doc, df, max_rows=30):
    if df is None or df.empty:
        doc.add_paragraph("No disponible en los artefactos generados.")
        return
    shown = df.head(max_rows).copy()
    table = doc.add_table(rows=1, cols=len(shown.columns))
    table.style = "Table Grid"
    for idx, column in enumerate(shown.columns):
        table.rows[0].cells[idx].text = str(column)
    for _, row in shown.iterrows():
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = "" if pd.isna(value) else str(value)
    if len(df) > max_rows:
        doc.add_paragraph(f"Tabla truncada a {max_rows} filas. Archivo completo disponible en metrics/.")


def metric_value(df, split, metric):
    if df is None or df.empty or split not in set(df.get("split", [])):
        return None
    row = df[df["split"] == split].iloc[0]
    value = row.get(metric)
    if pd.isna(value):
        return None
    return float(value)


def fmt_metric(value):
    return "No disponible" if value is None else f"{value:.4f}"


def load_csv_if_exists(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    return pd.read_csv(path)


def project_model_name():
    return PROJECT_DIR.name.replace("_", " ")


def collect_artifacts():
    return {
        "metrics": list_files("metrics"),
        "logs": list_files("logs"),
        "figures": list_files("figures"),
        "models": list_files("models"),
        "exports": list_files("exports"),
        "reports": [p for p in list_files("reports") if p.name != OUTPUT_DOCX],
    }


def add_artifact_list(doc, artifacts):
    for group, files in artifacts.items():
        doc.add_paragraph(group + ":", style=None)
        if not files:
            doc.add_paragraph("No se encontraron archivos.")
            continue
        for path in files:
            doc.add_paragraph(str(path.relative_to(PROJECT_DIR)), style="List Bullet")


def summarize_times(execution_log):
    rows = []
    if not execution_log:
        return rows
    for event in execution_log:
        stage = event.get("stage", "")
        details = event.get("details", {})
        if stage.endswith("_finished") and "duration_sec" in details:
            rows.append((stage.replace("_finished", ""), f"{details['duration_sec']:.3f} s"))
    return rows


def build_report():
    reports_dir = PROJECT_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    doc = Document()
    doc.add_heading(REPORT_TITLE, level=0)
    doc.add_paragraph(f"Fecha de generación: {datetime.now().isoformat(timespec='seconds')}")
    doc.add_paragraph(f"Proyecto: {PROJECT_DIR.name}")
    doc.add_paragraph(f"Ruta del proyecto: {PROJECT_DIR}")
    doc.add_paragraph("Tipo de modelo: clasificación")

    environment = load_json(PROJECT_DIR / "logs" / "environment_info.json")
    execution_log = load_json(PROJECT_DIR / "logs" / "execution_log.json")
    dataset_validation = load_json(PROJECT_DIR / "logs" / "dataset_validation.json")
    split_info = load_json(PROJECT_DIR / "logs" / "split_info.json")
    temporal_log = load_json(PROJECT_DIR / "logs" / "temporal_resolution_log.json")
    model_selection = load_json(PROJECT_DIR / "logs" / "model_selection.json")
    notebook_summary = read_text(PROJECT_DIR / "reports" / "notebook_summary.txt")

    baseline_metrics = load_csv_if_exists(PROJECT_DIR / "metrics" / "rf_baseline_metrics.csv")
    tuned_metrics = load_csv_if_exists(PROJECT_DIR / "metrics" / "rf_tuned_metrics.csv")
    final_metrics = load_csv_if_exists(PROJECT_DIR / "metrics" / "rf_final_metrics.csv")
    split_distribution = load_csv_if_exists(PROJECT_DIR / "metrics" / "split_distribution.csv")
    class_distribution = load_csv_if_exists(PROJECT_DIR / "metrics" / "class_distribution.csv")
    temporal_comparison = load_csv_if_exists(PROJECT_DIR / "metrics" / "rf_temporal_resolution_comparison.csv")

    doc.add_heading("1. Objetivo del modelo", level=1)
    doc.add_paragraph(
        "Entrenar y evaluar un RandomForestClassifier para clasificar la etiqueta "
        "operational_state_rule_based a partir de variables operativas principales."
    )

    doc.add_heading("2. Dataset utilizado", level=1)
    rows = []
    if dataset_validation:
        rows.extend([
            ("Filas", dataset_validation.get("n_rows")),
            ("Columnas", dataset_validation.get("n_columns")),
            ("Timestamp mínimo", dataset_validation.get("timestamp_min")),
            ("Timestamp máximo", dataset_validation.get("timestamp_max")),
        ])
    if temporal_log:
        rows.extend([
            ("Resolución temporal", temporal_log.get("temporal_resolution")),
            ("Filas antes de resolución", temporal_log.get("n_rows_before")),
            ("Filas después de resolución", temporal_log.get("n_rows_after")),
        ])
    add_kv_table(doc, rows or [("Dataset", "No disponible en los artefactos generados")])

    doc.add_heading("3. Configuración de ejecución", level=1)
    env_rows = []
    if environment:
        env_rows = [
            ("Python", environment.get("python")),
            ("Plataforma", environment.get("platform")),
            ("CPU", environment.get("processor")),
            ("RAM total GB", environment.get("ram_total_gb")),
            ("GPU detectada", environment.get("gpu_detected")),
            ("pandas", environment.get("pandas")),
            ("numpy", environment.get("numpy")),
            ("sklearn", environment.get("sklearn")),
        ]
    add_kv_table(doc, env_rows or [("Entorno", "No disponible en los artefactos generados")])

    doc.add_heading("4. Preparación de datos", level=1)
    doc.add_paragraph(
        "El notebook valida columnas críticas, convierte timestamp_utc a datetime, aplica la resolución temporal "
        "seleccionando filas existentes y excluye la clase unknown si aparece en el target."
    )
    if class_distribution is not None:
        doc.add_paragraph("Distribución de clases por split:")
        add_dataframe_table(doc, class_distribution, max_rows=40)

    doc.add_heading("5. Split temporal utilizado", level=1)
    doc.add_paragraph(
        "El split es temporal. El periodo 2026 se reserva como evaluación externa y no se usa para entrenar, "
        "optimizar hiperparámetros ni seleccionar el modelo final."
    )
    add_dataframe_table(doc, split_distribution)
    if split_info:
        add_kv_table(doc, [("Conteos por split", split_info.get("counts"))])

    doc.add_heading("6. Modelo o modelos entrenados", level=1)
    add_kv_table(doc, [
        ("Baseline", "RandomForestClassifier con class_weight='balanced'"),
        ("Optimización", "RandomizedSearchCV" if tuned_metrics is not None else "No disponible"),
        ("Métrica de selección", "f1_macro"),
        ("Modelo final seleccionado", model_selection.get("selected_model_name") if model_selection else None),
    ])

    doc.add_heading("7. Métricas obtenidas", level=1)
    doc.add_paragraph("Métricas baseline:")
    add_dataframe_table(doc, baseline_metrics)
    doc.add_paragraph("Métricas modelo optimizado:")
    add_dataframe_table(doc, tuned_metrics)
    doc.add_paragraph("Métricas modelo final:")
    add_dataframe_table(doc, final_metrics)

    doc.add_heading("8. Análisis de resultados", level=1)
    val_f1 = metric_value(final_metrics, "validation", "f1_macro")
    test_f1 = metric_value(final_metrics, "test_internal", "f1_macro")
    ext_f1 = metric_value(final_metrics, "external_2026_evaluation", "f1_macro")
    doc.add_paragraph(
        f"El modelo final obtiene f1_macro de {fmt_metric(val_f1)} en validation, "
        f"{fmt_metric(test_f1)} en test interno y {fmt_metric(ext_f1)} en evaluación externa 2026."
    )
    if val_f1 is not None and test_f1 is not None:
        if test_f1 < val_f1 - 0.05:
            doc.add_paragraph("Se observa una caída apreciable entre validation y test interno.")
        else:
            doc.add_paragraph("La diferencia entre validation y test interno no muestra una degradación fuerte.")
    if ext_f1 is not None:
        doc.add_paragraph(
            "La evaluación externa 2026 debe interpretarse como validación fuera del periodo usado para ajuste. "
            "Una diferencia frente a 2025 puede reflejar cambios de régimen o distribución."
        )

    doc.add_heading("9. Comparación baseline vs modelo optimizado", level=1)
    base_val = metric_value(baseline_metrics, "validation", "f1_macro")
    tuned_val = metric_value(tuned_metrics, "validation", "f1_macro")
    add_kv_table(doc, [
        ("f1_macro validation baseline", fmt_metric(base_val)),
        ("f1_macro validation optimizado", fmt_metric(tuned_val)),
        ("Selección", model_selection.get("selection_rule") if model_selection else None),
    ])

    doc.add_heading("10. Evaluación interna 2025", level=1)
    add_dataframe_table(doc, final_metrics[final_metrics["split"].isin(["validation", "test_internal"])] if final_metrics is not None else None)

    doc.add_heading("11. Evaluación externa 2026", level=1)
    add_dataframe_table(doc, final_metrics[final_metrics["split"] == "external_2026_evaluation"] if final_metrics is not None else None)

    doc.add_heading("12. Análisis de tiempos y recursos", level=1)
    add_kv_table(doc, summarize_times(execution_log) or [("Tiempos", "No disponibles")])
    if temporal_comparison is not None:
        doc.add_paragraph("Comparación de resoluciones temporales:")
        add_dataframe_table(doc, temporal_comparison, max_rows=40)

    doc.add_heading("13. Figuras generadas", level=1)
    figures = list_files("figures")
    if not figures:
        doc.add_paragraph("No se encontraron figuras PNG.")
    for fig in figures:
        if fig.suffix.lower() != ".png":
            continue
        doc.add_paragraph(fig.name)
        try:
            doc.add_picture(str(fig), width=Inches(6.0))
        except Exception as exc:
            doc.add_paragraph(f"No se pudo insertar la figura: {exc}")

    doc.add_heading("14. Artefactos generados", level=1)
    artifacts = collect_artifacts()
    add_artifact_list(doc, artifacts)

    doc.add_heading("15. Limitaciones metodológicas", level=1)
    doc.add_paragraph("La etiqueta operational_state_rule_based es derivada mediante reglas, no una verdad certificada de planta.")
    doc.add_paragraph("El modelo reproduce una segmentación definida previamente y puede aprender parcialmente la lógica de etiquetado.")
    doc.add_paragraph("Las clases desbalanceadas pueden afectar especialmente a métricas macro y clases minoritarias.")

    doc.add_heading("16. Valoración técnica final", level=1)
    if test_f1 is not None and test_f1 >= 0.75:
        rating = "Viable con cautela"
    elif test_f1 is not None and test_f1 >= 0.60:
        rating = "Parcialmente viable"
    else:
        rating = "No concluyente"
    doc.add_paragraph(
        f"Valoración cualitativa: {rating}. La valoración se apoya en las métricas reales generadas y en las limitaciones metodológicas descritas."
    )

    doc.add_heading("17. Conclusión", level=1)
    doc.add_paragraph(
        "El notebook ha generado artefactos suficientes para evaluar el modelo Random Forest. "
        "El modelo entrenado puede conservarse como referencia experimental, manteniendo cautela sobre la naturaleza derivada de la etiqueta."
    )

    if notebook_summary:
        doc.add_heading("Anexo. Resumen generado por el notebook", level=1)
        for line in notebook_summary.splitlines()[:120]:
            doc.add_paragraph(line)

    output_path = reports_dir / OUTPUT_DOCX
    doc.save(output_path)
    print(output_path)


if __name__ == "__main__":
    build_report()
