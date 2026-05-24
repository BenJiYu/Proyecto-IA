from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR.parent
REPORTS_DIR = PROJECT_DIR / "reports"

BASE_REPORT = REPORTS_DIR / "informe_resultados_knn.docx"
IMPROVED_REPORT = REPORTS_DIR / "informe_resultados_knn_mejorado.docx"
VALUATION_TXT = REPORTS_DIR / "valoracion informe.txt"
IMPROVEMENTS_TXT = REPORTS_DIR / "mejoras_informe_knn.txt"


def load_json(relative_path: str):
    path = PROJECT_DIR / relative_path
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_csv(relative_path: str) -> pd.DataFrame:
    path = PROJECT_DIR / relative_path
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def fmt(value, digits: int = 6) -> str:
    if value is None:
        return "No disponible"
    try:
        if pd.isna(value):
            return "No disponible"
    except TypeError:
        pass
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def fmt_time(seconds) -> str:
    if seconds is None:
        return "No disponible"
    seconds = float(seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours:
        return f"{hours} h {minutes} min {secs:.1f} s"
    if minutes:
        return f"{minutes} min {secs:.1f} s"
    return f"{secs:.1f} s"


def set_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)


def title(doc: Document, text: str, subtitle: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    run.bold = True
    run.font.size = Pt(18)
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run(subtitle).italic = True


def add_kv_table(doc: Document, rows: list[tuple[str, object]]) -> None:
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "Campo"
    table.rows[0].cells[1].text = "Valor"
    for key, value in rows:
        cells = table.add_row().cells
        cells[0].text = str(key)
        cells[1].text = fmt(value)
    doc.add_paragraph()


def add_df_table(doc: Document, df: pd.DataFrame, max_rows: int = 30, columns: list[str] | None = None) -> None:
    if df is None or df.empty:
        doc.add_paragraph("No disponible en los artefactos generados.")
        return
    shown = df.copy()
    if columns:
        shown = shown[[col for col in columns if col in shown.columns]]
    shown = shown.head(max_rows)
    table = doc.add_table(rows=1, cols=len(shown.columns))
    table.style = "Table Grid"
    for idx, column in enumerate(shown.columns):
        table.rows[0].cells[idx].text = str(column)
    for _, row in shown.iterrows():
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = "" if pd.isna(value) else fmt(value)
    if len(df) > max_rows:
        doc.add_paragraph(f"Tabla truncada a {max_rows} filas. Archivo completo disponible en metrics/.")
    doc.add_paragraph()


def metric_row(df: pd.DataFrame, model: str, split: str) -> dict:
    if df is None or df.empty:
        return {}
    rows = df[(df.get("model") == model) & (df.get("split") == split)]
    if rows.empty:
        return {}
    return rows.iloc[0].to_dict()


def final_metric_row(df: pd.DataFrame, split: str) -> dict:
    if df is None or df.empty:
        return {}
    rows = df[df.get("split") == split]
    if rows.empty:
        return {}
    return rows.iloc[0].to_dict()


def report_to_df(report: dict | None) -> pd.DataFrame:
    if not report:
        return pd.DataFrame()
    rows = []
    for label, payload in report.items():
        if label in {"accuracy", "macro avg", "weighted avg"}:
            continue
        if not isinstance(payload, dict):
            continue
        rows.append(
            {
                "class": label,
                "precision": payload.get("precision"),
                "recall": payload.get("recall"),
                "f1_score": payload.get("f1-score"),
                "support": payload.get("support"),
            }
        )
    return pd.DataFrame(rows)


def worst_class(report: dict | None) -> tuple[str, float | None]:
    df = report_to_df(report)
    if df.empty or "f1_score" not in df:
        return "No disponible", None
    row = df.sort_values("f1_score").iloc[0]
    return str(row["class"]), float(row["f1_score"])


def execution_times() -> dict[str, float]:
    log = load_json("logs/execution_log.json") or []
    times: dict[str, float] = {}
    if not isinstance(log, list):
        return times
    for item in log:
        if not isinstance(item, dict):
            continue
        details = item.get("details") or {}
        stage = item.get("stage")
        if "duration_sec" in details:
            times[stage] = float(details["duration_sec"])
        if "search_time_sec" in details:
            times[stage] = float(details["search_time_sec"])
    return times


def artifact_count(subdir: str) -> int:
    folder = PROJECT_DIR / subdir
    if not folder.exists():
        return 0
    return len([p for p in folder.rglob("*") if p.is_file()])


def insert_existing_figures(doc: Document, names: list[str]) -> None:
    for name in names:
        path = PROJECT_DIR / "figures" / name
        if not path.exists():
            doc.add_paragraph(f"Figura no encontrada: {name}")
            continue
        doc.add_paragraph(name)
        try:
            doc.add_picture(str(path), width=Inches(5.9))
        except Exception as exc:
            doc.add_paragraph(f"No se pudo insertar la figura: {exc}")


def build_context() -> dict:
    baseline = load_csv("metrics/knn_baseline_metrics.csv")
    tuned = load_csv("metrics/knn_tuned_metrics.csv")
    final = load_csv("metrics/knn_final_metrics.csv")
    extended = load_csv("metrics/knn_extended_final_metrics.csv")
    comparison = load_csv("metrics/knn_model_comparison.csv")
    cv = load_csv("metrics/knn_cv_results.csv")
    extended_cv = load_csv("metrics/knn_extended_cv_results.csv")
    class_distribution = load_csv("metrics/class_distribution.csv")

    rf_metrics = load_csv("../01_operational_state_random_forest/metrics/rf_final_metrics.csv")
    if not rf_metrics.empty:
        rf_metrics = rf_metrics.copy()
        rf_metrics["source_model"] = "random_forest"
    knn_for_compare = final.copy()
    if not knn_for_compare.empty:
        knn_for_compare["source_model"] = "knn"
    rf_vs_knn = pd.concat([knn_for_compare, rf_metrics], ignore_index=True) if not rf_metrics.empty else pd.DataFrame()

    return {
        "dataset_validation": load_json("logs/dataset_validation.json") or {},
        "alignment": load_json("logs/dataset_alignment_log.json") or {},
        "temporal": load_json("logs/temporal_resolution_log.json") or {},
        "split": load_json("logs/split_info.json") or {},
        "model_selection": load_json("logs/model_selection.json") or {},
        "extended_log": load_json("logs/knn_extended_search_log.json") or {},
        "times": execution_times(),
        "baseline": baseline,
        "tuned": tuned,
        "final": final,
        "extended": extended,
        "comparison": comparison,
        "cv": cv,
        "extended_cv": extended_cv,
        "class_distribution": class_distribution,
        "validation_report": load_json("metrics/knn_final_classification_report_validation.json"),
        "test_report": load_json("metrics/knn_final_classification_report_test_internal.json"),
        "external_report": load_json("metrics/knn_final_classification_report_external_2026_evaluation.json"),
        "test_cm": load_csv("figures/confusion_matrix_knn_test_internal.csv"),
        "external_cm": load_csv("figures/confusion_matrix_knn_external_2026.csv"),
        "rf_vs_knn": rf_vs_knn,
    }


def add_common_report_sections(doc: Document, ctx: dict) -> None:
    dataset = ctx["dataset_validation"]
    scaled = dataset.get("scaled", {})
    labeled = dataset.get("labeled", {})
    temporal = ctx["temporal"]
    split = ctx["split"]
    alignment = ctx["alignment"]
    model_selection = ctx["model_selection"]
    extended_log = ctx["extended_log"]

    doc.add_heading("1. Objetivo del modelo", level=1)
    doc.add_paragraph(
        "Entrenar y evaluar un KNeighborsClassifier para clasificar operational_state_rule_based "
        "como contraste supervisado basado en distancia frente al modelo principal Random Forest."
    )

    doc.add_heading("2. Dataset utilizado", level=1)
    add_kv_table(
        doc,
        [
            ("Dataset escalado", scaled.get("dataset_path")),
            ("Dataset etiquetado", labeled.get("dataset_path")),
            ("Filas dataset escalado", scaled.get("n_rows")),
            ("Columnas dataset escalado", scaled.get("n_columns")),
            ("Filas dataset etiquetado", labeled.get("n_rows")),
            ("Timestamp minimo", scaled.get("timestamp_min")),
            ("Timestamp maximo", scaled.get("timestamp_max")),
        ],
    )
    doc.add_paragraph(
        "KNN usa el dataset escalado z-score porque el algoritmo depende de distancias. "
        "El dataset etiquetado se usa para incorporar operational_state_rule_based por timestamp_utc."
    )

    doc.add_heading("3. Alineacion y preparacion de datos", level=1)
    add_kv_table(
        doc,
        [
            ("Columna de union", alignment.get("merge_key")),
            ("Filas dataset escalado antes", alignment.get("scaled_rows_before")),
            ("Filas dataset etiquetado", alignment.get("labeled_rows")),
            ("Filas despues del merge", alignment.get("rows_after_merge")),
            ("Etiquetas ausentes tras merge", alignment.get("missing_labels_after_merge")),
            ("Diferencias de etiqueta detectadas", alignment.get("label_differences_detected")),
        ],
    )

    doc.add_heading("4. Configuracion temporal y split", level=1)
    add_kv_table(
        doc,
        [
            ("Resolucion temporal", temporal.get("temporal_resolution")),
            ("Filas antes", temporal.get("n_rows_before")),
            ("Filas despues", temporal.get("n_rows_after")),
            ("Metodo", temporal.get("method")),
        ],
    )
    split_counts = pd.DataFrame(
        [{"split": key, "n_rows": value} for key, value in (split.get("counts") or {}).items()]
    )
    add_df_table(doc, split_counts)
    doc.add_paragraph("El periodo 2026 se mantiene como evaluacion externa y no se usa para seleccionar modelo.")

    doc.add_heading("5. Modelos y busqueda de hiperparametros", level=1)
    add_kv_table(
        doc,
        [
            ("Modelo base", "KNeighborsClassifier(n_neighbors=5)"),
            ("Modelo seleccionado", model_selection.get("selected_model_name")),
            ("Regla de seleccion", model_selection.get("selection_rule")),
            ("GridSearch original", "Activado, scoring=f1_macro"),
            ("Busqueda ampliada ejecutada", extended_log.get("run_extended_grid_search")),
            ("Combinaciones busqueda ampliada", extended_log.get("n_combinations")),
            ("Evaluaciones CV ampliadas", extended_log.get("n_total_evaluations")),
            ("Mejores hiperparametros ampliados", extended_log.get("best_params")),
        ],
    )


def build_base_report(ctx: dict) -> None:
    doc = Document()
    set_styles(doc)
    title(doc, "Informe de resultados - KNN operacional", "Proyecto 02 - Clasificacion operacional comparativa")
    doc.add_paragraph(f"Fecha de generacion: {datetime.now().isoformat(timespec='seconds')}")
    doc.add_paragraph(f"Directorio del proyecto: {PROJECT_DIR}")

    add_common_report_sections(doc, ctx)

    doc.add_heading("6. Metricas principales", level=1)
    metric_columns = ["model", "split", "n_rows", "accuracy", "f1_macro", "f1_weighted", "predict_time_sec", "train_time_sec"]
    doc.add_heading("Baseline", level=2)
    add_df_table(doc, ctx["baseline"], columns=metric_columns)
    doc.add_heading("GridSearch original", level=2)
    add_df_table(doc, ctx["tuned"], columns=metric_columns)
    doc.add_heading("Modelo final", level=2)
    add_df_table(doc, ctx["final"], columns=metric_columns)

    doc.add_heading("7. Comparacion baseline, GridSearch original y busqueda ampliada", level=1)
    add_df_table(
        doc,
        ctx["comparison"],
        columns=[
            "model",
            "search_type",
            "validation_f1_macro",
            "test_internal_f1_macro",
            "external_2026_f1_macro",
            "search_time_sec",
            "notes",
        ],
    )

    doc.add_heading("8. Evaluacion interna 2025 y externa 2026", level=1)
    val = final_metric_row(ctx["final"], "validation")
    test = final_metric_row(ctx["final"], "test_internal")
    ext = final_metric_row(ctx["final"], "external_2026_evaluation")
    add_kv_table(
        doc,
        [
            ("f1_macro validation", val.get("f1_macro")),
            ("f1_macro test_internal", test.get("f1_macro")),
            ("f1_macro external_2026_evaluation", ext.get("f1_macro")),
            ("accuracy external_2026_evaluation", ext.get("accuracy")),
            ("f1_weighted external_2026_evaluation", ext.get("f1_weighted")),
        ],
    )

    doc.add_heading("9. Classification reports por clase", level=1)
    for name, report in [
        ("validation", ctx["validation_report"]),
        ("test_internal", ctx["test_report"]),
        ("external_2026_evaluation", ctx["external_report"]),
    ]:
        doc.add_heading(name, level=2)
        add_df_table(doc, report_to_df(report), max_rows=20)

    doc.add_heading("10. Figuras generadas", level=1)
    insert_existing_figures(
        doc,
        [
            "confusion_matrix_knn_test_internal.png",
            "confusion_matrix_knn_external_2026.png",
        ],
    )

    doc.add_heading("11. Artefactos generados", level=1)
    add_kv_table(
        doc,
        [
            ("metrics", artifact_count("metrics")),
            ("logs", artifact_count("logs")),
            ("figures", artifact_count("figures")),
            ("models", artifact_count("models")),
            ("exports", artifact_count("exports")),
            ("reports", artifact_count("reports")),
        ],
    )

    doc.add_heading("12. Limitaciones metodologicas", level=1)
    doc.add_paragraph("KNN es sensible al escalado, dimensionalidad, ruido y clases fronterizas.")
    doc.add_paragraph("El entrenamiento formal es barato, pero la prediccion puede ser costosa en datasets grandes.")
    doc.add_paragraph("operational_state_rule_based procede de reglas operacionales, no de una certificacion externa de planta.")
    doc.add_paragraph("Si el z-score original fue ajustado con todo el periodo, podria existir fuga estadistica leve del escalado.")

    doc.add_heading("13. Valoracion tecnica final", level=1)
    doc.add_paragraph(
        "El modelo KNN es util como comparador metodologico de separabilidad por distancia. "
        "El rendimiento es razonable, pero inferior al candidato principal Random Forest y con mayor coste de prediccion."
    )

    doc.save(BASE_REPORT)


def build_improved_report(ctx: dict) -> None:
    doc = Document()
    set_styles(doc)
    title(doc, "Informe mejorado - KNN operacional", "Analisis critico de resultados, coste y limitaciones")
    doc.add_paragraph(f"Fecha de generacion: {datetime.now().isoformat(timespec='seconds')}")
    doc.add_paragraph(f"Directorio del proyecto: {PROJECT_DIR}")

    add_common_report_sections(doc, ctx)

    doc.add_heading("6. Lectura ejecutiva", level=1)
    tuned = ctx["comparison"][ctx["comparison"].get("model") == "knn_tuned"].iloc[0].to_dict()
    extended = ctx["comparison"][ctx["comparison"].get("model") == "knn_extended_tuned"].iloc[0].to_dict()
    doc.add_paragraph(
        "KNN confirma que existe separabilidad por distancia en el espacio escalado, pero no desplaza a Random Forest "
        "como candidato principal. El GridSearch original ya encontro la misma configuracion que la busqueda ampliada."
    )
    add_kv_table(
        doc,
        [
            ("f1_macro validation KNN tuned", tuned.get("validation_f1_macro")),
            ("f1_macro test_internal KNN tuned", tuned.get("test_internal_f1_macro")),
            ("f1_macro external_2026 KNN tuned", tuned.get("external_2026_f1_macro")),
            ("Tiempo GridSearch original", fmt_time(tuned.get("search_time_sec"))),
            ("Tiempo GridSearch ampliado", fmt_time(extended.get("search_time_sec"))),
            ("Mejora f1_macro validation ampliado vs original", float(extended.get("validation_f1_macro")) - float(tuned.get("validation_f1_macro"))),
        ],
    )

    doc.add_heading("7. Coste-beneficio de la busqueda ampliada", level=1)
    doc.add_paragraph(
        "La busqueda ampliada evaluo 184 combinaciones y 552 ajustes CV con scoring f1_macro. "
        "El coste fue muy alto y no produjo mejora frente al GridSearch original: encontro la misma configuracion "
        "manhattan, n_neighbors=5 y weights=distance."
    )
    add_df_table(
        doc,
        ctx["comparison"],
        columns=[
            "model",
            "search_type",
            "best_params",
            "validation_f1_macro",
            "test_internal_f1_macro",
            "external_2026_f1_macro",
            "search_time_sec",
            "notes",
        ],
    )
    doc.add_paragraph(
        "Decision tecnica: no conviene repetir esta busqueda ampliada como rutina salvo que cambie el dataset, "
        "el objetivo de modelado o la estrategia de reduccion de dimensionalidad."
    )

    doc.add_heading("8. Analisis por clase y estado transient", level=1)
    for split_name, report in [
        ("validation", ctx["validation_report"]),
        ("test_internal", ctx["test_report"]),
        ("external_2026_evaluation", ctx["external_report"]),
    ]:
        label, f1 = worst_class(report)
        doc.add_heading(split_name, level=2)
        add_df_table(doc, report_to_df(report), max_rows=20)
        doc.add_paragraph(f"Peor clase por f1-score: {label} ({fmt(f1)}).")
    doc.add_paragraph(
        "La clase transient debe interpretarse como clase fronteriza. En un enfoque por distancia, los registros de transicion "
        "tienden a quedar cerca de estados running o stopped, por lo que pequenos cambios en hiperparametros no resuelven "
        "por si solos la ambiguedad operacional."
    )

    doc.add_heading("9. Matrices de confusion", level=1)
    doc.add_heading("test_internal", level=2)
    add_df_table(doc, ctx["test_cm"], max_rows=20)
    doc.add_heading("external_2026_evaluation", level=2)
    add_df_table(doc, ctx["external_cm"], max_rows=20)
    insert_existing_figures(
        doc,
        [
            "confusion_matrix_knn_test_internal.png",
            "confusion_matrix_knn_external_2026.png",
            "confusion_matrix_knn_extended_test_internal.png",
            "confusion_matrix_knn_extended_external_2026.png",
        ],
    )

    doc.add_heading("10. Comparacion contextual con Random Forest", level=1)
    if ctx["rf_vs_knn"].empty:
        doc.add_paragraph("No se encontraron metricas de Random Forest para comparacion contextual.")
    else:
        add_df_table(
            doc,
            ctx["rf_vs_knn"],
            columns=["source_model", "model", "split", "accuracy", "f1_macro", "f1_weighted", "predict_time_sec"],
            max_rows=12,
        )
        doc.add_paragraph(
            "Random Forest mantiene mejor equilibrio entre f1_macro, coste de prediccion e interpretabilidad por importancia "
            "de variables. KNN queda como modelo secundario para explicar separabilidad por distancia."
        )

    doc.add_heading("11. Distribucion temporal y lectura de 2026", level=1)
    add_df_table(doc, ctx["class_distribution"], max_rows=40)
    doc.add_paragraph(
        "La evaluacion externa 2026 no debe leerse como un test identico a 2025: la distribucion operacional cambia, "
        "especialmente por el peso de stopped. Por eso la lectura principal debe combinar f1_macro, f1_weighted, matriz "
        "de confusion y conocimiento operacional."
    )

    doc.add_heading("12. Recomendaciones tecnicas", level=1)
    for text in [
        "Mantener KNN como comparador metodologico, no como modelo principal de clasificacion operacional.",
        "No repetir el GridSearch ampliado a 1min salvo que cambie el dataset o se plantee una estrategia nueva.",
        "Si se explora KNN en el futuro, priorizar reduccion de dimensionalidad, seleccion de variables o ventanas especificas para transient.",
        "Documentar el coste de prediccion como limitacion operativa importante.",
        "Mantener 2026 solo como evaluacion externa; no usarlo para seleccionar hiperparametros.",
    ]:
        doc.add_paragraph(text, style="List Bullet")

    doc.add_heading("13. Limitaciones", level=1)
    doc.add_paragraph("KNN depende fuertemente del escalado y de la metrica elegida.")
    doc.add_paragraph("El coste de prediccion crece con el tamano del conjunto de entrenamiento.")
    doc.add_paragraph("transient aparece como clase fronteriza y limita f1_macro.")
    doc.add_paragraph("Las etiquetas rule_based no equivalen a certificacion operacional externa.")

    doc.add_heading("14. Valoracion final mejorada", level=1)
    add_kv_table(
        doc,
        [
            ("Valoracion cualitativa", "Parcialmente viable"),
            ("Uso recomendado", "Comparador metodologico"),
            ("Candidato principal", "No; Random Forest es preferente para clasificacion operacional"),
            ("Resultado de busqueda ampliada", "No rentable; mismo optimo que GridSearch original"),
            ("Principal limitacion", "transient y coste de prediccion"),
        ],
    )

    doc.save(IMPROVED_REPORT)


def write_text_outputs(ctx: dict) -> None:
    comparison = ctx["comparison"]
    tuned = comparison[comparison.get("model") == "knn_tuned"].iloc[0].to_dict()
    extended = comparison[comparison.get("model") == "knn_extended_tuned"].iloc[0].to_dict()
    test_label, test_f1 = worst_class(ctx["test_report"])
    ext_label, ext_f1 = worst_class(ctx["external_report"])

    valuation = [
        "VALORACION TECNICA DEL INFORME - NOTEBOOK 2 KNN",
        "=" * 60,
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        f"Informe base: {BASE_REPORT}",
        f"Informe mejorado: {IMPROVED_REPORT}",
        "",
        "Resumen tecnico:",
        "- Se genero el informe normal y el informe mejorado desde artefactos reales ya existentes.",
        f"- f1_macro validation KNN tuned: {fmt(tuned.get('validation_f1_macro'))}.",
        f"- f1_macro test_internal KNN tuned: {fmt(tuned.get('test_internal_f1_macro'))}.",
        f"- f1_macro external_2026 KNN tuned: {fmt(tuned.get('external_2026_f1_macro'))}.",
        f"- Busqueda original: {fmt_time(tuned.get('search_time_sec'))}.",
        f"- Busqueda ampliada: {fmt_time(extended.get('search_time_sec'))}.",
        "- La busqueda ampliada encontro el mismo optimo y no mejoro las metricas principales.",
        f"- Peor clase test_internal: {test_label} ({fmt(test_f1)}).",
        f"- Peor clase external_2026: {ext_label} ({fmt(ext_f1)}).",
        "",
        "Valoracion:",
        "- Resultado parcialmente viable como contraste comparativo por distancia.",
        "- No se recomienda como candidato principal frente a Random Forest.",
        "- transient y el coste de prediccion son las principales limitaciones.",
    ]
    VALUATION_TXT.write_text("\n".join(valuation) + "\n", encoding="utf-8")

    improvements = [
        "MEJORAS Y SUGERENCIAS - INFORME KNN",
        "=" * 60,
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        f"Informe normal generado: {BASE_REPORT}",
        f"Informe mejorado generado: {IMPROVED_REPORT}",
        "",
        "Mejoras aplicadas al informe mejorado:",
        "- Analisis coste-beneficio de GridSearch original frente a busqueda ampliada.",
        "- Lectura especifica de transient como clase fronteriza.",
        "- Comparacion contextual con Random Forest.",
        "- Lectura de 2026 como evaluacion externa con distribucion distinta.",
        "- Recomendaciones tecnicas sobre no repetir la busqueda ampliada de forma rutinaria.",
        "- Correccion de ubicacion: los nuevos informes se generan en 02_knn_operational_state/reports/.",
        "",
        "Sugerencias futuras:",
        "- Mantener KNN como comparador metodologico.",
        "- Explorar reduccion de dimensionalidad antes de ampliar mas hiperparametros.",
        "- Revisar transient desde la definicion de reglas y ventanas de cambio de estado.",
        "- Documentar siempre el coste de prediccion junto a las metricas.",
        "",
        "Restricciones respetadas:",
        "- No se reentrenaron modelos.",
        "- No se ejecutaron notebooks.",
        "- No se modificaron metricas originales.",
        "- No se inventaron resultados.",
    ]
    IMPROVEMENTS_TXT.write_text("\n".join(improvements) + "\n", encoding="utf-8")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ctx = build_context()
    build_base_report(ctx)
    build_improved_report(ctx)
    write_text_outputs(ctx)
    print(BASE_REPORT)
    print(IMPROVED_REPORT)
    print(VALUATION_TXT)
    print(IMPROVEMENTS_TXT)


if __name__ == "__main__":
    main()
