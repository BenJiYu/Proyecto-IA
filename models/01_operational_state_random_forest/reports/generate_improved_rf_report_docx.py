from datetime import datetime
from pathlib import Path
import json

import pandas as pd
from docx import Document
from docx.shared import Inches


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORT_TITLE = "Informe mejorado de resultados - Random Forest operacional"
OUTPUT_DOCX = "informe_resultados_random_forest_mejorado.docx"
IMPROVEMENTS_TXT = "mejoras_informe_random_forest.txt"
COLAB_RECOMMENDATION_TXT = "recomendacion_colab_random_forest.txt"

SPLIT_LABELS = {
    "validation": "validation",
    "test_internal": "test interno 2025",
    "external_2026_evaluation": "evaluacion externa 2026",
}


def load_json(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_text(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    return path.read_text(encoding="utf-8", errors="replace")


def load_csv(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    return pd.read_csv(path)


def list_files(subdir):
    folder = PROJECT_DIR / subdir
    if not folder.exists():
        return []
    return sorted([p for p in folder.rglob("*") if p.is_file()])


def fmt_value(value, digits=6):
    if value is None:
        return "No disponible"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    try:
        if pd.isna(value):
            return "No disponible"
    except TypeError:
        pass
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def pct(value):
    if value is None:
        return "No disponible"
    return f"{100 * float(value):.2f}%"


def add_kv_table(doc, rows):
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "Campo"
    table.rows[0].cells[1].text = "Valor"
    for key, value in rows:
        cells = table.add_row().cells
        cells[0].text = str(key)
        cells[1].text = fmt_value(value)


def add_dataframe_table(doc, df, max_rows=30, max_cols=None):
    if df is None or df.empty:
        doc.add_paragraph("No disponible en los artefactos generados.")
        return
    shown = df.head(max_rows).copy()
    if max_cols is not None:
        shown = shown.iloc[:, :max_cols]
    table = doc.add_table(rows=1, cols=len(shown.columns))
    table.style = "Table Grid"
    for idx, column in enumerate(shown.columns):
        table.rows[0].cells[idx].text = str(column)
    for _, row in shown.iterrows():
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = fmt_value(value)
    if len(df) > max_rows:
        doc.add_paragraph(
            f"Tabla truncada a {max_rows} filas. Archivo completo disponible en metrics/."
        )


def metric_value(df, split, metric):
    if df is None or df.empty or "split" not in df.columns:
        return None
    rows = df[df["split"] == split]
    if rows.empty or metric not in rows.columns:
        return None
    value = rows.iloc[0][metric]
    return None if pd.isna(value) else float(value)


def report_to_df(report_json):
    if not report_json:
        return pd.DataFrame()
    rows = []
    for label, payload in report_json.items():
        if label == "accuracy":
            continue
        if not isinstance(payload, dict):
            continue
        row_type = "summary" if label in {"macro avg", "weighted avg"} else "class"
        rows.append(
            {
                "label": label,
                "type": row_type,
                "precision": payload.get("precision"),
                "recall": payload.get("recall"),
                "f1_score": payload.get("f1-score"),
                "support": payload.get("support"),
            }
        )
    return pd.DataFrame(rows)


def class_rows(report_df):
    if report_df is None or report_df.empty:
        return pd.DataFrame()
    return report_df[report_df["type"] == "class"].copy()


def summarize_report(report_df):
    cls = class_rows(report_df)
    if cls.empty:
        return {
            "worst_label": None,
            "worst_f1": None,
            "best_label": None,
            "best_f1": None,
            "transient_f1": None,
        }
    worst = cls.sort_values("f1_score", ascending=True).iloc[0]
    best = cls.sort_values("f1_score", ascending=False).iloc[0]
    transient = cls[cls["label"] == "transient"]
    return {
        "worst_label": worst["label"],
        "worst_f1": float(worst["f1_score"]),
        "best_label": best["label"],
        "best_f1": float(best["f1_score"]),
        "transient_f1": None if transient.empty else float(transient.iloc[0]["f1_score"]),
    }


def build_distribution_summary(class_distribution):
    if class_distribution is None or class_distribution.empty:
        return pd.DataFrame()
    pivot = class_distribution.pivot_table(
        index="class",
        columns="split",
        values="share",
        aggfunc="first",
    ).fillna(0.0)
    for col in pivot.columns:
        pivot[col] = pivot[col].map(lambda x: round(float(x), 6))
    return pivot.reset_index()


def compare_metric_rows(baseline_metrics, tuned_metrics):
    rows = []
    for split in ["validation", "test_internal", "external_2026_evaluation"]:
        for metric in ["accuracy", "f1_macro", "f1_weighted"]:
            baseline = metric_value(baseline_metrics, split, metric)
            tuned = metric_value(tuned_metrics, split, metric)
            rows.append(
                {
                    "split": split,
                    "metric": metric,
                    "baseline": baseline,
                    "tuned": tuned,
                    "delta_tuned_minus_baseline": None
                    if baseline is None or tuned is None
                    else tuned - baseline,
                }
            )
    return pd.DataFrame(rows)


def summarize_temporal_resolution(temporal_comparison):
    if temporal_comparison is None or temporal_comparison.empty:
        return pd.DataFrame()
    base = temporal_comparison.drop_duplicates("temporal_resolution")[
        ["temporal_resolution", "n_rows_total", "train_time_sec"]
    ].copy()
    for split in ["validation", "test_internal", "external_2026_evaluation"]:
        split_df = temporal_comparison[temporal_comparison["split"] == split][
            ["temporal_resolution", "accuracy", "f1_macro", "f1_weighted"]
        ].copy()
        split_df = split_df.rename(
            columns={
                "accuracy": f"accuracy_{split}",
                "f1_macro": f"f1_macro_{split}",
                "f1_weighted": f"f1_weighted_{split}",
            }
        )
        base = base.merge(split_df, on="temporal_resolution", how="left")
    order = ["1min", "2min", "5min", "10min", "30min", "1h", "2h", "6h", "12h", "1d"]
    base["order"] = base["temporal_resolution"].map({value: idx for idx, value in enumerate(order)})
    base = base.sort_values("order").drop(columns="order")
    ref = base[base["temporal_resolution"] == "1min"]
    if not ref.empty:
        ref = ref.iloc[0]
        base["relative_train_time_vs_1min"] = base["train_time_sec"] / ref["train_time_sec"]
        base["train_time_reduction_vs_1min"] = 1.0 - base["relative_train_time_vs_1min"]
        base["f1_macro_loss_vs_1min_test_internal"] = (
            ref["f1_macro_test_internal"] - base["f1_macro_test_internal"]
        )
    return base


def choose_colab_resolution(temporal_summary):
    if temporal_summary is None or temporal_summary.empty:
        return None, "No hay datos de comparacion temporal."
    ref_rows = temporal_summary[temporal_summary["temporal_resolution"] == "1min"]
    if ref_rows.empty:
        return None, "No existe referencia 1min en la comparacion temporal."
    ref = ref_rows.iloc[0]
    candidates = temporal_summary.copy()
    candidates = candidates[candidates["temporal_resolution"] != "1min"]
    if candidates.empty:
        return None, "No hay resoluciones alternativas."

    # Prefer a large time reduction while keeping internal f1_macro close to 1min.
    candidates["abs_f1_delta_test"] = (
        candidates["f1_macro_test_internal"] - ref["f1_macro_test_internal"]
    )
    close = candidates[
        (candidates["relative_train_time_vs_1min"] <= 0.20)
        & (candidates["abs_f1_delta_test"] >= -0.01)
        & (candidates["n_rows_total"] >= 50000)
    ].copy()
    if not close.empty:
        preferred_order = ["10min", "5min", "2min", "30min"]
        close["rank"] = close["temporal_resolution"].map(
            {value: idx for idx, value in enumerate(preferred_order)}
        ).fillna(99)
        row = close.sort_values(["rank", "relative_train_time_vs_1min"]).iloc[0]
        return row, "Mantiene f1_macro test_internal cercano a 1min y reduce claramente el tiempo."

    row = candidates.sort_values("f1_macro_test_internal", ascending=False).iloc[0]
    return row, "Seleccion alternativa por mayor f1_macro test_internal entre resoluciones no 1min."


def artifact_presence():
    required = [
        "metrics/rf_final_metrics.csv",
        "metrics/rf_tuned_metrics.csv",
        "metrics/rf_baseline_metrics.csv",
        "metrics/class_distribution.csv",
        "metrics/split_distribution.csv",
        "metrics/rf_final_classification_report_validation.json",
        "metrics/rf_final_classification_report_test_internal.json",
        "metrics/rf_final_classification_report_external_2026_evaluation.json",
        "metrics/rf_temporal_resolution_comparison.csv",
        "logs/execution_log.json",
        "logs/environment_info.json",
        "figures/confusion_matrix_rf_test_internal.png",
        "figures/confusion_matrix_rf_external_2026.png",
        "figures/feature_importance_rf.png",
    ]
    rows = []
    for rel in required:
        path = PROJECT_DIR / rel
        rows.append({"artifact": rel, "exists": path.exists(), "size_bytes": path.stat().st_size if path.exists() else None})
    return pd.DataFrame(rows)


def add_artifact_list(doc):
    for group in ["metrics", "logs", "figures", "models", "exports", "reports"]:
        doc.add_paragraph(group + ":")
        files = list_files(group)
        if group == "reports":
            files = [p for p in files if p.name != OUTPUT_DOCX]
        if not files:
            doc.add_paragraph("No se encontraron archivos.")
            continue
        for path in files:
            doc.add_paragraph(str(path.relative_to(PROJECT_DIR)), style="List Bullet")


def write_colab_recommendation(path, row, reason, temporal_summary):
    lines = [
        "RECOMENDACION DE RESOLUCION TEMPORAL PARA COLAB - RANDOM FOREST",
        "=" * 70,
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        "",
    ]
    ref = None
    if temporal_summary is not None and not temporal_summary.empty:
        ref_rows = temporal_summary[temporal_summary["temporal_resolution"] == "1min"]
        if not ref_rows.empty:
            ref = ref_rows.iloc[0]
    if row is None or ref is None:
        lines.extend(
            [
                "Resolucion recomendada: no concluyente",
                f"Motivo: {reason}",
            ]
        )
    else:
        reduction = 1.0 - float(row["relative_train_time_vs_1min"])
        lines.extend(
            [
                f"Resolucion recomendada: {row['temporal_resolution']}",
                f"Motivo: {reason}",
                f"f1_macro_test_internal 1min: {ref['f1_macro_test_internal']:.6f}",
                f"f1_macro_test_internal recomendada: {row['f1_macro_test_internal']:.6f}",
                f"tiempo_entrenamiento 1min: {ref['train_time_sec']:.6f} s",
                f"tiempo_entrenamiento recomendada: {row['train_time_sec']:.6f} s",
                f"reduccion aproximada de tiempo: {100 * reduction:.2f}%",
                "",
                "Advertencias:",
                "- Esta recomendacion se basa en los artefactos de la prueba temporal existente.",
                "- 2026 no se usa para seleccionar modelo ni resolucion.",
                "- Resoluciones muy gruesas pueden tener menos estabilidad estadistica aunque reduzcan el tiempo.",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_improvements_summary(path, missing, output_docx, colab_path):
    lines = [
        "MEJORAS INCORPORADAS AL INFORME RANDOM FOREST",
        "=" * 70,
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        f"Nuevo informe: {output_docx}",
        f"Recomendacion Colab: {colab_path}",
        "",
        "Apartados anadidos o ampliados:",
        "- Resumen ejecutivo.",
        "- Analisis de distribucion de clases por split.",
        "- Analisis por clase a partir de classification_report.",
        "- Coste-beneficio entre baseline y modelo optimizado.",
        "- Interpretacion especifica de la evaluacion externa 2026.",
        "- Analisis de resolucion temporal con tabla derivada.",
        "- Recomendacion de resolucion temporal para Colab.",
        "- Interpretacion de feature importance.",
        "- Lectura de matrices de confusion disponibles.",
        "- Valoracion tecnica final ampliada.",
        "",
        "Archivos usados:",
        "- metrics/class_distribution.csv",
        "- metrics/split_distribution.csv",
        "- metrics/rf_baseline_metrics.csv",
        "- metrics/rf_tuned_metrics.csv",
        "- metrics/rf_final_metrics.csv",
        "- metrics/rf_final_classification_report_*.json",
        "- metrics/rf_temporal_resolution_comparison.csv",
        "- metrics/feature_importance_rf.csv",
        "- logs/environment_info.json",
        "- logs/execution_log.json",
        "- logs/model_selection.json",
        "- figures/*.png",
        "- reports/notebook_summary.txt",
        "- reports/rf_temporal_resolution_summary.txt",
        "",
        "Limitaciones de la mejora:",
        "- No se ha reentrenado el modelo.",
        "- No se han modificado metricas originales.",
        "- Las conclusiones dependen exclusivamente de artefactos ya generados.",
        "- La evaluacion 2026 se interpreta como externa y no como test normal.",
        "",
        "Artefactos faltantes:",
    ]
    if missing.empty:
        lines.append("- Ninguno entre los artefactos criticos validados.")
    else:
        for artifact in missing["artifact"].tolist():
            lines.append(f"- {artifact}")
    path.write_text("\n".join(lines), encoding="utf-8")


def add_figures(doc):
    comments = {
        "confusion_matrix_rf_test_internal.png": "Matriz de confusion del test interno 2025.",
        "confusion_matrix_rf_external_2026.png": "Matriz de confusion de la evaluacion externa 2026.",
        "feature_importance_rf.png": "Importancia predictiva de variables en Random Forest.",
        "rf_temporal_resolution_accuracy_vs_train_time.png": "Accuracy frente a tiempo de entrenamiento por resolucion.",
        "rf_temporal_resolution_f1_macro_vs_train_time.png": "f1_macro frente a tiempo de entrenamiento por resolucion.",
        "rf_temporal_resolution_f1_weighted_vs_train_time.png": "f1_weighted frente a tiempo de entrenamiento por resolucion.",
        "rf_temporal_resolution_rows_vs_train_time.png": "Filas totales frente a tiempo de entrenamiento por resolucion.",
    }
    for fig in [p for p in list_files("figures") if p.suffix.lower() == ".png"]:
        doc.add_paragraph(fig.name)
        doc.add_paragraph(comments.get(fig.name, "Figura generada por el notebook."))
        try:
            doc.add_picture(str(fig), width=Inches(6.0))
        except Exception as exc:
            doc.add_paragraph(f"No se pudo insertar la figura: {exc}")


def build_report():
    reports_dir = PROJECT_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    presence = artifact_presence()
    missing = presence[presence["exists"] == False].copy()  # noqa: E712

    environment = load_json(PROJECT_DIR / "logs" / "environment_info.json")
    execution_log = load_json(PROJECT_DIR / "logs" / "execution_log.json")
    dataset_validation = load_json(PROJECT_DIR / "logs" / "dataset_validation.json")
    split_info = load_json(PROJECT_DIR / "logs" / "split_info.json")
    temporal_log = load_json(PROJECT_DIR / "logs" / "temporal_resolution_log.json")
    model_selection = load_json(PROJECT_DIR / "logs" / "model_selection.json")
    rf_best_hyperparameters = load_json(PROJECT_DIR / "metrics" / "rf_best_hyperparameters.json")
    notebook_summary = read_text(PROJECT_DIR / "reports" / "notebook_summary.txt")
    temporal_resolution_summary = read_text(PROJECT_DIR / "reports" / "rf_temporal_resolution_summary.txt")

    class_distribution = load_csv(PROJECT_DIR / "metrics" / "class_distribution.csv")
    split_distribution = load_csv(PROJECT_DIR / "metrics" / "split_distribution.csv")
    baseline_metrics = load_csv(PROJECT_DIR / "metrics" / "rf_baseline_metrics.csv")
    tuned_metrics = load_csv(PROJECT_DIR / "metrics" / "rf_tuned_metrics.csv")
    final_metrics = load_csv(PROJECT_DIR / "metrics" / "rf_final_metrics.csv")
    temporal_comparison = load_csv(PROJECT_DIR / "metrics" / "rf_temporal_resolution_comparison.csv")
    feature_importance = load_csv(PROJECT_DIR / "metrics" / "feature_importance_rf.csv")

    reports = {
        "validation": report_to_df(load_json(PROJECT_DIR / "metrics" / "rf_final_classification_report_validation.json")),
        "test_internal": report_to_df(load_json(PROJECT_DIR / "metrics" / "rf_final_classification_report_test_internal.json")),
        "external_2026_evaluation": report_to_df(
            load_json(PROJECT_DIR / "metrics" / "rf_final_classification_report_external_2026_evaluation.json")
        ),
    }
    report_summaries = {split: summarize_report(df) for split, df in reports.items()}

    distribution_summary = build_distribution_summary(class_distribution)
    cost_benefit = compare_metric_rows(baseline_metrics, tuned_metrics)
    temporal_summary = summarize_temporal_resolution(temporal_comparison)
    recommended_row, recommendation_reason = choose_colab_resolution(temporal_summary)

    doc = Document()
    doc.add_heading(REPORT_TITLE, level=0)
    doc.add_paragraph(f"Fecha de generacion: {datetime.now().isoformat(timespec='seconds')}")
    doc.add_paragraph(f"Proyecto: {PROJECT_DIR.name}")
    doc.add_paragraph(f"Ruta del proyecto: {PROJECT_DIR}")
    doc.add_paragraph("Tipo de modelo: clasificacion supervisada")

    val_f1 = metric_value(final_metrics, "validation", "f1_macro")
    test_f1 = metric_value(final_metrics, "test_internal", "f1_macro")
    ext_f1 = metric_value(final_metrics, "external_2026_evaluation", "f1_macro")
    train_time_baseline = None if baseline_metrics is None else float(baseline_metrics["train_time_sec"].iloc[0])
    train_time_tuned = None if tuned_metrics is None else float(tuned_metrics["train_time_sec"].iloc[0])
    time_ratio = None if not train_time_baseline or not train_time_tuned else train_time_tuned / train_time_baseline

    doc.add_heading("1. Resumen ejecutivo", level=1)
    add_kv_table(
        doc,
        [
            ("Modelo final", model_selection.get("selected_model_name") if model_selection else "No disponible"),
            ("f1_macro validation", val_f1),
            ("f1_macro test interno 2025", test_f1),
            ("f1_macro evaluacion externa 2026", ext_f1),
            ("Principal clase problematica test interno", report_summaries["test_internal"]["worst_label"]),
            ("f1 clase problematica test interno", report_summaries["test_internal"]["worst_f1"]),
            ("Coste relativo optimizacion vs baseline", None if time_ratio is None else f"{time_ratio:.2f}x"),
            ("Resolucion recomendada Colab", None if recommended_row is None else recommended_row["temporal_resolution"]),
            ("Valoracion final", "Viable con cautela"),
        ],
    )
    doc.add_paragraph(
        "El resultado es solido para las clases running y stopped, pero el rendimiento en "
        "transient penaliza el f1_macro. La evaluacion 2026 es alta, aunque debe leerse "
        "como externa y condicionada por una distribucion de clases distinta."
    )

    doc.add_heading("2. Validacion de artefactos", level=1)
    add_dataframe_table(doc, presence, max_rows=40)
    if not missing.empty:
        doc.add_paragraph("Hay artefactos faltantes; se omiten los apartados afectados.")

    doc.add_heading("3. Objetivo del modelo", level=1)
    doc.add_paragraph(
        "Entrenar y evaluar un RandomForestClassifier para clasificar "
        "operational_state_rule_based a partir de variables operativas escaladas. "
        "El modelo reproduce una etiqueta derivada por reglas y no certifica estados reales de planta."
    )

    doc.add_heading("4. Dataset utilizado", level=1)
    rows = []
    if dataset_validation:
        rows.extend(
            [
                ("Filas dataset", dataset_validation.get("n_rows")),
                ("Columnas dataset", dataset_validation.get("n_columns")),
                ("Timestamp minimo", dataset_validation.get("timestamp_min")),
                ("Timestamp maximo", dataset_validation.get("timestamp_max")),
            ]
        )
    if temporal_log:
        rows.extend(
            [
                ("Resolucion temporal ejecutada", temporal_log.get("temporal_resolution")),
                ("Filas antes de resolucion", temporal_log.get("n_rows_before")),
                ("Filas despues de resolucion", temporal_log.get("n_rows_after")),
            ]
        )
    add_kv_table(doc, rows or [("Dataset", "No disponible en los artefactos generados")])

    doc.add_heading("5. Configuracion de ejecucion", level=1)
    if environment:
        add_kv_table(
            doc,
            [
                ("Python", environment.get("python")),
                ("Plataforma", environment.get("platform")),
                ("CPU", environment.get("processor")),
                ("RAM total GB", environment.get("ram_total_gb")),
                ("GPU detectada", environment.get("gpu_detected")),
                ("GPU nota", environment.get("gpu_note")),
                ("pandas", environment.get("pandas")),
                ("numpy", environment.get("numpy")),
                ("sklearn", environment.get("sklearn")),
            ],
        )
    else:
        doc.add_paragraph("No disponible en los artefactos generados.")

    doc.add_heading("6. Preparacion de datos y split temporal", level=1)
    doc.add_paragraph(
        "El split es temporal. El periodo 2026 se reserva como evaluacion externa y no se usa "
        "para entrenar, optimizar hiperparametros ni seleccionar el modelo final."
    )
    add_dataframe_table(doc, split_distribution)
    if split_info:
        add_kv_table(doc, [("Conteos por split", split_info.get("counts"))])

    doc.add_heading("7. Analisis de distribucion de clases", level=1)
    doc.add_paragraph("Distribucion original por split:")
    add_dataframe_table(doc, class_distribution, max_rows=40)
    doc.add_paragraph("Resumen ancho de proporciones por clase:")
    add_dataframe_table(doc, distribution_summary, max_rows=20)
    if class_distribution is not None:
        stopped_2026 = class_distribution[
            (class_distribution["split"] == "external_2026_evaluation")
            & (class_distribution["class"] == "stopped")
        ]
        stopped_validation = class_distribution[
            (class_distribution["split"] == "validation") & (class_distribution["class"] == "stopped")
        ]
        transient_test = class_distribution[
            (class_distribution["split"] == "test_internal") & (class_distribution["class"] == "transient")
        ]
        doc.add_paragraph(
            "La distribucion cambia de forma relevante entre splits. En train hay presencia de "
            "los tres estados running y tambien stopped/transient; validation y test_internal "
            "presentan menos stopped, y external_2026_evaluation concentra una proporcion alta de stopped."
        )
        if not stopped_2026.empty:
            doc.add_paragraph(
                f"En 2026, stopped representa {pct(stopped_2026.iloc[0]['share'])} "
                f"({int(stopped_2026.iloc[0]['n_rows'])} filas). Este peso puede elevar accuracy "
                "y f1_weighted si la clase esta bien separada."
            )
        if not stopped_validation.empty:
            doc.add_paragraph(
                f"En validation, stopped representa solo {pct(stopped_validation.iloc[0]['share'])}; "
                "por tanto 2026 no debe leerse como un test normal con distribucion equivalente."
            )
        if not transient_test.empty:
            doc.add_paragraph(
                f"En test_internal, transient representa {pct(transient_test.iloc[0]['share'])}; "
                "al ser una clase minoritaria y transitoria puede afectar especialmente al f1_macro."
            )

    doc.add_heading("8. Modelo e hiperparametros", level=1)
    add_kv_table(
        doc,
        [
            ("Baseline", "RandomForestClassifier con configuracion base del notebook"),
            ("Optimizacion", "RandomizedSearchCV"),
            ("Metrica de seleccion", "f1_macro"),
            ("Modelo final seleccionado", model_selection.get("selected_model_name") if model_selection else None),
            ("Regla de seleccion", model_selection.get("selection_rule") if model_selection else None),
            ("Mejores hiperparametros", rf_best_hyperparameters.get("best_params") if rf_best_hyperparameters else None),
            ("Mejor f1_macro CV", rf_best_hyperparameters.get("best_score_f1_macro_cv") if rf_best_hyperparameters else None),
        ],
    )

    doc.add_heading("9. Metricas globales", level=1)
    doc.add_paragraph("Metricas baseline:")
    add_dataframe_table(doc, baseline_metrics)
    doc.add_paragraph("Metricas modelo optimizado:")
    add_dataframe_table(doc, tuned_metrics)
    doc.add_paragraph("Metricas modelo final:")
    add_dataframe_table(doc, final_metrics)

    doc.add_heading("10. Analisis por clase", level=1)
    for split, report_df in reports.items():
        doc.add_heading(SPLIT_LABELS[split], level=2)
        doc.add_paragraph("Clases reales:")
        add_dataframe_table(doc, class_rows(report_df), max_rows=20)
        doc.add_paragraph("Promedios del classification_report:")
        add_dataframe_table(doc, report_df[report_df["type"] == "summary"] if not report_df.empty else None)
        summary = report_summaries[split]
        doc.add_paragraph(
            f"Peor clase por f1-score: {fmt_value(summary['worst_label'])} "
            f"({fmt_value(summary['worst_f1'])}). Mejor clase: {fmt_value(summary['best_label'])} "
            f"({fmt_value(summary['best_f1'])})."
        )
    doc.add_paragraph(
        "La clase transient es la principal fuente de penalizacion del f1_macro, especialmente "
        "en test_internal. En external_2026_evaluation mejora respecto al test interno, pero "
        "este periodo tiene una distribucion distinta y no debe interpretarse como test normal."
    )

    doc.add_heading("11. Coste-beneficio de la optimizacion", level=1)
    add_dataframe_table(doc, cost_benefit, max_rows=30)
    if train_time_baseline is not None and train_time_tuned is not None:
        add_kv_table(
            doc,
            [
                ("Tiempo entrenamiento baseline", f"{train_time_baseline:.3f} s"),
                ("Tiempo busqueda/optimizacion", f"{train_time_tuned:.3f} s"),
                ("Coste relativo", f"{time_ratio:.2f}x" if time_ratio is not None else None),
                ("Delta f1_macro validation", metric_value(tuned_metrics, "validation", "f1_macro") - metric_value(baseline_metrics, "validation", "f1_macro")),
                ("Delta f1_macro test_internal", metric_value(tuned_metrics, "test_internal", "f1_macro") - metric_value(baseline_metrics, "test_internal", "f1_macro")),
                ("Delta f1_macro external_2026", metric_value(tuned_metrics, "external_2026_evaluation", "f1_macro") - metric_value(baseline_metrics, "external_2026_evaluation", "f1_macro")),
            ],
        )
        doc.add_paragraph(
            "La optimizacion mejora f1_macro en validation y test_internal, pero con un coste temporal "
            "muy superior al baseline. En 2026 el tuned empeora ligeramente frente al baseline; esto "
            "no cambia la seleccion porque 2026 no se usa para elegir modelo."
        )

    doc.add_heading("12. Interpretacion de la evaluacion externa 2026", level=1)
    add_dataframe_table(doc, final_metrics[final_metrics["split"] == "external_2026_evaluation"] if final_metrics is not None else None)
    doc.add_paragraph(
        "El resultado en 2026 es alto, pero debe interpretarse considerando la diferencia de "
        "distribucion de clases y el caracter externo del periodo. Una metrica alta en 2026 no "
        "implica necesariamente que el modelo generalice mejor que en 2025."
    )
    if ext_f1 is not None and test_f1 is not None:
        doc.add_paragraph(
            f"f1_macro test_internal es {test_f1:.6f}, mientras que f1_macro external_2026_evaluation "
            f"es {ext_f1:.6f}. La diferencia debe leerse junto con el peso de stopped en 2026."
        )

    doc.add_heading("13. Analisis de resolucion temporal", level=1)
    add_dataframe_table(
        doc,
        temporal_summary[
            [
                "temporal_resolution",
                "n_rows_total",
                "train_time_sec",
                "f1_macro_validation",
                "f1_macro_test_internal",
                "f1_macro_external_2026_evaluation",
                "relative_train_time_vs_1min",
                "f1_macro_loss_vs_1min_test_internal",
            ]
        ]
        if temporal_summary is not None and not temporal_summary.empty
        else None,
        max_rows=20,
    )
    if temporal_resolution_summary:
        doc.add_paragraph("Resumen textual generado por el notebook:")
        for line in temporal_resolution_summary.splitlines()[:80]:
            doc.add_paragraph(line)

    doc.add_heading("14. Recomendacion de resolucion temporal para Colab", level=1)
    if recommended_row is None:
        doc.add_paragraph("Recomendacion no concluyente con los artefactos disponibles.")
    else:
        doc.add_paragraph(
            f"Resolucion recomendada: {recommended_row['temporal_resolution']}. "
            f"Motivo: {recommendation_reason}"
        )
        add_kv_table(
            doc,
            [
                ("f1_macro_test_internal 1min", metric_value(temporal_comparison, "test_internal", "f1_macro") if False else temporal_summary[temporal_summary["temporal_resolution"] == "1min"].iloc[0]["f1_macro_test_internal"]),
                ("f1_macro_test_internal recomendada", recommended_row["f1_macro_test_internal"]),
                ("train_time 1min", temporal_summary[temporal_summary["temporal_resolution"] == "1min"].iloc[0]["train_time_sec"]),
                ("train_time recomendada", recommended_row["train_time_sec"]),
                ("Reduccion tiempo aprox.", pct(recommended_row["train_time_reduction_vs_1min"])),
            ],
        )
        doc.add_paragraph(
            "30min puede ser una opcion ligera para pruebas rapidas, pero tiene menos filas y peor "
            "lectura externa 2026. Para una ejecucion Colab razonablemente segura, 10min ofrece "
            "un equilibrio mas conservador."
        )

    doc.add_heading("15. Interpretacion de variables importantes", level=1)
    add_dataframe_table(doc, feature_importance.head(15) if feature_importance is not None else None, max_rows=15)
    doc.add_paragraph(
        "La importancia de variables en Random Forest es predictiva, no causal. Debe interpretarse "
        "como contribucion relativa del modelo entrenado a la separacion de la etiqueta rule_based."
    )

    doc.add_heading("16. Figuras y matrices de confusion", level=1)
    test_cm_csv = load_csv(PROJECT_DIR / "figures" / "confusion_matrix_rf_test_internal.csv")
    external_cm_csv = load_csv(PROJECT_DIR / "figures" / "confusion_matrix_rf_external_2026.csv")
    doc.add_paragraph("Matriz de confusion test interno 2025 en CSV:")
    add_dataframe_table(doc, test_cm_csv, max_rows=20)
    doc.add_paragraph("Matriz de confusion evaluacion externa 2026 en CSV:")
    add_dataframe_table(doc, external_cm_csv, max_rows=20)
    add_figures(doc)

    doc.add_heading("17. Analisis de tiempos y recursos", level=1)
    rows = []
    if execution_log:
        for event in execution_log:
            stage = event.get("stage", "")
            details = event.get("details", {})
            if stage.endswith("_finished") and "duration_sec" in details:
                rows.append((stage.replace("_finished", ""), f"{details['duration_sec']:.3f} s"))
    add_kv_table(doc, rows or [("Tiempos", "No disponibles")])

    doc.add_heading("18. Artefactos generados", level=1)
    add_artifact_list(doc)

    doc.add_heading("19. Limitaciones metodologicas", level=1)
    doc.add_paragraph("La etiqueta operational_state_rule_based es derivada por reglas, no una verdad certificada de planta.")
    doc.add_paragraph("El modelo puede reproducir sesgos o simplificaciones de esas reglas.")
    doc.add_paragraph("La clase transient presenta menor rendimiento y penaliza el f1_macro.")
    doc.add_paragraph("La evaluacion 2026 tiene distribucion de clases distinta y debe leerse como externa.")
    doc.add_paragraph("Si el z-score fue ajustado con todo el periodo, puede existir fuga estadistica del escalado.")

    doc.add_heading("20. Valoracion tecnica final ampliada", level=1)
    validation_test_gap = None if val_f1 is None or test_f1 is None else val_f1 - test_f1
    add_kv_table(
        doc,
        [
            ("Valoracion cualitativa", "Viable con cautela"),
            ("f1_macro validation", val_f1),
            ("f1_macro test_internal", test_f1),
            ("f1_macro external_2026", ext_f1),
            ("Diferencia validation - test_internal", validation_test_gap),
            ("Clase mas limitante", "transient"),
            ("Coste-beneficio optimizacion", "Mejora f1_macro interno con coste temporal alto"),
            ("Resolucion Colab recomendada", None if recommended_row is None else recommended_row["temporal_resolution"]),
        ],
    )
    doc.add_paragraph(
        "La valoracion es viable con cautela: el modelo es util para reproducir la segmentacion "
        "operacional definida por reglas, pero la interpretacion debe reconocer el peor rendimiento "
        "en transient, el coste de optimizacion y la diferencia de distribucion en 2026."
    )

    doc.add_heading("21. Conclusion", level=1)
    doc.add_paragraph(
        "El informe mejorado confirma que Random Forest es el enfoque supervisado mas solido entre "
        "los analizados hasta ahora, especialmente para estados running y stopped. La clase transient "
        "sigue siendo la principal limitacion. Para ejecuciones en Colab, la resolucion 10min aparece "
        "como equilibrio razonable entre coste y estabilidad, mientras que 1min queda como referencia "
        "final si el coste computacional no es critico."
    )

    if notebook_summary:
        doc.add_heading("Anexo. Resumen generado por el notebook", level=1)
        for line in notebook_summary.splitlines()[:140]:
            doc.add_paragraph(line)

    output_path = reports_dir / OUTPUT_DOCX
    doc.save(output_path)

    colab_path = reports_dir / COLAB_RECOMMENDATION_TXT
    write_colab_recommendation(colab_path, recommended_row, recommendation_reason, temporal_summary)

    improvements_path = reports_dir / IMPROVEMENTS_TXT
    write_improvements_summary(improvements_path, missing, output_path, colab_path)

    print(output_path)
    print(improvements_path)
    print(colab_path)


if __name__ == "__main__":
    build_report()
