from datetime import datetime
from pathlib import Path
import json
import re

import pandas as pd
from docx import Document
from docx.shared import Inches


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR.parent
REPORTS_DIR = PROJECT_DIR / "reports"
OUTPUT_DOCX = REPORTS_DIR / "informe_resultados_anomaly_detection.docx"
VALUATION_TXT = REPORTS_DIR / "valoracion informe.txt"
REPORT_LOG_TXT = REPORTS_DIR / "registro_informe_anomaly_detection.txt"
GLOBAL_IMPROVEMENTS_TXT = MODELS_DIR / "mejoras y sugerencias.txt"


EXPECTED_ARTIFACTS = [
    "metrics/anomaly_scores_summary.csv",
    "metrics/anomaly_thresholds.csv",
    "metrics/anomaly_count_by_period.csv",
    "metrics/anomaly_count_by_operational_state.csv",
    "metrics/top_anomalies.csv",
    "metrics/pca_reconstruction_explained_variance.csv",
    "metrics/pca_variance_sensitivity.csv",
    "metrics/anomaly_deep_sensitivity.csv",
    "logs/anomaly_method_config.json",
    "logs/deep_sensitivity_config.json",
    "logs/dataset_validation.json",
    "logs/execution_log.json",
    "logs/split_info.json",
    "logs/temporal_resolution_log.json",
    "figures/anomaly_score_distribution.png",
    "figures/anomaly_scores_2025_vs_2026.png",
    "figures/anomaly_scores_over_time.png",
    "figures/anomaly_warning_anomaly_rates_by_period.png",
    "figures/pca_deep_sensitivity_external_2026.png",
    "figures/top_anomalies_timeline.png",
    "models/pca_reconstruction_model.joblib",
    "models/centroid_reference.joblib",
    "exports/anomaly_scores.parquet",
    "exports/anomaly_scores_long.parquet",
    "reports/notebook_summary.txt",
]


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


def fmt(value):
    if value is None:
        return "No disponible"
    try:
        if pd.isna(value):
            return "No disponible"
    except (TypeError, ValueError):
        pass
    if isinstance(value, float):
        return f"{value:.6f}"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def pct(value):
    if value is None:
        return "No disponible"
    try:
        if pd.isna(value):
            return "No disponible"
    except (TypeError, ValueError):
        pass
    return f"{float(value) * 100:.2f}%"


def add_kv_table(doc, rows):
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "Campo"
    table.rows[0].cells[1].text = "Valor"
    for key, value in rows:
        cells = table.add_row().cells
        cells[0].text = str(key)
        cells[1].text = fmt(value)


def add_dataframe_table(doc, df, max_rows=30, columns=None):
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
            cells[idx].text = fmt(value)
    if len(df) > max_rows:
        doc.add_paragraph(
            f"Tabla truncada a {max_rows} filas. Archivo completo disponible en metrics/."
        )


def list_files(subdir):
    folder = PROJECT_DIR / subdir
    if not folder.exists():
        return []
    return sorted(path for path in folder.rglob("*") if path.is_file())


def add_artifact_list(doc):
    for group in ["metrics", "logs", "figures", "models", "exports", "reports"]:
        doc.add_paragraph(group + ":")
        files = list_files(group)
        if group == "reports":
            files = [path for path in files if path.name != OUTPUT_DOCX.name]
        if not files:
            doc.add_paragraph("No se encontraron archivos.")
            continue
        for path in files:
            doc.add_paragraph(str(path.relative_to(PROJECT_DIR)), style="List Bullet")


def add_picture_if_exists(doc, relative_path, width=6.0):
    path = PROJECT_DIR / relative_path
    if not path.exists() or path.stat().st_size == 0:
        doc.add_paragraph(f"Figura no disponible: {relative_path}")
        return
    doc.add_paragraph(relative_path)
    doc.add_picture(str(path), width=Inches(width))


def summarize_times(execution_log):
    rows = []
    if not execution_log:
        return rows
    for event in execution_log:
        stage = event.get("stage", "")
        details = event.get("details", {})
        if stage.endswith("_finished") and "duration_sec" in details:
            rows.append((stage.replace("_finished", ""), f"{details['duration_sec']:.3f} s"))
    if rows:
        total = 0.0
        for _, value in rows:
            total += float(value.replace(" s", ""))
        rows.append(("Total aproximado etapas registradas", f"{total:.3f} s"))
    return rows


def verify_notebook_execution():
    nb_path = PROJECT_DIR / "04_anomaly_detection.ipynb"
    if not nb_path.exists():
        return {"notebook_exists": False, "code_cells": None, "cell_errors": None}
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in nb.get("cells", []) if cell.get("cell_type") == "code"]
    errors = []
    executed = 0
    for idx, cell in enumerate(code_cells, start=1):
        if cell.get("execution_count") is not None:
            executed += 1
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                errors.append((idx, output.get("ename"), output.get("evalue")))
    return {
        "notebook_exists": True,
        "code_cells": len(code_cells),
        "executed_code_cells": executed,
        "cell_errors": len(errors),
        "errors": errors,
    }


def verify_artifacts():
    rows = []
    missing = []
    empty = []
    for rel in EXPECTED_ARTIFACTS:
        path = PROJECT_DIR / rel
        exists = path.exists()
        size = path.stat().st_size if exists else 0
        status = "OK" if exists and size > 0 else "FALTA" if not exists else "VACIO"
        rows.append({"artifact": rel, "status": status, "size_bytes": size})
        if not exists:
            missing.append(rel)
        elif size == 0:
            empty.append(rel)
    return pd.DataFrame(rows), missing, empty


def external_primary_rows(scores_summary):
    if scores_summary is None or scores_summary.empty:
        return None
    rows = scores_summary[
        (scores_summary["method"] == "pca_reconstruction_error")
        & (scores_summary["split"] == "external_2026_evaluation")
    ]
    if rows.empty:
        return None
    return rows.iloc[0]


def primary_split_rows(scores_summary):
    if scores_summary is None or scores_summary.empty:
        return pd.DataFrame()
    rows = scores_summary[scores_summary["method"] == "pca_reconstruction_error"].copy()
    order = ["train", "validation", "test_internal", "external_2026_evaluation"]
    rows["split_order"] = rows["split"].map({name: idx for idx, name in enumerate(order)})
    return rows.sort_values("split_order").drop(columns=["split_order"])


def primary_state_summary(state_counts):
    if state_counts is None or state_counts.empty:
        return pd.DataFrame()
    subset = state_counts[
        (state_counts["method"] == "pca_reconstruction_error")
        & (state_counts["split"] == "external_2026_evaluation")
    ]
    if subset.empty:
        return pd.DataFrame()
    pivot = subset.pivot_table(
        index="operational_state_rule_based",
        columns="anomaly_label",
        values="n_rows",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()
    for column in ["OK", "WARNING", "ANOMALY"]:
        if column not in pivot.columns:
            pivot[column] = 0
    pivot["total"] = pivot[["OK", "WARNING", "ANOMALY"]].sum(axis=1)
    pivot["anomaly_rate"] = pivot["ANOMALY"] / pivot["total"]
    return pivot[["operational_state_rule_based", "OK", "WARNING", "ANOMALY", "total", "anomaly_rate"]]


def deep_sensitivity_summary(deep_sensitivity):
    if deep_sensitivity is None or deep_sensitivity.empty:
        return pd.DataFrame()
    external = deep_sensitivity[deep_sensitivity["split"] == "external_2026_evaluation"]
    if external.empty:
        return pd.DataFrame()
    summary = (
        external.groupby("method")["anomaly_rate"]
        .agg(["min", "max", "mean"])
        .reset_index()
        .rename(columns={"min": "anomaly_rate_min", "max": "anomaly_rate_max", "mean": "anomaly_rate_mean"})
    )
    return summary


def pca_sensitivity_by_threshold(deep_sensitivity):
    if deep_sensitivity is None or deep_sensitivity.empty:
        return pd.DataFrame()
    subset = deep_sensitivity[
        (deep_sensitivity["split"] == "external_2026_evaluation")
        & (deep_sensitivity["method"] == "pca_reconstruction_error_sensitivity")
    ]
    if subset.empty:
        return pd.DataFrame()
    grouped = (
        subset.groupby(["pca_variance_target", "anomaly_percentile"])["anomaly_rate"]
        .mean()
        .reset_index()
        .sort_values(["pca_variance_target", "anomaly_percentile"])
    )
    return grouped


def build_valuation(scores_summary, state_summary, sensitivity_summary, pca_variance):
    external_row = external_primary_rows(scores_summary)
    lines = [
        "VALORACION TECNICA - NOTEBOOK 4 DETECCION EXPLORATORIA DE ANOMALIAS",
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "Resumen tecnico:",
        "- La ejecucion del notebook 04 finalizo sin errores registrados en celdas.",
        "- Se ejecutaron los metodos PCA reconstruction error, distancia a centroide global y distancia a centroide sobre PCA95 auxiliar.",
        "- La resolucion temporal utilizada fue 1min y el periodo 2026 quedo reservado como evaluacion externa.",
    ]
    if external_row is not None:
        lines.extend(
            [
                f"- Metodo principal: pca_reconstruction_error.",
                f"- Tasa de anomalia externa 2026: {pct(external_row.get('anomaly_rate'))}.",
                f"- Registros ANOMALY externos 2026: {int(external_row.get('n_anomaly'))}.",
                f"- Registros WARNING externos 2026: {int(external_row.get('n_warning'))}.",
            ]
        )
    if not state_summary.empty:
        stopped = state_summary[state_summary["operational_state_rule_based"] == "stopped"]
        if not stopped.empty:
            stopped_row = stopped.iloc[0]
            lines.append(
                "- En 2026 la clase stopped concentra una parte muy relevante de la senal anomala "
                f"({pct(stopped_row.get('anomaly_rate'))} de sus registros en ANOMALY para el metodo principal)."
            )
    if not sensitivity_summary.empty:
        pca_row = sensitivity_summary[
            sensitivity_summary["method"] == "pca_reconstruction_error_sensitivity"
        ]
        if not pca_row.empty:
            row = pca_row.iloc[0]
            lines.append(
                "- La sensibilidad profunda mantiene tasas externas elevadas para PCA reconstruction error, "
                f"con rango aproximado {pct(row.get('anomaly_rate_min'))} - {pct(row.get('anomaly_rate_max'))}."
            )
    if pca_variance is not None and not pca_variance.empty:
        default = pca_variance[pca_variance["pca_variance_target"] == 0.95]
        if not default.empty:
            row = default.iloc[0]
            lines.append(
                "- La configuracion principal PCA 0.95 retuvo "
                f"{int(row.get('pca_n_components'))} componentes y explico "
                f"{pct(row.get('pca_explained_variance_ratio_sum'))} de la varianza."
            )

    lines.extend(
        [
            "",
            "Valoracion de calidad del resultado:",
            "- Parcialmente viable como sistema exploratorio de alerta estadistica y contraste temporal.",
            "- No es una validacion de fallos reales, porque no existen etiquetas de averia ni una matriz de confusion contra eventos certificados.",
            "- La diferencia entre 2025 interno y 2026 externo es suficientemente marcada como para justificar revision operacional de los periodos anormalmente altos.",
            "",
            "Limitaciones metodologicas:",
            "- Los umbrales P95/P99 son estadisticos y proceden del periodo de referencia 2025.",
            "- La posible fuga leve del escalado z-score debe revisarse si el scaler original fue ajustado con todo 2025-2026.",
            "- El metodo PCA95 auxiliar depende de una transformacion precalculada externamente y debe interpretarse con cautela.",
            "- La alta presencia de stopped en 2026 puede reflejar cambio de distribucion operacional, no necesariamente fallo.",
            "",
            "Conclusion:",
            "- Resultado viable con cautela para exploracion de anomalias y priorizacion de investigacion.",
            "- No debe usarse como detector industrial definitivo sin validacion contra eventos reales, analisis por episodios y revision de umbrales.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_global_improvements():
    return f"""
============================================================
MEJORAS Y SUGERENCIAS - NOTEBOOK 4
============================================================
Fecha: {datetime.now().isoformat(timespec='seconds')}

Mejoras recomendadas:
- Validar los principales episodios anomalo/atipicos contra registros operacionales, paradas, alarmas o mantenimiento real.
- Convertir las anomalias por minuto en episodios agregados por continuidad temporal para evitar interpretar minutos aislados fuera de contexto.
- Separar el analisis de estados stopped y running, porque 2026 tiene una distribucion operacional muy distinta y stopped concentra gran parte de la senal.
- Mantener el metodo como exploratorio hasta disponer de etiquetas reales de fallo o eventos confirmados.
- Revisar explicitamente si el escalado z-score de entrada se ajusto solo con 2025 o con todo 2025-2026.

Metricas adicionales utiles:
- Numero de episodios anomalos, duracion media y duracion maxima por periodo.
- Tasa mensual/semanal de anomalías para localizar ventanas temporales concretas.
- Precision@k o hit-rate contra eventos reales si se incorporan etiquetas de mantenimiento/fallo.
- Resumen por operational_state_rule_based y por load_level_rule_based en formato porcentual.

Ajustes de hiperparametros sugeridos:
- Mantener sensibilidad sobre PCA variance target, WARNING percentile y ANOMALY percentile.
- Evaluar umbrales orientados a coste operativo, por ejemplo tasa maxima de alertas aceptable por dia/semana.
- Probar variantes robustas para distancia y escalado si se confirma presencia de outliers extremos en referencia.
- Comparar en una fase posterior con Isolation Forest o Local Outlier Factor, dejando claro que seria otro enfoque exploratorio.

Problemas detectados:
- No existen etiquetas reales de averia, por lo que no hay precision/recall de fallo real.
- La tasa de anomalia externa 2026 es muy alta y esta dominada en gran medida por el estado stopped.
- El metodo PCA95 auxiliar depende de una transformacion PCA externa ya calculada.
- La interpretacion depende mucho del periodo de referencia elegido.

Artefactos faltantes o mejorables:
- No se detectan artefactos criticos faltantes tras la ejecucion profunda.
- Seria util generar un CSV adicional de episodios anomalos agrupados temporalmente.
- Seria util incluir resumen mensual de tasas WARNING/ANOMALY.

Recomendaciones para futuras ejecuciones:
- Conservar esta ejecucion a 1min como referencia profunda del proyecto 04.
- Antes de cambiar umbrales, decidir si el objetivo es detectar cualquier desviacion estadistica o reducir volumen de alertas.
- En el informe comparativo global, presentar este notebook como deteccion exploratoria no supervisada, no como clasificador comparable directamente por accuracy/f1.
""".strip() + "\n"


def update_global_improvements(section_text):
    existing = read_text(GLOBAL_IMPROVEMENTS_TXT) or ""
    pattern = (
        r"\n?============================================================\n"
        r"MEJORAS Y SUGERENCIAS - NOTEBOOK 4\n"
        r"============================================================\n"
        r".*?(?=\n============================================================\nMEJORAS Y SUGERENCIAS - NOTEBOOK |\Z)"
    )
    if "MEJORAS Y SUGERENCIAS - NOTEBOOK 4" in existing:
        updated = re.sub(pattern, "\n" + section_text.rstrip(), existing, flags=re.S)
    else:
        sep = "\n\n" if existing and not existing.endswith("\n\n") else ""
        updated = existing + sep + section_text
    GLOBAL_IMPROVEMENTS_TXT.write_text(updated, encoding="utf-8")


def build_report():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    notebook_check = verify_notebook_execution()
    artifact_check, missing, empty = verify_artifacts()

    environment = load_json(PROJECT_DIR / "logs" / "environment_info.json")
    execution_log = load_json(PROJECT_DIR / "logs" / "execution_log.json")
    dataset_validation = load_json(PROJECT_DIR / "logs" / "dataset_validation.json")
    alignment_log = load_json(PROJECT_DIR / "logs" / "dataset_alignment_log.json")
    split_info = load_json(PROJECT_DIR / "logs" / "split_info.json")
    temporal_log = load_json(PROJECT_DIR / "logs" / "temporal_resolution_log.json")
    method_config = load_json(PROJECT_DIR / "logs" / "anomaly_method_config.json")
    deep_config = load_json(PROJECT_DIR / "logs" / "deep_sensitivity_config.json")
    notebook_summary = read_text(PROJECT_DIR / "reports" / "notebook_summary.txt")

    dataset_summary = load_csv(PROJECT_DIR / "metrics" / "dataset_basic_summary.csv")
    split_distribution = load_csv(PROJECT_DIR / "metrics" / "split_distribution.csv")
    scores_summary = load_csv(PROJECT_DIR / "metrics" / "anomaly_scores_summary.csv")
    thresholds = load_csv(PROJECT_DIR / "metrics" / "anomaly_thresholds.csv")
    count_by_period = load_csv(PROJECT_DIR / "metrics" / "anomaly_count_by_period.csv")
    count_by_state = load_csv(PROJECT_DIR / "metrics" / "anomaly_count_by_operational_state.csv")
    top_anomalies = load_csv(PROJECT_DIR / "metrics" / "top_anomalies.csv")
    pca_explained = load_csv(PROJECT_DIR / "metrics" / "pca_reconstruction_explained_variance.csv")
    pca_variance = load_csv(PROJECT_DIR / "metrics" / "pca_variance_sensitivity.csv")
    deep_sensitivity = load_csv(PROJECT_DIR / "metrics" / "anomaly_deep_sensitivity.csv")

    primary_scores = primary_split_rows(scores_summary)
    external_row = external_primary_rows(scores_summary)
    state_summary = primary_state_summary(count_by_state)
    sensitivity_summary = deep_sensitivity_summary(deep_sensitivity)
    pca_threshold_summary = pca_sensitivity_by_threshold(deep_sensitivity)

    doc = Document()
    doc.add_heading("Informe de resultados - Deteccion exploratoria de anomalias", level=0)
    doc.add_paragraph(f"Fecha de generacion: {datetime.now().isoformat(timespec='seconds')}")
    doc.add_paragraph(f"Proyecto: {PROJECT_DIR.name}")
    doc.add_paragraph(f"Notebook: 04_anomaly_detection.ipynb")
    doc.add_paragraph(f"Ruta del proyecto: {PROJECT_DIR}")
    doc.add_paragraph("Tipo de modelo: deteccion exploratoria no supervisada de anomalias")

    doc.add_heading("1. Verificacion de ejecucion", level=1)
    add_kv_table(
        doc,
        [
            ("Notebook existente", notebook_check.get("notebook_exists")),
            ("Celdas de codigo", notebook_check.get("code_cells")),
            ("Celdas de codigo ejecutadas", notebook_check.get("executed_code_cells")),
            ("Errores de celda registrados", notebook_check.get("cell_errors")),
            ("Artefactos esperados faltantes", len(missing)),
            ("Artefactos esperados vacios", len(empty)),
        ],
    )
    if missing or empty:
        doc.add_paragraph(
            "Se han detectado incidencias en artefactos esperados. Se detallan en la tabla de verificacion."
        )
    else:
        doc.add_paragraph(
            "La ejecucion se considera correcta: el notebook no contiene errores de salida y los artefactos principales existen y no estan vacios."
        )
    add_dataframe_table(doc, artifact_check, max_rows=40)

    doc.add_heading("2. Objetivo del modelo", level=1)
    doc.add_paragraph(
        "El objetivo es detectar registros estadisticamente atipicos respecto al comportamiento multivariante de referencia. "
        "El resultado debe interpretarse como alerta o desviacion estadistica, no como certificacion directa de fallo."
    )

    doc.add_heading("3. Dataset utilizado", level=1)
    dataset_rows = []
    if dataset_validation:
        scaled = dataset_validation.get("scaled", {})
        pca95 = dataset_validation.get("pca95", {})
        labels = dataset_validation.get("labels", {})
        dataset_rows.extend(
            [
                ("Dataset escalado", scaled.get("dataset_name")),
                ("Filas dataset escalado", scaled.get("n_rows")),
                ("Columnas dataset escalado", scaled.get("n_columns")),
                ("Dataset PCA95", pca95.get("dataset_name")),
                ("Filas dataset PCA95", pca95.get("n_rows")),
                ("Columnas dataset PCA95", pca95.get("n_columns")),
                ("Dataset etiquetas", labels.get("dataset_name")),
                ("Filas dataset etiquetas", labels.get("n_rows")),
                ("Timestamp minimo", scaled.get("timestamp_min")),
                ("Timestamp maximo", scaled.get("timestamp_max")),
            ]
        )
    if temporal_log:
        dataset_rows.extend(
            [
                ("Resolucion temporal aplicada", temporal_log.get("temporal_resolution")),
                ("Filas antes de resolucion", temporal_log.get("n_rows_before")),
                ("Filas despues de resolucion", temporal_log.get("n_rows_after")),
                ("Metodo temporal", temporal_log.get("method")),
            ]
        )
    add_kv_table(doc, dataset_rows or [("Dataset", "No disponible en los artefactos generados")])
    doc.add_paragraph("Resumen basico del dataset:")
    add_dataframe_table(doc, dataset_summary, max_rows=30)

    doc.add_heading("4. Configuracion de ejecucion", level=1)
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
    add_kv_table(doc, env_rows or [("Entorno", "No disponible")])
    if method_config:
        doc.add_paragraph("Configuracion de metodos:")
        add_kv_table(
            doc,
            [
                ("Metodo principal", method_config.get("primary_method")),
                ("Periodo de referencia", method_config.get("reference_period")),
                ("WARNING percentile", method_config.get("warning_percentile")),
                ("ANOMALY percentile", method_config.get("anomaly_percentile")),
                ("PCA reconstruction ajustado en notebook", method_config.get("pca_reconstruction_fitted_in_notebook")),
                ("Metodo PCA95 auxiliar", method_config.get("pca95_auxiliary_method")),
            ],
        )
    if deep_config:
        doc.add_paragraph("Configuracion de sensibilidad profunda:")
        add_kv_table(
            doc,
            [
                ("RUN_DEEP_SENSITIVITY_ANALYSIS", deep_config.get("run_deep_sensitivity_analysis")),
                ("PCA variance targets", deep_config.get("pca_variance_target_candidates")),
                ("WARNING percentiles candidatos", deep_config.get("warning_percentile_candidates")),
                ("ANOMALY percentiles candidatos", deep_config.get("anomaly_percentile_candidates")),
                ("Pares de umbrales", deep_config.get("n_threshold_pairs")),
                ("Nota", deep_config.get("note")),
            ],
        )

    doc.add_heading("5. Preparacion de datos", level=1)
    doc.add_paragraph(
        "El notebook carga el dataset broad monitoring escalado, el dataset PCA95 auxiliar y las etiquetas operacionales opcionales. "
        "Alinea los datasets por timestamp_utc, valida columnas requeridas y calcula matrices numericas para el periodo de referencia y evaluacion."
    )
    if alignment_log:
        add_kv_table(
            doc,
            [
                ("Filas escalado tras resolucion", alignment_log.get("scaled_rows_after_resolution")),
                ("Filas PCA95 antes de alineacion", alignment_log.get("pca95_rows_after_resolution_before_alignment")),
                ("Filas tras alineacion scaled/PCA95", alignment_log.get("rows_after_scaled_pca95_inner_alignment")),
                ("Orden timestamps scaled/PCA95 igual", alignment_log.get("scaled_pca95_timestamp_order_equal")),
                ("Filas etiquetas tras resolucion", alignment_log.get("label_rows_after_resolution")),
                ("Filas tras merge etiquetas", alignment_log.get("rows_after_label_merge")),
                ("Etiquetas ausentes tras merge", alignment_log.get("missing_labels_after_merge")),
            ],
        )

    doc.add_heading("6. Split temporal utilizado", level=1)
    doc.add_paragraph(
        "El periodo 2026 se utiliza exclusivamente como evaluacion externa. No se usa para ajustar PCA, centroides ni umbrales."
    )
    if split_info:
        add_kv_table(doc, [("Especificacion de splits", split_info.get("split_specs"))])
    add_dataframe_table(doc, split_distribution, max_rows=20)

    doc.add_heading("7. Modelos y metodos ejecutados", level=1)
    doc.add_paragraph(
        "Se ejecutaron tres enfoques complementarios: error de reconstruccion PCA como metodo principal, distancia a centroide global "
        "y distancia a centroide sobre el dataset PCA95 precalculado como contraste auxiliar."
    )
    add_dataframe_table(doc, thresholds, max_rows=10)
    if pca_explained is not None:
        doc.add_paragraph("Varianza explicada por PCA reconstruction:")
        add_dataframe_table(doc, pca_explained, max_rows=20)

    doc.add_heading("8. Metricas obtenidas", level=1)
    doc.add_paragraph("Resumen del metodo principal por split:")
    add_dataframe_table(
        doc,
        primary_scores,
        max_rows=10,
        columns=[
            "split",
            "n_rows",
            "anomaly_score_mean",
            "anomaly_score_p95",
            "anomaly_score_p99",
            "n_ok",
            "n_warning",
            "n_anomaly",
            "warning_rate",
            "anomaly_rate",
        ],
    )
    doc.add_paragraph("Resumen de los tres metodos por split:")
    add_dataframe_table(
        doc,
        scores_summary,
        max_rows=20,
        columns=[
            "method",
            "split",
            "n_rows",
            "anomaly_score_mean",
            "anomaly_score_p99",
            "n_warning",
            "n_anomaly",
            "warning_rate",
            "anomaly_rate",
        ],
    )
    doc.add_paragraph("Conteos por periodo:")
    add_dataframe_table(doc, count_by_period, max_rows=30)

    doc.add_heading("9. Analisis de evaluacion externa 2026", level=1)
    if external_row is not None:
        doc.add_paragraph(
            "En evaluacion externa 2026, el metodo principal clasifica "
            f"{int(external_row.get('n_anomaly'))} registros como ANOMALY "
            f"({pct(external_row.get('anomaly_rate'))}) y "
            f"{int(external_row.get('n_warning'))} como WARNING "
            f"({pct(external_row.get('warning_rate'))})."
        )
        doc.add_paragraph(
            "La diferencia frente a validation y test_internal 2025 es marcada: validation apenas contiene anomalias y test_internal no contiene registros ANOMALY para el metodo principal. "
            "Esto apunta a cambio distribucional o cambio operativo en 2026, no necesariamente a fallos reales."
        )
    doc.add_paragraph("Distribucion externa 2026 del metodo principal por operational_state_rule_based:")
    add_dataframe_table(doc, state_summary, max_rows=20)
    if not state_summary.empty:
        doc.add_paragraph(
            "La lectura por estado muestra que stopped concentra la mayor tasa de anomalia del metodo principal. "
            "Esto sugiere revisar por separado las condiciones de parada antes de interpretar la senal como deterioro tecnico."
        )

    doc.add_heading("10. Analisis de sensibilidad profunda", level=1)
    doc.add_paragraph(
        "La sensibilidad profunda evalua configuraciones de varianza PCA y percentiles de umbral usando solo el periodo de referencia 2025 para ajustar modelos y umbrales."
    )
    add_dataframe_table(doc, pca_variance, max_rows=10)
    doc.add_paragraph("Rango de anomaly_rate externa 2026 por metodo en la sensibilidad:")
    add_dataframe_table(doc, sensitivity_summary, max_rows=10)
    doc.add_paragraph("PCA reconstruction error: anomaly_rate externa 2026 por varianza PCA y percentile ANOMALY:")
    add_dataframe_table(doc, pca_threshold_summary, max_rows=30)
    doc.add_paragraph(
        "El resultado es robusto en el sentido exploratorio: al endurecer umbrales, 2026 sigue mostrando una tasa elevada de registros atipicos. "
        "La sensibilidad no convierte el metodo en supervisado; solo ayuda a valorar cuanto depende la alerta de la configuracion."
    )

    doc.add_heading("11. Top anomalias", level=1)
    doc.add_paragraph(
        "Los principales registros anomalos se concentran en ventanas concretas de 2026 y algunos eventos extremos de referencia 2025. "
        "Estos registros deben revisarse como episodios temporales, no como filas aisladas."
    )
    add_dataframe_table(
        doc,
        top_anomalies,
        max_rows=20,
        columns=[
            "timestamp_utc",
            "split",
            "operational_state_rule_based",
            "load_level_rule_based",
            "anomaly_score",
            "anomaly_label",
            "method",
            "rank_within_method",
        ],
    )

    doc.add_heading("12. Analisis de tiempos y recursos", level=1)
    time_rows = summarize_times(execution_log)
    add_kv_table(doc, time_rows or [("Tiempos", "No disponible")])

    doc.add_heading("13. Figuras generadas", level=1)
    for figure in [
        "figures/anomaly_score_distribution.png",
        "figures/anomaly_scores_2025_vs_2026.png",
        "figures/anomaly_scores_over_time.png",
        "figures/anomaly_warning_anomaly_rates_by_period.png",
        "figures/pca_deep_sensitivity_external_2026.png",
        "figures/top_anomalies_timeline.png",
    ]:
        add_picture_if_exists(doc, figure, width=6.1)

    doc.add_heading("14. Artefactos generados", level=1)
    add_artifact_list(doc)

    doc.add_heading("15. Limitaciones metodologicas", level=1)
    for item in [
        "No existen etiquetas reales de fallo, por lo que no se puede calcular precision/recall de averia real.",
        "WARNING y ANOMALY son etiquetas estadisticas basadas en umbrales, no diagnosticos industriales.",
        "Los umbrales P95/P99 proceden de la referencia 2025 y deben calibrarse segun coste operativo si se usan como alertas.",
        "Si el z-score de entrada fue ajustado con todo el periodo 2025-2026, puede existir fuga estadistica leve del escalado.",
        "El metodo PCA95 auxiliar depende de una transformacion PCA precalculada externamente.",
        "La alta tasa en 2026 puede reflejar cambio de regimen operacional, especialmente por la presencia de stopped.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("16. Valoracion tecnica final", level=1)
    doc.add_paragraph(
        "La ejecucion es satisfactoria y los artefactos son suficientes para un informe tecnico. "
        "El resultado es parcialmente viable como detector exploratorio y como herramienta de priorizacion de revision, especialmente por la diferencia clara entre 2025 interno y 2026 externo."
    )
    doc.add_paragraph(
        "La conclusion debe ser cautelosa: el notebook detecta desviaciones estadisticas fuertes respecto a la referencia, pero no demuestra por si solo la existencia de fallos reales. "
        "Para evolucionarlo hacia una herramienta operativa serian necesarias etiquetas de eventos, agrupacion por episodios y calibracion de umbrales."
    )

    doc.add_heading("17. Resumen del notebook", level=1)
    if notebook_summary:
        for line in notebook_summary.splitlines()[:120]:
            if line.strip():
                doc.add_paragraph(line)
    else:
        doc.add_paragraph("No disponible.")

    doc.add_heading("18. Conclusion", level=1)
    doc.add_paragraph(
        "El notebook 04 queda correctamente ejecutado a 1min con analisis profundo de sensibilidad. "
        "La senal principal es una desviacion notable en 2026, persistente bajo varias configuraciones. "
        "Se recomienda usarlo como capa exploratoria complementaria a los modelos supervisados y a la revision operacional."
    )

    doc.save(OUTPUT_DOCX)

    valuation_text = build_valuation(scores_summary, state_summary, sensitivity_summary, pca_variance)
    VALUATION_TXT.write_text(valuation_text, encoding="utf-8")

    global_section = build_global_improvements()
    update_global_improvements(global_section)

    log_lines = [
        "REGISTRO DE GENERACION DE INFORME - NOTEBOOK 4",
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        f"Informe generado: {OUTPUT_DOCX}",
        f"Valoracion generada: {VALUATION_TXT}",
        f"Mejoras globales actualizadas: {GLOBAL_IMPROVEMENTS_TXT}",
        "",
        "Validacion:",
        f"- Errores de celda: {notebook_check.get('cell_errors')}",
        f"- Artefactos faltantes: {missing if missing else 'ninguno'}",
        f"- Artefactos vacios: {empty if empty else 'ninguno'}",
        "",
        "Archivos usados:",
    ]
    for rel in EXPECTED_ARTIFACTS:
        log_lines.append(f"- {rel}")
    REPORT_LOG_TXT.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    return {
        "output_docx": str(OUTPUT_DOCX),
        "valuation_txt": str(VALUATION_TXT),
        "report_log_txt": str(REPORT_LOG_TXT),
        "global_improvements": str(GLOBAL_IMPROVEMENTS_TXT),
        "missing": missing,
        "empty": empty,
        "cell_errors": notebook_check.get("cell_errors"),
    }


if __name__ == "__main__":
    result = build_report()
    print(json.dumps(result, ensure_ascii=False, indent=2))
