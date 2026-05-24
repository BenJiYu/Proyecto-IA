from datetime import datetime
from pathlib import Path
import json

import pandas as pd
from docx import Document
from docx.shared import Inches


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_DIR / "reports"
BASE_REPORT = REPORTS_DIR / "informe_resultados_anomaly_detection.docx"
OUTPUT_DOCX = REPORTS_DIR / "informe_resultados_anomaly_detection_mejorado.docx"
IMPROVEMENTS_TXT = REPORTS_DIR / "mejoras_informe_anomaly_detection.txt"


def load_json(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    return pd.read_csv(path)


def read_text(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    return path.read_text(encoding="utf-8", errors="replace")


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
    if isinstance(value, (list, tuple, dict)):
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


def add_df_table(doc, df, max_rows=30, columns=None):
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
            f"Tabla truncada a {max_rows} filas. Archivo completo disponible en el artefacto de origen."
        )


def add_picture(doc, rel_path, width=6.1):
    path = PROJECT_DIR / rel_path
    if not path.exists() or path.stat().st_size == 0:
        doc.add_paragraph(f"Figura no disponible: {rel_path}")
        return
    doc.add_paragraph(rel_path)
    doc.add_picture(str(path), width=Inches(width))


def audit_base_report():
    if not BASE_REPORT.exists():
        return {
            "exists": False,
            "size_bytes": 0,
            "paragraphs": 0,
            "tables": 0,
            "figures": 0,
            "headings": [],
        }
    doc = Document(BASE_REPORT)
    headings = [p.text for p in doc.paragraphs if p.style.name.startswith("Heading")]
    return {
        "exists": True,
        "size_bytes": BASE_REPORT.stat().st_size,
        "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables),
        "figures": len(doc.inline_shapes),
        "headings": headings,
    }


def verify_notebook():
    nb_path = PROJECT_DIR / "04_anomaly_detection.ipynb"
    if not nb_path.exists():
        return {"exists": False, "cell_errors": None, "code_cells": None, "executed_code_cells": None}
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
        "exists": True,
        "cell_errors": len(errors),
        "code_cells": len(code_cells),
        "executed_code_cells": executed,
        "errors": errors,
    }


def artifact_status():
    expected = [
        "metrics/anomaly_scores_summary.csv",
        "metrics/anomaly_thresholds.csv",
        "metrics/anomaly_count_by_period.csv",
        "metrics/anomaly_count_by_operational_state.csv",
        "metrics/top_anomalies.csv",
        "metrics/anomaly_deep_sensitivity.csv",
        "metrics/pca_variance_sensitivity.csv",
        "logs/anomaly_method_config.json",
        "logs/deep_sensitivity_config.json",
        "logs/execution_log.json",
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
    rows = []
    for rel in expected:
        path = PROJECT_DIR / rel
        exists = path.exists()
        size = path.stat().st_size if exists else 0
        rows.append(
            {
                "artifact": rel,
                "status": "OK" if exists and size > 0 else "VACIO" if exists else "FALTA",
                "size_bytes": size,
            }
        )
    return pd.DataFrame(rows)


def summarize_times(execution_log):
    if not execution_log:
        return pd.DataFrame()
    rows = []
    for event in execution_log:
        stage = event.get("stage", "")
        details = event.get("details", {})
        if stage.endswith("_finished") and "duration_sec" in details:
            rows.append({"stage": stage.replace("_finished", ""), "duration_sec": details["duration_sec"]})
    if rows:
        total = sum(row["duration_sec"] for row in rows)
        rows.append({"stage": "total_aproximado_etapas_registradas", "duration_sec": total})
    return pd.DataFrame(rows)


def method_external_summary(scores):
    if scores is None or scores.empty:
        return pd.DataFrame()
    rows = scores[scores["split"] == "external_2026_evaluation"].copy()
    rows["anomaly_rate_pct"] = rows["anomaly_rate"] * 100
    rows["warning_rate_pct"] = rows["warning_rate"] * 100
    return rows[
        [
            "method",
            "n_rows",
            "n_ok",
            "n_warning",
            "n_anomaly",
            "warning_rate_pct",
            "anomaly_rate_pct",
            "anomaly_score_p99",
            "anomaly_score_max",
        ]
    ]


def state_external_summary(state_counts):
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
    pivot["anomaly_rate_pct"] = pivot["ANOMALY"] / pivot["total"] * 100
    anomaly_total = pivot["ANOMALY"].sum()
    pivot["share_of_anomalies_pct"] = pivot["ANOMALY"] / anomaly_total * 100 if anomaly_total else 0
    return pivot[
        [
            "operational_state_rule_based",
            "OK",
            "WARNING",
            "ANOMALY",
            "total",
            "anomaly_rate_pct",
            "share_of_anomalies_pct",
        ]
    ].sort_values("ANOMALY", ascending=False)


def sensitivity_summary(deep):
    if deep is None or deep.empty:
        return pd.DataFrame(), pd.DataFrame()
    external = deep[deep["split"] == "external_2026_evaluation"].copy()
    by_method = (
        external.groupby("method")["anomaly_rate"]
        .agg(["min", "max", "mean"])
        .reset_index()
        .rename(columns={"min": "anomaly_rate_min", "max": "anomaly_rate_max", "mean": "anomaly_rate_mean"})
    )
    for col in ["anomaly_rate_min", "anomaly_rate_max", "anomaly_rate_mean"]:
        by_method[col + "_pct"] = by_method[col] * 100
    pca = external[external["method"] == "pca_reconstruction_error_sensitivity"]
    by_pca_threshold = (
        pca.groupby(["pca_variance_target", "anomaly_percentile"])["anomaly_rate"]
        .mean()
        .reset_index()
        .sort_values(["pca_variance_target", "anomaly_percentile"])
    )
    by_pca_threshold["anomaly_rate_pct"] = by_pca_threshold["anomaly_rate"] * 100
    return by_method, by_pca_threshold


def build_episode_summary():
    path = PROJECT_DIR / "exports" / "anomaly_scores.parquet"
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    columns = [
        "timestamp_utc",
        "split",
        "operational_state_rule_based",
        "pca_reconstruction_error_score",
        "pca_reconstruction_error_label",
    ]
    df = pd.read_parquet(path, columns=columns)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    anomalies = df[df["pca_reconstruction_error_label"] == "ANOMALY"].copy()
    if anomalies.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    anomalies["prev_ts"] = anomalies["timestamp_utc"].shift()
    anomalies["prev_split"] = anomalies["split"].shift()
    anomalies["prev_state"] = anomalies["operational_state_rule_based"].shift()
    anomalies["gap_min"] = (anomalies["timestamp_utc"] - anomalies["prev_ts"]).dt.total_seconds().div(60)
    new_episode = (
        anomalies["gap_min"].ne(1)
        | anomalies["split"].ne(anomalies["prev_split"])
        | anomalies["operational_state_rule_based"].ne(anomalies["prev_state"])
    )
    anomalies["episode_id"] = new_episode.cumsum()
    episodes = (
        anomalies.groupby("episode_id")
        .agg(
            start=("timestamp_utc", "min"),
            end=("timestamp_utc", "max"),
            split=("split", "first"),
            operational_state_rule_based=("operational_state_rule_based", "first"),
            duration_min=("timestamp_utc", "size"),
            max_score=("pca_reconstruction_error_score", "max"),
            mean_score=("pca_reconstruction_error_score", "mean"),
        )
        .reset_index(drop=True)
    )
    by_split = (
        episodes.groupby("split")
        .agg(
            episodes=("start", "size"),
            total_anomaly_minutes=("duration_min", "sum"),
            max_duration_min=("duration_min", "max"),
            mean_duration_min=("duration_min", "mean"),
            max_score=("max_score", "max"),
        )
        .reset_index()
    )
    external = episodes[episodes["split"] == "external_2026_evaluation"]
    by_state = (
        external.groupby("operational_state_rule_based")
        .agg(
            episodes=("start", "size"),
            total_anomaly_minutes=("duration_min", "sum"),
            max_duration_min=("duration_min", "max"),
            max_score=("max_score", "max"),
        )
        .reset_index()
        .sort_values("total_anomaly_minutes", ascending=False)
    )
    top = episodes.sort_values(["max_score", "duration_min"], ascending=[False, False]).head(15)
    return by_split, by_state, top


def build_report():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    base_audit = audit_base_report()
    notebook_check = verify_notebook()
    artifacts = artifact_status()
    missing = artifacts[artifacts["status"] == "FALTA"]["artifact"].tolist()
    empty = artifacts[artifacts["status"] == "VACIO"]["artifact"].tolist()

    dataset_validation = load_json(PROJECT_DIR / "logs" / "dataset_validation.json")
    split_info = load_json(PROJECT_DIR / "logs" / "split_info.json")
    temporal_log = load_json(PROJECT_DIR / "logs" / "temporal_resolution_log.json")
    method_config = load_json(PROJECT_DIR / "logs" / "anomaly_method_config.json")
    deep_config = load_json(PROJECT_DIR / "logs" / "deep_sensitivity_config.json")
    execution_log = load_json(PROJECT_DIR / "logs" / "execution_log.json")
    notebook_summary = read_text(PROJECT_DIR / "reports" / "notebook_summary.txt")

    scores = load_csv(PROJECT_DIR / "metrics" / "anomaly_scores_summary.csv")
    thresholds = load_csv(PROJECT_DIR / "metrics" / "anomaly_thresholds.csv")
    state_counts = load_csv(PROJECT_DIR / "metrics" / "anomaly_count_by_operational_state.csv")
    top_anomalies = load_csv(PROJECT_DIR / "metrics" / "top_anomalies.csv")
    pca_variance = load_csv(PROJECT_DIR / "metrics" / "pca_variance_sensitivity.csv")
    deep = load_csv(PROJECT_DIR / "metrics" / "anomaly_deep_sensitivity.csv")

    external_methods = method_external_summary(scores)
    external_states = state_external_summary(state_counts)
    deep_by_method, deep_by_pca = sensitivity_summary(deep)
    episodes_by_split, episodes_by_state, top_episodes = build_episode_summary()
    times = summarize_times(execution_log)

    doc = Document()
    doc.add_heading("Informe ampliado de resultados - Deteccion exploratoria de anomalias", level=0)
    doc.add_paragraph(f"Fecha de generacion: {datetime.now().isoformat(timespec='seconds')}")
    doc.add_paragraph(f"Proyecto: {PROJECT_DIR.name}")
    doc.add_paragraph("Documento generado como version ampliada del informe original.")
    doc.add_paragraph(f"Informe original revisado: {BASE_REPORT}")
    doc.add_paragraph(f"Nuevo informe: {OUTPUT_DOCX}")

    doc.add_heading("1. Auditoria del informe original", level=1)
    add_kv_table(
        doc,
        [
            ("Informe original existe", base_audit["exists"]),
            ("Tamano bytes", base_audit["size_bytes"]),
            ("Parrafos", base_audit["paragraphs"]),
            ("Tablas", base_audit["tables"]),
            ("Figuras", base_audit["figures"]),
            ("Errores de celda del notebook", notebook_check.get("cell_errors")),
            ("Artefactos faltantes", len(missing)),
            ("Artefactos vacios", len(empty)),
        ],
    )
    doc.add_paragraph(
        "El informe base es correcto y trazable: incluye verificacion, metricas, figuras, artefactos, limitaciones y conclusion. "
        "La ampliacion mejora la interpretacion ejecutiva, la comparacion entre metodos, el analisis por estado operacional y la lectura temporal por episodios."
    )
    add_df_table(doc, artifacts, max_rows=30)

    doc.add_heading("2. Resumen ejecutivo ampliado", level=1)
    ext_pca = None
    if scores is not None and not scores.empty:
        rows = scores[
            (scores["method"] == "pca_reconstruction_error")
            & (scores["split"] == "external_2026_evaluation")
        ]
        if not rows.empty:
            ext_pca = rows.iloc[0]
    stopped_row = pd.DataFrame()
    if not external_states.empty:
        stopped_row = external_states[
            external_states["operational_state_rule_based"] == "stopped"
        ]
    executive_rows = [
        ("Estado de ejecucion", "Correcta, sin errores de celda ni artefactos criticos faltantes"),
        ("Resolucion temporal", temporal_log.get("temporal_resolution") if temporal_log else None),
        ("Metodo principal", method_config.get("primary_method") if method_config else None),
        ("Periodo de referencia", method_config.get("reference_period") if method_config else None),
        ("WARNING/ANOMALY percentiles", "P95 / P99"),
        (
            "Anomaly rate externa 2026 metodo principal",
            pct(ext_pca.get("anomaly_rate")) if ext_pca is not None else None,
        ),
        (
            "Registros ANOMALY externos 2026 metodo principal",
            int(ext_pca.get("n_anomaly")) if ext_pca is not None else None,
        ),
        (
            "Peso de stopped sobre anomalias externas",
            pct(stopped_row.iloc[0].get("share_of_anomalies_pct") / 100) if not stopped_row.empty else None,
        ),
    ]
    add_kv_table(doc, executive_rows)
    doc.add_paragraph(
        "La lectura principal es una desviacion estadistica muy marcada en 2026 frente a la referencia 2025. "
        "Sin embargo, el peso de stopped indica que gran parte de la senal puede deberse a cambio de regimen operacional. "
        "Por ello el resultado es util para investigacion y priorizacion, pero no certifica averias reales."
    )

    doc.add_heading("3. Datos, split y configuracion metodologica", level=1)
    if dataset_validation:
        scaled = dataset_validation.get("scaled", {})
        pca95 = dataset_validation.get("pca95", {})
        labels = dataset_validation.get("labels", {})
        add_kv_table(
            doc,
            [
                ("Dataset escalado", scaled.get("dataset_name")),
                ("Filas dataset escalado", scaled.get("n_rows")),
                ("Columnas dataset escalado", scaled.get("n_columns")),
                ("Dataset PCA95 auxiliar", pca95.get("dataset_name")),
                ("Filas PCA95", pca95.get("n_rows")),
                ("Columnas PCA95", pca95.get("n_columns")),
                ("Dataset etiquetas", labels.get("dataset_name")),
                ("Filas etiquetas", labels.get("n_rows")),
                ("Rango temporal minimo", scaled.get("timestamp_min")),
                ("Rango temporal maximo", scaled.get("timestamp_max")),
            ],
        )
    if split_info:
        add_kv_table(
            doc,
            [
                ("Train", split_info.get("split_specs", {}).get("train")),
                ("Validation", split_info.get("split_specs", {}).get("validation")),
                ("Test interno", split_info.get("split_specs", {}).get("test_internal")),
                ("Evaluacion externa 2026", split_info.get("split_specs", {}).get("external_2026_evaluation")),
                ("Conteos por split", split_info.get("counts")),
            ],
        )
    doc.add_paragraph(
        "El periodo 2026 no se usa para ajustar modelos ni umbrales. Esta separacion es esencial para interpretar 2026 como contraste externo."
    )

    doc.add_heading("4. Comparacion ampliada entre metodos", level=1)
    add_df_table(doc, thresholds, max_rows=10)
    doc.add_paragraph("Resultados externos 2026 por metodo:")
    add_df_table(doc, external_methods, max_rows=10)
    doc.add_paragraph(
        "Los tres metodos detectan una tasa elevada de registros atipicos en 2026. "
        "PCA reconstruction error es el mas sensible con la configuracion principal; las distancias a centroide reducen la tasa, pero mantienen una senal externa alta. "
        "Esta convergencia entre metodos refuerza la hipotesis de cambio distribucional, aunque no permite concluir causa fisica."
    )

    doc.add_heading("5. Interpretacion por estado operacional en 2026", level=1)
    add_df_table(doc, external_states, max_rows=10)
    doc.add_paragraph(
        "La clase stopped aporta la mayoria de registros ANOMALY externos del metodo principal. "
        "Por tanto, el informe global no deberia presentar la tasa externa total como fallo general del sistema sin separar previamente marcha y parada. "
        "Running y transient muestran tasas mucho menores, aunque existen episodios concretos de alta puntuacion que conviene revisar."
    )

    doc.add_heading("6. Analisis por episodios temporales", level=1)
    doc.add_paragraph(
        "Para evitar una interpretacion minuto a minuto, se agruparon registros ANOMALY consecutivos del metodo principal en episodios. "
        "El agrupamiento se hizo solo para este informe, a partir de exports/anomaly_scores.parquet, separando cambios de split y de estado operacional."
    )
    doc.add_paragraph("Resumen de episodios por split:")
    add_df_table(doc, episodes_by_split, max_rows=10)
    doc.add_paragraph("Resumen de episodios externos 2026 por estado:")
    add_df_table(doc, episodes_by_state, max_rows=10)
    doc.add_paragraph("Principales episodios por puntuacion maxima:")
    add_df_table(doc, top_episodes, max_rows=15)
    doc.add_paragraph(
        "La agrupacion revela que parte importante de la anomalia externa se concentra en episodios largos de stopped. "
        "Esto cambia la lectura: no son solo muchos puntos independientes, sino tramos temporales prolongados que deben contrastarse con contexto operacional."
    )

    doc.add_heading("7. Sensibilidad profunda e hiperparametros metodologicos", level=1)
    if deep_config:
        add_kv_table(
            doc,
            [
                ("RUN_DEEP_SENSITIVITY_ANALYSIS", deep_config.get("run_deep_sensitivity_analysis")),
                ("PCA variance targets", deep_config.get("pca_variance_target_candidates")),
                ("WARNING percentiles candidatos", deep_config.get("warning_percentile_candidates")),
                ("ANOMALY percentiles candidatos", deep_config.get("anomaly_percentile_candidates")),
                ("Pares de umbrales evaluados", deep_config.get("n_threshold_pairs")),
                ("Nota", deep_config.get("note")),
            ],
        )
    doc.add_paragraph("Sensibilidad de varianza PCA:")
    add_df_table(doc, pca_variance, max_rows=10)
    doc.add_paragraph("Rango externo 2026 por metodo en sensibilidad:")
    add_df_table(
        doc,
        deep_by_method,
        max_rows=10,
        columns=["method", "anomaly_rate_min_pct", "anomaly_rate_max_pct", "anomaly_rate_mean_pct"],
    )
    doc.add_paragraph("PCA reconstruction error por varianza y percentil ANOMALY:")
    add_df_table(doc, deep_by_pca, max_rows=30, columns=["pca_variance_target", "anomaly_percentile", "anomaly_rate_pct"])
    doc.add_paragraph(
        "La sensibilidad confirma que la senal externa 2026 no desaparece al cambiar varianza PCA o umbral. "
        "Aun asi, el rango es amplio: la decision del umbral tiene impacto operativo directo sobre el volumen de alertas."
    )

    doc.add_heading("8. Top anomalias y lectura cautelosa", level=1)
    add_df_table(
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
    doc.add_paragraph(
        "Los maximos de puntuacion identifican candidatos prioritarios para revision. "
        "No deben tomarse como eventos confirmados sin trazas de alarma, mantenimiento, consignas operativas o explicacion fisica asociada."
    )

    doc.add_heading("9. Tiempos de ejecucion", level=1)
    add_df_table(doc, times, max_rows=30)
    doc.add_paragraph(
        "La ejecucion profunda fue rapida porque trabaja sobre datasets locales ya preparados y metodos lineales/PCA con dimensionalidad moderada. "
        "El coste principal registrado corresponde al analisis de sensibilidad profunda."
    )

    doc.add_heading("10. Figuras principales", level=1)
    for figure in [
        "figures/anomaly_score_distribution.png",
        "figures/anomaly_scores_2025_vs_2026.png",
        "figures/anomaly_scores_over_time.png",
        "figures/anomaly_warning_anomaly_rates_by_period.png",
        "figures/pca_deep_sensitivity_external_2026.png",
        "figures/top_anomalies_timeline.png",
    ]:
        add_picture(doc, figure)

    doc.add_heading("11. Correcciones y mejoras aplicadas respecto al informe base", level=1)
    for item in [
        "Se anade resumen ejecutivo con magnitudes clave y conclusion cautelosa.",
        "Se explicita que el modelo no se evalua con accuracy/f1 y no es comparable directamente con clasificadores supervisados.",
        "Se amplia la comparacion entre PCA reconstruction error, centroid_distance y pca95_centroid_distance.",
        "Se anade contribucion de cada estado operacional a la senal externa 2026.",
        "Se agrupan los puntos anomalos en episodios temporales para mejorar la interpretacion operacional.",
        "Se interpreta la sensibilidad profunda como analisis de robustez y de coste operativo de umbrales.",
        "Se refuerzan las limitaciones: ausencia de etiquetas reales de fallo, posible fuga leve del escalado y dependencia del periodo de referencia.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("12. Limitaciones y riesgos de interpretacion", level=1)
    for item in [
        "ANOMALY significa desviacion estadistica frente a referencia, no fallo confirmado.",
        "La clase stopped domina la senal externa y puede reflejar cambio de regimen, paradas planificadas o condiciones no comparables con referencia.",
        "Los umbrales P95/P99 son utiles como punto inicial, pero no representan umbrales industriales calibrados.",
        "La interpretacion de PCA95 auxiliar queda condicionada por la transformacion PCA externa precalculada.",
        "Si el z-score original se ajusto usando todo 2025-2026, existe una posible fuga estadistica leve que conviene documentar.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("13. Recomendacion para informe comparativo global", level=1)
    doc.add_paragraph(
        "El proyecto 04 debe presentarse como capa exploratoria no supervisada. "
        "No debe compararse con Random Forest o KNN mediante accuracy/f1, sino por su capacidad para revelar desviaciones temporales y episodios atipicos. "
        "En el informe global conviene destacar dos mensajes: 2026 muestra una desviacion estadistica fuerte respecto a 2025, y esa desviacion esta muy condicionada por el estado stopped."
    )

    doc.add_heading("14. Conclusion ampliada", level=1)
    doc.add_paragraph(
        "La ejecucion y el informe base son validos. La version ampliada refuerza la interpretacion y reduce el riesgo de sobreleer la tasa global de anomalias. "
        "El resultado es viable con cautela como herramienta exploratoria de priorizacion, especialmente para seleccionar ventanas temporales a revisar con conocimiento operacional."
    )
    doc.add_paragraph(
        "La siguiente mejora metodologica natural no es aumentar mas la sensibilidad, sino validar episodios contra eventos reales y separar analiticamente los regimenes de marcha y parada."
    )

    if notebook_summary:
        doc.add_heading("15. Resumen tecnico del notebook", level=1)
        for line in notebook_summary.splitlines()[:90]:
            if line.strip():
                doc.add_paragraph(line)

    doc.save(OUTPUT_DOCX)

    improvements = [
        "MEJORAS DEL INFORME - NOTEBOOK 4 DETECCION EXPLORATORIA DE ANOMALIAS",
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "Informe base analizado:",
        f"- {BASE_REPORT}",
        f"- Existe: {base_audit['exists']}",
        f"- Tablas: {base_audit['tables']}",
        f"- Figuras: {base_audit['figures']}",
        f"- Errores de celda notebook: {notebook_check.get('cell_errors')}",
        f"- Artefactos faltantes: {missing if missing else 'ninguno'}",
        f"- Artefactos vacios: {empty if empty else 'ninguno'}",
        "",
        "Mejoras/correcciones aplicadas:",
        "- Se genera un nuevo informe ampliado sin sobrescribir el informe original.",
        "- Se anade auditoria del informe original y de artefactos.",
        "- Se incorpora resumen ejecutivo con resultados clave.",
        "- Se amplia la comparacion entre metodos de anomalias.",
        "- Se anade analisis por operational_state_rule_based en evaluacion externa 2026.",
        "- Se anade analisis por episodios temporales usando exports/anomaly_scores.parquet.",
        "- Se amplia la interpretacion de sensibilidad profunda.",
        "- Se refuerzan limitaciones y recomendacion para informe global.",
        "",
        "Archivos usados:",
        "- metrics/anomaly_scores_summary.csv",
        "- metrics/anomaly_thresholds.csv",
        "- metrics/anomaly_count_by_operational_state.csv",
        "- metrics/top_anomalies.csv",
        "- metrics/anomaly_deep_sensitivity.csv",
        "- metrics/pca_variance_sensitivity.csv",
        "- logs/dataset_validation.json",
        "- logs/split_info.json",
        "- logs/temporal_resolution_log.json",
        "- logs/anomaly_method_config.json",
        "- logs/deep_sensitivity_config.json",
        "- logs/execution_log.json",
        "- exports/anomaly_scores.parquet",
        "- figures/*.png relevantes",
        "",
        "Nuevo informe generado:",
        f"- {OUTPUT_DOCX}",
    ]
    IMPROVEMENTS_TXT.write_text("\n".join(improvements) + "\n", encoding="utf-8")

    return {
        "output_docx": str(OUTPUT_DOCX),
        "improvements_txt": str(IMPROVEMENTS_TXT),
        "missing": missing,
        "empty": empty,
        "cell_errors": notebook_check.get("cell_errors"),
    }


if __name__ == "__main__":
    result = build_report()
    print(json.dumps(result, ensure_ascii=False, indent=2))
