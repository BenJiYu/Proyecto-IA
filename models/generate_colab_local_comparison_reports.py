from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import json
import math
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches


ROOT = Path(__file__).resolve().parent
COLAB_ROOT = ROOT / "COLAB models"
ASSETS_DIR = ROOT / "LOCAL_vs_COLAB_assets"
GLOBAL_IMPROVEMENTS = ROOT / "mejoras y sugerencias.txt"
TEMPLATE_NAME = "características informes docx.txt"


@dataclass
class Project:
    code: str
    name: str
    title: str
    model_type: str
    prefix: str
    objective: str
    local_improved_report: str
    comparability_note: str


PROJECTS = [
    Project(
        "01",
        "01_operational_state_random_forest",
        "Random Forest - clasificacion operacional",
        "classification",
        "random_forest",
        "Clasificar operational_state_rule_based con Random Forest supervisado.",
        "reports/informe_resultados_random_forest_mejorado.docx",
        "Comparacion con cautela: local se ejecuto a 1min y Colab final a 10min. La prueba de resolucion temporal de Random Forest se usa como apoyo contextual.",
    ),
    Project(
        "02",
        "02_knn_operational_state",
        "KNN - clasificacion operacional comparativa",
        "classification",
        "knn",
        "Clasificar operational_state_rule_based mediante KNN como contraste por cercania.",
        "reports/informe_resultados_knn_mejorado.docx",
        "Comparable directa para la busqueda normal: ambos usan 1min y GridSearch original. La busqueda ampliada local se excluye de la comparativa principal.",
    ),
    Project(
        "03",
        "03_kmeans_operational_clustering",
        "K-Means - clustering operacional",
        "clustering",
        "kmeans",
        "Explorar estructura no supervisada y contrastarla con estados operacionales derivados por reglas.",
        "reports/informe_resultados_kmeans_mejorado.docx",
        "Comparable directa: ambos usan 1min y el mismo barrido de k.",
    ),
    Project(
        "04",
        "04_anomaly_detection",
        "Deteccion exploratoria de anomalias",
        "anomaly",
        "anomaly_detection",
        "Priorizar registros atipicos mediante scores exploratorios de anomalia.",
        "reports/informe_resultados_anomaly_detection_mejorado.docx",
        "Comparable directa: ambos usan 1min y la misma logica exploratoria.",
    ),
    Project(
        "05",
        "05_power_regression",
        "Regresion de potencia activa",
        "regression",
        "power_regression",
        "Estimar gen_act_pwr en estados de carga con regresion supervisada.",
        "reports/informe_resultados_power_regression_mejorado.docx",
        "Comparacion con cautela: local se ejecuto a 1min; Colab final se ejecuto a 10min tras detener un intento intensivo a 1min por duracion excesiva.",
    ),
]


def load_json(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"__error__": str(exc)}


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def read_text(path: Path) -> str:
    if not path.exists() or path.stat().st_size == 0:
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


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
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return "No disponible"
    seconds = float(seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    if h:
        return f"{h} h {m} min {s:.1f} s"
    if m:
        return f"{m} min {s:.1f} s"
    return f"{s:.1f} s"


def parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def add_kv_table(doc: Document, rows: list[tuple[str, object]]) -> None:
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "Campo"
    table.rows[0].cells[1].text = "Valor"
    for key, value in rows:
        cells = table.add_row().cells
        cells[0].text = str(key)
        cells[1].text = fmt(value)


def add_dataframe(doc: Document, df: pd.DataFrame, max_rows: int = 20, columns: list[str] | None = None) -> None:
    if df is None or df.empty:
        doc.add_paragraph("No disponible en los artefactos generados.")
        return
    shown = df.copy()
    if columns:
        shown = shown[[col for col in columns if col in shown.columns]]
    shown = shown.head(max_rows)
    table = doc.add_table(rows=1, cols=len(shown.columns))
    table.style = "Table Grid"
    for idx, col in enumerate(shown.columns):
        table.rows[0].cells[idx].text = str(col)
    for _, row in shown.iterrows():
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = fmt(value)
    if len(df) > max_rows:
        doc.add_paragraph(f"Tabla truncada a {max_rows} filas. Archivo completo disponible en el CSV correspondiente.")


def add_picture_if_exists(doc: Document, path: Path, comment: str = "", width: float = 6.0) -> None:
    if comment:
        doc.add_paragraph(comment)
    if path.exists() and path.stat().st_size > 0:
        try:
            doc.add_picture(str(path), width=Inches(width))
        except Exception as exc:
            doc.add_paragraph(f"No se pudo insertar la figura {path.name}: {exc}")
    else:
        doc.add_paragraph(f"No disponible: {path}")


def event_total_seconds(events, project_name: str, comparable: bool = False):
    if not isinstance(events, list):
        return None, None, None
    selected = []
    for event in events:
        if comparable and project_name == "02_knn_operational_state" and event.get("stage") == "extended_hyperparameter_search_started":
            break
        if event.get("timestamp_utc"):
            selected.append(parse_ts(event["timestamp_utc"]))
    if not selected:
        return None, None, None
    start = min(selected)
    end = max(selected)
    return (end - start).total_seconds(), start, end


def stage_durations(events):
    result = {}
    if not isinstance(events, list):
        return result
    for event in events:
        details = event.get("details", {}) if isinstance(event.get("details", {}), dict) else {}
        if "duration_sec" in details:
            stage = event.get("stage", "")
            result[stage] = float(details["duration_sec"])
    return result


def file_inventory(base: Path) -> pd.DataFrame:
    rows = []
    for group in ["metrics", "logs", "figures", "models", "exports", "reports"]:
        folder = base / group
        if not folder.exists():
            rows.append({"group": group, "file": "CARPETA AUSENTE", "size_bytes": 0, "last_write": ""})
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                rows.append(
                    {
                        "group": group,
                        "file": str(path.relative_to(base)),
                        "size_bytes": path.stat().st_size,
                        "last_write": path.stat().st_mtime,
                    }
                )
    return pd.DataFrame(rows)


def required_files(project: Project):
    common = [
        "logs/execution_log.json",
        "logs/environment_info.json",
        "logs/temporal_resolution_log.json",
        "logs/split_info.json",
        "reports/notebook_summary.txt",
    ]
    if project.model_type == "classification" and project.prefix == "random_forest":
        return common + [
            "metrics/rf_final_metrics.csv",
            "metrics/rf_tuned_metrics.csv",
            "metrics/rf_baseline_metrics.csv",
            "models/random_forest_operational_state.joblib",
        ]
    if project.model_type == "classification" and project.prefix == "knn":
        return common + [
            "metrics/knn_final_metrics.csv",
            "metrics/knn_tuned_metrics.csv",
            "metrics/knn_baseline_metrics.csv",
            "models/knn_operational_state.joblib",
        ]
    if project.model_type == "clustering":
        return common + [
            "metrics/kmeans_results_by_k.csv",
            "metrics/kmeans_cluster_distribution.csv",
            "models/kmeans_selected_model.joblib",
            "exports/kmeans_cluster_assignments.parquet",
        ]
    if project.model_type == "anomaly":
        return common + [
            "metrics/anomaly_scores_summary.csv",
            "metrics/anomaly_thresholds.csv",
            "metrics/top_anomalies.csv",
            "exports/anomaly_scores.parquet",
        ]
    if project.model_type == "regression":
        return common + [
            "metrics/regression_model_comparison.csv",
            "metrics/regression_gbr_metrics.csv",
            "metrics/regression_final_metrics.csv",
            "models/final_power_regression_model.joblib",
            "exports/regression_predictions.parquet",
        ]
    return common


def audit_project(project: Project, env: str, base: Path) -> dict:
    execution_log = load_json(base / "logs/execution_log.json") or []
    full_time, start, end = event_total_seconds(execution_log, project.name, comparable=False)
    comparable_time, _, comparable_end = event_total_seconds(execution_log, project.name, comparable=True)
    temporal = load_json(base / "logs/temporal_resolution_log.json") or {}
    environment = load_json(base / "logs/environment_info.json") or {}
    selection = load_json(base / "logs/model_selection.json") or {}
    required = required_files(project)
    missing = []
    empty = []
    for rel in required:
        path = base / rel
        if not path.exists():
            missing.append(rel)
        elif path.stat().st_size == 0:
            empty.append(rel)
    status = "OK" if not missing and not empty and full_time is not None else "PARCIAL"
    if missing or empty:
        status = "PARCIAL"
    return {
        "env": env,
        "base": base,
        "exists": base.exists(),
        "status": status,
        "missing": missing,
        "empty": empty,
        "execution_log": execution_log,
        "full_time_sec": full_time,
        "comparable_time_sec": comparable_time,
        "start_utc": start.isoformat() if start else "",
        "end_utc": end.isoformat() if end else "",
        "comparable_end_utc": comparable_end.isoformat() if comparable_end else "",
        "temporal_resolution": temporal.get("temporal_resolution"),
        "n_rows_after": temporal.get("n_rows_after"),
        "environment": environment,
        "selection": selection,
        "stage_durations": stage_durations(execution_log),
        "inventory": file_inventory(base),
        "summary_text": read_text(base / "reports/notebook_summary.txt"),
    }


def metric_classification(base: Path, prefix: str) -> tuple[pd.DataFrame, dict]:
    final = load_csv(base / f"metrics/{prefix}_final_metrics.csv")
    tuned = load_csv(base / f"metrics/{prefix}_tuned_metrics.csv")
    baseline = load_csv(base / f"metrics/{prefix}_baseline_metrics.csv")
    metrics = final if not final.empty else tuned
    key = {}
    if not metrics.empty:
        for split in ["validation", "test_internal", "external_2026_evaluation"]:
            rows = metrics[metrics["split"] == split]
            if not rows.empty:
                row = rows.iloc[0]
                key[f"{split}_accuracy"] = float(row.get("accuracy", np.nan))
                key[f"{split}_f1_macro"] = float(row.get("f1_macro", np.nan))
                key[f"{split}_f1_weighted"] = float(row.get("f1_weighted", np.nan))
    return metrics, key | {"baseline_rows": len(baseline), "tuned_rows": len(tuned)}


def metric_kmeans(base: Path) -> tuple[pd.DataFrame, dict]:
    results = load_csv(base / "metrics/kmeans_results_by_k.csv")
    selection = load_json(base / "logs/model_selection.json") or {}
    key = {"selected_k": selection.get("selected_k")}
    if not results.empty and key["selected_k"] is not None:
        row = results[results["k"] == key["selected_k"]]
        if not row.empty:
            row = row.iloc[0]
            key.update(
                {
                    "selected_silhouette": float(row.get("silhouette_score_sampled", np.nan)),
                    "selected_ari_2025": float(row.get("ari_vs_operational_state_2025", np.nan)),
                    "selected_nmi_2025": float(row.get("nmi_vs_operational_state_2025", np.nan)),
                    "selected_ari_2026": float(row.get("ari_vs_operational_state_2026", np.nan)),
                    "selected_nmi_2026": float(row.get("nmi_vs_operational_state_2026", np.nan)),
                }
            )
    return results, key


def metric_anomaly(base: Path) -> tuple[pd.DataFrame, dict]:
    scores = load_csv(base / "metrics/anomaly_scores_summary.csv")
    key = {}
    if not scores.empty:
        primary = scores[scores["method"] == "pca_reconstruction_error"]
        if primary.empty:
            primary = scores
        for split in ["train", "validation", "test_internal", "external_2026_evaluation"]:
            rows = primary[primary["split"] == split]
            if not rows.empty:
                row = rows.iloc[0]
                key[f"{split}_anomaly_rate"] = float(row.get("anomaly_rate", np.nan))
                key[f"{split}_warning_rate"] = float(row.get("warning_rate", np.nan))
                key[f"{split}_score_p99"] = float(row.get("anomaly_score_p99", np.nan))
                key[f"{split}_score_max"] = float(row.get("anomaly_score_max", np.nan))
    return scores, key


def metric_regression(base: Path) -> tuple[pd.DataFrame, dict]:
    comparison = load_csv(base / "metrics/regression_model_comparison.csv")
    key = {}
    if not comparison.empty:
        for model in ["linear_regression", "gradient_boosting"]:
            for split in ["validation", "test_internal", "external_2026_evaluation"]:
                rows = comparison[(comparison["model"] == model) & (comparison["split"] == split)]
                if not rows.empty:
                    row = rows.iloc[0]
                    key[f"{model}_{split}_rmse"] = float(row.get("rmse", np.nan))
                    key[f"{model}_{split}_mae"] = float(row.get("mae", np.nan))
                    key[f"{model}_{split}_r2"] = float(row.get("r2", np.nan))
    return comparison, key


def project_metrics(project: Project, base: Path) -> tuple[pd.DataFrame, dict]:
    if project.model_type == "classification":
        prefix = "rf" if project.prefix == "random_forest" else "knn"
        return metric_classification(base, prefix)
    if project.model_type == "clustering":
        return metric_kmeans(base)
    if project.model_type == "anomaly":
        return metric_anomaly(base)
    if project.model_type == "regression":
        return metric_regression(base)
    return pd.DataFrame(), {}


def report_name(project: Project, improved: bool) -> str:
    suffix = "_colab_mejorado.docx" if improved else "_colab.docx"
    return f"informe_resultados_{project.prefix}{suffix}"


def model_figures(base: Path, project: Project) -> list[Path]:
    if project.model_type == "classification":
        return sorted((base / "figures").glob("*.png"))[:6]
    if project.model_type == "clustering":
        return [base / "figures/kmeans_elbow_curve.png", base / "figures/kmeans_silhouette_by_k.png", base / "figures/kmeans_pca_clusters.png", base / "figures/kmeans_pca_operational_state.png"]
    if project.model_type == "anomaly":
        return [base / "figures/anomaly_score_distribution.png", base / "figures/anomaly_scores_over_time.png", base / "figures/top_anomalies_timeline.png", base / "figures/pca_deep_sensitivity_external_2026.png"]
    if project.model_type == "regression":
        return [base / "figures/regression_real_vs_predicted_external_2026.png", base / "figures/regression_residuals_external_2026.png", base / "figures/regression_absolute_error_by_load_level.png", base / "figures/feature_importance_gbr.png"]
    return []


def generate_colab_report(project: Project, audit: dict, metrics_df: pd.DataFrame, key_metrics: dict, improved: bool) -> Path:
    reports_dir = audit["base"] / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out = reports_dir / report_name(project, improved)
    doc = Document()
    title = f"Informe {'mejorado ' if improved else ''}COLAB - {project.title}"
    doc.add_heading(title, level=0)
    add_kv_table(
        doc,
        [
            ("Fecha de generacion", datetime.now().isoformat(timespec="seconds")),
            ("Proyecto Colab", str(audit["base"])),
            ("Documento de referencia", TEMPLATE_NAME),
            ("Estado de integridad", audit["status"]),
            ("Objetivo", project.objective),
        ],
    )

    doc.add_heading("1. Integridad de entregables", level=1)
    add_kv_table(
        doc,
        [
            ("Artefactos requeridos ausentes", audit["missing"] or "Ninguno"),
            ("Artefactos vacios", audit["empty"] or "Ninguno"),
            ("Tiempo total Colab", fmt_time(audit["full_time_sec"])),
            ("Inicio UTC", audit["start_utc"]),
            ("Fin UTC", audit["end_utc"]),
            ("Resolucion temporal", audit["temporal_resolution"]),
            ("Filas tras resolucion", audit["n_rows_after"]),
            ("Entorno", audit["environment"].get("platform")),
        ],
    )

    doc.add_heading("2. Configuracion y ejecucion", level=1)
    selection = audit["selection"] or {}
    add_kv_table(
        doc,
        [
            ("Seleccion de modelo/configuracion", selection),
            ("Duraciones principales", {k: fmt_time(v) for k, v in audit["stage_durations"].items() if any(s in k for s in ["hyperparameter", "kmeans", "anomaly", "sensitivity", "gradient"])}),
            ("Comparabilidad prevista", project.comparability_note),
        ],
    )

    doc.add_heading("3. Metricas principales", level=1)
    if not metrics_df.empty:
        add_dataframe(doc, metrics_df, max_rows=20)
    else:
        doc.add_paragraph("No se encontraron metricas tabulares principales para este modelo.")
    if key_metrics:
        add_kv_table(doc, sorted(key_metrics.items()))

    doc.add_heading("4. Analisis tecnico", level=1)
    if project.model_type == "classification":
        doc.add_paragraph(
            "La ejecucion Colab reproduce el flujo supervisado de clasificacion y conserva la evaluacion externa 2026 fuera del proceso de seleccion. "
            "La lectura debe centrarse en f1_macro, porque penaliza las clases minoritarias y la clase transient."
        )
    elif project.model_type == "clustering":
        doc.add_paragraph(
            "La ejecucion Colab reproduce el analisis no supervisado. La calidad debe interpretarse como estructura geometrica, no como validacion de estados fisicos certificados."
        )
    elif project.model_type == "anomaly":
        doc.add_paragraph(
            "La ejecucion Colab reproduce un analisis exploratorio de anomalias. Las etiquetas ANOMALY/WARNING son priorizaciones estadisticas, no fallos certificados."
        )
    elif project.model_type == "regression":
        doc.add_paragraph(
            "La ejecucion Colab de regresion se evalua como estimacion contemporanea de potencia, no como forecasting. La seleccion interna se mantiene sin usar 2026 para optimizar."
        )

    if improved:
        doc.add_heading("5. Revision critica y mejoras incorporadas", level=1)
        doc.add_paragraph(
            "El informe mejorado anade una lectura explicita de integridad, comparabilidad y coste computacional. "
            "Tambien separa resultados del modelo de resultados del entorno Colab, para evitar atribuir a la tecnica lo que depende de runtime gratuito."
        )
        if project.name == "02_knn_operational_state":
            doc.add_paragraph(
                "No se plantea KNN con GridSearch ampliado en Colab: en local requirio unas 17 h 30 min y Colab ya fue muy superior en tiempo para la busqueda normal."
            )
        if project.name == "05_power_regression":
            doc.add_paragraph(
                "La ejecucion final Colab usa 10min tras un intento intensivo a 1min detenido por duracion excesiva; por eso las metricas son utiles, pero la comparacion con local es cautelosa."
            )

    doc.add_heading("6. Figuras y artefactos", level=1)
    for fig in model_figures(audit["base"], project):
        if fig.exists():
            add_picture_if_exists(doc, fig, fig.name)
    doc.add_paragraph("Inventario resumido de artefactos:")
    inv = audit["inventory"].groupby("group").agg(n_files=("file", "count"), total_bytes=("size_bytes", "sum")).reset_index()
    add_dataframe(doc, inv, max_rows=20)

    doc.add_heading("7. Limitaciones y conclusion", level=1)
    doc.add_paragraph(
        "El informe se basa exclusivamente en artefactos Colab existentes. No se reentreno ningun modelo, no se corrigieron metricas y no se inventaron resultados."
    )
    doc.add_paragraph(
        "Conclusion: la ejecucion Colab es valida como evidencia de portabilidad cuando los artefactos estan completos, pero su interpretacion debe considerar tiempos superiores, cuota gratuita y cambios de resolucion cuando existan."
    )
    doc.save(out)
    return out


def write_colab_improvements(project: Project, audit: dict, base_doc: Path, improved_doc: Path) -> Path:
    out = audit["base"] / "reports" / f"mejoras_informe_{project.prefix}_colab.txt"
    lines = [
        f"MEJORAS Y SUGERENCIAS - COLAB {project.title}",
        "=" * 70,
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        f"Informe base: {base_doc}",
        f"Informe mejorado: {improved_doc}",
        "",
        "Integridad:",
        f"- Estado: {audit['status']}",
        f"- Ausentes: {audit['missing'] or 'Ninguno'}",
        f"- Vacios: {audit['empty'] or 'Ninguno'}",
        f"- Tiempo total Colab: {fmt_time(audit['full_time_sec'])}",
        f"- Resolucion temporal: {audit['temporal_resolution']}",
        "",
        "Mejoras aplicadas al informe:",
        "- Se anadio bloque de integridad de entregables.",
        "- Se documento comparabilidad frente a local.",
        "- Se separo calidad de modelo y rendimiento del entorno Colab.",
        "- Se conservaron limitaciones metodologicas sin inventar resultados.",
    ]
    if project.name == "02_knn_operational_state":
        lines += [
            "",
            "Nota KNN ampliado:",
            "- No se recomienda ejecutar el GridSearch ampliado en Colab gratuito.",
            "- En local requirio unas 17 h 30 min y la busqueda normal ya mostro tiempos Colab muy superiores.",
        ]
    if project.name == "05_power_regression":
        lines += [
            "",
            "Nota Power Regression:",
            "- La ejecucion final Colab usa 10min.",
            "- El intento intensivo a 1min no se usa como metrica final; se documenta como evidencia de inviabilidad practica.",
        ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def compare_metrics_table(project: Project, local_metrics: pd.DataFrame, colab_metrics: pd.DataFrame) -> pd.DataFrame:
    if project.model_type == "classification":
        cols = ["split", "accuracy", "f1_macro", "f1_weighted", "n_rows", "predict_time_sec"]
        l = local_metrics[cols].copy() if not local_metrics.empty else pd.DataFrame(columns=cols)
        c = colab_metrics[cols].copy() if not colab_metrics.empty else pd.DataFrame(columns=cols)
        l = l.rename(columns={col: f"local_{col}" for col in cols if col != "split"})
        c = c.rename(columns={col: f"colab_{col}" for col in cols if col != "split"})
        merged = l.merge(c, on="split", how="outer")
        if "local_f1_macro" in merged and "colab_f1_macro" in merged:
            merged["delta_colab_minus_local_f1_macro"] = merged["colab_f1_macro"] - merged["local_f1_macro"]
        return merged
    if project.model_type == "clustering":
        cols = [
            "k",
            "silhouette_score_sampled",
            "ari_vs_operational_state_2025",
            "nmi_vs_operational_state_2025",
            "ari_vs_operational_state_2026",
            "nmi_vs_operational_state_2026",
            "fit_time_sec",
        ]
        l = local_metrics[[col for col in cols if col in local_metrics]].copy()
        c = colab_metrics[[col for col in cols if col in colab_metrics]].copy()
        l = l.rename(columns={col: f"local_{col}" for col in l.columns if col != "k"})
        c = c.rename(columns={col: f"colab_{col}" for col in c.columns if col != "k"})
        return l.merge(c, on="k", how="outer")
    if project.model_type == "anomaly":
        cols = ["method", "split", "n_rows", "anomaly_rate", "warning_rate", "anomaly_score_p99", "anomaly_score_max"]
        l = local_metrics[[col for col in cols if col in local_metrics]].copy()
        c = colab_metrics[[col for col in cols if col in colab_metrics]].copy()
        l = l.rename(columns={col: f"local_{col}" for col in l.columns if col not in ["method", "split"]})
        c = c.rename(columns={col: f"colab_{col}" for col in c.columns if col not in ["method", "split"]})
        return l.merge(c, on=["method", "split"], how="outer")
    if project.model_type == "regression":
        cols = ["model", "split", "n_rows", "mae", "rmse", "median_absolute_error", "r2", "predict_time_sec", "train_time_sec"]
        l = local_metrics[[col for col in cols if col in local_metrics]].copy()
        c = colab_metrics[[col for col in cols if col in colab_metrics]].copy()
        l = l.rename(columns={col: f"local_{col}" for col in l.columns if col not in ["model", "split"]})
        c = c.rename(columns={col: f"colab_{col}" for col in c.columns if col not in ["model", "split"]})
        merged = l.merge(c, on=["model", "split"], how="outer")
        if "local_rmse" in merged and "colab_rmse" in merged:
            merged["delta_colab_minus_local_rmse"] = merged["colab_rmse"] - merged["local_rmse"]
        return merged
    return pd.DataFrame()


def generate_model_comparison_doc(project: Project, local_audit: dict, colab_audit: dict, local_metrics: pd.DataFrame, colab_metrics: pd.DataFrame, colab_improved: Path) -> tuple[Path, pd.DataFrame]:
    local_reports = local_audit["base"] / "reports"
    local_reports.mkdir(parents=True, exist_ok=True)
    out = local_reports / f"{project.name}_LOCAL_vs_COLAB.docx"
    table = compare_metrics_table(project, local_metrics, colab_metrics)
    doc = Document()
    doc.add_heading(f"{project.title} - LOCAL vs COLAB", level=0)
    add_kv_table(
        doc,
        [
            ("Fecha de generacion", datetime.now().isoformat(timespec="seconds")),
            ("Informe local mejorado", str(local_audit["base"] / project.local_improved_report)),
            ("Informe Colab mejorado", str(colab_improved)),
            ("Comparabilidad", project.comparability_note),
            ("Estado local", local_audit["status"]),
            ("Estado Colab", colab_audit["status"]),
        ],
    )
    doc.add_heading("1. Integridad y configuracion", level=1)
    add_dataframe(
        doc,
        pd.DataFrame(
            [
                {
                    "entorno": "LOCAL",
                    "resolucion": local_audit["temporal_resolution"],
                    "filas": local_audit["n_rows_after"],
                    "tiempo_total": fmt_time(local_audit["full_time_sec"]),
                    "tiempo_comparable": fmt_time(local_audit["comparable_time_sec"]),
                    "plataforma": local_audit["environment"].get("platform"),
                },
                {
                    "entorno": "COLAB",
                    "resolucion": colab_audit["temporal_resolution"],
                    "filas": colab_audit["n_rows_after"],
                    "tiempo_total": fmt_time(colab_audit["full_time_sec"]),
                    "tiempo_comparable": fmt_time(colab_audit["comparable_time_sec"]),
                    "plataforma": colab_audit["environment"].get("platform"),
                },
            ]
        ),
        max_rows=5,
    )
    doc.add_heading("2. Comparacion de metricas", level=1)
    add_dataframe(doc, table, max_rows=30)

    doc.add_heading("3. Analisis comparativo", level=1)
    local_time = local_audit["comparable_time_sec"]
    colab_time = colab_audit["comparable_time_sec"]
    ratio = None if not local_time or not colab_time else colab_time / local_time
    doc.add_paragraph(
        f"Ratio de tiempo Colab/local sobre la ejecucion comparable: {fmt(ratio, 3) if ratio is not None else 'No disponible'}. "
        "Este ratio debe leerse junto con la resolucion temporal y la integridad de artefactos."
    )
    if project.name == "01_operational_state_random_forest":
        doc.add_paragraph(
            "Random Forest Colab final usa 10min y aun asi tarda bastante mas que la ejecucion local a 1min. "
            "La prueba de resolucion temporal muestra que 10min conserva metricas cercanas, pero no permite afirmar equivalencia estricta."
        )
    elif project.name == "02_knn_operational_state":
        doc.add_paragraph(
            "KNN es la evidencia mas fuerte de penalizacion Colab en CPU: con la misma resolucion 1min y busqueda normal, Colab tarda varias horas frente a minutos en local. "
            "Por eso la busqueda ampliada queda descartada razonablemente en Colab gratuito."
        )
    elif project.name == "03_kmeans_operational_clustering":
        doc.add_paragraph(
            "K-Means reproduce practicamente las mismas metricas, pero con un coste temporal mayor en Colab. Al ser exploratorio, la portabilidad queda demostrada."
        )
    elif project.name == "04_anomaly_detection":
        doc.add_paragraph(
            "Anomaly Detection conserva artefactos equivalentes y tiempos bajos en ambos entornos, aunque Colab sigue siendo mas lento. Es el mejor candidato para demo ligera en Colab."
        )
    elif project.name == "05_power_regression":
        doc.add_paragraph(
            "Power Regression final en Colab usa 10min tras un intento intensivo no finalizado. Las metricas son coherentes con local, pero la comparacion no es directa. "
            "La experiencia respalda usar local como entorno de referencia para busquedas intensivas."
        )

    doc.add_heading("4. Puntos fuertes, mejoras y sugerencias", level=1)
    for item in [
        "Local ofrece mayor control de ejecucion, trazabilidad y estabilidad para tareas pesadas.",
        "Colab aporta portabilidad y capacidad de reproducir artefactos en un entorno externo, pero con rendimiento no garantizado.",
        "Las comparaciones no homogeneas por resolucion deben presentarse como evidencia de entorno, no como competicion directa de metricas.",
        "Los informes mejorados Colab son adecuados como entregable auxiliar, no sustituyen a los informes locales principales.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("5. Conclusion", level=1)
    if project.name in ["02_knn_operational_state", "03_kmeans_operational_clustering", "04_anomaly_detection"]:
        doc.add_paragraph(
            "La ejecucion Colab es comparable en resultado, pero local es superior en tiempo y control. Colab queda como entorno de comprobacion, no como entorno principal."
        )
    else:
        doc.add_paragraph(
            "La comparativa se considera valida con cautela por cambio de resolucion. Local sigue siendo la referencia principal; Colab resulta util si se adapta la configuracion."
        )
    doc.save(out)
    return out, table


def generate_global_assets(summary: pd.DataFrame, metric_tables: dict[str, pd.DataFrame]) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(ASSETS_DIR / "LOCAL_vs_COLAB_resumen_ejecuciones.csv", index=False)

    plot_df = summary.copy()
    plot_df = plot_df.dropna(subset=["local_comparable_time_sec", "colab_comparable_time_sec"])
    if not plot_df.empty:
        labels = plot_df["project_code"] + " " + plot_df["project_short"]
        x = np.arange(len(plot_df))
        width = 0.36
        plt.figure(figsize=(11, 5))
        plt.bar(x - width / 2, plot_df["local_comparable_time_sec"] / 60, width, label="Local")
        plt.bar(x + width / 2, plot_df["colab_comparable_time_sec"] / 60, width, label="Colab")
        plt.xticks(x, labels, rotation=20, ha="right")
        plt.ylabel("Minutos")
        plt.title("Tiempo de ejecucion comparable: Local vs Colab")
        plt.grid(axis="y", alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "LOCAL_vs_COLAB_tiempos.png", dpi=160)
        plt.close()

        plt.figure(figsize=(10, 4.8))
        plt.bar(labels, plot_df["time_ratio_colab_over_local"])
        plt.xticks(rotation=20, ha="right")
        plt.ylabel("Ratio Colab / Local")
        plt.title("Penalizacion relativa de tiempo en Colab")
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "LOCAL_vs_COLAB_ratios.png", dpi=160)
        plt.close()

    metric_rows = []
    for project_name, table in metric_tables.items():
        if table.empty:
            continue
        temp = table.copy()
        temp.insert(0, "project", project_name)
        metric_rows.append(temp)
    if metric_rows:
        pd.concat(metric_rows, ignore_index=True).to_csv(ASSETS_DIR / "LOCAL_vs_COLAB_metricas_comparadas.csv", index=False)


def generate_global_report(summary: pd.DataFrame, comparison_docs: dict[str, Path], improved: bool) -> Path:
    out = ROOT / ("LOCAL_vs_COLAB_mejorado.docx" if improved else "LOCAL_vs_COLAB.docx")
    doc = Document()
    doc.add_heading("Informe global LOCAL vs COLAB" + (" - mejorado" if improved else ""), level=0)
    add_kv_table(
        doc,
        [
            ("Fecha de generacion", datetime.now().isoformat(timespec="seconds")),
            ("Directorio local", str(ROOT)),
            ("Directorio Colab", str(COLAB_ROOT)),
            ("Base metodologica", "Artefactos reales generados por notebooks locales y Colab."),
            ("Reentrenamiento", "No"),
        ],
    )

    doc.add_heading("1. Resumen ejecutivo", level=1)
    doc.add_paragraph(
        "La comparativa muestra que Colab gratuito permite reproducir artefactos y validar portabilidad, pero no compite con el entorno local en rendimiento, estabilidad y control. "
        "En ejecuciones pesadas con busqueda de hiperparametros, el entorno local debe mantenerse como referencia principal."
    )
    add_dataframe(
        doc,
        summary[
            [
                "project_code",
                "project_short",
                "comparability",
                "local_resolution",
                "colab_resolution",
                "local_time",
                "colab_time",
                "time_ratio_colab_over_local",
                "conclusion_short",
            ]
        ],
        max_rows=10,
    )

    doc.add_heading("2. Tiempos de ejecucion", level=1)
    add_picture_if_exists(doc, ASSETS_DIR / "LOCAL_vs_COLAB_tiempos.png", "Comparacion de tiempos comparables.")
    add_picture_if_exists(doc, ASSETS_DIR / "LOCAL_vs_COLAB_ratios.png", "Ratio Colab/local.")
    doc.add_paragraph(
        "Los tiempos se interpretan con cautela cuando cambia la resolucion temporal. Para KNN se excluye deliberadamente el GridSearch ampliado local de 17 h 30 min, porque no fue una ejecucion razonable para Colab gratuito."
    )

    doc.add_heading("3. Comentarios por modelo", level=1)
    for _, row in summary.iterrows():
        doc.add_heading(f"{row['project_code']} - {row['project_short']}", level=2)
        add_kv_table(
            doc,
            [
                ("Comparabilidad", row["comparability"]),
                ("Tiempo local", row["local_time"]),
                ("Tiempo Colab", row["colab_time"]),
                ("Ratio Colab/local", row["time_ratio_colab_over_local"]),
                ("Informe comparativo", str(comparison_docs.get(row["project_name"], ""))),
            ],
        )
        doc.add_paragraph(row["commentary"])

    doc.add_heading("4. KNN ampliado y ejecuciones no planteadas en Colab", level=1)
    doc.add_paragraph(
        "No se plantea ejecutar KNN con GridSearch ampliado en Colab gratuito. En local requirio aproximadamente 17 h 30 min y no mejoro f1_macro frente al GridSearch normal. "
        "Dado que las ejecuciones Colab observadas fueron muy superiores a las locales incluso en configuraciones normales, seria inviable por tiempo, riesgo de desconexion y condiciones del entorno gratuito."
    )

    doc.add_heading("5. Power Regression y cambio de resolucion", level=1)
    doc.add_paragraph(
        "Power Regression es el caso mas claro de adaptacion del experimento: la ejecucion intensiva a 1min con busqueda de hiperparametros se detuvo tras varias horas y la ejecucion final Colab se realizo a 10min. "
        "Las metricas son coherentes con local, pero no son comparables de forma estricta por resolucion. Este caso demuestra que Colab gratuito puede servir para una configuracion ligera, no para la ejecucion intensiva de referencia."
    )

    doc.add_heading("6. Conclusiones de entorno", level=1)
    for item in [
        "Local gana en rendimiento y control operativo.",
        "Colab gana en portabilidad y demostracion externa, siempre que se adapten configuraciones pesadas.",
        "Drive y runtime gratuito introducen incertidumbre de persistencia y tiempo.",
        "La reduccion de resolucion temporal puede hacer viable Colab, pero convierte la comparacion en cautelosa.",
        "Los artefactos Colab completados son utiles para justificar reproducibilidad, no sustituyen la ejecucion local principal.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    if improved:
        doc.add_heading("7. Revision y mejora aplicada", level=1)
        doc.add_paragraph(
            "La version mejorada refuerza la distincion entre comparacion directa y comparacion con cautela, incorpora la justificacion del KNN ampliado no ejecutado en Colab y explicita que los fallos o intentos detenidos forman parte de la evidencia de entorno."
        )
        doc.add_paragraph(
            "Se recomienda presentar esta comparativa como evidencia empirica de infraestructura: el PC local no es un lujo, sino el entorno de referencia para modelado intensivo y trazabilidad."
        )

    doc.add_heading("Conclusion final", level=1)
    doc.add_paragraph(
        "El entorno local es mejor para el proyecto en terminos de tiempo, estabilidad, trazabilidad y control de artefactos. Colab gratuito es valido como entorno auxiliar para comprobar portabilidad y ejecutar versiones ligeras, pero no como plataforma principal para busquedas de hiperparametros extensas. "
        "La comparativa justifica mantener el entorno local como referencia de la fase de modelado y usar Colab solo como apoyo demostrativo o reproducible con configuraciones adaptadas."
    )
    doc.save(out)
    return out


def append_global_improvements(summary: pd.DataFrame, generated_docs: list[Path]) -> None:
    lines = [
        "",
        "=" * 70,
        "MEJORAS Y SUGERENCIAS - COMPARATIVA LOCAL VS COLAB",
        "=" * 70,
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "Documentos generados:",
        *[f"- {path}" for path in generated_docs],
        "",
        "Puntos clave:",
        "- Se generaron informes Colab base y mejorados para los cinco modelos.",
        "- Se generaron informes LOCAL_vs_COLAB por modelo en las carpetas locales.",
        "- Se genero informe global LOCAL_vs_COLAB y version mejorada en el directorio principal.",
        "- KNN GridSearch ampliado no se plantea en Colab gratuito por inviabilidad temporal y ausencia de mejora en local.",
        "- Power Regression Colab final se interpreta como configuracion 10min tras intento intensivo no finalizado.",
        "",
        "Resumen de comparabilidad:",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"- {row['project_code']} {row['project_short']}: {row['comparability']}; tiempo local {row['local_time']}; tiempo Colab {row['colab_time']}."
        )
    lines += [
        "",
        "Recomendacion final:",
        "- Usar local como entorno de referencia para ejecuciones pesadas y Colab como soporte de portabilidad/demo.",
        "- Documentar siempre resolucion temporal, estado de artefactos y si la comparacion es directa o cautelosa.",
    ]
    with GLOBAL_IMPROVEMENTS.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def short_name(project: Project) -> str:
    return {
        "01": "Random Forest",
        "02": "KNN",
        "03": "K-Means",
        "04": "Anomaly",
        "05": "Power Regression",
    }[project.code]


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    comparison_docs = {}
    metric_tables = {}
    generated_docs = []

    for project in PROJECTS:
        print(f"Procesando {project.code} {project.name}")
        local_base = ROOT / project.name
        colab_base = COLAB_ROOT / project.name
        local_audit = audit_project(project, "LOCAL", local_base)
        colab_audit = audit_project(project, "COLAB", colab_base)
        local_metrics, local_key = project_metrics(project, local_base)
        colab_metrics, colab_key = project_metrics(project, colab_base)

        colab_base_doc = generate_colab_report(project, colab_audit, colab_metrics, colab_key, improved=False)
        colab_improved_doc = generate_colab_report(project, colab_audit, colab_metrics, colab_key, improved=True)
        colab_improvements = write_colab_improvements(project, colab_audit, colab_base_doc, colab_improved_doc)

        comparison_doc, comparison_table = generate_model_comparison_doc(project, local_audit, colab_audit, local_metrics, colab_metrics, colab_improved_doc)
        metric_tables[project.name] = comparison_table
        comparison_docs[project.name] = comparison_doc
        generated_docs += [colab_base_doc, colab_improved_doc, colab_improvements, comparison_doc]

        local_time = local_audit["comparable_time_sec"]
        colab_time = colab_audit["comparable_time_sec"]
        ratio = None if not local_time or not colab_time else colab_time / local_time
        direct = (
            project.name in ["02_knn_operational_state", "03_kmeans_operational_clustering", "04_anomaly_detection"]
            and local_audit["temporal_resolution"] == colab_audit["temporal_resolution"]
        )
        comparability = "Directa" if direct else "Con cautela"
        if project.name == "02_knn_operational_state":
            local_display = local_time
        else:
            local_display = local_audit["full_time_sec"]
        summary_rows.append(
            {
                "project_code": project.code,
                "project_name": project.name,
                "project_short": short_name(project),
                "comparability": comparability,
                "local_resolution": local_audit["temporal_resolution"],
                "colab_resolution": colab_audit["temporal_resolution"],
                "local_time": fmt_time(local_display),
                "colab_time": fmt_time(colab_audit["full_time_sec"]),
                "local_comparable_time_sec": local_time,
                "colab_comparable_time_sec": colab_time,
                "time_ratio_colab_over_local": ratio,
                "local_rows": local_audit["n_rows_after"],
                "colab_rows": colab_audit["n_rows_after"],
                "local_status": local_audit["status"],
                "colab_status": colab_audit["status"],
                "conclusion_short": "Local preferente" if project.code != "04" else "Colab viable como demo ligera; local preferente",
                "commentary": project.comparability_note,
            }
        )

    summary = pd.DataFrame(summary_rows)
    generate_global_assets(summary, metric_tables)
    global_doc = generate_global_report(summary, comparison_docs, improved=False)
    global_improved = generate_global_report(summary, comparison_docs, improved=True)
    generated_docs += [global_doc, global_improved, ASSETS_DIR / "LOCAL_vs_COLAB_resumen_ejecuciones.csv", ASSETS_DIR / "LOCAL_vs_COLAB_metricas_comparadas.csv", ASSETS_DIR / "LOCAL_vs_COLAB_tiempos.png", ASSETS_DIR / "LOCAL_vs_COLAB_ratios.png"]
    append_global_improvements(summary, generated_docs)
    print("Generacion completada.")
    print(global_doc)
    print(global_improved)


if __name__ == "__main__":
    main()
