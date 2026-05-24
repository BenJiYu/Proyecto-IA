from datetime import datetime
from pathlib import Path
import json

import pandas as pd
from docx import Document
from docx.shared import Inches


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_TYPE = "clustering"
REPORT_TITLE = "Informe de resultados - K-Means clustering operacional"
OUTPUT_DOCX = "informe_resultados_kmeans.docx"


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


def fmt_value(value):
    if value is None:
        return "No disponible"
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    try:
        if pd.isna(value):
            return "No disponible"
    except TypeError:
        pass
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def add_kv_table(doc, rows):
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "Campo"
    table.rows[0].cells[1].text = "Valor"
    for key, value in rows:
        cells = table.add_row().cells
        cells[0].text = str(key)
        cells[1].text = fmt_value(value)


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
            cells[idx].text = fmt_value(value)
    if len(df) > max_rows:
        doc.add_paragraph(
            f"Tabla truncada a {max_rows} filas. Archivo completo disponible en metrics/."
        )


def add_artifact_list(doc, output_name):
    for group in ["metrics", "logs", "figures", "models", "exports", "reports"]:
        doc.add_paragraph(group + ":")
        files = list_files(group)
        if group == "reports":
            files = [p for p in files if p.name != output_name]
        if not files:
            doc.add_paragraph("No se encontraron archivos.")
            continue
        for path in files:
            doc.add_paragraph(str(path.relative_to(PROJECT_DIR)), style="List Bullet")


def summarize_times(execution_log):
    if not execution_log:
        return []
    rows = []
    for event in execution_log:
        stage = event.get("stage", "")
        details = event.get("details", {})
        if stage.endswith("_finished") and "duration_sec" in details:
            rows.append((stage.replace("_finished", ""), f"{details['duration_sec']:.3f} s"))
    total = 0.0
    for _, value in rows:
        try:
            total += float(value.replace(" s", ""))
        except ValueError:
            pass
    if rows:
        rows.append(("Total aproximado de etapas registradas", f"{total:.3f} s"))
    return rows


def metric_row(df, k):
    if df is None or df.empty:
        return None
    rows = df[df["k"] == k]
    if rows.empty:
        return None
    return rows.iloc[0]


def best_by(df, column):
    if df is None or df.empty or column not in df.columns:
        return None
    return df.sort_values(column, ascending=False).iloc[0]


def add_interpretation(doc, k_results, model_selection):
    selected_k = None
    if model_selection:
        selected_k = model_selection.get("selected_k")

    selected = metric_row(k_results, selected_k) if selected_k is not None else None
    best_sil = best_by(k_results, "silhouette_score_sampled")
    best_nmi_2025 = best_by(k_results, "nmi_vs_operational_state_2025")
    best_nmi_2026 = best_by(k_results, "nmi_vs_operational_state_2026")

    if selected is not None:
        doc.add_paragraph(
            "El modelo seleccionado usa k="
            f"{int(selected['k'])}, con silhouette muestreado "
            f"{selected['silhouette_score_sampled']:.6f}, ARI 2025 "
            f"{selected['ari_vs_operational_state_2025']:.6f} y NMI 2025 "
            f"{selected['nmi_vs_operational_state_2025']:.6f}."
        )
        doc.add_paragraph(
            "La seleccion esta basada en criterio geometrico no supervisado. "
            "Por tanto, no debe interpretarse como una validacion directa de los "
            "estados operacionales definidos por reglas."
        )

    if best_sil is not None:
        doc.add_paragraph(
            "El mayor silhouette corresponde a k="
            f"{int(best_sil['k'])}. Este resultado indica separacion geometrica "
            "fuerte, pero no necesariamente coincidencia semantica con estados "
            "operacionales."
        )

    if best_nmi_2025 is not None and best_nmi_2026 is not None:
        doc.add_paragraph(
            "La mejor correspondencia con operational_state_rule_based se observa "
            f"en k={int(best_nmi_2025['k'])} para 2025 "
            f"(NMI={best_nmi_2025['nmi_vs_operational_state_2025']:.6f}) y "
            f"en k={int(best_nmi_2026['k'])} para 2026 "
            f"(NMI={best_nmi_2026['nmi_vs_operational_state_2026']:.6f}). "
            "Esto sugiere que k=5 puede ser interpretativamente interesante, "
            "aunque no fue el seleccionado por el criterio puramente no supervisado."
        )


def build_report():
    reports_dir = PROJECT_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    environment = load_json(PROJECT_DIR / "logs" / "environment_info.json")
    execution_log = load_json(PROJECT_DIR / "logs" / "execution_log.json")
    dataset_validation = load_json(PROJECT_DIR / "logs" / "dataset_validation.json")
    alignment_log = load_json(PROJECT_DIR / "logs" / "dataset_alignment_log.json")
    split_info = load_json(PROJECT_DIR / "logs" / "split_info.json")
    temporal_log = load_json(PROJECT_DIR / "logs" / "temporal_resolution_log.json")
    model_selection = load_json(PROJECT_DIR / "logs" / "model_selection.json")
    pca_info = load_json(PROJECT_DIR / "logs" / "pca_visualization_info.json")
    notebook_summary = read_text(PROJECT_DIR / "reports" / "notebook_summary.txt")

    dataset_summary = load_csv(PROJECT_DIR / "metrics" / "dataset_basic_summary.csv")
    split_distribution = load_csv(PROJECT_DIR / "metrics" / "split_distribution.csv")
    k_results = load_csv(PROJECT_DIR / "metrics" / "kmeans_results_by_k_2025.csv")
    k_results_2026 = load_csv(PROJECT_DIR / "metrics" / "kmeans_results_by_k_2026_assignment.csv")
    cluster_distribution = load_csv(PROJECT_DIR / "metrics" / "kmeans_cluster_distribution.csv")
    cluster_profile = load_csv(PROJECT_DIR / "metrics" / "kmeans_cluster_profile.csv")
    crosstab_2025 = load_csv(PROJECT_DIR / "metrics" / "kmeans_cluster_vs_operational_state_2025.csv")
    crosstab_2026 = load_csv(PROJECT_DIR / "metrics" / "kmeans_cluster_vs_operational_state_2026.csv")
    crosstab_2025_norm = load_csv(
        PROJECT_DIR / "metrics" / "kmeans_cluster_vs_operational_state_2025_row_normalized.csv"
    )
    crosstab_2026_norm = load_csv(
        PROJECT_DIR / "metrics" / "kmeans_cluster_vs_operational_state_2026_row_normalized.csv"
    )

    doc = Document()
    doc.add_heading(REPORT_TITLE, level=0)
    doc.add_paragraph(f"Fecha de generacion: {datetime.now().isoformat(timespec='seconds')}")
    doc.add_paragraph(f"Proyecto: {PROJECT_DIR.name}")
    doc.add_paragraph(f"Ruta del proyecto: {PROJECT_DIR}")
    doc.add_paragraph("Tipo de modelo: clustering no supervisado")

    doc.add_heading("1. Objetivo del modelo", level=1)
    doc.add_paragraph(
        "Aplicar K-Means como contraste no supervisado de la estructura interna "
        "del dataset escalado y comparar de forma descriptiva los clusters con "
        "operational_state_rule_based."
    )

    doc.add_heading("2. Dataset utilizado", level=1)
    rows = []
    if dataset_validation:
        scaled = dataset_validation.get("scaled", {})
        labeled = dataset_validation.get("labeled", {})
        rows.extend(
            [
                ("Filas dataset escalado", scaled.get("n_rows")),
                ("Columnas dataset escalado", scaled.get("n_columns")),
                ("Filas dataset etiquetado", labeled.get("n_rows")),
                ("Timestamp minimo", scaled.get("timestamp_min")),
                ("Timestamp maximo", scaled.get("timestamp_max")),
            ]
        )
    if temporal_log:
        rows.extend(
            [
                ("Resolucion temporal", temporal_log.get("temporal_resolution")),
                ("Filas antes de resolucion", temporal_log.get("n_rows_before")),
                ("Filas despues de resolucion", temporal_log.get("n_rows_after")),
                ("Metodo temporal", temporal_log.get("method")),
            ]
        )
    add_kv_table(doc, rows or [("Dataset", "No disponible en los artefactos generados")])
    doc.add_paragraph("Resumen basico de datasets:")
    add_dataframe_table(doc, dataset_summary, max_rows=30)

    doc.add_heading("3. Configuracion de ejecucion", level=1)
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

    doc.add_heading("4. Preparacion de datos", level=1)
    doc.add_paragraph(
        "El notebook carga el dataset escalado, asocia las etiquetas por timestamp_utc "
        "para analisis descriptivo, valida alineacion y conserva 2026 como periodo "
        "externo de asignacion. El entrenamiento de K-Means se realiza sobre el "
        "bloque 2025 definido para el ajuste."
    )
    if alignment_log:
        add_kv_table(
            doc,
            [
                ("Filas escalado antes", alignment_log.get("scaled_rows_before")),
                ("Filas etiquetado", alignment_log.get("labeled_rows")),
                ("Filas despues del merge", alignment_log.get("rows_after_merge")),
                ("Etiquetas ausentes", alignment_log.get("missing_labels_after_merge")),
                ("Diferencias de etiqueta", alignment_log.get("label_mismatches")),
                ("Orden preservado", alignment_log.get("order_preserved")),
            ],
        )

    doc.add_heading("5. Split temporal utilizado", level=1)
    doc.add_paragraph(
        "2026 no se usa para ajustar centroides ni seleccionar el modelo. Se asigna "
        "posteriormente como evaluacion externa descriptiva."
    )
    add_dataframe_table(doc, split_distribution)
    if split_info:
        add_kv_table(doc, [("Conteos por split", split_info.get("counts"))])

    doc.add_heading("6. Modelo o modelos entrenados", level=1)
    k_values = k_results["k"].tolist() if k_results is not None else None
    add_kv_table(
        doc,
        [
            ("Modelo", "KMeans"),
            ("Valores de k evaluados", k_values),
            ("K seleccionado", model_selection.get("selected_k") if model_selection else None),
            ("Criterio de seleccion", model_selection.get("selection_reason") if model_selection else None),
            ("Advertencia de seleccion", model_selection.get("warning") if model_selection else None),
        ],
    )

    doc.add_heading("7. Metricas obtenidas", level=1)
    doc.add_paragraph("Resultados por k sobre el ajuste 2025:")
    add_dataframe_table(doc, k_results, max_rows=20)
    doc.add_paragraph("Asignacion descriptiva 2026 por k:")
    add_dataframe_table(doc, k_results_2026, max_rows=20)
    doc.add_paragraph("Distribucion de clusters del k seleccionado:")
    add_dataframe_table(doc, cluster_distribution, max_rows=30)
    doc.add_paragraph("Perfil de clusters:")
    add_dataframe_table(doc, cluster_profile, max_rows=30)

    doc.add_heading("8. Analisis de resultados", level=1)
    add_interpretation(doc, k_results, model_selection)

    doc.add_heading("9. Comparacion baseline vs optimizado", level=1)
    doc.add_paragraph(
        "No aplica en sentido estricto. K-Means no incluye baseline supervisado ni "
        "GridSearch de hiperparametros. La comparacion relevante es entre valores "
        "de k y entre criterio geometrico no supervisado frente a correspondencia "
        "descriptiva con operational_state_rule_based."
    )

    doc.add_heading("10. Evaluacion interna 2025", level=1)
    doc.add_paragraph("Cruce cluster vs operational_state_rule_based en 2025:")
    add_dataframe_table(doc, crosstab_2025, max_rows=30)
    doc.add_paragraph("Cruce normalizado por fila en 2025:")
    add_dataframe_table(doc, crosstab_2025_norm, max_rows=30)

    doc.add_heading("11. Evaluacion externa 2026", level=1)
    doc.add_paragraph(
        "Los registros de 2026 se asignan al modelo ya ajustado con 2025. Esta "
        "evaluacion es descriptiva y puede estar afectada por cambios de regimen, "
        "paradas o distribuciones distintas."
    )
    add_dataframe_table(doc, crosstab_2026, max_rows=30)
    doc.add_paragraph("Cruce normalizado por fila en 2026:")
    add_dataframe_table(doc, crosstab_2026_norm, max_rows=30)

    doc.add_heading("12. Analisis de tiempos y recursos", level=1)
    add_kv_table(doc, summarize_times(execution_log) or [("Tiempos", "No disponibles")])

    doc.add_heading("13. Figuras generadas", level=1)
    figure_comments = {
        "kmeans_elbow_curve.png": "Curva de inertia para observar reduccion de dispersion al aumentar k.",
        "kmeans_silhouette_by_k.png": "Silhouette muestreado por k; se uso como criterio no supervisado de seleccion.",
        "kmeans_pca_clusters.png": "Proyeccion PCA 2D coloreada por cluster seleccionado.",
        "kmeans_pca_operational_state.png": "Proyeccion PCA 2D coloreada por operational_state_rule_based para comparacion visual.",
    }
    figures = [p for p in list_files("figures") if p.suffix.lower() == ".png"]
    if not figures:
        doc.add_paragraph("No se encontraron figuras PNG.")
    for fig in figures:
        doc.add_paragraph(fig.name)
        doc.add_paragraph(figure_comments.get(fig.name, "Figura generada por el notebook."))
        try:
            doc.add_picture(str(fig), width=Inches(6.0))
        except Exception as exc:
            doc.add_paragraph(f"No se pudo insertar la figura: {exc}")
    if pca_info:
        doc.add_paragraph("Informacion de muestreo PCA:")
        add_kv_table(doc, list(pca_info.items()))

    doc.add_heading("14. Artefactos generados", level=1)
    add_artifact_list(doc, OUTPUT_DOCX)

    doc.add_heading("15. Limitaciones metodologicas", level=1)
    doc.add_paragraph("K-Means fuerza clusters aunque no existan agrupaciones naturales claras.")
    doc.add_paragraph("Los clusters no equivalen a estados reales certificados de planta.")
    doc.add_paragraph("El resultado es sensible a k, variables incluidas, escalado y transitorios.")
    doc.add_paragraph(
        "La correspondencia con operational_state_rule_based es descriptiva; usar esas etiquetas "
        "para elegir k cambiaria la filosofia del analisis no supervisado."
    )
    doc.add_paragraph(
        "Si el z-score fue ajustado con todo el periodo, puede existir fuga estadistica del escalado."
    )

    doc.add_heading("16. Valoracion tecnica final", level=1)
    doc.add_paragraph(
        "Valoracion cualitativa: parcialmente viable como contraste exploratorio. "
        "El modelo es util para analizar estructura geometrica y comparar con estados "
        "operacionales, pero no debe usarse como sustituto directo de un clasificador "
        "supervisado ni como prueba de estados fisicos reales."
    )

    doc.add_heading("17. Conclusion", level=1)
    doc.add_paragraph(
        "La ejecucion ha generado un analisis completo de K-Means con k entre 2 y 8. "
        "El criterio no supervisado selecciono k=3 por silhouette, mientras que k=5 "
        "muestra mejor correspondencia descriptiva con operational_state_rule_based. "
        "Conviene conservar el resultado como evidencia exploratoria y documentar "
        "esta diferencia de criterio en el informe global comparativo."
    )

    if notebook_summary:
        doc.add_heading("Anexo. Resumen generado por el notebook", level=1)
        for line in notebook_summary.splitlines()[:140]:
            doc.add_paragraph(line)

    output_path = reports_dir / OUTPUT_DOCX
    doc.save(output_path)
    print(output_path)


if __name__ == "__main__":
    build_report()
