from datetime import datetime
from pathlib import Path
import json

import pandas as pd
from docx import Document
from docx.shared import Inches


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORT_TITLE = "Informe mejorado de resultados - K-Means clustering operacional"
OUTPUT_DOCX = "informe_resultados_kmeans_mejorado.docx"
IMPROVEMENTS_TXT = "mejoras_informe_kmeans.txt"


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


def add_dataframe_table(doc, df, max_rows=30, columns=None):
    if df is None or df.empty:
        doc.add_paragraph("No disponible en los artefactos generados.")
        return
    shown = df.copy()
    if columns is not None:
        shown = shown[[col for col in columns if col in shown.columns]]
    shown = shown.head(max_rows)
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


def artifact_presence():
    required = [
        "metrics/kmeans_results_by_k.csv",
        "metrics/kmeans_results_by_k_2025.csv",
        "metrics/kmeans_results_by_k_2026_assignment.csv",
        "metrics/kmeans_cluster_distribution.csv",
        "metrics/kmeans_cluster_profile.csv",
        "metrics/kmeans_cluster_vs_operational_state_2025.csv",
        "metrics/kmeans_cluster_vs_operational_state_2025_row_normalized.csv",
        "metrics/kmeans_cluster_vs_operational_state_2026.csv",
        "metrics/kmeans_cluster_vs_operational_state_2026_row_normalized.csv",
        "figures/kmeans_elbow_curve.png",
        "figures/kmeans_silhouette_by_k.png",
        "figures/kmeans_pca_clusters.png",
        "figures/kmeans_pca_operational_state.png",
        "logs/model_selection.json",
        "logs/pca_visualization_info.json",
        "logs/temporal_resolution_log.json",
        "reports/notebook_summary.txt",
    ]
    rows = []
    for rel in required:
        path = PROJECT_DIR / rel
        rows.append(
            {
                "artifact": rel,
                "exists": path.exists(),
                "size_bytes": path.stat().st_size if path.exists() else None,
            }
        )
    return pd.DataFrame(rows)


def select_row(df, k):
    if df is None or df.empty or "k" not in df.columns:
        return None
    rows = df[df["k"] == k]
    return None if rows.empty else rows.iloc[0]


def best_row(df, column):
    if df is None or df.empty or column not in df.columns:
        return None
    return df.sort_values(column, ascending=False).iloc[0]


def k3_k5_table(k_results):
    if k_results is None or k_results.empty:
        return pd.DataFrame()
    rows = k_results[k_results["k"].isin([3, 5])].copy()
    return rows[
        [
            "k",
            "inertia",
            "silhouette_score_sampled",
            "ari_vs_operational_state_2025",
            "nmi_vs_operational_state_2025",
            "ari_vs_operational_state_2026",
            "nmi_vs_operational_state_2026",
            "fit_time_sec",
        ]
    ]


def transient_distribution_by_cluster(crosstab):
    if crosstab is None or crosstab.empty or "transient" not in crosstab.columns:
        return pd.DataFrame()
    total = crosstab["transient"].sum()
    df = crosstab[["cluster", "transient"]].copy()
    df["transient_share_within_transient_class"] = 0.0 if total == 0 else df["transient"] / total
    return df


def dominant_states(row_normalized):
    if row_normalized is None or row_normalized.empty:
        return {}
    state_columns = [col for col in row_normalized.columns if col != "cluster"]
    result = {}
    for _, row in row_normalized.iterrows():
        values = row[state_columns].sort_values(ascending=False)
        top = values.head(2)
        result[int(row["cluster"])] = ", ".join(
            [f"{state} ({pct(value)})" for state, value in top.items() if value > 0]
        )
    return result


def operational_reading(cluster_distribution, norm_2025, norm_2026):
    rows = []
    dom_2025 = dominant_states(norm_2025)
    dom_2026 = dominant_states(norm_2026)
    sizes_2025 = {}
    sizes_2026 = {}
    if cluster_distribution is not None and not cluster_distribution.empty:
        for _, row in cluster_distribution.iterrows():
            if row["period"] == "fit_2025":
                sizes_2025[int(row["cluster"])] = int(row["n_rows"])
            elif row["period"] == "external_2026_evaluation":
                sizes_2026[int(row["cluster"])] = int(row["n_rows"])

    clusters = sorted(set(dom_2025) | set(dom_2026) | set(sizes_2025) | set(sizes_2026))
    for cluster in clusters:
        if cluster == 0:
            reading = (
                "Puede interpretarse como operacion en marcha / generacion, "
                "porque agrupa la mayoria de registros running y parte de transient."
            )
        elif cluster == 1:
            reading = (
                "Puede interpretarse como parada o regimen sin generacion con condiciones "
                "de sistema aun conectadas o menos extremas."
            )
        elif cluster == 2:
            reading = (
                "Puede interpretarse como parada mas marcada o condicion de sistema mas "
                "claramente desconectada."
            )
        else:
            reading = "Lectura operativa tentativa no disponible."
        rows.append(
            {
                "cluster": cluster,
                "n_rows_2025": sizes_2025.get(cluster),
                "n_rows_2026": sizes_2026.get(cluster),
                "estados_predominantes_2025": dom_2025.get(cluster),
                "estados_predominantes_2026": dom_2026.get(cluster),
                "lectura_operativa_tentativa": reading,
            }
        )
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


def add_figures(doc):
    comments = {
        "kmeans_elbow_curve.png": "Curva de inertia para observar reduccion de dispersion al aumentar k.",
        "kmeans_silhouette_by_k.png": "Silhouette muestreado por k. Es criterio geometrico, no criterio operacional.",
        "kmeans_pca_clusters.png": "PCA 2D coloreado por cluster seleccionado. PCA solo se usa para visualizacion.",
        "kmeans_pca_operational_state.png": "PCA 2D coloreado por operational_state_rule_based para contraste visual.",
    }
    for fig in [p for p in list_files("figures") if p.suffix.lower() == ".png"]:
        doc.add_paragraph(fig.name)
        doc.add_paragraph(comments.get(fig.name, "Figura generada por el notebook."))
        try:
            doc.add_picture(str(fig), width=Inches(6.0))
        except Exception as exc:
            doc.add_paragraph(f"No se pudo insertar la figura: {exc}")


def write_improvements(path, missing, output_path):
    lines = [
        "MEJORAS INCORPORADAS AL INFORME K-MEANS",
        "=" * 70,
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        f"Nuevo informe: {output_path}",
        "",
        "Apartados anadidos o ampliados:",
        "- Interpretacion de k=3 frente a k=5.",
        "- Correccion de matiz: ARI 2026 maximo corresponde a k=2, no a k=5.",
        "- Interpretacion operacional cautelosa de clusters para k=3.",
        "- Analisis de tamanos de clusters.",
        "- Analisis de transient por distribucion dentro de la clase transient.",
        "- Explicacion de criterio geometrico frente a interpretabilidad operacional.",
        "- Matizacion sobre silhouette_score.",
        "- Matizacion metodologica sobre posible fuga estadistica del z-score.",
        "- Contexto PCA como visualizacion, no entrenamiento.",
        "- Valoracion tecnica final ampliada.",
        "- Recomendacion para informe comparativo global.",
        "",
        "Archivos usados:",
        "- metrics/kmeans_results_by_k.csv",
        "- metrics/kmeans_results_by_k_2025.csv",
        "- metrics/kmeans_results_by_k_2026_assignment.csv",
        "- metrics/kmeans_cluster_distribution.csv",
        "- metrics/kmeans_cluster_profile.csv",
        "- metrics/kmeans_cluster_vs_operational_state_2025.csv",
        "- metrics/kmeans_cluster_vs_operational_state_2025_row_normalized.csv",
        "- metrics/kmeans_cluster_vs_operational_state_2026.csv",
        "- metrics/kmeans_cluster_vs_operational_state_2026_row_normalized.csv",
        "- logs/model_selection.json",
        "- logs/pca_visualization_info.json",
        "- logs/temporal_resolution_log.json",
        "- figures/kmeans_*.png",
        "- reports/notebook_summary.txt",
        "",
        "Cambios interpretativos realizados:",
        "- k=3 se mantiene como mejor solucion geometrica por silhouette.",
        "- k=5 se presenta como alternativa descriptiva mas cercana a operational_state_rule_based por NMI 2025/2026 y ARI 2025.",
        "- Se explicita que k=2 obtiene el mayor ARI 2026.",
        "- Se evita afirmar que K-Means descubre estados reales certificados.",
        "- Se aclara que los perfiles estan en escala z-score.",
        "",
        "Limitaciones pendientes:",
        "- No existen perfiles de cluster guardados para k=5; solo se interpretan operacionalmente los clusters de k=3.",
        "- No se reentreno K-Means ni se genero nueva metrica.",
        "- Las conclusiones dependen de artefactos ya generados.",
        "",
        "Artefactos faltantes:",
    ]
    if missing.empty:
        lines.append("- Ninguno entre los artefactos criticos validados.")
    else:
        for artifact in missing["artifact"].tolist():
            lines.append(f"- {artifact}")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_report():
    reports_dir = PROJECT_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    presence = artifact_presence()
    missing = presence[presence["exists"] == False].copy()  # noqa: E712

    environment = load_json(PROJECT_DIR / "logs" / "environment_info.json")
    model_selection = load_json(PROJECT_DIR / "logs" / "model_selection.json")
    pca_info = load_json(PROJECT_DIR / "logs" / "pca_visualization_info.json")
    temporal_log = load_json(PROJECT_DIR / "logs" / "temporal_resolution_log.json")
    notebook_summary = read_text(PROJECT_DIR / "reports" / "notebook_summary.txt")

    k_results = load_csv(PROJECT_DIR / "metrics" / "kmeans_results_by_k.csv")
    k_results_2026 = load_csv(PROJECT_DIR / "metrics" / "kmeans_results_by_k_2026_assignment.csv")
    cluster_distribution = load_csv(PROJECT_DIR / "metrics" / "kmeans_cluster_distribution.csv")
    cluster_profile = load_csv(PROJECT_DIR / "metrics" / "kmeans_cluster_profile.csv")
    crosstab_2025 = load_csv(PROJECT_DIR / "metrics" / "kmeans_cluster_vs_operational_state_2025.csv")
    crosstab_2025_norm = load_csv(
        PROJECT_DIR / "metrics" / "kmeans_cluster_vs_operational_state_2025_row_normalized.csv"
    )
    crosstab_2026 = load_csv(PROJECT_DIR / "metrics" / "kmeans_cluster_vs_operational_state_2026.csv")
    crosstab_2026_norm = load_csv(
        PROJECT_DIR / "metrics" / "kmeans_cluster_vs_operational_state_2026_row_normalized.csv"
    )
    split_distribution = load_csv(PROJECT_DIR / "metrics" / "split_distribution.csv")

    selected_k = model_selection.get("selected_k") if model_selection else None
    selected_row = select_row(k_results, selected_k) if selected_k is not None else None
    k3 = select_row(k_results, 3)
    k5 = select_row(k_results, 5)
    best_sil = best_row(k_results, "silhouette_score_sampled")
    best_nmi_2025 = best_row(k_results, "nmi_vs_operational_state_2025")
    best_nmi_2026 = best_row(k_results, "nmi_vs_operational_state_2026")
    best_ari_2025 = best_row(k_results, "ari_vs_operational_state_2025")
    best_ari_2026 = best_row(k_results, "ari_vs_operational_state_2026")

    op_reading = operational_reading(cluster_distribution, crosstab_2025_norm, crosstab_2026_norm)
    transient_2025 = transient_distribution_by_cluster(crosstab_2025)
    transient_2026 = transient_distribution_by_cluster(crosstab_2026)

    doc = Document()
    doc.add_heading(REPORT_TITLE, level=0)
    doc.add_paragraph(f"Fecha de generacion: {datetime.now().isoformat(timespec='seconds')}")
    doc.add_paragraph(f"Proyecto: {PROJECT_DIR.name}")
    doc.add_paragraph(f"Ruta del proyecto: {PROJECT_DIR}")
    doc.add_paragraph("Tipo de modelo: clustering no supervisado")

    doc.add_heading("1. Resumen ejecutivo", level=1)
    add_kv_table(
        doc,
        [
            ("K seleccionado", selected_k),
            ("Criterio de seleccion", model_selection.get("selection_reason") if model_selection else None),
            ("Silhouette k=3", None if k3 is None else k3["silhouette_score_sampled"]),
            ("NMI 2025 k=3", None if k3 is None else k3["nmi_vs_operational_state_2025"]),
            ("NMI 2025 k=5", None if k5 is None else k5["nmi_vs_operational_state_2025"]),
            ("NMI 2026 k=3", None if k3 is None else k3["nmi_vs_operational_state_2026"]),
            ("NMI 2026 k=5", None if k5 is None else k5["nmi_vs_operational_state_2026"]),
            ("Valoracion final", "Parcialmente viable como contraste exploratorio"),
        ],
    )
    doc.add_paragraph(
        "K-Means aporta una lectura exploratoria de la geometria del dataset. k=3 es la "
        "solucion mas fuerte por silhouette, mientras que k=5 se aproxima mejor a "
        "operational_state_rule_based en NMI 2025/2026 y ARI 2025. Esta diferencia no "
        "es una contradiccion: responde a criterios distintos."
    )

    doc.add_heading("2. Validacion de artefactos", level=1)
    add_dataframe_table(doc, presence, max_rows=40)
    if not missing.empty:
        doc.add_paragraph("Hay artefactos faltantes; se omiten solo los apartados afectados.")

    doc.add_heading("3. Contexto de ejecucion", level=1)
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
                ("sklearn", environment.get("sklearn")),
            ],
        )
    if temporal_log:
        add_kv_table(
            doc,
            [
                ("Resolucion temporal", temporal_log.get("temporal_resolution")),
                ("Filas antes", temporal_log.get("n_rows_before")),
                ("Filas despues", temporal_log.get("n_rows_after")),
                ("Metodo", temporal_log.get("method")),
            ],
        )
    doc.add_paragraph("Split temporal:")
    add_dataframe_table(doc, split_distribution)

    doc.add_heading("4. Interpretacion de k=3 frente a k=5", level=1)
    add_dataframe_table(doc, k3_k5_table(k_results), max_rows=10)
    add_kv_table(
        doc,
        [
            ("Mejor k por silhouette", None if best_sil is None else int(best_sil["k"])),
            ("Valor silhouette maximo", None if best_sil is None else best_sil["silhouette_score_sampled"]),
            ("Mejor k por NMI 2025", None if best_nmi_2025 is None else int(best_nmi_2025["k"])),
            ("NMI 2025 maximo", None if best_nmi_2025 is None else best_nmi_2025["nmi_vs_operational_state_2025"]),
            ("Mejor k por NMI 2026", None if best_nmi_2026 is None else int(best_nmi_2026["k"])),
            ("NMI 2026 maximo", None if best_nmi_2026 is None else best_nmi_2026["nmi_vs_operational_state_2026"]),
            ("Mejor k por ARI 2025", None if best_ari_2025 is None else int(best_ari_2025["k"])),
            ("ARI 2025 maximo", None if best_ari_2025 is None else best_ari_2025["ari_vs_operational_state_2025"]),
            ("Mejor k por ARI 2026", None if best_ari_2026 is None else int(best_ari_2026["k"])),
            ("ARI 2026 maximo", None if best_ari_2026 is None else best_ari_2026["ari_vs_operational_state_2026"]),
        ],
    )
    doc.add_paragraph(
        "k=3 fue seleccionado por mayor silhouette_score muestreado y representa la mejor "
        "solucion segun criterio geometrico no supervisado. k=5 muestra mejor correspondencia "
        "descriptiva con operational_state_rule_based en NMI 2025/2026 y ARI 2025. En ARI 2026, "
        "el mayor valor corresponde a k=2, por lo que no debe afirmarse que k=5 domina todos "
        "los criterios externos."
    )
    doc.add_paragraph(
        "La diferencia entre k=3 y k=5 no es contradictoria. k=3 responde a compactacion y "
        "separacion geometrica; k=5 responde mejor a una lectura descriptiva frente a etiquetas "
        "operacionales derivadas por reglas."
    )

    doc.add_heading("5. Tamano de clusters e interpretacion operacional de k=3", level=1)
    doc.add_paragraph("Distribucion de clusters para el modelo seleccionado:")
    add_dataframe_table(doc, cluster_distribution, max_rows=20)
    doc.add_paragraph("Perfiles de cluster en escala z-score:")
    add_dataframe_table(doc, cluster_profile, max_rows=10)
    doc.add_paragraph(
        "Los perfiles se expresan en escala z-score. Valores positivos o negativos son "
        "relativos a la normalizacion del dataset y no deben leerse como unidades fisicas originales."
    )
    doc.add_paragraph("Lectura operacional tentativa:")
    add_dataframe_table(doc, op_reading, max_rows=10)
    doc.add_paragraph(
        "Esta lectura es descriptiva. No implica que los clusters sean estados reales certificados "
        "ni que K-Means haya descubierto automaticamente la logica operacional de planta."
    )

    doc.add_heading("6. Cruce cluster vs operational_state_rule_based", level=1)
    doc.add_paragraph("Cruce absoluto 2025:")
    add_dataframe_table(doc, crosstab_2025, max_rows=10)
    doc.add_paragraph("Cruce normalizado por fila 2025:")
    add_dataframe_table(doc, crosstab_2025_norm, max_rows=10)
    doc.add_paragraph("Cruce absoluto 2026:")
    add_dataframe_table(doc, crosstab_2026, max_rows=10)
    doc.add_paragraph("Cruce normalizado por fila 2026:")
    add_dataframe_table(doc, crosstab_2026_norm, max_rows=10)

    doc.add_heading("7. Comportamiento de la clase transient", level=1)
    doc.add_paragraph("Distribucion de transient por cluster en 2025:")
    add_dataframe_table(doc, transient_2025, max_rows=10)
    doc.add_paragraph("Distribucion de transient por cluster en 2026:")
    add_dataframe_table(doc, transient_2026, max_rows=10)
    if not transient_2025.empty and not transient_2026.empty:
        top_2025 = transient_2025.sort_values("transient_share_within_transient_class", ascending=False).iloc[0]
        top_2026 = transient_2026.sort_values("transient_share_within_transient_class", ascending=False).iloc[0]
        doc.add_paragraph(
            f"En 2025, la mayor parte de transient cae en el cluster {int(top_2025['cluster'])} "
            f"({pct(top_2025['transient_share_within_transient_class'])} de la clase transient). "
            f"En 2026 ocurre lo mismo con el cluster {int(top_2026['cluster'])} "
            f"({pct(top_2026['transient_share_within_transient_class'])})."
        )
    doc.add_paragraph(
        "La mayoria de registros transient se integran en el cluster asociado a operacion en marcha. "
        "Esto sugiere que los transitorios comparten patrones multivariantes con estados running y "
        "no forman necesariamente un cluster independiente claro. Es coherente con la dificultad "
        "observada en modelos supervisados, pero no implica que la etiqueta transient sea incorrecta."
    )

    doc.add_heading("8. Criterio geometrico frente a interpretabilidad operacional", level=1)
    doc.add_paragraph(
        "El silhouette_score mide cohesion interna y separacion geometrica entre clusters. ARI y NMI "
        "comparan la asignacion de clusters con operational_state_rule_based. Una solucion puede "
        "tener silhouette alto y baja correspondencia con estados; otra puede tener menor silhouette "
        "pero mayor utilidad interpretativa frente a estados operacionales."
    )
    doc.add_paragraph(
        "Por ello, k=3 se conserva como mejor solucion no supervisada por criterio geometrico, "
        "mientras que k=5 se considera alternativa descriptiva interesante para comparar con "
        "operational_state_rule_based. Son respuestas a preguntas distintas."
    )

    doc.add_heading("9. Matizacion sobre silhouette_score", level=1)
    doc.add_paragraph(
        "El silhouette_score favorece clusters compactos y separados, pero no evalua si esos clusters "
        "tienen significado operativo. Un silhouette alto no valida estados fisicos ni reglas de planta."
    )
    doc.add_paragraph(
        "En este caso, k=3 tiene silhouette alto, pero no separa claramente running_low_load, "
        "running_medium_load y running_high_load: esos estados quedan principalmente dentro del "
        "mismo cluster de operacion. Por tanto, k=3 es geometricamente solido pero operacionalmente "
        "mas grueso."
    )

    doc.add_heading("10. Matizacion sobre escalado z-score", level=1)
    doc.add_paragraph(
        "Si el StandardScaler usado para generar el dataset z-score fue ajustado con todo el periodo "
        "2025-2026, podria existir una fuga estadistica leve, ya que la escala incorporaria informacion "
        "del periodo externo. Esta fuga no usa el target ni las etiquetas, pero si puede afectar a la "
        "comparacion temporal de distribuciones. En una version metodologicamente mas estricta, el "
        "scaler deberia ajustarse solo con el periodo de entrenamiento o referencia."
    )
    doc.add_paragraph(
        "Esta limitacion no invalida por si sola el analisis, pero debe quedar documentada al comparar "
        "periodos temporales y modelos."
    )

    doc.add_heading("11. Contexto de visualizacion PCA", level=1)
    if pca_info:
        explained = pca_info.get("explained_variance_ratio", [])
        total = sum(explained) if explained else None
        add_kv_table(
            doc,
            [
                ("PCA sample size", pca_info.get("pca_sample_size")),
                ("PC1 explained variance", explained[0] if len(explained) > 0 else None),
                ("PC2 explained variance", explained[1] if len(explained) > 1 else None),
                ("PC1+PC2 explained variance", total),
                ("Nota", pca_info.get("note")),
            ],
        )
    doc.add_paragraph(
        "La PCA se usa solo para visualizacion bidimensional. No se usa para entrenar K-Means ni "
        "para seleccionar k."
    )

    doc.add_heading("12. Figuras generadas", level=1)
    add_figures(doc)

    doc.add_heading("13. Valoracion tecnica final ampliada", level=1)
    add_kv_table(
        doc,
        [
            ("Valoracion cualitativa", "Parcialmente viable como contraste exploratorio"),
            ("Silhouette k=3", None if k3 is None else k3["silhouette_score_sampled"]),
            ("ARI/NMI k=3 2025", None if k3 is None else f"{k3['ari_vs_operational_state_2025']:.6f} / {k3['nmi_vs_operational_state_2025']:.6f}"),
            ("ARI/NMI k=3 2026", None if k3 is None else f"{k3['ari_vs_operational_state_2026']:.6f} / {k3['nmi_vs_operational_state_2026']:.6f}"),
            ("NMI k=5 2025", None if k5 is None else k5["nmi_vs_operational_state_2025"]),
            ("NMI k=5 2026", None if k5 is None else k5["nmi_vs_operational_state_2026"]),
            ("Principal limitacion", "K-Means fuerza clusters y no valida estados operacionales absolutos."),
        ],
    )
    doc.add_paragraph(
        "K-Means es util para explorar estructura geometrica y contrastar interpretaciones, pero no "
        "sustituye a modelos supervisados ni valida estados operacionales de forma absoluta. Su valor "
        "principal es diagnostico: muestra que existe una separacion gruesa marcha/parada y que "
        "transient se comporta como clase fronteriza."
    )

    doc.add_heading("14. Recomendacion para comparacion global de modelos", level=1)
    doc.add_paragraph(
        "En el informe comparativo global, K-Means debe presentarse como modelo exploratorio no "
        "supervisado. No debe compararse directamente con Random Forest o KNN mediante accuracy/f1, "
        "porque no predice etiquetas supervisadas con el mismo objetivo."
    )
    doc.add_paragraph(
        "Deben destacarse dos resultados: k=3 como estructura geometrica fuerte y k=5 como alternativa "
        "mas cercana a operational_state_rule_based. La clase transient aparece como problematica o "
        "fronteriza, coherente con la lectura de los modelos supervisados."
    )

    doc.add_heading("15. Artefactos generados y conservados", level=1)
    add_artifact_list(doc)

    doc.add_heading("16. Conclusion", level=1)
    doc.add_paragraph(
        "El informe mejorado conserva k=3 como resultado no supervisado principal por silhouette, "
        "pero documenta que k=5 ofrece una lectura descriptiva mas alineada con operational_state_rule_based. "
        "La interpretacion operacional debe mantenerse prudente: los clusters sugieren patrones, no estados "
        "fisicos certificados."
    )

    if notebook_summary:
        doc.add_heading("Anexo. Resumen generado por el notebook", level=1)
        for line in notebook_summary.splitlines()[:140]:
            doc.add_paragraph(line)

    output_path = reports_dir / OUTPUT_DOCX
    doc.save(output_path)

    improvements_path = reports_dir / IMPROVEMENTS_TXT
    write_improvements(improvements_path, missing, output_path)

    print(output_path)
    print(improvements_path)


if __name__ == "__main__":
    build_report()
