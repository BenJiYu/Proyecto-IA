from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "INFORME FINAL FASE 2.docx"


PROJECTS = [
    {
        "id": "01",
        "dir": "01_operational_state_random_forest",
        "name": "Random Forest para clasificación operacional",
        "short": "Random Forest",
        "type": "Clasificación supervisada",
        "role": "Candidato principal supervisado para operational_state_rule_based.",
    },
    {
        "id": "02",
        "dir": "02_knn_operational_state",
        "name": "KNN para clasificación operacional comparativa",
        "short": "KNN",
        "type": "Clasificación supervisada comparativa",
        "role": "Modelo comparativo y prueba de sensibilidad al espacio métrico.",
    },
    {
        "id": "03",
        "dir": "03_kmeans_operational_clustering",
        "name": "K-Means para clustering operacional",
        "short": "K-Means",
        "type": "Aprendizaje no supervisado",
        "role": "Contraste exploratorio de estructura geométrica e interpretabilidad operacional.",
    },
    {
        "id": "04",
        "dir": "04_anomaly_detection",
        "name": "Detección exploratoria de anomalías",
        "short": "Anomaly Detection",
        "type": "Detección estadística no supervisada",
        "role": "Capa exploratoria de alerta y priorización de episodios anómalos.",
    },
    {
        "id": "05",
        "dir": "05_power_regression",
        "name": "Regresión de potencia activa",
        "short": "Power Regression",
        "type": "Regresión supervisada",
        "role": "Estimación de potencia esperada en estados en carga.",
    },
]


def read_json(path: Path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def fmt_num(value, ndigits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "N/D"
    try:
        return f"{float(value):.{ndigits}f}"
    except Exception:
        return str(value)


def fmt_time(seconds) -> str:
    if seconds is None or pd.isna(seconds):
        return "N/D"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes = seconds / 60
    if minutes < 60:
        return f"{minutes:.1f} min"
    hours = int(seconds // 3600)
    rem = seconds - hours * 3600
    mins = int(rem // 60)
    secs = rem - mins * 60
    return f"{hours} h {mins} min {secs:.1f} s"


def artifact_counts(project_dir: Path) -> dict[str, int]:
    counts = {}
    for subdir in ["metrics", "logs", "figures", "models", "exports", "reports"]:
        folder = project_dir / subdir
        counts[subdir] = len([p for p in folder.glob("*") if p.is_file()]) if folder.exists() else 0
    return counts


def execution_durations(project_dir: Path) -> dict[str, float]:
    log = read_json(project_dir / "logs" / "execution_log.json")
    durations: dict[str, float] = {}
    if isinstance(log, list):
        for item in log:
            if not isinstance(item, dict):
                continue
            stage = item.get("stage")
            details = item.get("details") or {}
            if "duration_sec" in details:
                durations[stage] = float(details["duration_sec"])
            if "search_time_sec" in details:
                durations[stage] = float(details["search_time_sec"])
    return durations


def temporal_resolution(project_dir: Path) -> str:
    data = read_json(project_dir / "logs" / "temporal_resolution_log.json") or {}
    return str(data.get("temporal_resolution", "N/D"))


def extract_project_summary(project: dict) -> dict:
    p = ROOT / project["dir"]
    counts = artifact_counts(p)
    durations = execution_durations(p)
    summary = {
        "project": project,
        "path": p,
        "counts": counts,
        "resolution": temporal_resolution(p),
        "durations": durations,
        "result": "",
        "main_metric": "",
        "technical_value": "",
        "main_limitation": "",
        "recommendation": "",
    }

    if project["id"] == "01":
        final_metrics = read_csv(p / "metrics" / "rf_final_metrics.csv")
        tuned = read_csv(p / "metrics" / "rf_tuned_metrics.csv")
        model_sel = read_json(p / "logs" / "model_selection.json") or {}
        def row(split):
            return final_metrics[final_metrics["split"] == split].iloc[0]
        val = row("validation")
        test = row("test_internal")
        ext = row("external_2026_evaluation")
        train_time = tuned["train_time_sec"].iloc[0] if tuned is not None and "train_time_sec" in tuned.columns else None
        summary.update(
            result=(
                f"Modelo seleccionado: {model_sel.get('selected_model_name', 'rf_tuned')}. "
                f"f1_macro validation={fmt_num(val['f1_macro'])}, test_internal={fmt_num(test['f1_macro'])}, "
                f"external_2026={fmt_num(ext['f1_macro'])}."
            ),
            main_metric=f"f1_macro external_2026={fmt_num(ext['f1_macro'])}; f1_macro test_internal={fmt_num(test['f1_macro'])}",
            technical_value="Viable con cautela. Es el clasificador supervisado más sólido del bloque operacional.",
            main_limitation="La clase transient y la caída validation/test_internal recomiendan revisar estabilidad por clase.",
            recommendation="Usarlo como candidato principal de clasificación, manteniendo lectura prudente de etiquetas rule_based.",
        )
        summary["search_time"] = train_time
    elif project["id"] == "02":
        comp = read_csv(p / "metrics" / "knn_model_comparison.csv")
        tuned = comp[comp["model"] == "knn_tuned"].iloc[0]
        ext = comp[comp["model"] == "knn_extended_tuned"].iloc[0] if "knn_extended_tuned" in set(comp["model"]) else None
        improvement = 0.0
        if ext is not None:
            improvement = float(ext["validation_f1_macro"]) - float(tuned["validation_f1_macro"])
        summary.update(
            result=(
                f"KNN tuned alcanza f1_macro validation={fmt_num(tuned['validation_f1_macro'])}, "
                f"test_internal={fmt_num(tuned['test_internal_f1_macro'])}, "
                f"external_2026={fmt_num(tuned['external_2026_f1_macro'])}. "
                f"La búsqueda ampliada no aporta mejora medible ({fmt_num(improvement, 6)} en validation)."
            ),
            main_metric=f"f1_macro external_2026={fmt_num(tuned['external_2026_f1_macro'])}; extended search={fmt_time(ext['search_time_sec']) if ext is not None else 'N/D'}",
            technical_value="Parcialmente viable como comparador; no es el candidato operativo preferente.",
            main_limitation="Coste computacional alto en búsqueda ampliada y mejora nula frente al grid original.",
            recommendation="Mantenerlo como evidencia comparativa y no repetir el grid ampliado salvo cambio de dataset o estrategia.",
        )
        summary["search_time"] = float(tuned["search_time_sec"])
        summary["extended_search_time"] = float(ext["search_time_sec"]) if ext is not None else None
    elif project["id"] == "03":
        results = read_csv(p / "metrics" / "kmeans_results_by_k.csv")
        selected = results[results["k"] == 3].iloc[0]
        k5 = results[results["k"] == 5].iloc[0]
        summary.update(
            result=(
                f"k=3 seleccionado por silhouette_score_sampled={fmt_num(selected['silhouette_score_sampled'])}. "
                f"NMI 2025={fmt_num(selected['nmi_vs_operational_state_2025'])}, "
                f"NMI 2026={fmt_num(selected['nmi_vs_operational_state_2026'])}. "
                f"k=5 mejora la correspondencia descriptiva con NMI 2026={fmt_num(k5['nmi_vs_operational_state_2026'])}."
            ),
            main_metric=f"silhouette k=3={fmt_num(selected['silhouette_score_sampled'])}; NMI 2026 k=5={fmt_num(k5['nmi_vs_operational_state_2026'])}",
            technical_value="Parcialmente viable como contraste exploratorio e interpretativo.",
            main_limitation="Un buen silhouette no equivale a validación operacional de estados reales.",
            recommendation="Presentar k=3 como estructura geométrica y k=5 como alternativa interpretativa.",
        )
        summary["search_time"] = durations.get("kmeans_k_comparison_finished")
    elif project["id"] == "04":
        scores = read_csv(p / "metrics" / "anomaly_scores_summary.csv")
        primary = scores[scores["method"] == "pca_reconstruction_error"]
        ext = primary[primary["split"] == "external_2026_evaluation"].iloc[0]
        val = primary[primary["split"] == "validation"].iloc[0]
        test = primary[primary["split"] == "test_internal"].iloc[0]
        summary.update(
            result=(
                f"Método principal: PCA reconstruction error. anomaly_rate validation={fmt_num(val['anomaly_rate'])}, "
                f"test_internal={fmt_num(test['anomaly_rate'])}, external_2026={fmt_num(ext['anomaly_rate'])}."
            ),
            main_metric=f"anomaly_rate external_2026={fmt_num(ext['anomaly_rate'])}",
            technical_value="Viable con cautela como capa exploratoria de alerta estadística.",
            main_limitation="No existe validación contra etiquetas reales de avería; una anomalía no implica diagnóstico causal.",
            recommendation="Usarlo para priorizar episodios, cruzándolo con eventos reales, alarmas y mantenimiento.",
        )
        summary["search_time"] = durations.get("deep_sensitivity_analysis_finished")
    elif project["id"] == "05":
        comparison = read_csv(p / "metrics" / "regression_model_comparison.csv")
        linear_ext = comparison[(comparison["model"] == "linear_regression") & (comparison["split"] == "external_2026_evaluation")].iloc[0]
        gbr_ext = comparison[(comparison["model"] == "gradient_boosting") & (comparison["split"] == "external_2026_evaluation")].iloc[0]
        linear_val = comparison[(comparison["model"] == "linear_regression") & (comparison["split"] == "validation")].iloc[0]
        gbr_val = comparison[(comparison["model"] == "gradient_boosting") & (comparison["split"] == "validation")].iloc[0]
        summary.update(
            result=(
                f"Linear Regression gana por RMSE validation={fmt_num(linear_val['rmse'])} frente a GBR={fmt_num(gbr_val['rmse'])}, "
                f"pero falla en 2026 con RMSE={fmt_num(linear_ext['rmse'])}. "
                f"Gradient Boosting mantiene RMSE external_2026={fmt_num(gbr_ext['rmse'])}."
            ),
            main_metric=f"RMSE external_2026 GBR={fmt_num(gbr_ext['rmse'])}; RMSE external_2026 linear={fmt_num(linear_ext['rmse'])}",
            technical_value="Viable con cautela si se prioriza Gradient Boosting; no viable como solución externa si se conserva solo Linear Regression.",
            main_limitation="La regla de selección por validation no incorpora robustez externa ni control de extrapolación.",
            recommendation="Presentar Gradient Boosting como candidato técnico preferente para potencia esperada.",
        )
        summary["search_time"] = durations.get("gbr_hyperparameter_search_finished")

    return summary


def add_heading(document: Document, text: str, level: int = 1):
    document.add_heading(text, level=level)


def add_table(document: Document, headers: list[str], rows: list[list[str]]):
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, header in enumerate(headers):
        hdr[i].text = str(header)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
    document.add_paragraph()
    return table


def add_bullets(document: Document, items: list[str]):
    for item in items:
        document.add_paragraph(item, style="List Bullet")


def local_vs_colab_rows() -> list[list[str]]:
    path = ROOT / "LOCAL_vs_COLAB_assets" / "LOCAL_vs_COLAB_resumen_ejecuciones.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    rows = []
    for _, row in df.iterrows():
        rows.append(
            [
                str(row.get("project", "N/D")),
                str(row.get("comparability", "N/D")),
                str(row.get("local_resolution", "N/D")),
                str(row.get("colab_resolution", "N/D")),
                str(row.get("local_time", "N/D")),
                str(row.get("colab_time", "N/D")),
                fmt_num(row.get("ratio_colab_local"), 2),
            ]
        )
    return rows


def generate():
    summaries = [extract_project_summary(project) for project in PROJECTS]

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("INFORME FINAL FASE 2")
    run.bold = True
    run.font.size = Pt(20)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("Valoración global de entregables de modelado, artefactos e informes").italic = True
    doc.add_paragraph(f"Fecha de generación: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    doc.add_paragraph(f"Directorio analizado: {ROOT}")

    add_heading(doc, "1. Alcance del informe", 1)
    doc.add_paragraph(
        "Este documento valora la Fase 2 del proyecto a partir de los cinco proyectos de modelado ya generados, "
        "sus artefactos locales, los artefactos de Colab, los informes individuales, los informes mejorados, "
        "las comparativas LOCAL vs COLAB y los registros de mejoras. No se reentrena ningún modelo ni se inventan métricas."
    )

    add_heading(doc, "2. Resumen ejecutivo", 1)
    doc.add_paragraph(
        "La Fase 2 presenta un conjunto de entregables amplio, coherente y defendible como fase de análisis y modelado. "
        "El trabajo no se limita a entrenar modelos: incluye trazabilidad de artefactos, split temporal, evaluación externa 2026, "
        "informes técnicos, revisión crítica, comparación de entorno local frente a Colab y documentación de limitaciones. "
        "Desde el punto de vista educativo es un entregable fuerte. Desde el punto de vista profesional es una base seria de "
        "prototipado analítico, aunque todavía no equivale a validación industrial ni a un sistema productivo."
    )
    add_bullets(
        doc,
        [
            "Candidato supervisado principal: Random Forest, por equilibrio entre rendimiento y robustez.",
            "Comparador supervisado: KNN, útil metodológicamente, pero no recomendable como primera opción operativa.",
            "Exploración estructural: K-Means, valioso para entender geometría de datos y tensiones con operational_state_rule_based.",
            "Capa exploratoria de alerta: Anomaly Detection, útil para priorizar episodios, no para diagnóstico causal.",
            "Regresión de potencia: Gradient Boosting es preferible como candidato técnico frente a Linear Regression cuando se exige robustez externa.",
        ],
    )

    add_heading(doc, "3. Inventario global de proyectos", 1)
    add_table(
        doc,
        ["Proyecto", "Tipo", "Resolución local", "Métricas", "Logs", "Figuras", "Modelos", "Reports", "Exports"],
        [
            [
                s["project"]["short"],
                s["project"]["type"],
                s["resolution"],
                str(s["counts"]["metrics"]),
                str(s["counts"]["logs"]),
                str(s["counts"]["figures"]),
                str(s["counts"]["models"]),
                str(s["counts"]["reports"]),
                str(s["counts"]["exports"]),
            ]
            for s in summaries
        ],
    )

    add_heading(doc, "4. Matriz ejecutiva de resultados", 1)
    add_table(
        doc,
        ["Modelo", "Rol en Fase 2", "Resultado clave", "Valoración", "Recomendación"],
        [
            [
                s["project"]["short"],
                s["project"]["role"],
                s["main_metric"],
                s["technical_value"],
                s["recommendation"],
            ]
            for s in summaries
        ],
    )

    add_heading(doc, "5. Valoración proyecto a proyecto", 1)
    for s in summaries:
        add_heading(doc, f"5.{s['project']['id']} {s['project']['name']}", 2)
        doc.add_paragraph(s["result"])
        add_table(
            doc,
            ["Aspecto", "Valoración"],
            [
                ["Rol", s["project"]["role"]],
                ["Resolución temporal", s["resolution"]],
                ["Tiempo o búsqueda principal", fmt_time(s.get("search_time"))],
                ["Limitación principal", s["main_limitation"]],
                ["Recomendación", s["recommendation"]],
            ],
        )
        if s["project"]["id"] == "02":
            doc.add_paragraph(
                f"La búsqueda ampliada de KNN debe tratarse como evidencia experimental: consumió {fmt_time(s.get('extended_search_time'))} "
                "y confirmó el mismo óptimo que el GridSearch original. Es un buen resultado desde el punto de vista de aprendizaje, "
                "pero no rentable como rutina de ejecución."
            )
        if s["project"]["id"] == "05":
            doc.add_paragraph(
                "La regresión de potencia requiere especial cuidado de presentación: la regla automática de selección por validation "
                "elige Linear Regression, pero el análisis externo muestra que Gradient Boosting es mucho más estable. La conclusión "
                "profesional debe priorizar robustez temporal, no solo el mínimo error interno."
            )

    add_heading(doc, "6. Calidad de los entregables", 1)
    add_paragraphs = [
        "Los entregables tienen una calidad alta para una fase de modelado: cada notebook deja métricas, logs, figuras, modelos y resúmenes. Además, los informes no se limitan a repetir métricas, sino que interpretan resultados, costes, limitaciones y riesgos.",
        "La existencia de informes mejorados y de registros de mejoras incrementa mucho el valor del proyecto, porque convierte la ejecución en un ciclo de análisis y revisión. Esto se acerca más a una práctica profesional que a una simple demostración de notebooks.",
        "El uso de evaluación externa 2026, la separación de train/validation/test_internal/external y la insistencia en no usar 2026 para seleccionar modelo son puntos fuertes metodológicos claros.",
    ]
    for paragraph in add_paragraphs:
        doc.add_paragraph(paragraph)

    add_heading(doc, "7. Valor educativo", 1)
    doc.add_paragraph(
        "Como Fase 2 educativa, el conjunto es muy valioso. Permite explicar clasificación, comparación de modelos, clustering, "
        "detección de anomalías y regresión en un mismo dominio de datos. También muestra decisiones reales: cuándo optimizar, "
        "cuándo parar, cuándo una métrica engaña, cuándo una búsqueda más cara no compensa y cómo justificar diferencias de entorno."
    )
    add_bullets(
        doc,
        [
            "Enseña a separar modelos supervisados, no supervisados y regresión sin mezclarlos indebidamente.",
            "Muestra el valor del split temporal y de una evaluación externa realista.",
            "Documenta experimentos no rentables, como el KNN ampliado, lo cual tiene valor formativo.",
            "Introduce lectura crítica de métricas: f1_macro frente a accuracy, silhouette frente a interpretabilidad, RMSE interno frente a robustez externa.",
            "Sirve como base sólida para memoria, defensa oral y construcción posterior de una app demostrativa.",
        ],
    )

    add_heading(doc, "8. Valor profesional", 1)
    doc.add_paragraph(
        "Desde un enfoque profesional, la Fase 2 es defendible como prototipo analítico avanzado o prueba de concepto técnica. "
        "No es una chapuza ni un mero conjunto de salidas automáticas: hay trazabilidad, revisión, cautela interpretativa y "
        "criterios de parada. Dicho esto, no debe presentarse como sistema industrial validado."
    )
    add_table(
        doc,
        ["Dimensión", "Estado actual", "Lectura profesional"],
        [
            ["Reproducibilidad", "Alta en artefactos, logs e informes", "Buena base; faltan manifiestos/checksums y versionado formal de datos."],
            ["Metodología temporal", "Train/validation/test 2025 y external 2026", "Punto fuerte importante para evitar conclusiones demasiado optimistas."],
            ["Calidad de análisis", "Informes base, mejorados y comparativas", "Muy superior a una entrega mínima de notebooks."],
            ["Robustez industrial", "No validada con eventos certificados", "Todavía experimental; requiere validación operacional externa."],
            ["Escalabilidad", "Local rinde mejor que Colab gratuito", "Correctamente documentado; local debe ser entorno de referencia para ejecuciones pesadas."],
        ],
    )

    add_heading(doc, "9. Comparativa Local vs Colab", 1)
    lvsc_rows = local_vs_colab_rows()
    if lvsc_rows:
        add_table(
            doc,
            ["Proyecto", "Comparabilidad", "Local", "Colab", "Tiempo local", "Tiempo Colab", "Ratio"],
            lvsc_rows,
        )
    doc.add_paragraph(
        "La comparativa deja una conclusión clara: Colab gratuito sirve como apoyo de portabilidad y demostración, pero no como "
        "entorno principal para ejecuciones pesadas. En especial, no es razonable trasladar el KNN ampliado a Colab cuando en local "
        "ya requirió más de 17 horas y no mejoró el resultado. Las comparaciones con diferente resolución temporal deben mantenerse "
        "explícitamente marcadas como no directas."
    )
    for image_name in ["LOCAL_vs_COLAB_tiempos.png", "LOCAL_vs_COLAB_ratios.png"]:
        image_path = ROOT / "LOCAL_vs_COLAB_assets" / image_name
        if image_path.exists():
            doc.add_picture(str(image_path), width=Inches(6.2))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading(doc, "10. Puntos fuertes transversales", 1)
    add_bullets(
        doc,
        [
            "Arquitectura por proyecto clara y autocontenida.",
            "Artefactos variados y auditables: CSV, JSON, PNG, joblib, parquet y DOCX.",
            "Evaluación temporal prudente, con 2026 separado como evaluación externa.",
            "Informes mejorados que incorporan interpretación y limitaciones, no solo métricas.",
            "Comparativa local frente a Colab honesta, incluyendo ejecuciones no equivalentes y restricciones reales.",
            "Documentación explícita de costes computacionales y decisiones de no continuar con búsquedas poco rentables.",
        ],
    )

    add_heading(doc, "11. Puntos de mejora", 1)
    add_bullets(
        doc,
        [
            "Crear un índice maestro de artefactos con rutas, fecha, tamaño, hash y estado validado.",
            "Cerrar la procedencia del escalado z-score para descartar o matizar definitivamente fuga estadística.",
            "Añadir model cards o fichas técnicas por modelo con uso previsto, restricciones y riesgos.",
            "Consolidar métricas por clase en tablas transversales, especialmente para transient.",
            "Validar anomalías contra eventos reales de mantenimiento, alarmas o incidencias si esos datos están disponibles.",
            "En Power Regression, incorporar una regla de selección que penalice extrapolaciones extremas y valore robustez externa.",
            "Diferenciar formalmente artefactos finales de artefactos intermedios o intentos no satisfactorios.",
        ],
    )

    add_heading(doc, "12. Recomendaciones para cerrar Fase 2", 1)
    add_bullets(
        doc,
        [
            "Usar Random Forest como referencia principal de clasificación operacional.",
            "Mantener KNN como comparador metodológico, documentando que ampliar grid no aportó mejora.",
            "Presentar K-Means como contraste exploratorio: k=3 por geometría y k=5 como alternativa interpretativa.",
            "Presentar Anomaly Detection como priorización de eventos, no como detector certificado de averías.",
            "Para regresión de potencia, defender Gradient Boosting como candidato técnico preferente para robustez externa.",
            "Usar el entorno local como base de ejecución pesada y Colab como entorno demostrativo o de portabilidad.",
            "Preparar un informe global de resultados finales del proyecto completo si la Fase 3 requiere integración/app/presentación.",
        ],
    )

    add_heading(doc, "13. Conclusión final", 1)
    doc.add_paragraph(
        "La Fase 2 puede considerarse terminada con un nivel de calidad alto para un proyecto educativo avanzado y con valor "
        "profesional como prototipo analítico. El conjunto no debe venderse como validación industrial definitiva, pero sí como "
        "un trabajo serio de modelado, comparación, documentación y análisis crítico. La principal virtud no está solo en que los "
        "modelos funcionen, sino en que sus límites quedan documentados. Esa diferencia es importante: convierte los notebooks en "
        "un entregable defendible."
    )
    doc.add_paragraph(
        "Valoración global: Fase 2 viable, coherente y defendible. Requiere una futura capa de consolidación, trazabilidad formal "
        "y validación con eventos reales si se desea avanzar hacia un entorno profesional operativo."
    )

    doc.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    out = generate()
    print(out)
