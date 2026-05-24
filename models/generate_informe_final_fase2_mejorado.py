from __future__ import annotations

from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

from generate_informe_final_fase2 import (
    ROOT,
    PROJECTS,
    add_bullets,
    add_heading,
    add_table,
    extract_project_summary,
    fmt_time,
)


INPUT_DOC = ROOT / "INFORME FINAL FASE 2.docx"
OUTPUT_DOC = ROOT / "INFORME FINAL FASE 2 MEJORADO.docx"
OUTPUT_LOG = ROOT / "mejoras_aplicadas_informe_final_fase2.txt"


LOCAL_VS_COLAB_ROWS = [
    [
        "Random Forest",
        "Con cautela",
        "1min",
        "10min",
        "26 min 18.5 s",
        "2 h 26 min 33.6 s",
        "5.571020",
        "Local preferente; Colab valido como portabilidad con resolucion reducida.",
    ],
    [
        "KNN",
        "Directa",
        "1min",
        "1min",
        "7 min 6.5 s",
        "3 h 48 min 50.5 s",
        "32.194734",
        "Local claramente preferente; Colab muy costoso para KNN.",
    ],
    [
        "K-Means",
        "Directa",
        "1min",
        "1min",
        "2 min 27.8 s",
        "6 min 10.5 s",
        "2.507040",
        "Colab viable, aunque local sigue siendo mas eficiente.",
    ],
    [
        "Anomaly Detection",
        "Directa",
        "1min",
        "1min",
        "21.8 s",
        "1 min 51.5 s",
        "5.116514",
        "Colab viable como demo ligera; local preferente.",
    ],
    [
        "Power Regression",
        "Con cautela",
        "1min",
        "10min",
        "19 min 15.7 s",
        "11 min 3.4 s",
        "0.574018",
        "No es comparacion directa; Colab fue mas rapido porque se ejecuto con resolucion reducida.",
    ],
]


def set_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)


def centered_title(doc: Document, title_text: str, subtitle_text: str) -> None:
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(title_text)
    run.bold = True
    run.font.size = Pt(20)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run(subtitle_text).italic = True


def generate_report() -> None:
    summaries = [extract_project_summary(project) for project in PROJECTS]

    doc = Document()
    set_styles(doc)
    centered_title(
        doc,
        "INFORME FINAL FASE 2 MEJORADO",
        "Cierre tecnico, metodologico y decisional de la fase de modelado",
    )
    doc.add_paragraph(f"Fecha de generacion: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    doc.add_paragraph(f"Documento de entrada: {INPUT_DOC}")
    doc.add_paragraph(f"Documento de salida: {OUTPUT_DOC}")
    doc.add_paragraph(f"Directorio analizado: {ROOT}")

    add_heading(doc, "1. Alcance y fuentes", 1)
    doc.add_paragraph(
        "Este documento mejora el informe final de Fase 2 a partir de artefactos ya existentes. "
        "No se han reentrenado modelos, no se han ejecutado notebooks y no se han modificado metricas, "
        "datasets, modelos ni informes individuales. La mejora es formal, interpretativa y de cierre tecnico."
    )
    add_bullets(
        doc,
        [
            "Informe base: INFORME FINAL FASE 2.docx.",
            "Informes individuales e informes mejorados de los cinco proyectos.",
            "Metricas CSV, logs JSON, figuras PNG, modelos joblib y exports parquet ya generados.",
            "Comparativas LOCAL_vs_COLAB y activos graficos asociados.",
            "Registro acumulado mejoras y sugerencias.txt y documento FASE2.txt.",
        ],
    )

    add_heading(doc, "2. Resumen ejecutivo reforzado", 1)
    doc.add_paragraph(
        "La Fase 2 queda cerrada como una fase de modelado experimental solida, trazable y defendible. "
        "El conjunto de notebooks no se limita a entrenar modelos, sino que documenta metricas, costes, "
        "limitaciones, artefactos, comparativas de entorno y revision critica. Random Forest se consolida "
        "como candidato principal para clasificacion operacional, mientras que Gradient Boosting se perfila "
        "como candidato tecnico preferente para estimacion de potencia activa. KNN y K-Means aportan contraste "
        "metodologico y exploratorio, y el modelo de anomalias permite priorizar periodos estadisticamente "
        "atipicos sin afirmar diagnostico causal."
    )
    doc.add_paragraph(
        "Colab se considera un entorno auxiliar de portabilidad y demostracion, no el entorno principal de "
        "entrenamiento. La ejecucion local se mantiene como referencia por rendimiento, estabilidad y control "
        "de artefactos. Las pruebas en Colab demuestran que los notebooks son transferibles y generan artefactos "
        "completos, pero tambien evidencian que el runtime gratuito no es adecuado para busquedas intensivas de "
        "hiperparametros sobre el dataset completo."
    )
    doc.add_paragraph(
        "Los modelos no deben interpretarse como una simple competicion de algoritmos. Cada proyecto responde a "
        "una pregunta distinta: Random Forest evalua la capacidad de reproducir estados operacionales rule_based; "
        "KNN contrasta la separabilidad por distancia; K-Means explora la estructura natural sin etiquetas; "
        "Anomaly Detection prioriza desviaciones estadisticas; y Power Regression estima potencia activa en estados de carga."
    )

    add_heading(doc, "3. Inventario de proyectos y artefactos", 1)
    add_table(
        doc,
        ["Proyecto", "Tipo", "Resolucion local", "Metricas", "Logs", "Figuras", "Modelos", "Reports", "Exports"],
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
        ["Modelo", "Rol en Fase 2", "Resultado clave", "Valoracion", "Recomendacion"],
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

    add_heading(doc, "5. Valoracion proyecto a proyecto", 1)
    for s in summaries:
        add_heading(doc, f"5.{s['project']['id']} {s['project']['name']}", 2)
        doc.add_paragraph(s["result"])
        add_table(
            doc,
            ["Aspecto", "Valoracion"],
            [
                ["Rol", s["project"]["role"]],
                ["Resolucion temporal", s["resolution"]],
                ["Tiempo o busqueda principal", fmt_time(s.get("search_time"))],
                ["Limitacion principal", s["main_limitation"]],
                ["Recomendacion", s["recommendation"]],
            ],
        )
        if s["project"]["id"] == "02":
            doc.add_paragraph(
                "La busqueda ampliada de KNN tiene valor como prueba metodologica, pero no como rutina futura: "
                f"requirio {fmt_time(s.get('extended_search_time'))} y no mejoro el resultado del GridSearch normal."
            )
        if s["project"]["id"] == "05":
            doc.add_paragraph(
                "La lectura profesional de Power Regression debe priorizar Gradient Boosting frente a Linear Regression. "
                "La lineal ajusta muy bien internamente, pero no mantiene robustez externa en una parte de 2026."
            )

    add_heading(doc, "6. Calidad educativa y profesional", 1)
    doc.add_paragraph(
        "Desde el punto de vista educativo, la Fase 2 es fuerte porque permite explicar un flujo completo de aprendizaje "
        "automatico aplicado: preparacion de datasets, splits temporales, modelos supervisados, modelos no supervisados, "
        "regresion, anomalias, busqueda de hiperparametros, analisis de costes e informes de resultados."
    )
    doc.add_paragraph(
        "Desde el punto de vista profesional, el entregable es defendible como prototipo analitico avanzado. Tiene "
        "trazabilidad, cautela interpretativa y separacion de roles entre modelos. No obstante, no debe presentarse como "
        "validacion industrial: faltan eventos oficiales, validacion operacional externa, versionado formal y criterios "
        "productivos de monitorizacion."
    )

    add_heading(doc, "7. Comparativa Local vs Colab", 1)
    doc.add_paragraph(
        "La comparativa de entornos se interpreta como evidencia de rendimiento practico, portabilidad y viabilidad de ejecucion. "
        "Cuando la resolucion temporal coincide, la comparacion permite valorar mejor el coste relativo del entorno. Cuando la "
        "resolucion cambia, la comparacion debe leerse con cautela."
    )
    add_table(
        doc,
        [
            "Proyecto",
            "Comparabilidad",
            "Resolucion local",
            "Resolucion Colab",
            "Tiempo local",
            "Tiempo Colab",
            "Ratio Colab/local",
            "Interpretacion",
        ],
        LOCAL_VS_COLAB_ROWS,
    )
    doc.add_paragraph(
        "Nota: Las comparaciones con distinta resolucion temporal no deben interpretarse como benchmark directo de hardware. "
        "En esos casos, la comparacion evalua portabilidad y viabilidad practica con configuracion adaptada."
    )

    add_heading(doc, "8. Tipo de comparacion Local vs Colab", 1)
    add_table(
        doc,
        ["Tipo de comparacion", "Proyectos", "Interpretacion"],
        [
            [
                "Directa",
                "KNN; K-Means; Anomaly Detection",
                "Mismo dataset/resolucion principal, por lo que permite comparar tiempos de entorno con mayor limpieza.",
            ],
            [
                "Con cautela",
                "Random Forest; Power Regression",
                "La resolucion temporal cambia entre local y Colab; se compara portabilidad y viabilidad practica, no rendimiento estrictamente equivalente.",
            ],
        ],
    )

    add_heading(doc, "9. Criterio de parada y coste computacional", 1)
    doc.add_paragraph(
        "La busqueda ampliada de KNN se intento como prueba metodologica. En local requirio aproximadamente 17 h 29 min 51.3 s "
        "y no aporto mejora frente al GridSearch normal. Por ese motivo no se planteo trasladarla a Colab: el coste esperado "
        "en tiempo y estabilidad no era justificable. En Power Regression, la ejecucion intensiva a 1min en Colab fue detenida "
        "por duracion excesiva y se ejecuto finalmente a 10min."
    )
    doc.add_paragraph(
        "Las ejecuciones detenidas o descartadas por duracion excesiva se documentan como evidencia de viabilidad computacional, "
        "no como fallos del proyecto. En un flujo de modelado realista, el coste computacional forma parte de la decision tecnica: "
        "no toda busqueda mas exhaustiva compensa si la mejora esperada es marginal."
    )
    for image_name in ["LOCAL_vs_COLAB_tiempos.png", "LOCAL_vs_COLAB_ratios.png"]:
        image_path = ROOT / "LOCAL_vs_COLAB_assets" / image_name
        if image_path.exists():
            doc.add_picture(str(image_path), width=Inches(6.2))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading(doc, "10. Proyeccion hacia integracion demostrativa", 1)
    doc.add_paragraph(
        "La Fase 2 no implementa una aplicacion final, pero deja preparados los elementos tecnicos necesarios para una posible "
        "demo posterior: modelos entrenados, metricas, datasets derivados, artefactos .joblib, informes de resultados y analisis "
        "de limitaciones. La integracion futura deberia mantener la cautela metodologica: las predicciones de estado reproducen "
        "etiquetas rule_based, el anomaly_score no certifica fallos y la potencia esperada debe apoyarse preferentemente en el "
        "modelo Gradient Boosting por su mayor robustez externa."
    )
    add_table(
        doc,
        ["Elemento reutilizable", "Uso potencial", "Cautela"],
        [
            ["Random Forest", "Prediccion de estado operacional", "Reproduce etiquetas rule_based; no certifica estados fisicos."],
            ["Gradient Boosting Regressor", "Estimacion de potencia activa esperada", "Preferible a Linear Regression por robustez externa."],
            ["Anomaly Detection", "Indicador exploratorio de desviacion estadistica", "No diagnostica fallos ni causalidad."],
            ["K-Means", "Lectura exploratoria de estructura marcha/parada", "No sustituye a modelos supervisados."],
            ["KNN", "Evidencia comparativa de separabilidad por distancia", "No es candidato principal por coste y rendimiento relativo."],
        ],
    )

    add_heading(doc, "11. Tabla final de valoracion por dimension", 1)
    add_table(
        doc,
        ["Dimension", "Valoracion", "Comentario"],
        [
            ["Trazabilidad", "Alta", "Cada notebook genera metricas, logs, figuras, modelos, reports y artefactos auditables."],
            ["Calidad de datasets", "Alta", "Los datasets estan separados por finalidad y usan Parquet como formato principal."],
            ["Clasificacion operacional", "Viable con cautela", "Random Forest es el candidato principal; transient sigue siendo la clase limitante."],
            ["Comparacion supervisada", "Parcialmente viable", "KNN aporta contraste metodologico, pero no supera a Random Forest."],
            ["Clustering", "Exploratorio util", "K-Means revela estructura marcha/parada; k=5 aproxima mejor los estados."],
            ["Anomalias", "Exploratorio util con cautela", "Detecta desviaciones estadisticas, no fallos certificados."],
            ["Regresion de potencia", "Viable con Gradient Boosting", "Linear Regression ajusta internamente pero no es robusta externamente; GBR es preferible."],
            ["Portabilidad Colab", "Parcial", "Colab permite reproducir artefactos, pero no sustituye al entorno local en entrenamientos intensivos."],
            ["Madurez profesional", "Prototipo analitico avanzado", "Tiene trazabilidad y criterio tecnico, pero no validacion industrial."],
        ],
    )

    add_heading(doc, "12. Puntos de mejora", 1)
    add_bullets(
        doc,
        [
            "Crear un indice maestro de artefactos finales con rutas, fechas, tamanos, hash y estado validado.",
            "Diferenciar formalmente artefactos finales de intentos intermedios o ejecuciones no satisfactorias.",
            "Cerrar la procedencia exacta del escalado z-score para matizar o descartar fuga estadistica.",
            "Consolidar metricas por clase en una tabla transversal, especialmente para transient.",
            "Cruzar anomalias con eventos reales, alarmas o mantenimiento si esos datos estan disponibles.",
            "En Power Regression, incorporar una regla de seleccion que penalice extrapolaciones extremas y valore robustez externa.",
            "Crear fichas tecnicas/model cards por modelo con uso previsto, restricciones, datos usados y riesgos.",
        ],
    )

    add_heading(doc, "13. Cierre de Fase 2", 1)
    doc.add_paragraph(
        "La Fase 2 se considera cerrada a nivel de modelado experimental. Quedan fuera de este cierre la integracion en una "
        "aplicacion, la validacion industrial con eventos oficiales y la consolidacion final del proyecto completo. La fase "
        "entrega modelos, metricas, informes, artefactos y criterios tecnicos suficientes para alimentar una etapa posterior "
        "de integracion demostrativa."
    )

    add_heading(doc, "14. Conclusion final", 1)
    doc.add_paragraph(
        "La Fase 2 queda cerrada como una fase de modelado experimental solida, trazable y defendible. El conjunto de notebooks "
        "no se limita a entrenar modelos, sino que documenta metricas, costes, limitaciones, artefactos, comparativas de entorno "
        "y revision critica. Random Forest se consolida como candidato principal para clasificacion operacional, mientras que "
        "Gradient Boosting se perfila como candidato tecnico preferente para estimacion de potencia activa. KNN y K-Means aportan "
        "contraste metodologico y exploratorio, y el modelo de anomalias permite priorizar periodos estadisticamente atipicos sin "
        "afirmar diagnostico causal. La ejecucion en Colab valida portabilidad, pero confirma que el entorno local debe mantenerse "
        "como referencia para entrenamientos intensivos. En conjunto, la Fase 2 constituye un entregable de alto nivel educativo y "
        "valor profesional como prototipo analitico, quedando pendiente la integracion demostrativa y cualquier validacion industrial posterior."
    )

    doc.save(OUTPUT_DOC)


def write_change_log() -> None:
    lines = [
        "MEJORAS APLICADAS AL INFORME FINAL FASE 2",
        "=" * 55,
        f"Fecha de generacion: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Documento de entrada: {INPUT_DOC}",
        f"Documento de salida: {OUTPUT_DOC}",
        "",
        "Mejoras aplicadas:",
        "- Se genero una nueva version del informe final sin sobrescribir el documento original.",
        "- Se corrigio la tabla Local vs Colab con nombres reales de proyectos, tiempos, resoluciones, ratios e interpretacion.",
        "- Se anadio una nota metodologica sobre comparaciones con distinta resolucion temporal.",
        "- Se incorporo una tabla de tipo de comparacion: directa vs con cautela.",
        "- Se reforzo el rol de Colab como entorno auxiliar de portabilidad y demostracion.",
        "- Se anadio el apartado Criterio de parada y coste computacional.",
        "- Se documento la busqueda ampliada de KNN y su ausencia de mejora pese al coste de 17 h 29 min 51.3 s.",
        "- Se documento la adaptacion de Power Regression en Colab por duracion excesiva a resolucion 1min.",
        "- Se anadio el puente conceptual hacia una posible integracion demostrativa futura.",
        "- Se anadio una tabla final de valoracion por dimension.",
        "- Se reforzo la diferencia metodologica entre los cinco modelos.",
        "- Se reescribio la conclusion final con cierre tecnico de Fase 2.",
        "",
        "Secciones modificadas o ampliadas:",
        "- Alcance y fuentes.",
        "- Resumen ejecutivo reforzado.",
        "- Matriz ejecutiva de resultados.",
        "- Valoracion proyecto a proyecto.",
        "- Comparativa Local vs Colab.",
        "- Tipo de comparacion Local vs Colab.",
        "- Criterio de parada y coste computacional.",
        "- Proyeccion hacia integracion demostrativa.",
        "- Tabla final de valoracion por dimension.",
        "- Cierre de Fase 2.",
        "- Conclusion final.",
        "",
        "Artefactos usados:",
        "- INFORME FINAL FASE 2.docx.",
        "- LOCAL_vs_COLAB_mejorado.docx.",
        "- LOCAL_vs_COLAB_assets/LOCAL_vs_COLAB_resumen_ejecuciones.csv.",
        "- LOCAL_vs_COLAB_assets/LOCAL_vs_COLAB_tiempos.png.",
        "- LOCAL_vs_COLAB_assets/LOCAL_vs_COLAB_ratios.png.",
        "- Informes mejorados individuales de los proyectos 01 a 05.",
        "- Metricas CSV y logs JSON ya generados en los proyectos 01 a 05.",
        "- mejoras y sugerencias.txt.",
        "- FASE2.txt.",
        "",
        "Advertencias y limitaciones:",
        "- No se reentrenaron modelos.",
        "- No se ejecutaron notebooks.",
        "- No se modificaron metricas originales.",
        "- No se modificaron modelos joblib, datasets parquet ni informes individuales.",
        "- No se presentan los resultados como validacion industrial.",
        "- Las comparaciones Local vs Colab con resolucion temporal distinta se interpretan con cautela.",
    ]
    OUTPUT_LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate_report()
    write_change_log()
    print(OUTPUT_DOC)
    print(OUTPUT_LOG)
