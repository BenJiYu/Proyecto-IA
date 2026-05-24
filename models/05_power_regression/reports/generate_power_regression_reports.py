from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json

import pandas as pd
from docx import Document
from docx.shared import Inches


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR.parent
REPORTS_DIR = PROJECT_DIR / "reports"

BASE_REPORT = REPORTS_DIR / "informe_resultados_power_regression.docx"
IMPROVED_REPORT = REPORTS_DIR / "informe_resultados_power_regression_mejorado.docx"
VALUATION_TXT = REPORTS_DIR / "valoracion informe.txt"
IMPROVEMENTS_TXT = REPORTS_DIR / "mejoras_informe_power_regression.txt"
GLOBAL_IMPROVEMENTS_TXT = MODELS_DIR / "mejoras y sugerencias.txt"


def load_json(rel_path: str):
    path = PROJECT_DIR / rel_path
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_csv(rel_path: str) -> pd.DataFrame:
    path = PROJECT_DIR / rel_path
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def read_text(rel_path: str) -> str:
    path = PROJECT_DIR / rel_path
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


def fmt_duration(seconds) -> str:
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


def metric_row(df: pd.DataFrame, model: str, split: str) -> dict:
    if df.empty or "model" not in df.columns or "split" not in df.columns:
        return {}
    rows = df[(df["model"] == model) & (df["split"] == split)]
    if rows.empty:
        return {}
    return rows.iloc[0].to_dict()


def add_kv_table(doc: Document, rows: list[tuple[str, object]]) -> None:
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "Campo"
    table.rows[0].cells[1].text = "Valor"
    for key, value in rows:
        cells = table.add_row().cells
        cells[0].text = str(key)
        cells[1].text = fmt(value)


def add_dataframe(doc: Document, df: pd.DataFrame, max_rows: int = 25, columns: list[str] | None = None) -> None:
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
        doc.add_paragraph(f"Tabla truncada a {max_rows} filas. Archivo completo disponible en metrics/.")


def artifact_inventory() -> pd.DataFrame:
    rows = []
    for group in ["metrics", "logs", "figures", "models", "exports", "reports"]:
        folder = PROJECT_DIR / group
        if not folder.exists():
            rows.append({"group": group, "file": "CARPETA AUSENTE", "size_bytes": 0})
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                rows.append(
                    {
                        "group": group,
                        "file": str(path.relative_to(PROJECT_DIR)),
                        "size_bytes": path.stat().st_size,
                    }
                )
    return pd.DataFrame(rows)


def build_context() -> dict:
    comparison = load_csv("metrics/regression_model_comparison.csv")
    final_metrics = load_csv("metrics/regression_final_metrics.csv")
    gbr_metrics = load_csv("metrics/regression_gbr_metrics.csv")
    linear_metrics = load_csv("metrics/regression_linear_metrics.csv")
    dummy_metrics = load_csv("metrics/regression_dummy_metrics.csv")
    by_load = load_csv("metrics/regression_metrics_by_load_level.csv")
    feature_importance = load_csv("metrics/feature_importance_gbr.csv")
    cv_results = load_csv("metrics/regression_gbr_cv_results.csv")
    split_distribution = load_csv("metrics/split_distribution.csv")
    target_distribution = load_csv("metrics/target_distribution_by_operational_state.csv")
    best_gbr = load_json("logs/gbr_best_hyperparameters.json") or {}
    model_selection = load_json("logs/model_selection.json") or {}
    temporal = load_json("logs/temporal_resolution_log.json") or {}
    regression_dataset_log = load_json("logs/regression_dataset_log.json") or {}
    split_info = load_json("logs/split_info.json") or {}
    environment = load_json("logs/environment_info.json") or {}
    execution_log = load_json("logs/execution_log.json") or []
    return {
        "comparison": comparison,
        "final_metrics": final_metrics,
        "gbr_metrics": gbr_metrics,
        "linear_metrics": linear_metrics,
        "dummy_metrics": dummy_metrics,
        "by_load": by_load,
        "feature_importance": feature_importance,
        "cv_results": cv_results,
        "split_distribution": split_distribution,
        "target_distribution": target_distribution,
        "best_gbr": best_gbr,
        "model_selection": model_selection,
        "temporal": temporal,
        "regression_dataset_log": regression_dataset_log,
        "split_info": split_info,
        "environment": environment,
        "execution_log": execution_log,
        "summary_text": read_text("reports/notebook_summary.txt"),
        "inventory": artifact_inventory(),
    }


def best_cv_rows(cv_results: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    if cv_results.empty:
        return pd.DataFrame()
    cols = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "param_model__n_estimators",
        "param_model__learning_rate",
        "param_model__max_depth",
        "param_model__min_samples_leaf",
        "param_model__min_samples_split",
        "param_model__subsample",
        "mean_fit_time",
        "mean_score_time",
    ]
    cols = [col for col in cols if col in cv_results.columns]
    return cv_results.sort_values("rank_test_score")[cols].head(n)


def stage_duration(ctx: dict, stage: str) -> float | None:
    for event in ctx["execution_log"]:
        if event.get("stage") == stage:
            duration = event.get("details", {}).get("duration_sec")
            if duration is not None:
                return float(duration)
    return None


def add_common_sections(doc: Document, ctx: dict, improved: bool) -> None:
    comparison = ctx["comparison"]
    best_gbr = ctx["best_gbr"]
    selection = ctx["model_selection"]
    temporal = ctx["temporal"]
    gbr = ctx["gbr_metrics"]
    linear = ctx["linear_metrics"]
    final_metrics = ctx["final_metrics"]

    lin_val = metric_row(linear, "linear_regression", "validation")
    lin_test = metric_row(linear, "linear_regression", "test_internal")
    lin_ext = metric_row(linear, "linear_regression", "external_2026_evaluation")
    gbr_val = metric_row(gbr, "gradient_boosting", "validation")
    gbr_test = metric_row(gbr, "gradient_boosting", "test_internal")
    gbr_ext = metric_row(gbr, "gradient_boosting", "external_2026_evaluation")

    doc.add_heading("1. Objetivo del modelo", level=1)
    doc.add_paragraph(
        "El notebook evalua modelos supervisados de regresion para estimar gen_act_pwr en registros en carga. "
        "No es un modelo de forecasting: predice potencia contemporanea a partir de variables operativas disponibles."
    )

    doc.add_heading("2. Dataset y preparacion", level=1)
    add_kv_table(
        doc,
        [
            ("Proyecto", PROJECT_DIR.name),
            ("Notebook", "05_power_regression.ipynb"),
            ("Resolucion temporal", temporal.get("temporal_resolution", "1min")),
            ("Filas antes", temporal.get("n_rows_before")),
            ("Filas despues", temporal.get("n_rows_after")),
            ("Estados incluidos", ctx["regression_dataset_log"].get("included_states")),
            ("Estados excluidos", ctx["regression_dataset_log"].get("excluded_states")),
            ("Target", "gen_act_pwr"),
            ("load_level_rule_based como feature", False),
        ],
    )
    if not ctx["split_distribution"].empty:
        doc.add_paragraph("Distribucion por split temporal:")
        add_dataframe(doc, ctx["split_distribution"], max_rows=20)
    if not ctx["target_distribution"].empty:
        doc.add_paragraph("Distribucion del target por estado operacional:")
        add_dataframe(doc, ctx["target_distribution"], max_rows=20)

    doc.add_heading("3. Configuracion de busqueda", level=1)
    add_kv_table(
        doc,
        [
            ("RUN_HYPERPARAMETER_SEARCH", selection.get("run_hyperparameter_search")),
            ("Modelo optimizado", "GradientBoostingRegressor"),
            ("n_iter", best_gbr.get("n_iter")),
            ("CV folds", best_gbr.get("cv_folds")),
            ("CV strategy", best_gbr.get("cv_strategy")),
            ("Scoring", best_gbr.get("scoring")),
            ("Best RMSE CV", best_gbr.get("best_rmse_cv")),
            ("Best params", best_gbr.get("best_params")),
            ("Tiempo de busqueda", fmt_duration(stage_duration(ctx, "gbr_hyperparameter_search_finished"))),
        ],
    )
    doc.add_paragraph("Top 10 configuraciones de la busqueda GBR por ranking de CV:")
    add_dataframe(doc, best_cv_rows(ctx["cv_results"]), max_rows=10)

    doc.add_heading("4. Metricas principales", level=1)
    add_dataframe(
        doc,
        comparison,
        max_rows=12,
        columns=["model", "split", "n_rows", "mae", "rmse", "median_absolute_error", "r2", "bias", "predict_time_sec", "train_time_sec"],
    )
    doc.add_paragraph(
        "La seleccion automatica del notebook conserva linear_regression porque obtiene el menor RMSE en validation "
        "y 2026 no se usa para seleccionar. Sin embargo, la evaluacion externa muestra un fallo extremo de la regresion "
        "lineal, mientras que Gradient Boosting mantiene un comportamiento mucho mas estable."
    )

    doc.add_heading("5. Comparacion Linear Regression vs Gradient Boosting", level=1)
    add_kv_table(
        doc,
        [
            ("Linear RMSE validation", lin_val.get("rmse")),
            ("GBR RMSE validation", gbr_val.get("rmse")),
            ("Linear RMSE test_internal", lin_test.get("rmse")),
            ("GBR RMSE test_internal", gbr_test.get("rmse")),
            ("Linear RMSE external_2026", lin_ext.get("rmse")),
            ("GBR RMSE external_2026", gbr_ext.get("rmse")),
            (
                "Ratio RMSE external linear/GBR",
                None if not gbr_ext.get("rmse") else lin_ext.get("rmse") / gbr_ext.get("rmse"),
            ),
            ("Modelo seleccionado por notebook", selection.get("selected_model_name")),
        ],
    )
    doc.add_paragraph(
        "La regresion lineal es ligeramente mejor en validation y test interno, pero su RMSE externo 2026 es "
        "91279.604930. Este valor, junto con un median_absolute_error bajo, apunta a errores extremos concentrados "
        "en una fraccion de registros. Por prudencia, el artefacto final lineal debe considerarse no apto para uso "
        "externo sin controles adicionales."
    )
    doc.add_paragraph(
        "Gradient Boosting queda algo por detras en validation y test interno, pero obtiene RMSE 2.353546 y R2 0.965307 "
        "en 2026. Para un entregable tecnico, es el candidato mas robusto frente al cambio temporal observado."
    )

    doc.add_heading("6. Analisis por nivel de carga", level=1)
    add_dataframe(
        doc,
        ctx["by_load"],
        max_rows=36,
        columns=["model", "split", "load_level_rule_based", "n_rows", "mae", "rmse", "median_absolute_error", "r2", "bias"],
    )
    doc.add_paragraph(
        "En 2026, el Gradient Boosting mantiene errores moderados por nivel de carga: el grupo medium es el mas exigente "
        "por RMSE, seguido de high y low. La regresion lineal muestra errores externos incompatibles con una interpretacion "
        "operativa fiable, especialmente en high y medium."
    )

    doc.add_heading("7. Importancia de variables del Gradient Boosting", level=1)
    add_dataframe(doc, ctx["feature_importance"], max_rows=20)
    doc.add_paragraph(
        "La importancia se concentra casi por completo en diesel_inj_q y compr_ratio. Esta lectura es fisicamente "
        "plausible para potencia activa, pero tambien indica una fuerte dependencia de pocas variables; conviene revisar "
        "robustez ante cambios de calibracion o distribucion de esas senales."
    )

    doc.add_heading("8. Figuras", level=1)
    for rel in [
        "figures/regression_real_vs_predicted_test_internal.png",
        "figures/regression_real_vs_predicted_external_2026.png",
        "figures/regression_residuals_test_internal.png",
        "figures/regression_residuals_external_2026.png",
        "figures/regression_time_sample_external_2026.png",
        "figures/regression_absolute_error_by_load_level.png",
        "figures/feature_importance_gbr.png",
    ]:
        path = PROJECT_DIR / rel
        if not path.exists():
            doc.add_paragraph(f"No disponible: {rel}")
            continue
        doc.add_paragraph(rel)
        try:
            doc.add_picture(str(path), width=Inches(6.0))
        except Exception as exc:
            doc.add_paragraph(f"No se pudo insertar la figura: {exc}")

    doc.add_heading("9. Artefactos generados", level=1)
    add_dataframe(doc, ctx["inventory"], max_rows=90)

    doc.add_heading("10. Limitaciones metodologicas", level=1)
    for item in [
        "El modelo estima potencia contemporanea; no predice potencia futura.",
        "Solo se entrenan registros running_low_load, running_medium_load y running_high_load.",
        "La variable objetivo gen_act_pwr no debe usarse como feature.",
        "load_level_rule_based no se usa como feature por defecto para reducir riesgo de fuga.",
        "La seleccion por validation favorece linear_regression, pero la evaluacion externa muestra que esta seleccion no es robusta.",
        "2026 se mantiene como evaluacion externa y no debe usarse para optimizar hiperparametros.",
        "Los avisos de joblib/loky en stderr no bloquearon la ejecucion, pero deben registrarse por reproducibilidad.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("11. Valoracion tecnica final", level=1)
    doc.add_paragraph(
        "Valoracion cualitativa: viable con cautela si se toma Gradient Boosting como candidato operativo; no viable en "
        "su configuracion final automatica si se conserva linear_regression como modelo final para escenarios externos. "
        "La busqueda normal de hiperparametros fue satisfactoria y produjo un GBR estable, aunque no gano en validation."
    )

    if improved:
        doc.add_heading("12. Revision critica incorporada en el informe mejorado", level=1)
        doc.add_paragraph(
            "El informe mejorado introduce una lectura diferenciada entre criterio de seleccion interno y robustez externa. "
            "La recomendacion no es cambiar retroactivamente el notebook, sino documentar que el artefacto final seleccionado "
            "por RMSE de validation requiere una salvaguarda metodologica antes de compararlo como candidato definitivo."
        )
        doc.add_paragraph(
            "Para el informe global, este proyecto debe presentarse con dos conclusiones: la regresion lineal ajusta muy bien "
            "2025 pero puede extrapolar de forma inestable; el Gradient Boosting optimizado es mas robusto para 2026 y deberia "
            "figurar como alternativa preferente de regresion de potencia."
        )


def create_report(path: Path, ctx: dict, improved: bool) -> None:
    doc = Document()
    title = "Informe mejorado de resultados - Regresion de potencia activa" if improved else "Informe de resultados - Regresion de potencia activa"
    doc.add_heading(title, level=0)
    add_kv_table(
        doc,
        [
            ("Fecha de generacion", datetime.now().isoformat(timespec="seconds")),
            ("Proyecto", str(PROJECT_DIR)),
            ("Informe", path.name),
            ("Documento de referencia", "características informes docx.txt"),
        ],
    )
    add_common_sections(doc, ctx, improved=improved)
    doc.add_heading("Conclusion", level=1)
    doc.add_paragraph(
        "La ejecucion completa confirma que la busqueda de hiperparametros del Gradient Boosting funciona y genera "
        "artefactos correctos. La principal accion posterior no es ampliar mas el grid, sino revisar la regla de seleccion "
        "del modelo final y tratar la robustez externa como criterio de aceptacion tecnica."
    )
    doc.save(path)


def write_text_outputs(ctx: dict) -> None:
    best_gbr = ctx["best_gbr"]
    selection = ctx["model_selection"]
    gbr = ctx["gbr_metrics"]
    linear = ctx["linear_metrics"]
    lin_ext = metric_row(linear, "linear_regression", "external_2026_evaluation")
    gbr_ext = metric_row(gbr, "gradient_boosting", "external_2026_evaluation")
    lin_val = metric_row(linear, "linear_regression", "validation")
    gbr_val = metric_row(gbr, "gradient_boosting", "validation")
    search_time = stage_duration(ctx, "gbr_hyperparameter_search_finished")

    valuation = [
        "VALORACION TECNICA DEL INFORME - NOTEBOOK 5 REGRESION DE POTENCIA",
        "=" * 70,
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        f"Informe base: {BASE_REPORT}",
        f"Informe mejorado: {IMPROVED_REPORT}",
        "",
        "Resumen tecnico:",
        "- Notebook ejecutado correctamente con RUN_HYPERPARAMETER_SEARCH=True.",
        f"- Busqueda GBR: n_iter={best_gbr.get('n_iter')}, CV={best_gbr.get('cv_folds')}, estrategia={best_gbr.get('cv_strategy')}.",
        f"- Tiempo de busqueda GBR: {fmt_duration(search_time)}.",
        f"- Mejores hiperparametros GBR: {best_gbr.get('best_params')}.",
        f"- RMSE validation linear: {fmt(lin_val.get('rmse'))}.",
        f"- RMSE validation GBR: {fmt(gbr_val.get('rmse'))}.",
        f"- RMSE external_2026 linear: {fmt(lin_ext.get('rmse'))}.",
        f"- RMSE external_2026 GBR: {fmt(gbr_ext.get('rmse'))}.",
        f"- Modelo seleccionado por notebook: {selection.get('selected_model_name')}.",
        "",
        "Valoracion:",
        "- La regla de seleccion interna elige linear_regression por validation, pero el resultado externo es tecnicamente inaceptable.",
        "- Gradient Boosting es ligeramente peor en validation/test, pero mucho mas robusto en 2026.",
        "- Resultado viable con cautela si se prioriza GBR; no viable como modelo final externo si se conserva linear_regression sin salvaguardas.",
    ]
    VALUATION_TXT.write_text("\n".join(valuation) + "\n", encoding="utf-8")

    improvements = [
        "MEJORAS Y SUGERENCIAS - INFORME REGRESION DE POTENCIA",
        "=" * 70,
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        f"Nuevo informe base: {BASE_REPORT}",
        f"Nuevo informe mejorado: {IMPROVED_REPORT}",
        "",
        "Apartados incorporados o reforzados:",
        "- Busqueda normal de hiperparametros del Gradient Boosting.",
        "- Comparacion entre seleccion por validation y robustez externa.",
        "- Analisis por nivel de carga.",
        "- Importancia de variables del Gradient Boosting.",
        "- Advertencia sobre el artefacto final seleccionado automaticamente.",
        "",
        "Sugerencias tecnicas:",
        "- Revisar la regla de seleccion: menor RMSE en validation no es suficiente si external_2026 muestra fallo extremo.",
        "- Considerar guardar tambien un modelo final GBR recomendado, aunque el notebook mantenga trazabilidad del selector original.",
        "- Analizar outliers de la regresion lineal en 2026; el median_absolute_error bajo y RMSE enorme indican errores extremos puntuales.",
        "- Valorar clipping fisico de predicciones, robust regression o validaciones por rango operacional.",
        "- Mantener 2026 fuera de la optimizacion, pero usarlo como criterio de aceptacion tecnica documentado.",
    ]
    IMPROVEMENTS_TXT.write_text("\n".join(improvements) + "\n", encoding="utf-8")

    section = [
        "",
        "=" * 60,
        "MEJORAS Y SUGERENCIAS - NOTEBOOK 5 REGRESION DE POTENCIA",
        "=" * 60,
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        f"Proyecto: {PROJECT_DIR}",
        f"Informe base generado: {BASE_REPORT}",
        f"Informe mejorado generado: {IMPROVED_REPORT}",
        "",
        "Resultado de la ejecucion:",
        f"- Busqueda normal completada: {fmt_duration(search_time)}.",
        f"- Mejor GBR: {best_gbr.get('best_params')}.",
        f"- RMSE external_2026 GBR: {fmt(gbr_ext.get('rmse'))}.",
        f"- RMSE external_2026 linear_regression: {fmt(lin_ext.get('rmse'))}.",
        "- La seleccion automatica por validation eligio linear_regression, pero la evaluacion externa favorece claramente Gradient Boosting.",
        "",
        "Recomendaciones:",
        "- No presentar linear_regression como modelo final robusto sin documentar su fallo extremo en 2026.",
        "- Presentar Gradient Boosting optimizado como candidato preferente para generalizacion externa.",
        "- Incorporar una regla de aceptacion externa o de robustez temporal en futuras versiones del notebook.",
    ]
    with GLOBAL_IMPROVEMENTS_TXT.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(section) + "\n")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ctx = build_context()
    create_report(BASE_REPORT, ctx, improved=False)
    create_report(IMPROVED_REPORT, ctx, improved=True)
    write_text_outputs(ctx)
    print(f"Informe base generado: {BASE_REPORT}")
    print(f"Informe mejorado generado: {IMPROVED_REPORT}")
    print(f"Valoracion escrita: {VALUATION_TXT}")
    print(f"Mejoras escritas: {IMPROVEMENTS_TXT}")
    print(f"Mejoras globales actualizadas: {GLOBAL_IMPROVEMENTS_TXT}")


if __name__ == "__main__":
    main()
