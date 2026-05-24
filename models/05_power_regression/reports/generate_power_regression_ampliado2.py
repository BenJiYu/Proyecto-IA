from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches
from sklearn.metrics import r2_score


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_DIR / "reports"
METRICS_DIR = PROJECT_DIR / "metrics"
FIGURES_DIR = PROJECT_DIR / "figures"
MODELS_DIR = PROJECT_DIR / "models"
EXPORTS_DIR = PROJECT_DIR / "exports"

OUTPUT_DOCX = REPORTS_DIR / "informe_resultados_power_regression_ampliado2.docx"
OUTPUT_TXT = REPORTS_DIR / "mejoras_informe_power_regression_ampliado2.txt"

WINDOWS = [
    {
        "window_id": "PRE_REVISION_2026",
        "start": "2026-01-01 00:00:00+00:00",
        "end": "2026-02-03 00:00:00+00:00",
        "description": "Periodo previo al inicio de revision.",
    },
    {
        "window_id": "POST_REVISION_PRE_AVERIA",
        "start": "2026-03-04 00:00:00+00:00",
        "end": "2026-03-23 04:30:00+00:00",
        "description": "Periodo posterior a revision y anterior al disparo grave.",
    },
    {
        "window_id": "ZOOM_PRE_AVERIA",
        "start": "2026-03-23 02:00:00+00:00",
        "end": "2026-03-23 05:00:00+00:00",
        "description": "Zoom de las horas previas e inmediatamente posteriores al disparo.",
    },
    {
        "window_id": "POST_REPARACION",
        "start": "2026-04-23 00:00:00+00:00",
        "end": "2026-04-30 23:59:00+00:00",
        "description": "Periodo posterior a puesta en servicio tras reparacion.",
    },
]

CRITICAL_EVENT_TS = pd.Timestamp("2026-03-23 04:30:00+00:00")
CRITICAL_EVENT_LABEL = "Disparo por averia grave del generador"
ALLOWED_STATES = ["running_low_load", "running_medium_load", "running_high_load"]
MODELS_TO_COMPARE = ["linear_regression", "gradient_boosting"]
IMPORTANT_FEATURES = [
    "diesel_inj_q",
    "compr_ratio",
    "air_q",
    "turb_speed",
    "gen_freq",
    "gen_disch_press",
    "turb_disch_temp",
]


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


def ensure_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True)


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
        doc.add_paragraph(f"Tabla truncada a {max_rows} filas. Archivo completo disponible en metrics/.")


def window_mask(df: pd.DataFrame, window: dict) -> pd.Series:
    start = pd.Timestamp(window["start"])
    end = pd.Timestamp(window["end"])
    return (df["timestamp_utc"] >= start) & (df["timestamp_utc"] <= end)


def labels_for_ts(ts: pd.Timestamp) -> str:
    labels = []
    for window in WINDOWS:
        if pd.Timestamp(window["start"]) <= ts <= pd.Timestamp(window["end"]):
            labels.append(window["window_id"])
    return "|".join(labels) if labels else "OTRA_2026"


def compute_regression_metrics(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "n_rows": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "median_absolute_error": np.nan,
            "r2": np.nan,
            "bias": np.nan,
            "error_p95": np.nan,
            "error_p99": np.nan,
            "max_abs_error": np.nan,
            "pct_abs_error_gt_1mw": np.nan,
            "pct_abs_error_gt_2mw": np.nan,
            "pct_abs_error_gt_5mw": np.nan,
            "y_pred_min": np.nan,
            "y_pred_max": np.nan,
            "y_real_min": np.nan,
            "y_real_max": np.nan,
        }
    error = df["y_pred"] - df["y_true"]
    abs_error = error.abs()
    squared_error = error**2
    r2 = np.nan
    if len(df) >= 2 and df["y_true"].nunique(dropna=True) > 1:
        r2 = r2_score(df["y_true"], df["y_pred"])
    return {
        "n_rows": int(len(df)),
        "mae": float(abs_error.mean()),
        "rmse": float(np.sqrt(squared_error.mean())),
        "median_absolute_error": float(abs_error.median()),
        "r2": float(r2) if not pd.isna(r2) else np.nan,
        "bias": float(error.mean()),
        "error_p95": float(abs_error.quantile(0.95)),
        "error_p99": float(abs_error.quantile(0.99)),
        "max_abs_error": float(abs_error.max()),
        "pct_abs_error_gt_1mw": float((abs_error > 1).mean() * 100),
        "pct_abs_error_gt_2mw": float((abs_error > 2).mean() * 100),
        "pct_abs_error_gt_5mw": float((abs_error > 5).mean() * 100),
        "y_pred_min": float(df["y_pred"].min()),
        "y_pred_max": float(df["y_pred"].max()),
        "y_real_min": float(df["y_true"].min()),
        "y_real_max": float(df["y_true"].max()),
    }


def load_predictions() -> pd.DataFrame:
    path = EXPORTS_DIR / "regression_predictions.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    pred = pd.read_parquet(path)
    required = {
        "timestamp_utc",
        "split",
        "operational_state_rule_based",
        "load_level_rule_based",
        "model",
        "y_true",
        "y_pred",
    }
    missing = required - set(pred.columns)
    if missing:
        raise ValueError(f"Faltan columnas en regression_predictions.parquet: {sorted(missing)}")
    pred = pred.copy()
    pred["timestamp_utc"] = ensure_utc(pred["timestamp_utc"])
    pred = pred[pred["operational_state_rule_based"].isin(ALLOWED_STATES)].copy()
    pred = pred[pred["model"].isin(MODELS_TO_COMPARE + ["final_linear_regression"])].copy()
    pred["error"] = pred["y_pred"] - pred["y_true"]
    pred["abs_error"] = pred["error"].abs()
    pred["squared_error"] = pred["error"] ** 2
    return pred


def compute_window_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for window in WINDOWS:
        mask = window_mask(pred, window)
        event_in_window = pd.Timestamp(window["start"]) <= CRITICAL_EVENT_TS <= pd.Timestamp(window["end"])
        for model in MODELS_TO_COMPARE:
            subset = pred[mask & (pred["model"] == model)].copy()
            metrics = compute_regression_metrics(subset)
            rows.append(
                {
                    "window_id": window["window_id"],
                    "window_description": window["description"],
                    "window_start_utc": window["start"],
                    "window_end_utc": window["end"],
                    "critical_event_in_window": event_in_window,
                    "critical_event_label": CRITICAL_EVENT_LABEL if event_in_window else "",
                    "model": model,
                    **metrics,
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(METRICS_DIR / "power_regression_operational_windows_metrics.csv", index=False)
    return result


def compute_prediction_ranges(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add_scope(scope_type: str, scope_name: str, data: pd.DataFrame) -> None:
        for model in MODELS_TO_COMPARE:
            subset = data[data["model"] == model].copy()
            if subset.empty:
                continue
            y_real_min = subset["y_true"].min()
            y_real_max = subset["y_true"].max()
            rows.append(
                {
                    "scope_type": scope_type,
                    "scope": scope_name,
                    "model": model,
                    "n_rows": int(len(subset)),
                    "y_real_min": float(y_real_min),
                    "y_real_max": float(y_real_max),
                    "y_pred_min": float(subset["y_pred"].min()),
                    "y_pred_max": float(subset["y_pred"].max()),
                    "y_pred_p01": float(subset["y_pred"].quantile(0.01)),
                    "y_pred_p99": float(subset["y_pred"].quantile(0.99)),
                    "n_pred_below_real_min": int((subset["y_pred"] < y_real_min).sum()),
                    "n_pred_above_real_max": int((subset["y_pred"] > y_real_max).sum()),
                    "n_pred_negative": int((subset["y_pred"] < 0).sum()),
                    "n_pred_unrealistic_high": int((subset["y_pred"] > 100).sum()),
                }
            )

    for split, data in pred.groupby("split"):
        add_scope("split", split, data)
    for window in WINDOWS:
        add_scope("window", window["window_id"], pred[window_mask(pred, window)])
    result = pd.DataFrame(rows)
    result.to_csv(METRICS_DIR / "power_regression_prediction_ranges.csv", index=False)
    return result


def build_wide_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    meta_cols = ["timestamp_utc", "split", "operational_state_rule_based", "load_level_rule_based", "y_true"]
    linear = pred[pred["model"] == "linear_regression"][
        meta_cols + ["y_pred", "error", "abs_error", "squared_error"]
    ].rename(
        columns={
            "y_pred": "y_pred_linear",
            "error": "error_linear",
            "abs_error": "abs_error_linear",
            "squared_error": "squared_error_linear",
        }
    )
    gbr = pred[pred["model"] == "gradient_boosting"][
        ["timestamp_utc", "y_pred", "error", "abs_error", "squared_error"]
    ].rename(
        columns={
            "y_pred": "y_pred_gradient_boosting",
            "error": "error_gradient_boosting",
            "abs_error": "abs_error_gradient_boosting",
            "squared_error": "squared_error_gradient_boosting",
        }
    )
    return linear.merge(gbr, on="timestamp_utc", how="left")


def compute_top_errors(wide: pd.DataFrame) -> pd.DataFrame:
    external = wide[wide["split"] == "external_2026_evaluation"].copy()
    external["ventana_operacional"] = external["timestamp_utc"].map(labels_for_ts)
    top = external.sort_values("abs_error_linear", ascending=False).head(100).copy()
    dataset_path = EXPORTS_DIR / "TG_dataset_regression_power_v1.parquet"
    available_features = []
    if dataset_path.exists():
        data = pd.read_parquet(dataset_path)
        data = data.copy()
        data["timestamp_utc"] = ensure_utc(data["timestamp_utc"])
        available_features = [col for col in IMPORTANT_FEATURES if col in data.columns]
        feature_frame = data[["timestamp_utc"] + available_features].drop_duplicates("timestamp_utc")
        top = top.merge(feature_frame, on="timestamp_utc", how="left")
    cols = [
        "timestamp_utc",
        "split",
        "operational_state_rule_based",
        "load_level_rule_based",
        "y_true",
        "y_pred_linear",
        "error_linear",
        "abs_error_linear",
        "squared_error_linear",
        "y_pred_gradient_boosting",
        "abs_error_gradient_boosting",
        "ventana_operacional",
    ] + available_features
    top = top[[col for col in cols if col in top.columns]]
    top.to_csv(METRICS_DIR / "linear_regression_top_errors_external_2026.csv", index=False)
    return top


def extract_linear_coefficients() -> pd.DataFrame:
    model_path = MODELS_DIR / "linear_regression_power.joblib"
    if not model_path.exists():
        return pd.DataFrame(columns=["feature", "coefficient", "abs_coefficient"])
    pipeline = joblib.load(model_path)
    model = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else pipeline
    if not hasattr(model, "coef_"):
        return pd.DataFrame(columns=["feature", "coefficient", "abs_coefficient"])
    feature_log = load_json("logs/feature_columns.json") or {}
    features = feature_log.get("numeric_features") or []
    if len(features) != len(model.coef_):
        try:
            features = list(pipeline.named_steps["preprocess"].get_feature_names_out())
        except Exception:
            features = [f"feature_{idx}" for idx in range(len(model.coef_))]
    rows = []
    for feature, coef in zip(features, model.coef_):
        rows.append({"feature": str(feature).replace("numeric__", ""), "coefficient": float(coef), "abs_coefficient": abs(float(coef))})
    result = pd.DataFrame(rows).sort_values("abs_coefficient", ascending=False)
    result.to_csv(METRICS_DIR / "linear_regression_coefficients.csv", index=False)
    return result


def save_bar_comparison(window_metrics: pd.DataFrame, metric: str, path: Path, title: str, ylabel: str) -> None:
    pivot = window_metrics.pivot(index="window_id", columns="model", values=metric).reindex([w["window_id"] for w in WINDOWS])
    ax = pivot.plot(kind="bar", figsize=(11, 5), width=0.78)
    ax.set_title(title)
    ax.set_xlabel("Ventana operacional")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Modelo")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def generate_figures(pred: pd.DataFrame, wide: pd.DataFrame, window_metrics: pd.DataFrame) -> None:
    save_bar_comparison(
        window_metrics,
        "rmse",
        FIGURES_DIR / "power_regression_windows_rmse_comparison.png",
        "RMSE por ventana operacional",
        "RMSE",
    )
    save_bar_comparison(
        window_metrics,
        "mae",
        FIGURES_DIR / "power_regression_windows_mae_comparison.png",
        "MAE por ventana operacional",
        "MAE",
    )

    external = wide[wide["split"] == "external_2026_evaluation"].copy()
    plt.figure(figsize=(12, 5))
    plt.plot(external["timestamp_utc"], external["abs_error_linear"], label="Linear Regression", linewidth=0.9, alpha=0.85)
    plt.plot(external["timestamp_utc"], external["abs_error_gradient_boosting"], label="Gradient Boosting", linewidth=0.9, alpha=0.85)
    plt.yscale("symlog", linthresh=1)
    plt.title("Error absoluto en evaluacion externa 2026")
    plt.xlabel("Fecha")
    plt.ylabel("Error absoluto (escala symlog)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "power_regression_external_2026_linear_vs_gbr_errors.png", dpi=160)
    plt.close()

    zoom_window = next(w for w in WINDOWS if w["window_id"] == "ZOOM_PRE_AVERIA")
    zoom = wide[window_mask(wide, zoom_window)].copy()
    plt.figure(figsize=(12, 5))
    plt.plot(zoom["timestamp_utc"], zoom["y_true"], label="Potencia real", linewidth=1.6)
    plt.plot(zoom["timestamp_utc"], zoom["y_pred_linear"], label="Linear Regression", linewidth=1.2)
    plt.plot(zoom["timestamp_utc"], zoom["y_pred_gradient_boosting"], label="Gradient Boosting", linewidth=1.2)
    plt.axvline(CRITICAL_EVENT_TS, color="red", linestyle="--", label=CRITICAL_EVENT_LABEL)
    plt.title("Zoom operacional 2026-03-23 02:00-05:00")
    plt.xlabel("Fecha")
    plt.ylabel("gen_act_pwr")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "power_regression_zoom_trip_20260323.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharey=True)
    compare_windows = [
        next(w for w in WINDOWS if w["window_id"] == "POST_REVISION_PRE_AVERIA"),
        next(w for w in WINDOWS if w["window_id"] == "POST_REPARACION"),
    ]
    for ax, window in zip(axes, compare_windows):
        data = wide[window_mask(wide, window)].copy()
        if data.empty:
            ax.set_title(f"{window['window_id']} sin datos")
            continue
        plot_data = data.set_index("timestamp_utc")[["y_true", "y_pred_gradient_boosting"]].resample("10min").mean().dropna()
        ax.plot(plot_data.index, plot_data["y_true"], label="Potencia real", linewidth=1.3)
        ax.plot(plot_data.index, plot_data["y_pred_gradient_boosting"], label="Prediccion GBR", linewidth=1.2)
        if window["window_id"] == "POST_REVISION_PRE_AVERIA":
            ax.axvline(CRITICAL_EVENT_TS, color="red", linestyle="--", label=CRITICAL_EVENT_LABEL)
        ax.set_title(window["window_id"])
        ax.set_ylabel("gen_act_pwr")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[-1].set_xlabel("Fecha")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "power_regression_post_revision_vs_post_repair.png", dpi=160)
    plt.close()


def summarize_findings(window_metrics: pd.DataFrame, ranges: pd.DataFrame, top_errors: pd.DataFrame, coefficients: pd.DataFrame) -> dict:
    post_lin = window_metrics[(window_metrics["window_id"] == "POST_REPARACION") & (window_metrics["model"] == "linear_regression")].iloc[0]
    post_gbr = window_metrics[(window_metrics["window_id"] == "POST_REPARACION") & (window_metrics["model"] == "gradient_boosting")].iloc[0]
    pre_lin = window_metrics[(window_metrics["window_id"] == "PRE_REVISION_2026") & (window_metrics["model"] == "linear_regression")].iloc[0]
    zoom_lin = window_metrics[(window_metrics["window_id"] == "ZOOM_PRE_AVERIA") & (window_metrics["model"] == "linear_regression")].iloc[0]
    extreme_count = int((top_errors["abs_error_linear"] > 1000).sum()) if not top_errors.empty else 0
    top_window_counts = top_errors["ventana_operacional"].value_counts().to_dict() if "ventana_operacional" in top_errors else {}
    linear_external_range = ranges[
        (ranges["scope_type"] == "split")
        & (ranges["scope"] == "external_2026_evaluation")
        & (ranges["model"] == "linear_regression")
    ].iloc[0]
    return {
        "pre_revision_linear_rmse": float(pre_lin["rmse"]),
        "zoom_linear_rmse": float(zoom_lin["rmse"]),
        "post_repair_linear_rmse": float(post_lin["rmse"]),
        "post_repair_gbr_rmse": float(post_gbr["rmse"]),
        "post_repair_linear_mae": float(post_lin["mae"]),
        "post_repair_gbr_mae": float(post_gbr["mae"]),
        "top_errors_window_counts": top_window_counts,
        "top_errors_max_abs": float(top_errors["abs_error_linear"].max()) if not top_errors.empty else np.nan,
        "top_errors_first_ts": str(top_errors["timestamp_utc"].min()) if not top_errors.empty else "",
        "top_errors_last_ts": str(top_errors["timestamp_utc"].max()) if not top_errors.empty else "",
        "linear_external_pred_max": float(linear_external_range["y_pred_max"]),
        "linear_external_unrealistic_high": int(linear_external_range["n_pred_unrealistic_high"]),
        "top_coefficients": coefficients.head(5).to_dict("records") if not coefficients.empty else [],
        "extreme_count_top100": extreme_count,
    }


def create_docx(ctx: dict) -> None:
    doc = Document()
    doc.add_heading("Informe ampliado 2 - Regresion de potencia activa", level=0)
    add_kv_table(
        doc,
        [
            ("Fecha de generacion", datetime.now().isoformat(timespec="seconds")),
            ("Proyecto", str(PROJECT_DIR)),
            ("Informe base revisado", "reports/informe_resultados_power_regression_mejorado.docx"),
            ("Nuevo informe", str(OUTPUT_DOCX)),
            ("Reentrenamiento", "No"),
            ("Notebook principal ejecutado", "No"),
        ],
    )

    findings = ctx["findings"]
    window_metrics = ctx["window_metrics"]
    ranges = ctx["ranges"]
    top_errors = ctx["top_errors"]
    coefficients = ctx["coefficients"]
    best_gbr = ctx["best_gbr"]
    selection = ctx["selection"]

    doc.add_heading("1. Resumen ejecutivo ampliado", level=1)
    doc.add_paragraph(
        "La ampliacion confirma que el fallo de Linear Regression en 2026 no es un error uniforme en todo el periodo. "
        "El modelo funciona razonablemente en la etapa pre-revision y en el zoom del 23/03/2026, pero genera "
        "predicciones extremadamente fuera de rango en la etapa post-reparacion. Gradient Boosting no obtiene el menor "
        "RMSE en validation, pero mantiene un comportamiento mucho mas estable en 2026."
    )
    doc.add_paragraph(
        f"El maximo error absoluto detectado para Linear Regression es {fmt(findings['top_errors_max_abs'])}; "
        f"la maxima prediccion lineal en 2026 alcanza {fmt(findings['linear_external_pred_max'])}. "
        "El evento operacional marcado en el analisis es 2026-03-23 04:30:00+00:00."
    )
    add_kv_table(
        doc,
        [
            ("RMSE Linear PRE_REVISION_2026", findings["pre_revision_linear_rmse"]),
            ("RMSE Linear ZOOM_PRE_AVERIA", findings["zoom_linear_rmse"]),
            ("RMSE Linear POST_REPARACION", findings["post_repair_linear_rmse"]),
            ("RMSE GBR POST_REPARACION", findings["post_repair_gbr_rmse"]),
            ("Maximo error absoluto Linear top 100", findings["top_errors_max_abs"]),
            ("Maxima prediccion Linear 2026", findings["linear_external_pred_max"]),
            ("Predicciones Linear > 100 en 2026", findings["linear_external_unrealistic_high"]),
        ],
    )

    doc.add_heading("2. Motivo de la ampliacion", level=1)
    doc.add_paragraph(
        "El informe anterior detecto una contradiccion metodologica: el notebook selecciona Linear Regression por menor "
        "RMSE en validation, pero la evaluacion externa 2026 muestra un RMSE extremo. Esta ampliacion localiza el fallo, "
        "comprueba si se debe a errores concentrados y compara ambos modelos en ventanas operacionales concretas."
    )

    doc.add_heading("3. Error extremo de Linear Regression en 2026", level=1)
    doc.add_paragraph(
        "El patron observado es compatible con extrapolacion o inestabilidad ante cambio de distribucion. La mediana "
        "del error absoluto en 2026 es baja en las metricas globales previas, pero el RMSE se dispara por un conjunto "
        "reducido de predicciones absurdamente altas."
    )
    doc.add_paragraph("Top 20 errores absolutos de Linear Regression en 2026:")
    add_dataframe(
        doc,
        top_errors,
        max_rows=20,
        columns=[
            "timestamp_utc",
            "operational_state_rule_based",
            "load_level_rule_based",
            "y_true",
            "y_pred_linear",
            "abs_error_linear",
            "y_pred_gradient_boosting",
            "abs_error_gradient_boosting",
            "ventana_operacional",
        ],
    )

    doc.add_heading("4. Comparacion por ventanas operacionales", level=1)
    add_dataframe(
        doc,
        window_metrics,
        max_rows=12,
        columns=[
            "window_id",
            "model",
            "n_rows",
            "mae",
            "rmse",
            "median_absolute_error",
            "r2",
            "bias",
            "error_p95",
            "error_p99",
            "max_abs_error",
            "pct_abs_error_gt_5mw",
        ],
    )
    doc.add_paragraph(
        "La ventana POST_REPARACION concentra el deterioro de la regresion lineal. En cambio, PRE_REVISION_2026 y "
        "ZOOM_PRE_AVERIA no explican el RMSE extremo global de 2026."
    )

    doc.add_heading("5. Comparacion Linear Regression vs Gradient Boosting", level=1)
    doc.add_paragraph(
        "Gradient Boosting es mas estable en los periodos externos problematicos. En POST_REPARACION, Linear Regression "
        f"alcanza RMSE {fmt(findings['post_repair_linear_rmse'])}, frente a RMSE "
        f"{fmt(findings['post_repair_gbr_rmse'])} de Gradient Boosting. Esto justifica tratar Linear Regression como "
        "baseline y Gradient Boosting como candidato tecnico preferente para estimacion de potencia esperada."
    )
    add_kv_table(
        doc,
        [
            ("Modelo seleccionado por notebook", selection.get("selected_model_name")),
            ("Regla de seleccion", selection.get("selection_rule")),
            ("Best params GBR", best_gbr.get("best_params")),
            ("Best RMSE CV GBR", best_gbr.get("best_rmse_cv")),
        ],
    )

    doc.add_heading("6. Zoom del 23/03/2026 02:00-05:00", level=1)
    doc.add_paragraph(
        "El zoom alrededor del disparo del generador no muestra el fallo extremo de Linear Regression. En esa ventana "
        "concreta, la lineal mantiene un error bajo y Gradient Boosting presenta un error algo mayor. Por tanto, el "
        "evento del 23/03/2026 es relevante operacionalmente, pero no es la causa directa del RMSE extremo de la lineal."
    )

    doc.add_heading("7. Rango de predicciones y errores extremos", level=1)
    add_dataframe(
        doc,
        ranges[
            (ranges["scope_type"].isin(["split", "window"]))
            & (ranges["model"].isin(["linear_regression", "gradient_boosting"]))
        ],
        max_rows=20,
        columns=[
            "scope_type",
            "scope",
            "model",
            "n_rows",
            "y_real_min",
            "y_real_max",
            "y_pred_min",
            "y_pred_max",
            "y_pred_p01",
            "y_pred_p99",
            "n_pred_unrealistic_high",
        ],
    )
    doc.add_paragraph(
        "El criterio y_pred > 100 es razonable como indicador inicial de prediccion fisicamente absurda, porque el rango "
        "real observado de potencia en estos datos queda muy por debajo de ese valor. En 2026, Linear Regression genera "
        "predicciones que superan ampliamente ese umbral; Gradient Boosting no presenta ese patron."
    )

    doc.add_heading("8. Coeficientes de Linear Regression", level=1)
    if coefficients.empty:
        doc.add_paragraph("No fue posible extraer coeficientes del modelo lineal.")
    else:
        doc.add_paragraph(
            "Los coeficientes pertenecen al espacio transformado por el pipeline, incluyendo StandardScaler. Deben "
            "interpretarse como sensibilidad relativa en variables escaladas, no como pendientes fisicas directas."
        )
        add_dataframe(doc, coefficients, max_rows=14)

    doc.add_heading("9. Figuras generadas", level=1)
    figure_comments = [
        ("figures/power_regression_windows_rmse_comparison.png", "Comparacion de RMSE por ventana y modelo."),
        ("figures/power_regression_windows_mae_comparison.png", "Comparacion de MAE por ventana y modelo."),
        (
            "figures/power_regression_external_2026_linear_vs_gbr_errors.png",
            "Error absoluto en 2026 con escala symlog para visualizar extremos.",
        ),
        ("figures/power_regression_zoom_trip_20260323.png", "Zoom del 23/03/2026 con evento critico marcado."),
        (
            "figures/power_regression_post_revision_vs_post_repair.png",
            "Comparacion visual post revision/pre-averia frente a post reparacion.",
        ),
    ]
    for rel, comment in figure_comments:
        doc.add_paragraph(comment)
        path = PROJECT_DIR / rel
        if path.exists():
            doc.add_picture(str(path), width=Inches(6.0))
        else:
            doc.add_paragraph(f"No disponible: {rel}")

    doc.add_heading("10. Recomendacion tecnica de modelo", level=1)
    doc.add_paragraph(
        "Linear Regression debe mantenerse como baseline interpretable y como referencia de ajuste interno, pero no como "
        "candidato tecnico preferente para estimacion esperada de potencia en escenarios externos. Gradient Boosting debe "
        "considerarse el candidato preferente porque evita las extrapolaciones extremas y mantiene mejor robustez temporal."
    )

    doc.add_heading("11. Limitaciones", level=1)
    for item in [
        "No se reentrenaron modelos ni se modifico la seleccion original del notebook.",
        "Las ventanas operacionales se evaluan con predicciones ya generadas; no son un nuevo protocolo de entrenamiento.",
        "El analisis no afirma causalidad ni prediccion de fallos.",
        "La interpretacion de coeficientes lineales se limita al espacio escalado del pipeline.",
        "El umbral y_pred > 100 es un criterio fisico inicial razonable, pero deberia validarse con conocimiento de planta.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("12. Conclusion", level=1)
    doc.add_paragraph(
        "La ampliacion demuestra que el RMSE extremo de Linear Regression en 2026 se debe a errores extremos concentrados "
        "en el periodo post-reparacion, no a un mal rendimiento uniforme. Gradient Boosting ofrece una respuesta mucho mas "
        "estable y debe figurar como candidato tecnico preferente para estimacion de potencia esperada, manteniendo Linear "
        "Regression como baseline y como advertencia metodologica sobre extrapolacion."
    )
    doc.save(OUTPUT_DOCX)


def write_txt(ctx: dict) -> None:
    findings = ctx["findings"]
    generated = [
        "reports/informe_resultados_power_regression_ampliado2.docx",
        "reports/mejoras_informe_power_regression_ampliado2.txt",
        "metrics/power_regression_operational_windows_metrics.csv",
        "metrics/linear_regression_top_errors_external_2026.csv",
        "metrics/power_regression_prediction_ranges.csv",
        "metrics/linear_regression_coefficients.csv",
        "figures/power_regression_windows_rmse_comparison.png",
        "figures/power_regression_windows_mae_comparison.png",
        "figures/power_regression_external_2026_linear_vs_gbr_errors.png",
        "figures/power_regression_zoom_trip_20260323.png",
        "figures/power_regression_post_revision_vs_post_repair.png",
    ]
    lines = [
        "MEJORAS INFORME POWER REGRESSION AMPLIADO 2",
        "=" * 70,
        f"Fecha: {datetime.now().isoformat(timespec='seconds')}",
        f"Proyecto: {PROJECT_DIR}",
        f"Informe generado: {OUTPUT_DOCX}",
        "",
        "Archivos usados:",
        "- metrics/regression_linear_metrics.csv",
        "- metrics/regression_gbr_metrics.csv",
        "- metrics/regression_model_comparison.csv",
        "- metrics/regression_metrics_by_load_level.csv",
        "- logs/model_selection.json",
        "- logs/gbr_best_hyperparameters.json",
        "- logs/feature_columns.json",
        "- exports/regression_predictions.parquet",
        "- exports/TG_dataset_regression_power_v1.parquet",
        "- models/linear_regression_power.joblib",
        "",
        "Salidas generadas:",
        *[f"- {item}" for item in generated],
        "",
        "Cambios interpretativos realizados:",
        "- Se localiza el fallo extremo de Linear Regression en 2026.",
        "- Se comparan Linear Regression y Gradient Boosting por ventanas operacionales.",
        "- Se demuestra que el zoom del 23/03/2026 no explica el RMSE extremo de la lineal.",
        "- Se documenta que POST_REPARACION concentra el problema principal.",
        "- Se extraen coeficientes de Linear Regression y se interpretan con cautela por estar en espacio escalado.",
        "",
        "Hallazgos principales:",
        f"- RMSE Linear POST_REPARACION: {fmt(findings['post_repair_linear_rmse'])}.",
        f"- RMSE GBR POST_REPARACION: {fmt(findings['post_repair_gbr_rmse'])}.",
        f"- Maximo error absoluto Linear en top 100: {fmt(findings['top_errors_max_abs'])}.",
        f"- Maxima prediccion Linear en 2026: {fmt(findings['linear_external_pred_max'])}.",
        f"- Top errores por ventana: {findings['top_errors_window_counts']}.",
        "",
        "Limitaciones pendientes:",
        "- No se reentreno ningun modelo.",
        "- No se modifico la seleccion original del notebook.",
        "- No se afirma causalidad ni prediccion de fallos.",
        "- El umbral y_pred > 100 debe validarse con criterio operacional experto.",
        "",
        "Recomendacion:",
        "- Mantener Linear Regression como baseline.",
        "- Considerar Gradient Boosting como candidato tecnico preferente para estimacion de potencia esperada.",
    ]
    OUTPUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    pred = load_predictions()
    wide = build_wide_predictions(pred)
    window_metrics = compute_window_metrics(pred)
    ranges = compute_prediction_ranges(pred)
    top_errors = compute_top_errors(wide)
    coefficients = extract_linear_coefficients()
    generate_figures(pred, wide, window_metrics)

    ctx = {
        "pred": pred,
        "wide": wide,
        "window_metrics": window_metrics,
        "ranges": ranges,
        "top_errors": top_errors,
        "coefficients": coefficients,
        "best_gbr": load_json("logs/gbr_best_hyperparameters.json") or {},
        "selection": load_json("logs/model_selection.json") or {},
    }
    ctx["findings"] = summarize_findings(window_metrics, ranges, top_errors, coefficients)
    create_docx(ctx)
    write_txt(ctx)
    print(f"Informe generado: {OUTPUT_DOCX}")
    print(f"Mejoras generadas: {OUTPUT_TXT}")
    print("Metricas y figuras ampliadas generadas correctamente.")


if __name__ == "__main__":
    main()
