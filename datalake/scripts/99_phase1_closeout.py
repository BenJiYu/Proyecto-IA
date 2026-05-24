from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATALAKE_ROOT = PROJECT_ROOT / "TurbinaGas_DataLake"
REPORTS_ROOT = PROJECT_ROOT / "reports"
SCHEMA_CONTRACTS_DIR = REPORTS_ROOT / "schema_contracts"
CSV_ENCODING = "utf-8-sig"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    path: Path
    role: str


def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding=CSV_ENCODING)


def write_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding=CSV_ENCODING)


def calculate_sha256(path: Path, chunk_size: int = 1_048_576) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 4)


def parquet_compression_set(path: Path) -> str:
    parquet_file = pq.ParquetFile(path)
    metadata = parquet_file.metadata
    compressions: set[str] = set()
    for row_group_index in range(metadata.num_row_groups):
        row_group = metadata.row_group(row_group_index)
        for column_index in range(row_group.num_columns):
            compressions.add(str(row_group.column(column_index).compression).upper())
    return " | ".join(sorted(compressions))


def dataset_specs() -> list[DatasetSpec]:
    return [
        DatasetSpec(
            "gold_clean_current",
            DATALAKE_ROOT / "04_gold/final_clean/current/TG_dataset_clean_current.parquet",
            "official_gold_clean_dataset",
        ),
        DatasetSpec(
            "processed_v1",
            DATALAKE_ROOT / "04_gold/final_processed/current/TG_dataset_processed_v1.parquet",
            "curated_processed_dataset",
        ),
        DatasetSpec(
            "operational_core_raw",
            DATALAKE_ROOT
            / "04_gold/final_models/operational_core/TG_dataset_operational_core_raw_v1.parquet",
            "model_dataset_original_scale",
        ),
        DatasetSpec(
            "operational_core_scaled_zscore",
            DATALAKE_ROOT
            / "04_gold/final_models/operational_core/TG_dataset_operational_core_scaled_zscore_v1.parquet",
            "model_dataset_scaled",
        ),
        DatasetSpec(
            "operational_core_labeled",
            DATALAKE_ROOT
            / "04_gold/final_models/operational_core/TG_dataset_operational_core_labeled_v1.parquet",
            "model_dataset_rule_based_labels",
        ),
        DatasetSpec(
            "broad_monitoring_scaled_zscore",
            DATALAKE_ROOT
            / "04_gold/final_models/broad_monitoring/TG_dataset_broad_monitoring_scaled_zscore_v1.parquet",
            "model_dataset_scaled",
        ),
        DatasetSpec(
            "broad_monitoring_pca95",
            DATALAKE_ROOT
            / "04_gold/final_models/broad_monitoring/TG_dataset_broad_monitoring_pca95_v1.parquet",
            "model_dataset_dimensionality_reduction",
        ),
        DatasetSpec(
            "digital_twin",
            DATALAKE_ROOT / "04_gold/final_models/digital_twin/TG_dataset_digital_twin_v1.parquet",
            "model_dataset_interpretable_view",
        ),
    ]


def column_role(column_name: str) -> str:
    normalized = str(column_name).lower()
    if normalized in {"timestamp_utc", "timestamp_local"}:
        return "timestamp"
    if normalized.startswith("pc") and normalized[2:].isdigit():
        return "pca_component"
    if normalized.endswith(("_mean", "_max", "_std")):
        return "aggregate_feature"
    if normalized.endswith("_rule_based"):
        return "rule_based_label"
    return "sensor_or_model_feature"


def build_schema_contract(dataset_name: str, df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "dataset_name": dataset_name,
                "column_position": index + 1,
                "column_name": column,
                "dtype": str(df[column].dtype),
                "role": column_role(column),
                "nullable_observed": bool(df[column].isna().any()),
            }
            for index, column in enumerate(df.columns)
        ]
    )


def period_from_dataset(df: pd.DataFrame) -> pd.Series:
    if "timestamp_local" not in df.columns:
        if "timestamp_utc" not in df.columns:
            return pd.Series(dtype="string")
        return pd.to_datetime(df["timestamp_utc"], errors="coerce", utc=True).dt.strftime("%Y-%m")
    return pd.to_datetime(df["timestamp_local"], errors="coerce").dt.strftime("%Y-%m")


def build_dataset_manifest_rows(
    config: dict[str, Any],
    execution_timestamp: str,
) -> tuple[list[dict[str, Any]], dict[str, pd.DataFrame]]:
    official_last_period = str(config.get("gold_clean", {}).get("official_last_period", ""))
    rows: list[dict[str, Any]] = []
    loaded_datasets: dict[str, pd.DataFrame] = {}

    for spec in dataset_specs():
        row: dict[str, Any] = {
            "execution_timestamp": execution_timestamp,
            "artifact_type": "dataset",
            "artifact_name": spec.name,
            "role": spec.role,
            "path": relative_path(spec.path),
            "exists": spec.path.exists(),
            "size_mb": "",
            "sha256": "",
            "rows": "",
            "columns": "",
            "parquet_compression": "",
            "min_timestamp_utc": "",
            "max_timestamp_utc": "",
            "first_period": "",
            "last_period": "",
            "official_closed_period_ok": "",
            "status": "MISSING",
            "notes": "",
        }
        if not spec.path.exists():
            rows.append(row)
            continue

        try:
            df = pd.read_parquet(spec.path)
            loaded_datasets[spec.name] = df
            periods = sorted(period_from_dataset(df).dropna().astype(str).unique())
            min_timestamp_utc = ""
            max_timestamp_utc = ""
            if "timestamp_utc" in df.columns:
                timestamp_utc = pd.to_datetime(df["timestamp_utc"], errors="coerce", utc=True)
                min_timestamp_utc = timestamp_utc.min().isoformat()
                max_timestamp_utc = timestamp_utc.max().isoformat()
            last_period = periods[-1] if periods else ""
            official_ok = (
                bool(last_period)
                and bool(official_last_period)
                and last_period <= official_last_period
            )
            row.update(
                {
                    "size_mb": file_size_mb(spec.path),
                    "sha256": calculate_sha256(spec.path),
                    "rows": len(df),
                    "columns": len(df.columns),
                    "parquet_compression": parquet_compression_set(spec.path),
                    "min_timestamp_utc": min_timestamp_utc,
                    "max_timestamp_utc": max_timestamp_utc,
                    "first_period": periods[0] if periods else "",
                    "last_period": last_period,
                    "official_closed_period_ok": official_ok,
                    "status": "OK" if official_ok or spec.name != "gold_clean_current" else "REVIEW",
                }
            )
        except Exception as exc:  # noqa: BLE001
            row.update({"status": "ERROR", "notes": str(exc)})
        rows.append(row)

    return rows, loaded_datasets


def artifact_file_candidates() -> list[Path]:
    paths: list[Path] = [
        PROJECT_ROOT / "FASE1.TXT",
        PROJECT_ROOT / "requirements.txt",
        PROJECT_ROOT / "metadata/tag_dictionary.csv",
    ]
    paths.extend(sorted((PROJECT_ROOT / "config").glob("*.yaml")))
    paths.extend(sorted((PROJECT_ROOT / "scripts").glob("*.py")))
    paths.extend(sorted((PROJECT_ROOT / "scripts/transform").glob("*.py")))
    paths.extend(sorted((PROJECT_ROOT / "analysis").glob("*/scripts/*.py")))
    paths.extend(sorted((PROJECT_ROOT / "benchmarks/RW_test/scripts").glob("*.py")))
    paths.extend(sorted((PROJECT_ROOT / "tests").glob("*.py")))
    paths.extend(sorted((PROJECT_ROOT / "analysis").glob("*/reports/*.txt")))
    paths.extend(sorted((PROJECT_ROOT / "analysis").glob("*/reports/*.docx")))
    paths.extend(sorted((PROJECT_ROOT / "analysis/operational_labeling/metrics").glob("*.csv")))
    paths.extend(sorted((PROJECT_ROOT / "analysis/operational_labeling/logs").glob("*.json")))
    paths.extend(sorted((PROJECT_ROOT / "analysis/operational_labeling/figures").glob("*.png")))
    paths.extend(sorted((PROJECT_ROOT / "analysis/final_models/model_artifacts").glob("*.pkl")))
    paths.extend(sorted((DATALAKE_ROOT / "06_logs").glob("*/*.csv")))
    paths.extend(sorted((DATALAKE_ROOT / "06_logs/final_models").glob("*.csv")))
    return paths


def build_file_manifest_rows(execution_timestamp: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for path in artifact_file_candidates():
        if path in seen:
            continue
        seen.add(path)
        rows.append(
            {
                "execution_timestamp": execution_timestamp,
                "artifact_type": "file",
                "artifact_name": path.name,
                "role": "supporting_evidence",
                "path": relative_path(path),
                "exists": path.exists(),
                "size_mb": file_size_mb(path) if path.exists() else "",
                "sha256": calculate_sha256(path) if path.exists() and path.is_file() else "",
                "rows": "",
                "columns": "",
                "parquet_compression": "",
                "min_timestamp_utc": "",
                "max_timestamp_utc": "",
                "first_period": "",
                "last_period": "",
                "official_closed_period_ok": "",
                "status": "OK" if path.exists() else "MISSING",
                "notes": "",
            }
        )
    return rows


def expected_calendar_minutes(period: str) -> int:
    start = pd.Period(period, freq="M").start_time
    end = (pd.Period(period, freq="M") + 1).start_time
    return int((end - start).total_seconds() // 60)


def build_gold_monthly_quality_summary(gold_df: pd.DataFrame) -> pd.DataFrame:
    timestamp_local = pd.to_datetime(gold_df["timestamp_local"], errors="coerce")
    timestamp_utc = pd.to_datetime(gold_df["timestamp_utc"], errors="coerce", utc=True)
    working_df = gold_df.copy()
    working_df["__timestamp_local"] = timestamp_local
    working_df["__timestamp_utc"] = timestamp_utc
    working_df["__period"] = timestamp_local.dt.strftime("%Y-%m")
    sensor_columns = [
        column
        for column in gold_df.columns
        if column not in {"timestamp_local", "timestamp_utc"}
    ]

    rows: list[dict[str, Any]] = []
    for period, group in working_df.groupby("__period", dropna=True):
        expected_records = expected_calendar_minutes(str(period))
        observed_records = int(len(group))
        sensor_cells = observed_records * max(len(sensor_columns), 1)
        nulls_total = int(group[sensor_columns].isna().sum().sum()) if sensor_columns else 0
        rows.append(
            {
                "period": period,
                "rows": observed_records,
                "expected_calendar_minutes": expected_records,
                "coverage_percentage_vs_calendar": round(observed_records / expected_records * 100, 4),
                "columns_total": len(gold_df.columns),
                "sensor_columns": len(sensor_columns),
                "sensor_nulls_total": nulls_total,
                "sensor_nulls_percentage": round(nulls_total / sensor_cells * 100, 6) if sensor_cells else 0,
                "duplicated_timestamp_utc": int(group["__timestamp_utc"].duplicated().sum()),
                "min_timestamp_local": group["__timestamp_local"].min(),
                "max_timestamp_local": group["__timestamp_local"].max(),
                "min_timestamp_utc": group["__timestamp_utc"].min(),
                "max_timestamp_utc": group["__timestamp_utc"].max(),
            }
        )
    return pd.DataFrame(rows)


def latest_log_row(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {"status": "MISSING", "rows_in_log": 0}
    try:
        df = pd.read_csv(path, dtype=str)
    except Exception as exc:  # noqa: BLE001
        return {"status": "ERROR", "rows_in_log": 0, "notes": str(exc)}
    if df.empty:
        return {"status": "EMPTY", "rows_in_log": 0}
    row = df.iloc[-1].to_dict()
    row["status"] = "OK"
    row["rows_in_log"] = len(df)
    return row


def pick_first(row: dict[str, Any], candidates: list[str]) -> str:
    for candidate in candidates:
        value = row.get(candidate)
        if value is None:
            continue
        if pd.isna(value):
            continue
        if str(value).strip():
            return str(value)
    return ""


def build_official_execution_rows(execution_timestamp: str) -> list[dict[str, Any]]:
    log_specs = [
        (
            "01_landing_check",
            DATALAKE_ROOT / "06_logs/ingestion/log_ingesta.csv",
            ["batch_id"],
            ["detected_at"],
            ["landing_status"],
        ),
        (
            "02_raw_to_bronze",
            DATALAKE_ROOT / "06_logs/validation/log_raw_to_bronze.csv",
            ["batch_id"],
            ["processed_at"],
            ["bronze_status", "raw_status"],
        ),
        (
            "03_clean_bronze_to_silver",
            DATALAKE_ROOT / "06_logs/cleaning/log_bronze_to_silver.csv",
            ["batch_id"],
            ["processed_at"],
            ["cleaning_status"],
        ),
        (
            "04_build_gold_clean",
            DATALAKE_ROOT / "06_logs/cleaning/log_build_gold_clean.csv",
            ["batch_id"],
            ["built_at"],
            ["gold_status"],
        ),
        (
            "processed_v1",
            DATALAKE_ROOT / "06_logs/transformation/log_transform_processed_v1.csv",
            ["execution_id"],
            ["timestamp_execution"],
            ["status"],
        ),
        (
            "final_model_datasets",
            DATALAKE_ROOT / "06_logs/final_models/log_final_models_creation.csv",
            ["execution_id"],
            ["timestamp_execution"],
            ["status"],
        ),
    ]

    rows: list[dict[str, Any]] = []
    for process_name, path, id_candidates, timestamp_candidates, status_candidates in log_specs:
        latest = latest_log_row(path)
        rows.append(
            {
                "closeout_timestamp": execution_timestamp,
                "process_name": process_name,
                "log_path": relative_path(path),
                "latest_execution_id": pick_first(latest, id_candidates),
                "latest_timestamp": pick_first(latest, timestamp_candidates),
                "latest_status": pick_first(latest, status_candidates) or latest.get("status", ""),
                "rows_in_log": latest.get("rows_in_log", ""),
                "source_available": path.exists(),
                "notes": latest.get("notes", ""),
            }
        )

    operational_labeling_log = PROJECT_ROOT / "analysis/operational_labeling/logs/execution_log.json"
    if operational_labeling_log.exists():
        try:
            payload = json.loads(operational_labeling_log.read_text(encoding="utf-8"))
            rows.append(
                {
                    "closeout_timestamp": execution_timestamp,
                    "process_name": "operational_labeling",
                    "log_path": relative_path(operational_labeling_log),
                    "latest_execution_id": "",
                    "latest_timestamp": str(payload.get("timestamp_execution", "")),
                    "latest_status": str(payload.get("status", "")),
                    "rows_in_log": 1,
                    "source_available": True,
                    "notes": (
                        f"output_rows={payload.get('output_rows', '')}; "
                        f"output_columns={payload.get('output_columns', '')}"
                    ),
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {
                    "closeout_timestamp": execution_timestamp,
                    "process_name": "operational_labeling",
                    "log_path": relative_path(operational_labeling_log),
                    "latest_execution_id": "",
                    "latest_timestamp": "",
                    "latest_status": "ERROR",
                    "rows_in_log": 0,
                    "source_available": True,
                    "notes": str(exc),
                }
            )
    else:
        rows.append(
            {
                "closeout_timestamp": execution_timestamp,
                "process_name": "operational_labeling",
                "log_path": relative_path(operational_labeling_log),
                "latest_execution_id": "",
                "latest_timestamp": "",
                "latest_status": "MISSING",
                "rows_in_log": 0,
                "source_available": False,
                "notes": "",
            }
        )
    return rows


def write_schema_contracts(loaded_datasets: dict[str, pd.DataFrame]) -> None:
    SCHEMA_CONTRACTS_DIR.mkdir(parents=True, exist_ok=True)
    for dataset_name, df in loaded_datasets.items():
        contract = build_schema_contract(dataset_name, df)
        output_path = SCHEMA_CONTRACTS_DIR / f"schema_contract_{dataset_name}.csv"
        write_dataframe(contract, output_path)


def write_closeout_summary(
    manifest_rows: list[dict[str, Any]],
    loaded_datasets: dict[str, pd.DataFrame],
    execution_rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    dataset_rows = [row for row in manifest_rows if row["artifact_type"] == "dataset"]
    missing_rows = [row for row in manifest_rows if row["status"] != "OK"]
    gold_row = next((row for row in dataset_rows if row["artifact_name"] == "gold_clean_current"), {})
    lines = [
        "CIERRE TECNICO DE FASE 1",
        "",
        f"Fecha de cierre: {datetime.now().isoformat(timespec='seconds')}",
        f"Datasets inventariados: {len(dataset_rows)}",
        f"Artefactos totales inventariados: {len(manifest_rows)}",
        f"Artefactos con estado distinto de OK: {len(missing_rows)}",
        "",
        "Gold Clean oficial:",
        f"- filas: {gold_row.get('rows', '')}",
        f"- columnas: {gold_row.get('columns', '')}",
        f"- periodo: {gold_row.get('first_period', '')} a {gold_row.get('last_period', '')}",
        f"- compresion: {gold_row.get('parquet_compression', '')}",
        f"- periodo oficial cerrado correcto: {gold_row.get('official_closed_period_ok', '')}",
        "",
        "Fuentes de ejecucion registradas:",
    ]
    for row in execution_rows:
        lines.append(
            f"- {row['process_name']}: {row['latest_execution_id']} | "
            f"{row['latest_timestamp']} | {row['latest_status']}"
        )
    lines.extend(
        [
            "",
            "Contratos de esquema generados:",
            f"- {relative_path(SCHEMA_CONTRACTS_DIR)}",
            "",
            "Observacion:",
            "Este cierre no modifica el Data Lake; documenta el estado oficial, "
            "las salidas disponibles y los controles minimos de reproducibilidad.",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = REPORTS_ROOT / "phase1_closeout.log"
    setup_logging(log_path)

    execution_timestamp = datetime.now().isoformat(timespec="seconds")
    logging.info("Inicio del cierre tecnico de Fase 1.")

    config = load_yaml(PROJECT_ROOT / "config/config.yaml")
    dataset_rows, loaded_datasets = build_dataset_manifest_rows(config, execution_timestamp)
    file_rows = build_file_manifest_rows(execution_timestamp)
    manifest_rows = dataset_rows + file_rows
    write_csv(manifest_rows, REPORTS_ROOT / "phase1_manifest.csv")

    if "gold_clean_current" in loaded_datasets:
        monthly_quality = build_gold_monthly_quality_summary(loaded_datasets["gold_clean_current"])
        write_dataframe(monthly_quality, REPORTS_ROOT / "gold_monthly_quality_summary.csv")

    execution_rows = build_official_execution_rows(execution_timestamp)
    write_csv(execution_rows, REPORTS_ROOT / "phase1_official_executions.csv")

    write_schema_contracts(loaded_datasets)
    write_closeout_summary(
        manifest_rows=manifest_rows,
        loaded_datasets=loaded_datasets,
        execution_rows=execution_rows,
        output_path=REPORTS_ROOT / "phase1_closeout_summary.txt",
    )

    logging.info("Cierre tecnico de Fase 1 completado.")
    print("Phase 1 closeout generated successfully:")
    print(relative_path(REPORTS_ROOT / "phase1_manifest.csv"))
    print(relative_path(REPORTS_ROOT / "phase1_official_executions.csv"))
    print(relative_path(REPORTS_ROOT / "gold_monthly_quality_summary.csv"))
    print(relative_path(SCHEMA_CONTRACTS_DIR))
    print(relative_path(REPORTS_ROOT / "phase1_closeout_summary.txt"))


if __name__ == "__main__":
    main()
