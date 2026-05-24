from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from rw_benchmark_common import (
    bool_value,
    build_logger,
    ensure_directories,
    load_config,
    normalize_compression,
    resolve_paths,
)


def calculate_profile(
    df: pd.DataFrame,
    config: dict[str, Any],
    source_path: Path,
) -> dict[str, Any]:
    dataset_profile = config["dataset_profile"]
    timestamp_utc_column = dataset_profile["timestamp_utc_column"]
    timestamp_local_column = dataset_profile["timestamp_local_column"]
    expected_frequency_minutes = int(dataset_profile["expected_frequency_minutes"])

    profile: dict[str, Any] = {
        "timestamp_ejecucion": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "file_name": source_path.name,
        "file_size_mb": round(source_path.stat().st_size / (1024 * 1024), 4),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "timestamp_local_column": timestamp_local_column,
        "timestamp_utc_column": timestamp_utc_column,
        "min_timestamp_local": "",
        "max_timestamp_local": "",
        "min_timestamp_utc": "",
        "max_timestamp_utc": "",
        "duplicate_rows_total": 0,
        "duplicate_timestamp_utc_total": 0,
        "nulls_total": 0,
        "nulls_percentage": 0.0,
        "gap_count": 0,
        "max_gap_minutes": 0,
        "numeric_columns_count": 0,
        "datetime_columns_count": 0,
        "object_columns_count": 0,
    }

    if timestamp_local_column in df.columns:
        local_ts = pd.to_datetime(df[timestamp_local_column], errors="coerce")
        profile["min_timestamp_local"] = str(local_ts.min())
        profile["max_timestamp_local"] = str(local_ts.max())

    if timestamp_utc_column in df.columns:
        utc_ts = pd.to_datetime(df[timestamp_utc_column], errors="coerce", utc=True)
        profile["min_timestamp_utc"] = str(utc_ts.min())
        profile["max_timestamp_utc"] = str(utc_ts.max())

        if bool_value(dataset_profile.get("calculate_gaps", True)):
            ordered = utc_ts.dropna().drop_duplicates().sort_values()
            if len(ordered) > 1:
                gaps = ordered.diff().dt.total_seconds().div(60).fillna(0)
                relevant_gaps = gaps[gaps > expected_frequency_minutes]
                profile["gap_count"] = int(len(relevant_gaps))
                profile["max_gap_minutes"] = int(relevant_gaps.max()) if not relevant_gaps.empty else 0

        if bool_value(dataset_profile.get("calculate_duplicates", True)):
            profile["duplicate_timestamp_utc_total"] = int(utc_ts.duplicated().sum())

    if bool_value(dataset_profile.get("calculate_duplicates", True)):
        profile["duplicate_rows_total"] = int(df.duplicated().sum())

    if bool_value(dataset_profile.get("calculate_nulls", True)):
        total_cells = len(df) * len(df.columns)
        nulls_total = int(df.isna().sum().sum())
        profile["nulls_total"] = nulls_total
        profile["nulls_percentage"] = round((nulls_total / total_cells) * 100, 4) if total_cells else 0.0

    if bool_value(dataset_profile.get("calculate_column_types", True)):
        dtype_summary = df.dtypes.astype(str)
        profile["numeric_columns_count"] = int(dtype_summary.str.contains("int|float|double", case=False).sum())
        profile["datetime_columns_count"] = int(dtype_summary.str.contains("datetime", case=False).sum())
        profile["object_columns_count"] = int(dtype_summary.str.contains("object|string", case=False).sum())

    return profile


def write_generated_formats(
    df: pd.DataFrame,
    config: dict[str, Any],
    paths: dict[str, Path],
    logger,
) -> list[Path]:
    files = config["files"]
    csv_config = config["csv"]
    parquet_config = config["parquet"]

    generated_dir = paths["data_generated"]
    temp_dir = paths["data_temp"]
    ensure_directories(generated_dir, temp_dir)

    generated_paths = [
        generated_dir / files["generated_csv"],
        generated_dir / files["generated_parquet_uncompressed"],
        generated_dir / files["generated_parquet_snappy"],
        generated_dir / files["generated_parquet_zstd"],
    ]
    for file_path in generated_paths:
        if file_path.exists():
            file_path.unlink()

    csv_path = generated_dir / files["generated_csv"]
    df.to_csv(
        csv_path,
        index=bool_value(csv_config.get("index", False)),
        encoding=str(csv_config.get("encoding", "utf-8")),
        sep=str(csv_config.get("separator", ",")),
    )
    logger.info("CSV generado: %s", csv_path.as_posix())

    parquet_engine = str(parquet_config.get("engine", "pyarrow"))
    parquet_targets = [
        (
            generated_dir / files["generated_parquet_uncompressed"],
            normalize_compression(parquet_config.get("compression_uncompressed")),
        ),
        (
            generated_dir / files["generated_parquet_snappy"],
            normalize_compression(parquet_config.get("compression_snappy")),
        ),
        (
            generated_dir / files["generated_parquet_zstd"],
            normalize_compression(parquet_config.get("compression_zstd")),
        ),
    ]
    for parquet_path, compression in parquet_targets:
        df.to_parquet(parquet_path, index=False, engine=parquet_engine, compression=compression)
        logger.info(
            "Parquet generado: %s | compression=%s",
            parquet_path.as_posix(),
            compression if compression is not None else "none",
        )

    return [csv_path, *[path for path, _ in parquet_targets]]


def main() -> None:
    config = load_config()
    paths = resolve_paths(config)
    files = config["files"]
    logging_config = config["logging"]

    ensure_directories(
        paths["benchmark_root"],
        paths["data_input"],
        paths["data_generated"],
        paths["data_temp"],
        paths["results"],
        paths["logs"],
    )

    log_path = paths["logs"] / files["prepare_log"]
    logger = build_logger(
        log_path=log_path,
        level_name=str(logging_config.get("level", "INFO")),
        console_output=bool(logging_config.get("console_output", True)),
        file_output=bool(logging_config.get("file_output", True)),
    )

    source_path = paths["gold_clean_source"]
    if not source_path.exists():
        raise SystemExit(
            f"No existe el dataset origen del benchmark: {source_path.as_posix()}"
        )

    input_path = paths["data_input"] / files["input_snappy"]
    shutil.copy2(source_path, input_path)
    logger.info("Dataset Gold Clean copiado a input: %s", input_path.as_posix())

    parquet_engine = str(config["parquet"].get("engine", "pyarrow"))
    df = pd.read_parquet(input_path, engine=parquet_engine)
    logger.info("Dataset cargado. Filas=%s | Columnas=%s", len(df), len(df.columns))

    profile = calculate_profile(df, config, input_path)
    profile_path = paths["results"] / files["dataset_profile"]
    pd.DataFrame([profile]).to_csv(profile_path, index=False, encoding="utf-8")
    logger.info("Perfil de dataset generado: %s", profile_path.as_posix())

    generated_files = write_generated_formats(df, config, paths, logger)

    print("Benchmark dataset preparation completed.")
    print()
    print(f"Source dataset: {source_path.as_posix()}")
    print(f"Copied input dataset: {input_path.as_posix()}")
    print(f"Rows / columns: {len(df)} / {len(df.columns)}")
    print(f"Dataset profile: {profile_path.as_posix()}")
    print("Generated files:")
    for file_path in generated_files:
        size_mb = round(file_path.stat().st_size / (1024 * 1024), 4)
        print(f"- {file_path.name} | {size_mb} MB")
    print(f"Log generated: {log_path.as_posix()}")


if __name__ == "__main__":
    main()
