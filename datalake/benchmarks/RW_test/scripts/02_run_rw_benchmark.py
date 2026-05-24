from __future__ import annotations

import shutil
import time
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


def average_or_last(values: list[float], use_average: bool) -> float:
    if not values:
        return 0.0
    if use_average:
        return round(sum(values) / len(values), 6)
    return round(values[-1], 6)


def read_dataset(file_path: Path, file_kind: str, config: dict[str, Any]) -> pd.DataFrame:
    if file_kind == "csv":
        csv_config = config["csv"]
        return pd.read_csv(
            file_path,
            encoding=str(csv_config.get("encoding", "utf-8")),
            sep=str(csv_config.get("separator", ",")),
        )
    parquet_engine = str(config["parquet"].get("engine", "pyarrow"))
    return pd.read_parquet(file_path, engine=parquet_engine)


def write_dataset(
    df: pd.DataFrame,
    file_path: Path,
    file_kind: str,
    compression: str | None,
    config: dict[str, Any],
) -> None:
    if file_kind == "csv":
        csv_config = config["csv"]
        df.to_csv(
            file_path,
            index=bool_value(csv_config.get("index", False)),
            encoding=str(csv_config.get("encoding", "utf-8")),
            sep=str(csv_config.get("separator", ",")),
        )
        return

    parquet_engine = str(config["parquet"].get("engine", "pyarrow"))
    df.to_parquet(file_path, index=False, engine=parquet_engine, compression=compression)


def build_temp_path(temp_dir: Path, stem: str, suffix: str, run_number: int) -> Path:
    return temp_dir / f"{stem}_run_{run_number}{suffix}"


def benchmark_read(
    file_path: Path,
    file_kind: str,
    config: dict[str, Any],
    repeat_count: int,
) -> tuple[list[float], pd.DataFrame]:
    timings: list[float] = []
    last_df = pd.DataFrame()
    for _ in range(repeat_count):
        start = time.perf_counter()
        last_df = read_dataset(file_path, file_kind, config)
        timings.append(time.perf_counter() - start)
    return timings, last_df


def benchmark_write(
    df: pd.DataFrame,
    temp_dir: Path,
    stem: str,
    suffix: str,
    file_kind: str,
    compression: str | None,
    config: dict[str, Any],
    repeat_count: int,
    keep_temp_files: bool,
) -> list[float]:
    timings: list[float] = []
    for run_number in range(1, repeat_count + 1):
        temp_path = build_temp_path(temp_dir, stem, suffix, run_number)
        if temp_path.exists():
            temp_path.unlink()
        start = time.perf_counter()
        write_dataset(df, temp_path, file_kind, compression, config)
        timings.append(time.perf_counter() - start)
        if not keep_temp_files and temp_path.exists():
            temp_path.unlink()
    return timings


def shape_consistency(reference_df: pd.DataFrame, candidate_df: pd.DataFrame) -> bool:
    return reference_df.shape == candidate_df.shape


def columns_consistency(reference_df: pd.DataFrame, candidate_df: pd.DataFrame) -> bool:
    return list(reference_df.columns) == list(candidate_df.columns)


def main() -> None:
    config = load_config()
    paths = resolve_paths(config)
    files = config["files"]
    logging_config = config["logging"]
    benchmark_config = config["benchmark"]
    parquet_config = config["parquet"]

    ensure_directories(paths["results"], paths["logs"], paths["data_temp"])

    log_path = paths["logs"] / files["benchmark_log"]
    logger = build_logger(
        log_path=log_path,
        level_name=str(logging_config.get("level", "INFO")),
        console_output=bool(logging_config.get("console_output", True)),
        file_output=bool(logging_config.get("file_output", True)),
    )

    input_dataset_path = paths["data_input"] / files["input_snappy"]
    if not input_dataset_path.exists():
        raise SystemExit(
            "Falta el dataset de entrada del benchmark. Ejecutar primero "
            "benchmarks/RW_test/scripts/01_prepare_benchmark_datasets.py"
        )

    reference_df = pd.read_parquet(
        input_dataset_path,
        engine=str(parquet_config.get("engine", "pyarrow")),
    )

    generated_dir = paths["data_generated"]
    candidates = [
        {
            "format_label": "CSV",
            "file_kind": "csv",
            "compression": "none",
            "file_path": generated_dir / files["generated_csv"],
            "suffix": ".csv",
        },
        {
            "format_label": "Parquet",
            "file_kind": "parquet",
            "compression": "uncompressed",
            "file_path": generated_dir / files["generated_parquet_uncompressed"],
            "suffix": ".parquet",
        },
        {
            "format_label": "Parquet",
            "file_kind": "parquet",
            "compression": "snappy",
            "file_path": generated_dir / files["generated_parquet_snappy"],
            "suffix": ".parquet",
        },
        {
            "format_label": "Parquet",
            "file_kind": "parquet",
            "compression": "zstd",
            "file_path": generated_dir / files["generated_parquet_zstd"],
            "suffix": ".parquet",
        },
    ]

    missing_files = [item["file_path"].as_posix() for item in candidates if not item["file_path"].exists()]
    if missing_files:
        raise SystemExit(
            "Faltan archivos generados para el benchmark. Ejecutar primero "
            "benchmarks/RW_test/scripts/01_prepare_benchmark_datasets.py\n"
            + "\n".join(missing_files)
        )

    repeat_read = int(benchmark_config.get("repeat_read_tests", 3))
    repeat_write = int(benchmark_config.get("repeat_write_tests", 3))
    use_average = bool_value(benchmark_config.get("use_average_time", True), default=True)
    keep_temp_files = bool_value(benchmark_config.get("keep_temp_files", False), default=False)
    validate_shape = bool_value(benchmark_config.get("validate_shape_consistency", True), default=True)
    validate_columns = bool_value(benchmark_config.get("validate_columns_consistency", True), default=True)

    results_rows: list[dict[str, Any]] = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for candidate in candidates:
        file_path = Path(candidate["file_path"])
        read_timings, candidate_df = benchmark_read(
            file_path=file_path,
            file_kind=str(candidate["file_kind"]),
            config=config,
            repeat_count=repeat_read,
        )

        compression = None
        if candidate["compression"] == "snappy":
            compression = normalize_compression(parquet_config.get("compression_snappy"))
        elif candidate["compression"] == "zstd":
            compression = normalize_compression(parquet_config.get("compression_zstd"))
        elif candidate["compression"] == "uncompressed":
            compression = normalize_compression(parquet_config.get("compression_uncompressed"))

        write_timings = benchmark_write(
            df=reference_df,
            temp_dir=paths["data_temp"],
            stem=file_path.stem,
            suffix=str(candidate["suffix"]),
            file_kind=str(candidate["file_kind"]),
            compression=compression,
            config=config,
            repeat_count=repeat_write,
            keep_temp_files=keep_temp_files,
        )

        row = {
            "timestamp_ejecucion": timestamp,
            "benchmark_name": config["project"]["benchmark_name"],
            "formato": candidate["format_label"],
            "compresion": candidate["compression"],
            "file_name": file_path.name,
            "rows": int(len(candidate_df)),
            "columns": int(len(candidate_df.columns)),
            "size_bytes": int(file_path.stat().st_size),
            "size_mb": round(file_path.stat().st_size / (1024 * 1024), 4),
            "read_repetitions": repeat_read,
            "write_repetitions": repeat_write,
            "read_time_seconds": average_or_last(read_timings, use_average),
            "write_time_seconds": average_or_last(write_timings, use_average),
            "shape_consistent": shape_consistency(reference_df, candidate_df) if validate_shape else True,
            "columns_consistent": columns_consistency(reference_df, candidate_df) if validate_columns else True,
            "notes": "",
        }
        results_rows.append(row)
        logger.info(
            "Benchmark completado para %s | compression=%s | size_mb=%s | read_s=%s | write_s=%s",
            candidate["format_label"],
            candidate["compression"],
            row["size_mb"],
            row["read_time_seconds"],
            row["write_time_seconds"],
        )

    results_df = pd.DataFrame(results_rows)
    csv_size = float(results_df.loc[results_df["compresion"] == "none", "size_bytes"].iloc[0])
    parquet_uncompressed_read = float(
        results_df.loc[results_df["compresion"] == "uncompressed", "read_time_seconds"].iloc[0]
    )
    parquet_uncompressed_write = float(
        results_df.loc[results_df["compresion"] == "uncompressed", "write_time_seconds"].iloc[0]
    )
    results_df["size_ratio_vs_csv"] = results_df["size_bytes"].apply(
        lambda value: round(float(value) / csv_size, 4) if csv_size else 0.0
    )
    results_df["read_ratio_vs_parquet_uncompressed"] = results_df["read_time_seconds"].apply(
        lambda value: round(float(value) / parquet_uncompressed_read, 4) if parquet_uncompressed_read else 0.0
    )
    results_df["write_ratio_vs_parquet_uncompressed"] = results_df["write_time_seconds"].apply(
        lambda value: round(float(value) / parquet_uncompressed_write, 4) if parquet_uncompressed_write else 0.0
    )

    benchmark_results_path = paths["results"] / files["benchmark_results"]
    benchmark_results_powerbi_path = paths["results"] / files["benchmark_results_powerbi"]
    results_df.to_csv(benchmark_results_path, index=False, encoding="utf-8")
    results_df.to_csv(benchmark_results_powerbi_path, index=False, encoding="utf-8")
    logger.info("Resultados CSV generados: %s", benchmark_results_path.as_posix())
    logger.info("Copia Power BI generada: %s", benchmark_results_powerbi_path.as_posix())

    if not keep_temp_files and paths["data_temp"].exists():
        for temp_file in paths["data_temp"].glob("*"):
            if temp_file.is_file():
                temp_file.unlink()
            elif temp_file.is_dir():
                shutil.rmtree(temp_file)

    print("RW benchmark completed.")
    print()
    print(f"Benchmark: {config['project']['benchmark_name']}")
    print(f"Input dataset: {input_dataset_path.as_posix()}")
    print("Results summary:")
    for _, row in results_df.iterrows():
        print(
            f"- {row['formato']} | {row['compresion']} | "
            f"{row['size_mb']} MB | read {row['read_time_seconds']} s | "
            f"write {row['write_time_seconds']} s"
        )
    print(f"Results CSV: {benchmark_results_path.as_posix()}")
    print(f"Power BI CSV: {benchmark_results_powerbi_path.as_posix()}")
    print(f"Log generated: {log_path.as_posix()}")


if __name__ == "__main__":
    main()
