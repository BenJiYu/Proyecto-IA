from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATALAKE_ROOT = PROJECT_ROOT / "TurbinaGas_DataLake"


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def parquet_compressions(path: Path) -> set[str]:
    parquet_file = pq.ParquetFile(path)
    compressions: set[str] = set()
    for row_group_index in range(parquet_file.metadata.num_row_groups):
        row_group = parquet_file.metadata.row_group(row_group_index)
        for column_index in range(row_group.num_columns):
            compressions.add(str(row_group.column(column_index).compression).upper())
    return compressions


def normalize_sensor_key(value: str) -> str:
    return "".join(character.lower() for character in str(value) if character.isalnum())


def test_core_configs_are_readable() -> None:
    for relative_path in [
        "config/config.yaml",
        "config/configTRANS.yaml",
        "config/configEDA.yaml",
        "config/configEDA_processed.yaml",
        "config/configMODEL_DATASETS.yaml",
        "config/configOP_LABELS.yaml",
        "config/configRW_test.yaml",
    ]:
        config = load_yaml(PROJECT_ROOT / relative_path)
        assert isinstance(config, dict)
        assert config


def test_gold_clean_current_is_official_closed_period_snappy() -> None:
    config = load_yaml(PROJECT_ROOT / "config/config.yaml")
    official_last_period = config["gold_clean"]["official_last_period"]
    gold_path = DATALAKE_ROOT / "04_gold/final_clean/current/TG_dataset_clean_current.parquet"

    assert gold_path.exists()
    assert parquet_compressions(gold_path) == {"SNAPPY"}

    gold_df = pd.read_parquet(gold_path)
    assert gold_df.shape == (697_920, 74)
    assert "timestamp_utc" in gold_df.columns
    assert "timestamp_local" in gold_df.columns
    assert pd.to_datetime(gold_df["timestamp_utc"], utc=True).is_monotonic_increasing

    periods = pd.to_datetime(gold_df["timestamp_local"]).dt.strftime("%Y-%m")
    assert periods.min() == "2025-01"
    assert periods.max() == official_last_period == "2026-04"


def test_tag_dictionary_matches_gold_and_processed_sensor_counts() -> None:
    transform_config = load_yaml(PROJECT_ROOT / "config/configTRANS.yaml")
    excluded_variables = set(transform_config["excluded_variables"]["variable_names"])
    dictionary = pd.read_csv(PROJECT_ROOT / "metadata/tag_dictionary.csv")
    gold_df = pd.read_parquet(
        DATALAKE_ROOT / "04_gold/final_clean/current/TG_dataset_clean_current.parquet"
    )
    processed_df = pd.read_parquet(
        DATALAKE_ROOT / "04_gold/final_processed/current/TG_dataset_processed_v1.parquet"
    )

    gold_sensor_columns = [c for c in gold_df.columns if c not in {"timestamp_local", "timestamp_utc"}]
    processed_sensor_columns = [
        c for c in processed_df.columns if c not in {"timestamp_local", "timestamp_utc"}
    ]

    assert len(dictionary) == 72
    assert len(gold_sensor_columns) == 72
    assert len(processed_sensor_columns) == 69

    dictionary_gold_keys = {normalize_sensor_key(value) for value in dictionary["sensor_id"]}
    dictionary_processed_keys = {
        normalize_sensor_key(row["sensor_id"])
        for _, row in dictionary.iterrows()
        if row["variable_name"] not in excluded_variables
    }
    assert {normalize_sensor_key(value) for value in gold_sensor_columns} == dictionary_gold_keys
    assert {normalize_sensor_key(value) for value in processed_sensor_columns} == dictionary_processed_keys


def test_processed_and_final_model_outputs_are_readable_and_snappy() -> None:
    expected_outputs = {
        "processed_v1": (
            DATALAKE_ROOT / "04_gold/final_processed/current/TG_dataset_processed_v1.parquet",
            697_920,
        ),
        "operational_core_raw": (
            DATALAKE_ROOT
            / "04_gold/final_models/operational_core/TG_dataset_operational_core_raw_v1.parquet",
            697_920,
        ),
        "operational_core_scaled": (
            DATALAKE_ROOT
            / "04_gold/final_models/operational_core/TG_dataset_operational_core_scaled_zscore_v1.parquet",
            697_920,
        ),
        "operational_core_labeled": (
            DATALAKE_ROOT
            / "04_gold/final_models/operational_core/TG_dataset_operational_core_labeled_v1.parquet",
            697_920,
        ),
        "broad_monitoring_scaled": (
            DATALAKE_ROOT
            / "04_gold/final_models/broad_monitoring/TG_dataset_broad_monitoring_scaled_zscore_v1.parquet",
            697_920,
        ),
        "broad_monitoring_pca95": (
            DATALAKE_ROOT
            / "04_gold/final_models/broad_monitoring/TG_dataset_broad_monitoring_pca95_v1.parquet",
            697_920,
        ),
        "digital_twin": (
            DATALAKE_ROOT / "04_gold/final_models/digital_twin/TG_dataset_digital_twin_v1.parquet",
            697_920,
        ),
    }

    for dataset_name, (path, expected_rows) in expected_outputs.items():
        assert path.exists(), dataset_name
        assert parquet_compressions(path) == {"SNAPPY"}, dataset_name
        df = pd.read_parquet(path)
        assert len(df) == expected_rows, dataset_name
        assert "timestamp_utc" in df.columns, dataset_name
        assert pd.to_datetime(df["timestamp_utc"], utc=True).is_monotonic_increasing, dataset_name


def test_operational_core_labeled_dataset_has_valid_rule_based_labels() -> None:
    path = (
        DATALAKE_ROOT
        / "04_gold/final_models/operational_core/TG_dataset_operational_core_labeled_v1.parquet"
    )
    df = pd.read_parquet(path)
    expected_states = {
        "stopped",
        "transient",
        "running_low_load",
        "running_medium_load",
        "running_high_load",
    }
    expected_load_levels = {"none", "low", "medium", "high"}

    assert len(df) == 697_920
    assert "operational_state_rule_based" in df.columns
    assert "load_level_rule_based" in df.columns
    assert df["operational_state_rule_based"].isna().sum() == 0
    assert set(df["operational_state_rule_based"].unique()) == expected_states
    assert set(df["load_level_rule_based"].unique()) == expected_load_levels
    assert (
        df["operational_state_rule_based"].isin(
            ["running_low_load", "running_medium_load", "running_high_load"]
        )
        & (df["gen_act_pwr"] <= 1.0)
    ).sum() == 0
    assert (df["operational_state_rule_based"].eq("stopped") & (df["gen_act_pwr"] > 1.0)).sum() == 0


def test_serialized_transformers_exist_and_are_loadable() -> None:
    artifacts = {
        "operational_core_standard_scaler.pkl": "mean_",
        "broad_monitoring_standard_scaler.pkl": "mean_",
        "broad_monitoring_pca95.pkl": "components_",
    }
    artifacts_dir = PROJECT_ROOT / "analysis/final_models/model_artifacts"

    for file_name, expected_attribute in artifacts.items():
        path = artifacts_dir / file_name
        assert path.exists()
        with path.open("rb") as handle:
            artifact = pickle.load(handle)
        assert hasattr(artifact, expected_attribute)


def test_phase1_closeout_artifacts_exist() -> None:
    expected_files = [
        PROJECT_ROOT / "reports/phase1_manifest.csv",
        PROJECT_ROOT / "reports/phase1_official_executions.csv",
        PROJECT_ROOT / "reports/gold_monthly_quality_summary.csv",
        PROJECT_ROOT / "reports/phase1_closeout_summary.txt",
    ]
    for path in expected_files:
        assert path.exists()
        assert path.stat().st_size > 0

    manifest = pd.read_csv(PROJECT_ROOT / "reports/phase1_manifest.csv")
    assert "gold_clean_current" in set(manifest["artifact_name"])
    assert "operational_core_labeled" in set(manifest["artifact_name"])
    gold_manifest = manifest[manifest["artifact_name"].eq("gold_clean_current")].iloc[0]
    assert bool(gold_manifest["official_closed_period_ok"])

    schema_contracts = list((PROJECT_ROOT / "reports/schema_contracts").glob("schema_contract_*.csv"))
    assert len(schema_contracts) >= 8
