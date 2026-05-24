"""Build a static digital twin reference dataset from the configured source file."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from server.services.config_service import SERVER_DIR, ensure_parent_dir, load_json, resolve_server_path


CONFIG_PATH = SERVER_DIR / "config" / "digital_twin_config.json"
MAPPING_PATH = SERVER_DIR / "config" / "digital_twin_mapping.json"


def main() -> None:
    """Build the digital twin reference parquet and JSON summary."""
    config = load_json(CONFIG_PATH)
    mapping = load_json(MAPPING_PATH)
    summary, reference_df = build_reference(config, mapping)

    output_reference_path = resolve_server_path(config["output_reference_path"])
    output_summary_path = resolve_server_path(config["output_summary_path"])
    ensure_parent_dir(output_reference_path)
    ensure_parent_dir(output_summary_path)

    reference_df.to_parquet(output_reference_path, index=False)
    output_summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Digital twin reference generated.")
    print(f"Input dataset: {summary['input_dataset']}")
    print(f"Output reference: {summary['output_reference']}")
    print(f"Rows in source: {summary['input_rows']}")
    print(f"Rows after stable filter: {summary['rows_after_stable_filter']}")
    print(f"Reference rows: {summary['reference_rows']}")
    print(f"Available regimes: {', '.join(summary['available_regimes'])}")
    if summary["warnings"]:
        print("Warnings:")
        for warning in summary["warnings"]:
            print(f"- {warning}")


def build_reference(config: dict[str, Any], mapping: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    """Build the reference frame and its summary payload."""
    warnings: list[str] = []
    input_path = resolve_server_path(config["input_dataset_path"])
    if not input_path.exists():
        raise SystemExit(f"Digital twin input dataset not found: {input_path}")

    frame = read_dataset(input_path)
    state_column = config["operational_state_column"]
    if state_column not in frame.columns:
        raise SystemExit(f"Configured operational state column not found: {state_column}")

    stable_mapping = config["stable_state_mapping"]
    excluded_states = set(config.get("excluded_states", []))
    input_rows = len(frame)

    stable_source_states = set(stable_mapping)
    stable_frame = frame[frame[state_column].isin(stable_source_states)].copy()
    if excluded_states:
        stable_frame = stable_frame[~stable_frame[state_column].isin(excluded_states)].copy()
    if stable_frame.empty:
        raise SystemExit("No stable-state rows available after filtering the configured source dataset.")

    stable_frame["regime"] = stable_frame[state_column].map(stable_mapping)
    rows_after_stable_filter = len(stable_frame)

    anomaly_cfg = config.get("optional_anomaly_filter", {})
    rows_after_anomaly_filter = rows_after_stable_filter
    if anomaly_cfg.get("enabled"):
        status_column = anomaly_cfg.get("status_column")
        exclude_values = {str(value) for value in anomaly_cfg.get("exclude_values", [])}
        if status_column in stable_frame.columns:
            stable_frame = stable_frame[~stable_frame[status_column].astype(str).isin(exclude_values)].copy()
            rows_after_anomaly_filter = len(stable_frame)
        else:
            warnings.append(
                f"Anomaly filter enabled but column '{status_column}' was not found. Filter skipped."
            )

    numeric_columns = list(stable_frame.select_dtypes(include=["number"]).columns)
    excluded_columns = set(config.get("exclude_columns", []))
    candidate_columns = [
        column
        for column in numeric_columns
        if column not in excluded_columns and column != state_column
    ]
    if not candidate_columns:
        raise SystemExit("No numeric columns available to build the digital twin reference.")

    mapping_tags = mapping.get("tags", {})
    zone_labels = mapping.get("zone_labels", {})
    unknown_policy = str(config.get("unknown_tag_policy", "others"))
    min_samples = int(config.get("min_samples_per_regime_tag", 5))

    records: list[dict[str, Any]] = []
    omitted_tags: set[str] = set()
    others_tags: set[str] = set()

    for source_state, regime in stable_mapping.items():
        state_frame = stable_frame[stable_frame[state_column] == source_state]
        if state_frame.empty:
            continue
        for tag in candidate_columns:
            tag_series = pd.to_numeric(state_frame[tag], errors="coerce").dropna()
            if len(tag_series) < min_samples:
                continue

            mapping_entry = mapping_tags.get(tag)
            if mapping_entry is None:
                if unknown_policy == "omit":
                    omitted_tags.add(tag)
                    continue
                others_tags.add(tag)
                mapping_entry = {
                    "zone": "others",
                    "zone_label": zone_labels.get("others", "Otros"),
                    "family": "other",
                    "label": tag,
                    "unit": "",
                    "display_order": 9999,
                }

            stats = {
                "mean": float(tag_series.mean()),
                "median": float(tag_series.median()),
                "std": float(tag_series.std(ddof=0)),
                "min": float(tag_series.min()),
                "max": float(tag_series.max()),
                "p05": float(tag_series.quantile(0.05)),
                "p25": float(tag_series.quantile(0.25)),
                "p75": float(tag_series.quantile(0.75)),
                "p95": float(tag_series.quantile(0.95)),
            }
            records.append(
                {
                    "regime": regime,
                    "source_operational_state": source_state,
                    "zone": mapping_entry["zone"],
                    "zone_label": mapping_entry.get("zone_label") or zone_labels.get(mapping_entry["zone"], mapping_entry["zone"]),
                    "family": mapping_entry.get("family", ""),
                    "tag": tag,
                    "label": mapping_entry.get("label", tag),
                    "unit": mapping_entry.get("unit", ""),
                    "display_order": int(mapping_entry.get("display_order", 9999)),
                    "expected_value": stats["median"],
                    "normal_min": stats["p05"],
                    "normal_max": stats["p95"],
                    "mean": stats["mean"],
                    "median": stats["median"],
                    "std": stats["std"],
                    "min": stats["min"],
                    "max": stats["max"],
                    "p05": stats["p05"],
                    "p25": stats["p25"],
                    "p75": stats["p75"],
                    "p95": stats["p95"],
                    "n_samples": int(len(tag_series)),
                }
            )

    if not records:
        raise SystemExit("No digital twin reference rows were generated. Review filters and minimum samples.")

    reference_df = pd.DataFrame(records).sort_values(
        by=["regime", "zone", "display_order", "label", "tag"],
        kind="stable",
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_dataset": str(input_path.relative_to(SERVER_DIR)),
        "output_reference": config["output_reference_path"],
        "output_summary": config["output_summary_path"],
        "input_rows": int(input_rows),
        "rows_after_stable_filter": int(rows_after_stable_filter),
        "rows_after_optional_filter": int(rows_after_anomaly_filter),
        "reference_rows": int(len(reference_df)),
        "available_regimes": list(dict.fromkeys(reference_df["regime"].tolist())),
        "source_states_present": sorted(reference_df["source_operational_state"].unique().tolist()),
        "processed_tags": int(reference_df["tag"].nunique()),
        "omitted_tags_count": len(omitted_tags),
        "omitted_tags": sorted(omitted_tags),
        "others_tags_count": len(others_tags),
        "others_tags": sorted(others_tags),
        "warnings": warnings,
        "errors": [],
    }
    return summary, reference_df.reset_index(drop=True)


def read_dataset(path: Path) -> pd.DataFrame:
    """Read a parquet or CSV dataset using the file extension."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise SystemExit(f"Unsupported digital twin dataset format: {path.suffix}")


if __name__ == "__main__":
    main()
