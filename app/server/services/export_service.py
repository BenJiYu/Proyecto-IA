"""Manual RAW export helper."""

from __future__ import annotations

from pathlib import Path


def export_raw_month_to_xlsx(raw_csv_path: Path, output_dir: Path, month: str) -> Path:
    """Export RAW CSV rows to an XLSX file for a month.

    This is intentionally manual and not scheduled. It requires pandas/openpyxl
    to be installed in the runtime environment.
    """
    import pandas as pd  # type: ignore

    if not raw_csv_path.exists():
        raise FileNotFoundError(raw_csv_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(raw_csv_path)
    if "timestamp_utc" in df.columns:
        df = df[df["timestamp_utc"].astype(str).str.startswith(month)]
    output_path = output_dir / f"server_raw_dataset_{month}.xlsx"
    df.to_excel(output_path, index=False)
    return output_path
