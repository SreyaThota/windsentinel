"""Load Kelmarsh Greenbyte SCADA, status logs, and static metadata."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from windsentinel.config import RAW_DATA_DIR, SCADA_COLUMN_MAP, YEARS

TURBINE_NUM_RE = re.compile(r"Kelmarsh_(\d+)_")


def _find_header_skiprows(csv_path: Path, max_scan: int = 30) -> int:
    """Count leading '#' metadata lines before the actual CSV header."""
    skip = 0
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        for _ in range(max_scan):
            line = f.readline()
            if not line:
                break
            stripped = line.lstrip()
            if stripped.startswith("#"):
                # Greenbyte SCADA data places '# Date and time,...' on the header line itself.
                if "," in stripped and "Date and time" in stripped:
                    break
                skip += 1
            else:
                break
    return skip


def _extract_turbine_id(path: Path) -> str:
    match = TURBINE_NUM_RE.search(path.name)
    if not match:
        raise ValueError(f"Could not parse turbine number from filename: {path.name}")
    return f"KWF{match.group(1)}"


def load_static_metadata(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load Kelmarsh_WT_static.csv."""
    path = raw_dir / "Kelmarsh_WT_static.csv"
    df = pd.read_csv(path)
    df.columns = [c.lstrip("\ufeff").strip() for c in df.columns]
    return df


def load_scada_data(
    raw_dir: Path = RAW_DATA_DIR,
    years: list[str] | tuple[str, ...] = YEARS,
) -> pd.DataFrame:
    """Load and standardize 10-minute SCADA data across selected years and turbines."""
    use_cols_raw = list(SCADA_COLUMN_MAP.keys())
    frames: list[pd.DataFrame] = []

    for year in years:
        year_dir = raw_dir / f"scada_{year}"
        csv_files = sorted(year_dir.glob("Turbine_Data_*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No Turbine_Data_*.csv files found in {year_dir}")

        for csv_path in csv_files:
            skip = _find_header_skiprows(csv_path)
            # First column in file header is '# Date and time'
            file_cols = pd.read_csv(csv_path, skiprows=skip, nrows=0).columns.tolist()
            first_col_raw = file_cols[0]
            wanted = [
                first_col_raw if c == "Date and time" else c
                for c in use_cols_raw
                if (first_col_raw if c == "Date and time" else c) in file_cols
            ]
            df = pd.read_csv(csv_path, skiprows=skip, usecols=wanted, low_memory=False)
            df = df.rename(columns={first_col_raw: "Date and time"})
            df = df.rename(columns=SCADA_COLUMN_MAP)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df["turbine_id"] = _extract_turbine_id(csv_path)
            frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["turbine_id", "timestamp"]).reset_index(drop=True)
    return combined


def parse_duration_hours(duration_str: object) -> float:
    """Parse HH:MM:SS duration string (hours may exceed 24) into float hours."""
    if not isinstance(duration_str, str) or ":" not in duration_str:
        return 0.0
    parts = duration_str.strip().split(":")
    if len(parts) != 3:
        return 0.0
    try:
        hours, mins, secs = int(parts[0]), int(parts[1]), int(parts[2])
        return hours + mins / 60.0 + secs / 3600.0
    except ValueError:
        return 0.0


def load_status_logs(
    raw_dir: Path = RAW_DATA_DIR,
    years: list[str] | tuple[str, ...] = YEARS,
) -> pd.DataFrame:
    """Load and standardize Greenbyte Status/Event logs across selected years and turbines."""
    frames: list[pd.DataFrame] = []
    for year in years:
        year_dir = raw_dir / f"scada_{year}"
        csv_files = sorted(year_dir.glob("Status_*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No Status_*.csv files found in {year_dir}")

        for csv_path in csv_files:
            skip = _find_header_skiprows(csv_path)
            df = pd.read_csv(csv_path, skiprows=skip, low_memory=False)
            df["turbine_id"] = _extract_turbine_id(csv_path)
            df["ts_start"] = pd.to_datetime(df["Timestamp start"], utc=True, errors="coerce")
            # Ongoing / open-ended events use '-' in Timestamp end
            df["ts_end"] = pd.to_datetime(
                df["Timestamp end"].replace("-", pd.NA), utc=True, errors="coerce"
            )
            df["duration_hours"] = df["Duration"].map(parse_duration_hours)
            frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["turbine_id", "ts_start"]).reset_index(drop=True)
    return combined
