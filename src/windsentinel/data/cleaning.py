"""Data cleaning, 10-minute grid alignment, and status-based healthy labeling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from windsentinel.config import TARGET_COL, TEST_START, TRAIN_END, VAL_END, VAL_START

CORE_PREDICTOR_COLS = [
    "wind_speed",
    "power_kw",
    "rotor_rpm",
    "generator_rpm",
    "nacelle_ambient_temp",
    "nacelle_temp",
]


def align_to_10min_grid(scada: pd.DataFrame) -> pd.DataFrame:
    """Align each turbine's SCADA records onto a uniform 10-minute UTC grid."""
    aligned_parts: list[pd.DataFrame] = []
    for turbine_id, grp in scada.groupby("turbine_id", sort=True):
        grp = grp.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        full_idx = pd.date_range(
            start=grp["timestamp"].min(),
            end=grp["timestamp"].max(),
            freq="10min",
            tz="UTC",
        )
        reindexed = grp.set_index("timestamp").reindex(full_idx)
        reindexed.index.name = "timestamp"
        reindexed["turbine_id"] = turbine_id
        aligned_parts.append(reindexed.reset_index())

    out = pd.concat(aligned_parts, ignore_index=True)
    return out.sort_values(["turbine_id", "timestamp"]).reset_index(drop=True)


def _mark_intervals_on_grid(
    grid_ns: np.ndarray,
    starts_ns: np.ndarray,
    ends_ns: np.ndarray,
) -> np.ndarray:
    """Return boolean mask where each 10-min grid point overlaps any [start, end] interval."""
    mask = np.zeros(len(grid_ns), dtype=bool)
    if len(starts_ns) == 0:
        return mask

    # Sweep-line / searchsorted over grid points per interval (status logs have ~10k rows max)
    valid = ~np.isnan(starts_ns) & ~np.isnan(ends_ns) & (ends_ns >= starts_ns)
    s_arr = starts_ns[valid]
    e_arr = ends_ns[valid]
    left_idx = np.searchsorted(grid_ns, s_arr, side="left")
    right_idx = np.searchsorted(grid_ns, e_arr, side="right")
    for li, ri in zip(left_idx, right_idx, strict=True):
        if ri > li:
            mask[li:ri] = True
    return mask


def label_turbine_states(
    scada_grid: pd.DataFrame,
    status_logs: pd.DataFrame,
    fault_buffer_before_h: float = 2.0,
    fault_buffer_after_h: float = 1.0,
) -> pd.DataFrame:
    """Attach status flags, sensor sanity flags, healthy labels, and time splits."""
    df = scada_grid.copy()

    # Physical sanity bounds for target temperature (catches open-circuit 324.1°C sensor rails)
    target = df[TARGET_COL]
    df["is_sensor_fault"] = target.isna() | (target < -10.0) | (target > 110.0)

    # Operating regime: active grid-connected power generation above cut-in
    avail_ok = df["data_availability"].isna() | (df["data_availability"] >= 1.0)
    df["is_operating"] = (
        avail_ok
        & (df["power_kw"] > 10.0)
        & (df["wind_speed"] >= 3.0)
        & (df["rotor_rpm"] > 1.0)
    )

    # Vectorized overlap with Status/Event logs per turbine
    has_stop = np.zeros(len(df), dtype=bool)
    has_forced_outage = np.zeros(len(df), dtype=bool)
    has_warning = np.zeros(len(df), dtype=bool)
    has_comm_loss = np.zeros(len(df), dtype=bool)
    in_fault_buffer = np.zeros(len(df), dtype=bool)

    before_ns = int(fault_buffer_before_h * 3600 * 1e9)
    after_ns = int(fault_buffer_after_h * 3600 * 1e9)

    for turbine_id, idx in df.groupby("turbine_id").groups.items():
        pos = np.asarray(list(idx), dtype=int)
        grid_ns = df.loc[pos, "timestamp"].dt.as_unit("ns").astype("int64").to_numpy()
        st = status_logs[status_logs["turbine_id"] == turbine_id].copy()
        if st.empty:
            continue

        # Fallback end time for open-ended informational/status rows: +10 min
        ts_start = st["ts_start"].dt.as_unit("ns")
        ts_end = st["ts_end"].fillna(ts_start + pd.Timedelta(minutes=10)).dt.as_unit("ns")
        valid_ts = (ts_start.notna() & ts_end.notna()).to_numpy()
        s_ns = np.where(valid_ts, ts_start.astype("int64"), np.nan)
        e_ns = np.where(valid_ts, ts_end.astype("int64"), np.nan)

        stop_sel = (st["Status"] == "Stop").to_numpy()
        fo_sel = (st["IEC category"] == "Forced outage").to_numpy()
        warn_sel = (st["Status"] == "Warning").to_numpy()
        comm_sel = (st["Status"] == "Communication").to_numpy()

        has_stop[pos] = _mark_intervals_on_grid(grid_ns, s_ns[stop_sel], e_ns[stop_sel])
        has_forced_outage[pos] = _mark_intervals_on_grid(grid_ns, s_ns[fo_sel], e_ns[fo_sel])
        has_warning[pos] = _mark_intervals_on_grid(grid_ns, s_ns[warn_sel], e_ns[warn_sel])
        has_comm_loss[pos] = _mark_intervals_on_grid(grid_ns, s_ns[comm_sel], e_ns[comm_sel])

        fault_sel = stop_sel | fo_sel
        in_fault_buffer[pos] = _mark_intervals_on_grid(
            grid_ns, s_ns[fault_sel] - before_ns, e_ns[fault_sel] + after_ns
        )

    df["has_stop"] = has_stop
    df["has_forced_outage"] = has_forced_outage
    df["has_warning"] = has_warning
    df["has_comm_loss"] = has_comm_loss
    df["in_fault_buffer"] = in_fault_buffer

    predictors_present = df[CORE_PREDICTOR_COLS].notna().all(axis=1)
    df["is_healthy"] = (
        df["is_operating"]
        & ~df["is_sensor_fault"]
        & ~df["has_stop"]
        & ~df["has_forced_outage"]
        & ~df["has_warning"]
        & ~df["has_comm_loss"]
        & ~df["in_fault_buffer"]
        & predictors_present
    )

    # Strictly chronological split
    train_end_ts = pd.Timestamp(TRAIN_END, tz="UTC")
    val_start_ts = pd.Timestamp(VAL_START, tz="UTC")
    val_end_ts = pd.Timestamp(VAL_END, tz="UTC")
    test_start_ts = pd.Timestamp(TEST_START, tz="UTC")

    df["split"] = "other"
    df.loc[df["timestamp"] <= train_end_ts, "split"] = "train"
    df.loc[(df["timestamp"] >= val_start_ts) & (df["timestamp"] <= val_end_ts), "split"] = "val"
    df.loc[df["timestamp"] >= test_start_ts, "split"] = "test"

    return df
