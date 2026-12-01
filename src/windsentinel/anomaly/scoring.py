"""Residual smoothing, validation-calibrated thresholding, persistence, and alert extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from windsentinel.config import EWMA_SPAN, PERSISTENCE_STEPS, RESIDUAL_PERCENTILE, TARGET_COL


def apply_persistence(trigger: np.ndarray | pd.Series, min_consecutive: int) -> np.ndarray:
    """Keep True only within contiguous True runs of length >= min_consecutive."""
    arr = np.asarray(trigger, dtype=bool)
    if min_consecutive <= 1:
        return arr.copy()
    n = len(arr)
    out = np.zeros(n, dtype=bool)
    run_start: int | None = None

    for i, val in enumerate(arr):
        if val and run_start is None:
            run_start = i
        elif not val and run_start is not None:
            if i - run_start >= min_consecutive:
                out[run_start:i] = True
            run_start = None
    if run_start is not None and n - run_start >= min_consecutive:
        out[run_start:n] = True
    return out


def compute_ewma_residuals(df: pd.DataFrame, span: int = EWMA_SPAN) -> pd.Series:
    """Compute per-turbine EWMA-smoothed operating residuals without smearing across stops."""
    op_resid = df["residual_c"].where(df["is_operating"] & ~df["is_sensor_fault"])
    ewma = op_resid.groupby(df["turbine_id"], sort=False).transform(
        lambda s: s.ewm(span=span, min_periods=max(2, span // 2), ignore_na=False).mean()
    )
    return ewma.where(df["is_operating"] & ~df["is_sensor_fault"])


def calibrate_threshold(
    df: pd.DataFrame,
    percentile: float = RESIDUAL_PERCENTILE,
) -> float:
    """Calibrate positive residual threshold strictly on healthy validation rows."""
    val_healthy = df[(df["split"] == "val") & df["is_healthy"]]["ewma_residual"].dropna()
    if val_healthy.empty:
        raise ValueError("No valid validation healthy residuals available for threshold calibration.")
    return float(np.percentile(val_healthy.to_numpy(), percentile))


def score_thermal_anomalies(
    df: pd.DataFrame,
    threshold_c: float,
    persistence_steps: int = PERSISTENCE_STEPS,
) -> pd.DataFrame:
    """Flag sustained thermal anomalies where EWMA residual exceeds threshold for N steps."""
    out = df.copy()
    out["thermal_trigger_raw"] = (out["ewma_residual"] > threshold_c).fillna(False)

    sustained = np.zeros(len(out), dtype=bool)
    for _, idx in out.groupby("turbine_id", sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=int)
        sustained[pos] = apply_persistence(
            out.loc[pos, "thermal_trigger_raw"].to_numpy(),
            min_consecutive=persistence_steps,
        )
    out["thermal_alert_active"] = sustained
    return out


def _classify_severity(peak_resid: float, threshold_c: float, has_power_drop: bool) -> str:
    if peak_resid >= max(threshold_c * 2.0, threshold_c + 4.0) or (
        peak_resid >= threshold_c * 1.4 and has_power_drop
    ):
        return "high"
    if peak_resid >= threshold_c * 1.3 or has_power_drop:
        return "medium"
    return "low"


def extract_alert_episodes(
    df: pd.DataFrame,
    threshold_c: float,
    merge_gap_steps: int = 12,
    include_power_only: bool = False,
) -> pd.DataFrame:
    """Group sustained alert steps into discrete alert episodes per turbine."""
    episodes: list[dict] = []
    alert_counter = 1

    for turbine_id, grp in df.groupby("turbine_id", sort=True):
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        active = grp["thermal_alert_active"].to_numpy()
        if include_power_only:
            active = active | grp["power_alert_active"].to_numpy()

        idx = np.flatnonzero(active)
        if len(idx) == 0:
            continue

        # Merge segments separated by <= merge_gap_steps (e.g. 12 steps = 2 hours)
        runs: list[tuple[int, int]] = []
        start_i = int(idx[0])
        prev_i = int(idx[0])
        for cur_i in idx[1:]:
            cur_i = int(cur_i)
            if cur_i - prev_i <= merge_gap_steps + 1:
                prev_i = cur_i
            else:
                runs.append((start_i, prev_i))
                start_i = cur_i
                prev_i = cur_i
        runs.append((start_i, prev_i))

        for s_i, e_i in runs:
            seg = grp.iloc[s_i : e_i + 1]
            has_thermal = bool(seg["thermal_alert_active"].any())
            has_power = bool(seg["power_alert_active"].any())
            if has_thermal and has_power:
                alert_type = "Combined (Thermal + Power)"
            elif has_thermal:
                alert_type = "Thermal (NBM)"
            else:
                alert_type = "Power Curve"

            valid_ewma = seg["ewma_residual"].dropna()
            peak_pos = valid_ewma.idxmax() if not valid_ewma.empty else seg.index[0]
            peak_row = seg.loc[peak_pos]

            peak_resid = float(peak_row["ewma_residual"]) if pd.notna(peak_row["ewma_residual"]) else 0.0
            mean_resid = float(valid_ewma.mean()) if not valid_ewma.empty else 0.0
            mean_p_def = float(seg["power_deficit_kw"].dropna().mean()) if seg["power_deficit_kw"].notna().any() else 0.0
            mean_p_pct = float(seg["power_deviation_pct"].dropna().mean()) if seg["power_deviation_pct"].notna().any() else 0.0
            duration_h = (seg["timestamp"].iloc[-1] - seg["timestamp"].iloc[0]).total_seconds() / 3600.0 + (10.0 / 60.0)

            episodes.append(
                {
                    "alert_id": f"ALT-{alert_counter:04d}",
                    "turbine_id": turbine_id,
                    "alert_type": alert_type,
                    "start_time": seg["timestamp"].iloc[0],
                    "end_time": seg["timestamp"].iloc[-1],
                    "peak_time": peak_row["timestamp"],
                    "duration_hours": round(duration_h, 2),
                    "n_active_steps": int(seg["thermal_alert_active"].sum()),
                    "peak_residual_c": round(peak_resid, 2),
                    "mean_residual_c": round(mean_resid, 2),
                    "threshold_c": round(threshold_c, 2),
                    "actual_temp_at_peak": round(float(peak_row[TARGET_COL]), 2),
                    "expected_temp_at_peak": round(float(peak_row["predicted_temp"]), 2),
                    "mean_power_deficit_kw": round(mean_p_def, 1),
                    "mean_power_dev_pct": round(mean_p_pct, 1),
                    "split": str(seg["split"].iloc[0]),
                    "severity": _classify_severity(peak_resid, threshold_c, has_power),
                }
            )
            alert_counter += 1

    if not episodes:
        return pd.DataFrame()
    return pd.DataFrame(episodes).sort_values("start_time", ascending=False).reset_index(drop=True)
