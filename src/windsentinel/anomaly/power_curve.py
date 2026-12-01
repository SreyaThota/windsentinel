"""Per-turbine empirical power-curve modeling and under-performance detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from windsentinel.anomaly.scoring import apply_persistence
from windsentinel.config import (
    POWER_CURVE_BIN_WIDTH,
    POWER_CURVE_MAX_WIND,
    POWER_CURVE_MIN_SAMPLES,
    POWER_CURVE_MIN_WIND,
    POWER_CURVE_PERSISTENCE,
)


def _wind_bin(wind_speed: pd.Series, bin_width: float) -> pd.Series:
    return (np.floor(wind_speed / bin_width) * bin_width).round(3)


def fit_power_curves(
    df_healthy_train: pd.DataFrame,
    bin_width: float = POWER_CURVE_BIN_WIDTH,
    min_wind: float = POWER_CURVE_MIN_WIND,
    max_wind: float = POWER_CURVE_MAX_WIND,
    min_samples: int = POWER_CURVE_MIN_SAMPLES,
) -> pd.DataFrame:
    """Fit per-turbine normal power curve bins strictly from healthy training data."""
    sub = df_healthy_train[
        (df_healthy_train["wind_speed"] >= min_wind)
        & (df_healthy_train["wind_speed"] <= max_wind)
        & df_healthy_train["power_kw"].notna()
    ].copy()
    sub["wind_bin"] = _wind_bin(sub["wind_speed"], bin_width)

    curves = (
        sub.groupby(["turbine_id", "wind_bin"], as_index=False)
        .agg(
            expected_power_kw=("power_kw", "median"),
            mean_power_kw=("power_kw", "mean"),
            p10_power_kw=("power_kw", lambda s: float(np.percentile(s, 10))),
            std_power_kw=("power_kw", "std"),
            n_samples=("power_kw", "count"),
        )
    )
    curves = curves[curves["n_samples"] >= min_samples].reset_index(drop=True)
    return curves


def score_power_curve(
    df: pd.DataFrame,
    curves: pd.DataFrame,
    bin_width: float = POWER_CURVE_BIN_WIDTH,
    min_deficit_kw: float = 150.0,
    persistence_steps: int = POWER_CURVE_PERSISTENCE,
) -> pd.DataFrame:
    """Compare operating power output against each turbine's healthy empirical curve."""
    out = df.copy()
    out["wind_bin"] = _wind_bin(out["wind_speed"], bin_width)
    out = out.merge(
        curves[["turbine_id", "wind_bin", "expected_power_kw", "p10_power_kw"]],
        on=["turbine_id", "wind_bin"],
        how="left",
    )

    out["power_deficit_kw"] = out["expected_power_kw"] - out["power_kw"]
    valid_exp = out["expected_power_kw"].notna() & (out["expected_power_kw"] > 100.0)
    out["power_deviation_pct"] = np.where(
        valid_exp,
        100.0 * (out["power_kw"] - out["expected_power_kw"]) / out["expected_power_kw"],
        np.nan,
    )

    # Exclude high blade pitch (> 5 deg) to avoid flagging intentional grid curtailment
    not_curtailed = out["blade_pitch_a"].isna() | (out["blade_pitch_a"] <= 5.0)
    raw_underperf = (
        out["is_operating"]
        & valid_exp
        & not_curtailed
        & (out["power_kw"] < out["p10_power_kw"])
        & (out["power_deficit_kw"] >= min_deficit_kw)
    )
    out["power_underperf_raw"] = raw_underperf.fillna(False)

    sustained = np.zeros(len(out), dtype=bool)
    for _, idx in out.groupby("turbine_id", sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=int)
        sustained[pos] = apply_persistence(
            out.loc[pos, "power_underperf_raw"].to_numpy(), min_consecutive=persistence_steps
        )
    out["power_alert_active"] = sustained
    return out
