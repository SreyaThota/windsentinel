"""Unit tests for input-only NBM feature engineering."""

from __future__ import annotations

import pandas as pd

from windsentinel.config import TARGET_COL
from windsentinel.features.build import FEATURE_COLUMNS, build_features


def _sample_scada_df() -> pd.DataFrame:
    ts = pd.date_range("2022-01-01", periods=10, freq="10min", tz="UTC")
    rows = []
    for tid, base_p in [("KWF1", 500.0), ("KWF2", 1200.0)]:
        for i, t in enumerate(ts):
            rows.append(
                {
                    "timestamp": t,
                    "turbine_id": tid,
                    "wind_speed": 7.0 + 0.1 * i,
                    "wind_speed_std": 0.5,
                    "power_kw": base_p + 10.0 * i,
                    "rotor_rpm": 12.0,
                    "generator_rpm": 1100.0,
                    "nacelle_ambient_temp": 10.0,
                    "nacelle_temp": 20.0 + 0.2 * i,
                    "blade_pitch_a": 0.0,
                    TARGET_COL: 40.0 + 5.0 * i,
                }
            )
    return pd.DataFrame(rows)


def test_build_features_contains_all_expected_columns_and_no_target_leakage() -> None:
    df = _sample_scada_df()
    out = build_features(df)

    for col in FEATURE_COLUMNS:
        assert col in out.columns
    assert TARGET_COL not in FEATURE_COLUMNS


def test_rolling_features_do_not_bleed_across_turbines() -> None:
    df = _sample_scada_df()
    out = build_features(df)

    kwf1_first = out[out["turbine_id"] == "KWF1"].iloc[0]
    kwf2_first = out[out["turbine_id"] == "KWF2"].iloc[0]

    assert kwf1_first["turbine_idx"] == 0
    assert kwf2_first["turbine_idx"] == 1
    assert kwf1_first["power_kw_roll_mean_1h"] == 500.0
    assert kwf2_first["power_kw_roll_mean_1h"] == 1200.0

    kwf1_last = out[out["turbine_id"] == "KWF1"].iloc[-1]
    # Last 6 points of KWF1 have powers 540..590 -> mean = 565.0
    assert kwf1_last["power_kw_roll_mean_1h"] == 565.0
