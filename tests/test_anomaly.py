"""Unit tests for residual smoothing, thresholding, persistence, and power-curve checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from windsentinel.anomaly.power_curve import fit_power_curves, score_power_curve
from windsentinel.anomaly.scoring import (
    apply_persistence,
    calibrate_threshold,
    compute_ewma_residuals,
    score_thermal_anomalies,
)


def test_apply_persistence_requires_exact_consecutive_runs() -> None:
    # Runs of length 2, 3, and 4 -> with min_consecutive=3, first run must be cleared
    trigger = np.array([True, True, False, True, True, True, False, True, True, True, True])
    expected = np.array([False, False, False, True, True, True, False, True, True, True, True])
    actual = apply_persistence(trigger, min_consecutive=3)
    assert np.array_equal(actual, expected)


def test_calibrate_threshold_uses_only_val_healthy_rows() -> None:
    df = pd.DataFrame(
        {
            "split": ["train", "val", "val", "val", "val", "test"],
            "is_healthy": [True, True, True, False, True, True],
            "ewma_residual": [50.0, 1.0, 2.0, 99.0, 3.0, 80.0],
        }
    )
    # Val healthy values are [1.0, 2.0, 3.0]; 50th percentile == 2.0
    thr = calibrate_threshold(df, percentile=50.0)
    assert thr == pytest.approx(2.0)


def test_compute_ewma_residuals_masks_stopped_and_faulted_rows() -> None:
    ts = pd.date_range("2022-01-01", periods=6, freq="10min", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "turbine_id": ["KWF1"] * 6,
            "residual_c": [1.0, 1.5, 2.0, 50.0, 1.0, 1.0],
            "is_operating": [True, True, True, False, True, True],
            "is_sensor_fault": [False, False, False, False, False, False],
        }
    )
    ewma = compute_ewma_residuals(df, span=4)
    assert pd.isna(ewma.iloc[3])
    assert ewma.iloc[2] == pytest.approx(1.66, abs=0.25)


def test_score_thermal_anomalies_respects_turbine_boundaries() -> None:
    ts = pd.date_range("2022-01-01", periods=4, freq="10min", tz="UTC")
    # 2 steps on KWF1 + 2 steps on KWF2 must NOT combine into a 4-step run
    df = pd.DataFrame(
        {
            "timestamp": list(ts[:2]) + list(ts[:2]),
            "turbine_id": ["KWF1", "KWF1", "KWF2", "KWF2"],
            "ewma_residual": [5.0, 5.0, 5.0, 5.0],
        }
    )
    scored = score_thermal_anomalies(df, threshold_c=3.0, persistence_steps=3)
    assert not scored["thermal_alert_active"].any()


def test_power_curve_flags_sustained_underperformance_without_curtailment() -> None:
    ts = pd.date_range("2021-06-01", periods=40, freq="10min", tz="UTC")
    train = pd.DataFrame(
        {
            "timestamp": ts,
            "turbine_id": ["KWF1"] * 40,
            "wind_speed": [8.2] * 40,
            "power_kw": np.linspace(950.0, 1050.0, 40),
        }
    )
    curves = fit_power_curves(train, min_samples=20)
    assert len(curves) == 1
    assert curves["expected_power_kw"].iloc[0] == pytest.approx(1000.0, abs=5.0)

    test_ts = pd.date_range("2022-06-01", periods=8, freq="10min", tz="UTC")
    test_df = pd.DataFrame(
        {
            "timestamp": test_ts,
            "turbine_id": ["KWF1"] * 8,
            "wind_speed": [8.2] * 8,
            "power_kw": [600.0] * 8,
            "blade_pitch_a": [0.0] * 8,
            "is_operating": [True] * 8,
        }
    )
    scored = score_power_curve(test_df, curves, min_deficit_kw=150.0, persistence_steps=6)
    assert scored["power_alert_active"].all()

    # High blade pitch (> 5 deg) indicates curtailment, so should NOT trigger power alert
    curtailed_df = test_df.copy()
    curtailed_df["blade_pitch_a"] = 14.0
    scored_curt = score_power_curve(curtailed_df, curves, min_deficit_kw=150.0, persistence_steps=6)
    assert not scored_curt["power_alert_active"].any()
