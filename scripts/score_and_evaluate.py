"""Phase 3 pipeline: score residuals & power curves, extract alerts, evaluate honestly, and export artifacts."""

from __future__ import annotations

import json

import pandas as pd

from windsentinel.anomaly.evaluate import (
    cluster_outage_events,
    evaluate_alerts,
    summary_to_dict,
)
from windsentinel.anomaly.power_curve import fit_power_curves, score_power_curve
from windsentinel.anomaly.scoring import (
    calibrate_threshold,
    compute_ewma_residuals,
    extract_alert_episodes,
    score_thermal_anomalies,
)
from windsentinel.config import ARTIFACTS_DIR, PERSISTENCE_STEPS, PROCESSED_DATA_DIR


def main() -> None:
    print("[1/5] Loading processed SCADA features & status logs...")
    df = pd.read_parquet(PROCESSED_DATA_DIR / "scada_features.parquet")
    status_logs = pd.read_parquet(PROCESSED_DATA_DIR / "status_logs.parquet")

    print("[2/5] Computing EWMA residuals & calibrating threshold on healthy validation data...")
    df["ewma_residual"] = compute_ewma_residuals(df)
    thr_p99 = calibrate_threshold(df, percentile=99.0)
    thr_p995 = calibrate_threshold(df, percentile=99.5)
    print(f"  Val healthy EWMA residual p99 = {thr_p99:.2f} °C, p99.5 = {thr_p995:.2f} °C")

    # Use 99.5th percentile to keep false alert rate low while preserving lead time
    threshold_c = thr_p995
    df = score_thermal_anomalies(df, threshold_c=threshold_c, persistence_steps=PERSISTENCE_STEPS)

    print("[3/5] Fitting empirical per-turbine power curves (2021 healthy) & scoring...")
    train_healthy = df[(df["split"] == "train") & df["is_healthy"]]
    power_curves = fit_power_curves(train_healthy)
    df = score_power_curve(df, power_curves)

    print("[4/5] Extracting alert episodes & running honest event evaluation on 2022...")
    alerts_df = extract_alert_episodes(
        df,
        threshold_c=threshold_c,
        merge_gap_steps=12,
        include_power_only=True,
    )
    thermal_alerts_df = extract_alert_episodes(
        df,
        threshold_c=threshold_c,
        merge_gap_steps=12,
        include_power_only=False,
    )

    forced_outages = cluster_outage_events(
        status_logs, iec_filter="Forced outage", min_total_hours=0.5, merge_gap_hours=2.0
    )
    any_stops = cluster_outage_events(
        status_logs, iec_filter=None, status_filter=["Stop"], min_total_hours=0.25, merge_gap_hours=2.0
    )

    # Evaluate thermal-only alerts and combined alerts on out-of-sample 2022 test (May-Dec) and full 2022
    eval_results = {}
    for label, al_df in [("thermal_nbm", thermal_alerts_df), ("combined_thermal_and_power", alerts_df)]:
        s_test, ev_test = evaluate_alerts(
            al_df, forced_outages, any_stops,
            eval_start="2022-05-01 00:00:00",
            eval_end="2022-12-31 23:50:00",
            eval_label="Test (2022 May-Dec)",
        )
        s_2022, ev_2022 = evaluate_alerts(
            al_df, forced_outages, any_stops,
            eval_start="2022-01-01 00:00:00",
            eval_end="2022-12-31 23:50:00",
            eval_label="Full 2022 (Val+Test)",
        )
        eval_results[label] = {
            "test": summary_to_dict(s_test),
            "full_2022": summary_to_dict(s_2022),
        }
        if label == "combined_thermal_and_power":
            event_eval_2022 = ev_2022

    print("\n=== HONEST EVALUATION SUMMARY ===")
    print(json.dumps(eval_results, indent=2))

    print("[5/5] Saving precomputed parquet artifacts for Streamlit app...")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    # Save compact 2022+late-2021 timeseries for fast Streamlit loading (<15 MB)
    app_cols = [
        "timestamp",
        "turbine_id",
        "split",
        "wind_speed",
        "power_kw",
        "expected_power_kw",
        "p10_power_kw",
        "power_deficit_kw",
        "power_deviation_pct",
        "rotor_rpm",
        "generator_rpm",
        "nacelle_ambient_temp",
        "nacelle_temp",
        "blade_pitch_a",
        "gen_bearing_front_temp",
        "predicted_temp",
        "residual_c",
        "ewma_residual",
        "is_operating",
        "is_healthy",
        "is_sensor_fault",
        "has_stop",
        "has_forced_outage",
        "thermal_alert_active",
        "power_alert_active",
    ]
    # Keep 2022 full year for live app + replay, using float32 + zstd for fast free-tier hosting
    df_2022 = df[df["timestamp"] >= "2022-01-01"][app_cols].copy()
    float_cols = df_2022.select_dtypes(include=["float64"]).columns
    df_2022[float_cols] = df_2022[float_cols].astype("float32")
    df_2022.to_parquet(
        ARTIFACTS_DIR / "timeseries_2022.parquet", index=False, compression="zstd"
    )
    # Also save full scored parquet in data/processed for P4 SHAP computation
    df.to_parquet(PROCESSED_DATA_DIR / "scada_scored.parquet", index=False)

    alerts_2022 = alerts_df[alerts_df["start_time"] >= "2022-01-01"].reset_index(drop=True)
    alerts_2022.to_parquet(ARTIFACTS_DIR / "alerts.parquet", index=False)
    power_curves.to_parquet(ARTIFACTS_DIR / "power_curves.parquet", index=False)
    event_eval_2022.to_parquet(ARTIFACTS_DIR / "outage_events_2022.parquet", index=False)

    eval_payload = {
        "threshold_c": round(threshold_c, 3),
        "threshold_percentile": 99.5,
        "ewma_span_steps": 6,
        "persistence_steps": PERSISTENCE_STEPS,
        "results": eval_results,
    }
    (ARTIFACTS_DIR / "evaluation_metrics.json").write_text(
        json.dumps(eval_payload, indent=2), encoding="utf-8"
    )
    print(f"  Saved {len(alerts_2022)} 2022 alerts, {len(event_eval_2022)} outage episodes, and timeseries_2022.parquet.")


if __name__ == "__main__":
    main()
