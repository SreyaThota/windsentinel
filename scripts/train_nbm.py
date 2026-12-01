"""Phase 2 pipeline: clean SCADA data, label healthy periods, train NBM, save validation plots."""

from __future__ import annotations

import json

from windsentinel.config import ARTIFACTS_DIR, PLOTS_DIR, PROCESSED_DATA_DIR, TARGET_COL
from windsentinel.data.cleaning import align_to_10min_grid, label_turbine_states
from windsentinel.data.loader import load_scada_data, load_status_logs
from windsentinel.features.build import build_features
from windsentinel.model.nbm import (
    predict_expected_temperature,
    save_nbm_artifacts,
    save_validation_plots,
    train_nbm_model,
)


def main() -> None:
    print("[1/5] Loading Kelmarsh SCADA & status logs (2021-2022)...")
    scada_raw = load_scada_data()
    status_logs = load_status_logs()
    print(f"  Loaded SCADA rows: {len(scada_raw):,}, Status rows: {len(status_logs):,}")

    print("[2/5] Aligning to 10-minute UTC grid & labeling healthy periods...")
    scada_grid = align_to_10min_grid(scada_raw)
    scada_labeled = label_turbine_states(scada_grid, status_logs)
    for split_name in ["train", "val", "test"]:
        sub = scada_labeled[scada_labeled["split"] == split_name]
        print(
            f"  Split '{split_name}': total={len(sub):,}, "
            f"operating={int(sub['is_operating'].sum()):,}, "
            f"healthy={int(sub['is_healthy'].sum()):,}, "
            f"sensor_fault={int(sub['is_sensor_fault'].sum()):,}"
        )

    print("[3/5] Engineering input-only thermal features...")
    df_feat = build_features(scada_labeled)

    print("[4/5] Training LightGBM Normal Behaviour Model on healthy 2021 rows...")
    model, metrics = train_nbm_model(df_feat)
    df_feat["predicted_temp"] = predict_expected_temperature(model, df_feat)
    df_feat["residual_c"] = df_feat[TARGET_COL] - df_feat["predicted_temp"]

    print("\n  NBM Metrics (healthy rows):")
    print(json.dumps({k: vars(v) for k, v in metrics.items()}, indent=2))

    print("[5/5] Saving processed parquet, model, metrics, and validation plots...")
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df_feat.to_parquet(PROCESSED_DATA_DIR / "scada_features.parquet", index=False)
    status_logs.to_parquet(PROCESSED_DATA_DIR / "status_logs.parquet", index=False)
    save_nbm_artifacts(model, metrics, ARTIFACTS_DIR)
    plot_paths = save_validation_plots(df_feat, PLOTS_DIR)
    print(f"  Saved {len(plot_paths)} plots: {[p.name for p in plot_paths]}")


if __name__ == "__main__":
    main()
