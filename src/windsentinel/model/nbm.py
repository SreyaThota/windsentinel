"""LightGBM Normal Behaviour Model (NBM) training, evaluation, and validation plots."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from windsentinel.config import TARGET_COL, TARGET_DISPLAY_NAME
from windsentinel.features.build import FEATURE_COLUMNS


@dataclass
class SplitMetrics:
    """Regression metrics on healthy data for a single chronological split."""

    n_rows: int
    mae: float
    rmse: float
    r2: float
    residual_mean: float
    residual_std: float
    residual_p95: float
    residual_p99: float


def train_nbm_model(df: pd.DataFrame) -> tuple[lgb.LGBMRegressor, dict[str, SplitMetrics]]:
    """Train LightGBM NBM strictly on healthy training data with val early stopping."""
    healthy = df[df["is_healthy"]].copy()
    train_df = healthy[healthy["split"] == "train"]
    val_df = healthy[healthy["split"] == "val"]
    test_df = healthy[healthy["split"] == "test"]

    if train_df.empty or val_df.empty:
        raise ValueError("Train or validation healthy split is empty; cannot train NBM.")

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COL]
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df[TARGET_COL]

    model = lgb.LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="mae",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    metrics: dict[str, SplitMetrics] = {}
    for split_name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        if part.empty:
            continue
        preds = model.predict(part[FEATURE_COLUMNS])
        y_true = part[TARGET_COL].to_numpy()
        resid = y_true - preds
        metrics[split_name] = SplitMetrics(
            n_rows=int(len(part)),
            mae=float(mean_absolute_error(y_true, preds)),
            rmse=float(root_mean_squared_error(y_true, preds)),
            r2=float(r2_score(y_true, preds)),
            residual_mean=float(np.mean(resid)),
            residual_std=float(np.std(resid)),
            residual_p95=float(np.percentile(resid, 95)),
            residual_p99=float(np.percentile(resid, 99)),
        )

    return model, metrics


def predict_expected_temperature(model: lgb.LGBMRegressor, df: pd.DataFrame) -> pd.Series:
    """Predict normal expected component temperature for rows with valid core predictors."""
    preds = np.full(len(df), np.nan, dtype=float)
    valid_mask = df[["wind_speed", "power_kw", "rotor_rpm", "nacelle_temp"]].notna().all(axis=1)
    if valid_mask.any():
        preds[valid_mask.to_numpy()] = model.predict(df.loc[valid_mask, FEATURE_COLUMNS])
    return pd.Series(preds, index=df.index, name="predicted_temp")


def save_validation_plots(
    df_scored: pd.DataFrame,
    plots_dir: Path,
) -> list[Path]:
    """Generate and save NBM validation diagnostic plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    val_healthy = df_scored[(df_scored["split"] == "val") & df_scored["is_healthy"]].dropna(
        subset=[TARGET_COL, "predicted_temp"]
    )
    test_healthy = df_scored[(df_scored["split"] == "test") & df_scored["is_healthy"]].dropna(
        subset=[TARGET_COL, "predicted_temp"]
    )

    # 1. Parity plot (val + test healthy)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    sample_val = val_healthy.sample(n=min(6000, len(val_healthy)), random_state=42)
    sample_test = test_healthy.sample(n=min(6000, len(test_healthy)), random_state=42)
    ax.scatter(
        sample_val["predicted_temp"],
        sample_val[TARGET_COL],
        s=6,
        alpha=0.25,
        label="Val (2022 Jan-Apr)",
        color="#38bdf8",
    )
    ax.scatter(
        sample_test["predicted_temp"],
        sample_test[TARGET_COL],
        s=6,
        alpha=0.2,
        label="Test (2022 May-Dec)",
        color="#34d399",
    )
    lims = [0, 75]
    ax.plot(lims, lims, "--", color="#f59e0b", linewidth=1.5, label="Ideal (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(f"Predicted {TARGET_DISPLAY_NAME}")
    ax.set_ylabel(f"Actual {TARGET_DISPLAY_NAME}")
    ax.set_title("NBM Healthy Parity Check (Out-of-Time 2022)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    parity_path = plots_dir / "nbm_validation_parity.png"
    fig.tight_layout()
    fig.savefig(parity_path, dpi=150)
    plt.close(fig)
    saved.append(parity_path)

    # 2. Residual distribution across splits
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for label, sub, color in [
        ("Train healthy (2021)", df_scored[(df_scored["split"] == "train") & df_scored["is_healthy"]], "#64748b"),
        ("Val healthy (2022 Jan-Apr)", val_healthy, "#38bdf8"),
        ("Test healthy (2022 May-Dec)", test_healthy, "#34d399"),
    ]:
        res = (sub[TARGET_COL] - sub["predicted_temp"]).dropna()
        ax.hist(res.clip(-15, 15), bins=80, density=True, alpha=0.45, label=label, color=color)
    ax.axvline(0.0, color="#f59e0b", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Residual: Actual - Expected (°C)")
    ax.set_ylabel("Density")
    ax.set_title("Healthy Residual Distribution by Chronological Split")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    dist_path = plots_dir / "nbm_residual_distribution.png"
    fig.tight_layout()
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)
    saved.append(dist_path)

    # 3. Sample 14-day healthy time series (KWF1 val period)
    sub_ts = val_healthy[
        (val_healthy["turbine_id"] == "KWF1")
        & (val_healthy["timestamp"] >= "2022-02-01")
        & (val_healthy["timestamp"] < "2022-02-15")
    ]
    if not sub_ts.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(sub_ts["timestamp"], sub_ts[TARGET_COL], label="Actual", linewidth=1.2, color="#e2e8f0")
        ax.plot(sub_ts["timestamp"], sub_ts["predicted_temp"], label="NBM Expected", linewidth=1.2, color="#38bdf8")
        ax.set_ylabel(TARGET_DISPLAY_NAME)
        ax.set_title("KWF1 Healthy Validation Sample (Feb 1-14, 2022)")
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
        ts_path = plots_dir / "nbm_timeseries_sample.png"
        fig.tight_layout()
        fig.savefig(ts_path, dpi=150)
        plt.close(fig)
        saved.append(ts_path)

    return saved


def save_nbm_artifacts(
    model: lgb.LGBMRegressor,
    metrics: dict[str, SplitMetrics],
    artifacts_dir: Path,
) -> None:
    """Persist trained NBM model and validation metrics JSON."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifacts_dir / "nbm_model.joblib")
    payload = {k: asdict(v) for k, v in metrics.items()}
    (artifacts_dir / "nbm_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
