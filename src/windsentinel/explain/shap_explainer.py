"""SHAP feature attribution and structured alert context builder."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import joblib
import numpy as np
import pandas as pd
import shap

from windsentinel.config import ARTIFACTS_DIR, TARGET_DISPLAY_NAME
from windsentinel.features.build import FEATURE_COLUMNS, FEATURE_LABELS


@dataclass
class ShapDriver:
    """Single feature contribution toward expected NBM temperature."""

    feature: str
    label: str
    value: float
    shap_value_c: float


@dataclass
class AlertContext:
    """Structured telemetry & SHAP context passed to LLM or template explainer."""

    alert_id: str
    turbine_id: str
    alert_type: str
    peak_time: str
    start_time: str
    duration_hours: float
    component: str
    expected_temp_c: float
    actual_temp_c: float
    residual_c: float
    threshold_c: float
    residual_trend: str
    top_shap_features: list[ShapDriver]
    power_curve_deviation_pct: float
    power_deficit_kw: float
    severity: str

    def to_prompt_dict(self) -> dict:
        """Return a clean JSON-serializable dict for prompt formatting."""
        data = asdict(self)
        data["top_shap_features"] = [asdict(d) for d in self.top_shap_features]
        return data


def compute_residual_trend(ts_df: pd.DataFrame, turbine_id: str, peak_time: pd.Timestamp) -> str:
    """Summarize residual change over the 3 hours leading up to peak_time."""
    sub = ts_df[
        (ts_df["turbine_id"] == turbine_id)
        & (ts_df["timestamp"] >= peak_time - pd.Timedelta(hours=3))
        & (ts_df["timestamp"] <= peak_time)
    ].sort_values("timestamp")
    vals = sub["ewma_residual"].dropna()
    if len(vals) < 3:
        return "uncertain (insufficient recent operating points)"
    delta = float(vals.iloc[-1] - vals.iloc[0])
    if delta >= 1.5:
        return f"rising (+{delta:.1f} °C over prior 3h)"
    if delta <= -1.5:
        return f"easing ({delta:.1f} °C over prior 3h)"
    return f"sustained ({delta:+.1f} °C over prior 3h)"


def compute_alert_shap(
    alerts_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    model_path=ARTIFACTS_DIR / "nbm_model.joblib",
) -> tuple[pd.DataFrame, list[AlertContext]]:
    """Compute per-alert SHAP explanations at each alert's peak timestamp."""
    if alerts_df.empty:
        return pd.DataFrame(), []

    model = joblib.load(model_path)
    explainer = shap.TreeExplainer(model)

    # Match each alert to its exact (turbine_id, peak_time) feature row
    keyed = alerts_df[["alert_id", "turbine_id", "peak_time"]].rename(
        columns={"peak_time": "timestamp"}
    )
    matched = keyed.merge(scored_df, on=["turbine_id", "timestamp"], how="left")

    X = matched[FEATURE_COLUMNS].copy()
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_arr = np.asarray(shap_values, dtype=float)
    base_val = float(np.asarray(explainer.expected_value).ravel()[0])

    shap_rows: list[dict] = []
    contexts: list[AlertContext] = []

    for i, alert_row in alerts_df.reset_index(drop=True).iterrows():
        row_shap = shap_arr[i]
        row_feat = X.iloc[i]
        order = np.argsort(np.abs(row_shap))[::-1]

        top3: list[ShapDriver] = []
        for idx in order[:3]:
            fname = FEATURE_COLUMNS[int(idx)]
            fval = float(row_feat[fname]) if pd.notna(row_feat[fname]) else float("nan")
            top3.append(
                ShapDriver(
                    feature=fname,
                    label=FEATURE_LABELS.get(fname, fname),
                    value=round(fval, 2) if np.isfinite(fval) else 0.0,
                    shap_value_c=round(float(row_shap[int(idx)]), 2),
                )
            )

        trend = compute_residual_trend(
            scored_df, str(alert_row["turbine_id"]), pd.Timestamp(alert_row["peak_time"])
        )
        ctx = AlertContext(
            alert_id=str(alert_row["alert_id"]),
            turbine_id=str(alert_row["turbine_id"]),
            alert_type=str(alert_row["alert_type"]),
            peak_time=pd.Timestamp(alert_row["peak_time"]).strftime("%Y-%m-%d %H:%M UTC"),
            start_time=pd.Timestamp(alert_row["start_time"]).strftime("%Y-%m-%d %H:%M UTC"),
            duration_hours=float(alert_row["duration_hours"]),
            component=TARGET_DISPLAY_NAME,
            expected_temp_c=float(alert_row["expected_temp_at_peak"]),
            actual_temp_c=float(alert_row["actual_temp_at_peak"]),
            residual_c=float(alert_row["peak_residual_c"]),
            threshold_c=float(alert_row["threshold_c"]),
            residual_trend=trend,
            top_shap_features=top3,
            power_curve_deviation_pct=float(alert_row["mean_power_dev_pct"]),
            power_deficit_kw=float(alert_row["mean_power_deficit_kw"]),
            severity=str(alert_row["severity"]),
        )
        contexts.append(ctx)

        shap_record: dict = {
            "alert_id": ctx.alert_id,
            "turbine_id": ctx.turbine_id,
            "base_value_c": round(base_val, 2),
            "residual_trend": trend,
        }
        for rank, drv in enumerate(top3, start=1):
            shap_record[f"top{rank}_feature"] = drv.feature
            shap_record[f"top{rank}_label"] = drv.label
            shap_record[f"top{rank}_value"] = drv.value
            shap_record[f"top{rank}_shap_c"] = drv.shap_value_c
        for j, fname in enumerate(FEATURE_COLUMNS):
            shap_record[f"shap__{fname}"] = round(float(row_shap[j]), 3)
            shap_record[f"val__{fname}"] = (
                round(float(row_feat[fname]), 3) if pd.notna(row_feat[fname]) else np.nan
            )
        shap_rows.append(shap_record)

    return pd.DataFrame(shap_rows), contexts
