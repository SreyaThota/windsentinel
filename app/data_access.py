"""Cached artifact loaders and live explainer helpers for the Streamlit app."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from windsentinel.config import ARTIFACTS_DIR, TURBINE_IDS
from windsentinel.explain.shap_explainer import AlertContext, ShapDriver
from windsentinel.features.build import FEATURE_COLUMNS, FEATURE_LABELS
from windsentinel.llm.base import TechnicianNote
from windsentinel.llm.gemini import GeminiExplainerProvider
from windsentinel.llm.template import TemplateExplainerProvider


@st.cache_data(show_spinner=False)
def load_timeseries() -> pd.DataFrame:
    """Load precomputed 2022 10-minute SCADA + NBM + residual timeseries."""
    df = pd.read_parquet(ARTIFACTS_DIR / "timeseries_2022.parquet")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


@st.cache_data(show_spinner=False)
def load_alerts() -> pd.DataFrame:
    """Load precomputed 2022 alert episodes."""
    df = pd.read_parquet(ARTIFACTS_DIR / "alerts.parquet")
    for col in ["start_time", "end_time", "peak_time"]:
        df[col] = pd.to_datetime(df[col], utc=True)
    return df.sort_values("start_time", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_alert_shap() -> pd.DataFrame:
    """Load precomputed per-alert SHAP values."""
    return pd.read_parquet(ARTIFACTS_DIR / "alert_shap.parquet")


@st.cache_data(show_spinner=False)
def load_alert_notes() -> pd.DataFrame:
    """Load precomputed technician notes."""
    return pd.read_parquet(ARTIFACTS_DIR / "alert_notes.parquet")


@st.cache_data(show_spinner=False)
def load_power_curves() -> pd.DataFrame:
    """Load empirical per-turbine normal power curve bins."""
    return pd.read_parquet(ARTIFACTS_DIR / "power_curves.parquet")


@st.cache_data(show_spinner=False)
def load_outage_events() -> pd.DataFrame:
    """Load 2022 clustered Forced Outage episodes with detection evaluation."""
    df = pd.read_parquet(ARTIFACTS_DIR / "outage_events_2022.parquet")
    for col in ["event_start", "event_end"]:
        df[col] = pd.to_datetime(df[col], utc=True)
    return df


@st.cache_data(show_spinner=False)
def load_metrics() -> tuple[dict, dict]:
    """Load NBM regression metrics and event evaluation metrics."""
    nbm_path = Path(ARTIFACTS_DIR / "nbm_metrics.json")
    eval_path = Path(ARTIFACTS_DIR / "evaluation_metrics.json")
    nbm = json.loads(nbm_path.read_text(encoding="utf-8"))
    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    return nbm, ev


def get_turbine_list() -> list[str]:
    """Return ordered Kelmarsh turbine IDs."""
    return list(TURBINE_IDS)


def build_alert_context_from_row(
    alert_row: pd.Series,
    shap_row: pd.Series | None,
) -> AlertContext:
    """Reconstruct AlertContext from precomputed alert and SHAP rows."""
    top3: list[ShapDriver] = []
    if shap_row is not None:
        for rank in (1, 2, 3):
            fname = str(shap_row.get(f"top{rank}_feature", ""))
            if fname:
                top3.append(
                    ShapDriver(
                        feature=fname,
                        label=str(shap_row.get(f"top{rank}_label", FEATURE_LABELS.get(fname, fname))),
                        value=float(shap_row.get(f"top{rank}_value", 0.0)),
                        shap_value_c=float(shap_row.get(f"top{rank}_shap_c", 0.0)),
                    )
                )
        trend = str(shap_row.get("residual_trend", "uncertain"))
    else:
        trend = "uncertain"

    return AlertContext(
        alert_id=str(alert_row["alert_id"]),
        turbine_id=str(alert_row["turbine_id"]),
        alert_type=str(alert_row["alert_type"]),
        peak_time=pd.Timestamp(alert_row["peak_time"]).strftime("%Y-%m-%d %H:%M UTC"),
        start_time=pd.Timestamp(alert_row["start_time"]).strftime("%Y-%m-%d %H:%M UTC"),
        duration_hours=float(alert_row["duration_hours"]),
        component="Generator Bearing Front Temp (°C)",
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


def get_shap_series_for_alert(shap_row: pd.Series) -> pd.DataFrame:
    """Extract sorted feature SHAP contributions for horizontal bar plotting."""
    rows = []
    for fname in FEATURE_COLUMNS:
        sval = shap_row.get(f"shap__{fname}")
        fval = shap_row.get(f"val__{fname}")
        if pd.notna(sval):
            rows.append(
                {
                    "feature": fname,
                    "label": FEATURE_LABELS.get(fname, fname),
                    "shap_c": float(sval),
                    "abs_shap": abs(float(sval)),
                    "feature_value": float(fval) if pd.notna(fval) else None,
                }
            )
    return pd.DataFrame(rows).sort_values("abs_shap", ascending=True).reset_index(drop=True)


def explain_alert_live(
    context: AlertContext,
    api_key_override: str | None = None,
) -> TechnicianNote:
    """Generate a live technician note using Gemini if a key is available, else template fallback."""
    key = (api_key_override or "").strip()
    if key:
        return GeminiExplainerProvider(api_key=key).explain(context)
    return TemplateExplainerProvider().explain(context)
