"""WindSentinel Streamlit entrypoint using st.navigation."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure src/ is importable on Streamlit Cloud / HF Spaces / Docker without editable install
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

st.set_page_config(
    page_title="WindSentinel | Turbine Early Warning",
    page_icon=":material/wind_power:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "selected_turbine" not in st.session_state:
    st.session_state.selected_turbine = "KWF2"
if "selected_alert_id" not in st.session_state:
    st.session_state.selected_alert_id = "ALT-0154"

fleet_page = st.Page(
    "app_pages/fleet_overview.py",
    title="Fleet overview",
    icon=":material/grid_view:",
    help="Health status cards across all 6 Kelmarsh turbines, alert counts, and fleet timeline.",
    default=True,
)
detail_page = st.Page(
    "app_pages/turbine_detail.py",
    title="Turbine detail & replay",
    icon=":material/monitoring:",
    help="Actual vs expected bearing temperature, smoothed residuals, power curve, and live failure-week replay.",
)
inbox_page = st.Page(
    "app_pages/alert_inbox.py",
    title="Alert inbox",
    icon=":material/notifications_active:",
    help="Inspect alerts with per-alert SHAP drivers and plain-language AI technician notes.",
)
how_page = st.Page(
    "app_pages/how_it_works.py",
    title="How it works",
    icon=":material/architecture:",
    help="Model architecture, honest out-of-sample evaluation metrics, and known limitations.",
)

nav = st.navigation([fleet_page, detail_page, inbox_page, how_page], position="top")
st.title(f"WindSentinel · {nav.title}", icon=nav.icon)
nav.run()
