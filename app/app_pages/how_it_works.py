"""How it works page: architecture, honest evaluation metrics, and explicit limitations."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from data_access import load_metrics, load_outage_events

st.caption(
    "System architecture, strictly chronological validation/test numbers, and engineering limits on open Kelmarsh SCADA data."
)

nbm_meta, eval_meta = load_metrics()
events_df = load_outage_events()

st.subheader("Pipeline architecture")
st.html(
    """
<div style="background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:18px;overflow-x:auto;">
  <svg width="100%" viewBox="0 0 980 175" xmlns="http://www.w3.org/2000/svg" style="font-family:Inter,Segoe UI,sans-serif;">
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/>
      </marker>
    </defs>
    <g>
      <rect x="10" y="30" width="150" height="110" rx="8" fill="#111827" stroke="#334155"/>
      <text x="85" y="60" fill="#38bdf8" font-size="13" font-weight="600" text-anchor="middle">1. Kelmarsh SCADA</text>
      <text x="85" y="83" fill="#cbd5e1" font-size="11" text-anchor="middle">10-min telemetry +</text>
      <text x="85" y="100" fill="#cbd5e1" font-size="11" text-anchor="middle">Greenbyte status logs</text>
      <text x="85" y="120" fill="#94a3b8" font-size="10" text-anchor="middle">Healthy-only 2021 train</text>
    </g>
    <line x1="160" y1="85" x2="195" y2="85" stroke="#38bdf8" stroke-width="2" marker-end="url(#arrow)"/>
    <g>
      <rect x="200" y="30" width="165" height="110" rx="8" fill="#111827" stroke="#334155"/>
      <text x="282" y="60" fill="#38bdf8" font-size="13" font-weight="600" text-anchor="middle">2. LightGBM NBM</text>
      <text x="282" y="83" fill="#cbd5e1" font-size="11" text-anchor="middle">Predicts normal generator</text>
      <text x="282" y="100" fill="#cbd5e1" font-size="11" text-anchor="middle">bearing front temp (°C)</text>
      <text x="282" y="120" fill="#94a3b8" font-size="10" text-anchor="middle">14 input-only features</text>
    </g>
    <line x1="365" y1="85" x2="400" y2="85" stroke="#38bdf8" stroke-width="2" marker-end="url(#arrow)"/>
    <g>
      <rect x="405" y="30" width="175" height="110" rx="8" fill="#111827" stroke="#334155"/>
      <text x="492" y="60" fill="#fbbf24" font-size="13" font-weight="600" text-anchor="middle">3. Scoring &amp; Power Curve</text>
      <text x="492" y="83" fill="#cbd5e1" font-size="11" text-anchor="middle">1h EWMA residual &gt; P99.5</text>
      <text x="492" y="100" fill="#cbd5e1" font-size="11" text-anchor="middle">+ 6-step persistence (1h)</text>
      <text x="492" y="120" fill="#94a3b8" font-size="10" text-anchor="middle">+ Empirical power curve</text>
    </g>
    <line x1="580" y1="85" x2="615" y2="85" stroke="#38bdf8" stroke-width="2" marker-end="url(#arrow)"/>
    <g>
      <rect x="620" y="30" width="155" height="110" rx="8" fill="#111827" stroke="#334155"/>
      <text x="697" y="60" fill="#34d399" font-size="13" font-weight="600" text-anchor="middle">4. SHAP Context</text>
      <text x="697" y="83" fill="#cbd5e1" font-size="11" text-anchor="middle">TreeExplainer top-3</text>
      <text x="697" y="100" fill="#cbd5e1" font-size="11" text-anchor="middle">drivers + trend +</text>
      <text x="697" y="120" fill="#94a3b8" font-size="10" text-anchor="middle">power-curve deficit</text>
    </g>
    <line x1="775" y1="85" x2="810" y2="85" stroke="#38bdf8" stroke-width="2" marker-end="url(#arrow)"/>
    <g>
      <rect x="815" y="30" width="155" height="110" rx="8" fill="#111827" stroke="#334155"/>
      <text x="892" y="60" fill="#a78bfa" font-size="13" font-weight="600" text-anchor="middle">5. Technician Note</text>
      <text x="892" y="83" fill="#cbd5e1" font-size="11" text-anchor="middle">Gemini API (grounded)</text>
      <text x="892" y="100" fill="#cbd5e1" font-size="11" text-anchor="middle">or rule-based template</text>
      <text x="892" y="120" fill="#94a3b8" font-size="10" text-anchor="middle">Zero-key fallback</text>
    </g>
  </svg>
</div>
"""
)

c_nbm, c_eval = st.columns(2)
with c_nbm:
    st.subheader("Normal Behaviour Model (healthy splits)")
    nbm_rows = []
    for split_name, label in [
        ("train", "Train (2021 Jan-Dec)"),
        ("val", "Val (2022 Jan-Apr)"),
        ("test", "Test (2022 May-Dec)"),
    ]:
        m = nbm_meta[split_name]
        nbm_rows.append(
            {
                "Split": label,
                "Healthy Rows": f"{m['n_rows']:,}",
                "MAE (°C)": round(m["mae"], 2),
                "RMSE (°C)": round(m["rmse"], 2),
                "R²": round(m["r2"], 3),
                "P99 Resid (°C)": round(m["residual_p99"], 2),
            }
        )
    st.dataframe(pd.DataFrame(nbm_rows), hide_index=True, width="stretch")

with c_eval:
    st.subheader("Out-of-sample alert evaluation (2022)")
    eval_rows = []
    for key, label in [
        ("thermal_nbm", "Thermal NBM only"),
        ("combined_thermal_and_power", "Thermal + Power Curve"),
    ]:
        for win_key, win_label in [("test", "May-Dec 2022 (Test)"), ("full_2022", "Full 2022")]:
            s = eval_meta["results"][key][win_key]
            eval_rows.append(
                {
                    "Detector": label,
                    "Window": win_label,
                    "Forced Outages": f"{s['detected_forced_outages']}/{s['total_forced_outages']} ({s['detection_rate_pct']}%)",
                    "Thermal/Drivetrain": f"{s['detected_thermal_drivetrain']}/{s['thermal_drivetrain_outages']} ({s['thermal_detection_rate_pct']}%)",
                    "Median Lead (h)": s["median_lead_time_hours"],
                    "False Alerts / Turb-Mo": s["false_alerts_per_turbine_month_strict"],
                }
            )
    st.dataframe(pd.DataFrame(eval_rows), hide_index=True, width="stretch")

st.subheader("Honest limits & engineering notes")
st.markdown(
    """
- **Sensor scope**: The thermal NBM monitors `Generator bearing front temperature (°C)`. Non-thermal forced outages in Kelmarsh (anemometer defects, blade pitch limit switches, tower wind oscillations, safety chain trips) are outside bearing thermal physics unless accompanied by power-curve loss.
- **10-minute averaging**: SCADA averages smooth out sub-second mechanical transients and sudden electrical trips (`Frequency converter error` trips without gradual heating are hard to anticipate from 10-min bearing temperatures alone).
- **False-alert trade-off**: On unseen May–Dec 2022 data, the thermal NBM alone achieves **30.0%** recall on thermal/drivetrain outages (**35.0 h** median lead time) at **2.77** false alerts per turbine-month against strict forced-outage logs (**2.22** against any stop). Adding the power-curve check raises thermal/drivetrain detection to **40.0%** (**36.8%** overall forced outages) at the cost of **5.67** false alerts per turbine-month.
- **Operational drift**: Ambient seasonal extremes (e.g., July 2022 UK heatwave) and unlogged fan/filter maintenance shift bearing baselines slightly in year 2 (`test R² = 0.777` vs `val R² = 0.911`). Production deployment would add rolling baseline recalibration and high-frequency vibration/oil-debris telemetry.
"""
)

st.caption(
    "Independent prototype built on open data (Kelmarsh wind farm dataset, Cubico Sustainable Investments, CC-BY-4.0, Zenodo DOI 10.5281/zenodo.16807551). Not affiliated with any turbine manufacturer or energy company."
)
