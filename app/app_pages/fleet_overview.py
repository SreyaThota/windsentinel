"""Fleet overview page: 6 turbine health cards, KPIs, and fleet alert volume."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from charts import plot_monthly_alerts
from data_access import (
    get_turbine_list,
    load_alerts,
    load_metrics,
    load_outage_events,
)

st.caption(
    "Early-warning health monitor for 6 Senvion MM92 turbines (Kelmarsh open SCADA dataset, 2022 out-of-sample evaluation)."
)

alerts_df = load_alerts()
events_df = load_outage_events()
_, eval_meta = load_metrics()

window_options = {
    "Oct 2022 (KWF2 Fan Overload Week)": ("2022-10-21", "2022-10-29"),
    "Jul 2022 (Heatwave Converter Week)": ("2022-07-15", "2022-07-22"),
    "Dec 2022 (End-of-Year Snapshot)": ("2022-12-20", "2023-01-01"),
    "Full 2022 (All 12 Months)": ("2022-01-01", "2023-01-01"),
}
selected_window = st.segmented_control(
    "Monitoring window",
    options=list(window_options.keys()),
    default="Oct 2022 (KWF2 Fan Overload Week)",
    key="fleet_window_select",
)
if selected_window is None:
    selected_window = "Oct 2022 (KWF2 Fan Overload Week)"

t_start_str, t_end_str = window_options[selected_window]
t_start = pd.Timestamp(t_start_str, tz="UTC")
t_end = pd.Timestamp(t_end_str, tz="UTC")

win_alerts = alerts_df[(alerts_df["start_time"] >= t_start) & (alerts_df["start_time"] < t_end)]
win_events = events_df[(events_df["event_start"] >= t_start) & (events_df["event_start"] < t_end)]

test_thermal = eval_meta["results"]["thermal_nbm"]["test"]
test_comb = eval_meta["results"]["combined_thermal_and_power"]["test"]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Fleet size", "6 turbines", "Senvion MM92 · 2.05 MW")
k2.metric("Alerts in window", f"{len(win_alerts)}", f"{int((win_alerts['severity'] == 'high').sum())} high urgency")
k3.metric(
    "Thermal-drivetrain detection",
    f"{test_comb['thermal_detection_rate_pct']:.1f}%",
    f"May-Dec 2022 test ({test_comb['detected_thermal_drivetrain']}/{test_comb['thermal_drivetrain_outages']} events)",
)
k4.metric(
    "Thermal NBM median lead time",
    f"{test_thermal['median_lead_time_hours']:.1f} h",
    f"{test_thermal['false_alerts_per_turbine_month_strict']:.2f} false alerts / turbine-mo",
)

st.subheader("Turbine fleet status")
turbines = get_turbine_list()

for row_start in (0, 3):
    cols = st.columns(3)
    for col_idx, tid in enumerate(turbines[row_start : row_start + 3]):
        t_alerts = win_alerts[win_alerts["turbine_id"] == tid].sort_values(
            "start_time", ascending=False
        )
        t_events = win_events[win_events["turbine_id"] == tid]

        has_high = bool((t_alerts["severity"] == "high").any())
        has_med = bool((t_alerts["severity"] == "medium").any())
        if has_high:
            badge = ":red[● Alert (High)]"
        elif has_med or len(t_alerts) > 0:
            badge = ":orange[● Watch]"
        else:
            badge = ":green[● Normal]"

        with cols[col_idx], st.container(border=True):
            top_l, top_r = st.columns([1.2, 1])
            top_l.markdown(f"### {tid}")
            top_r.markdown(f"**{badge}**")
            st.caption("2.05 MW · Generator Bearing Front NBM")

            m1, m2 = st.columns(2)
            m1.metric("Alerts", len(t_alerts))
            m2.metric("Forced outages", len(t_events))

            if not t_alerts.empty:
                last_al = t_alerts.iloc[0]
                st.markdown(
                    f"**Last alert:** `{last_al['alert_id']}` ({last_al['alert_type']})  \n"
                    f"{last_al['start_time'].strftime('%Y-%m-%d %H:%M UTC')} · "
                    f"peak `{last_al['peak_residual_c']:+.1f} °C`"
                )
            else:
                st.markdown("**Last alert:** None in selected window")

            if st.button(
                f"Inspect {tid}",
                key=f"inspect_{tid}",
                icon=":material/monitoring:",
                width="stretch",
            ):
                st.session_state.selected_turbine = tid
                st.switch_page("app_pages/turbine_detail.py")

st.subheader("2022 Fleet alert history")
left_col, right_col = st.columns([1.3, 1.0])
with left_col:
    st.plotly_chart(plot_monthly_alerts(alerts_df), width="stretch")

with right_col:
    st.markdown("**Recent alerts in selected window**")
    if win_alerts.empty:
        st.info("No alerts fired during this monitoring window.")
    else:
        display_cols = [
            "alert_id",
            "turbine_id",
            "severity",
            "alert_type",
            "start_time",
            "peak_residual_c",
        ]
        st.dataframe(
            win_alerts[display_cols].head(12),
            hide_index=True,
            width="stretch",
            column_config={
                "alert_id": "Alert",
                "turbine_id": "Turbine",
                "severity": "Severity",
                "alert_type": "Type",
                "start_time": st.column_config.DatetimeColumn("Start (UTC)", format="YYYY-MM-DD HH:mm"),
                "peak_residual_c": st.column_config.NumberColumn("Peak ΔT (°C)", format="%+.1f"),
            },
        )
