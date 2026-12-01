"""Turbine detail & failure-week replay page."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from charts import plot_power_curve, plot_residual_timeline, plot_temperature_comparison
from data_access import (
    get_turbine_list,
    load_alerts,
    load_metrics,
    load_outage_events,
    load_power_curves,
    load_timeseries,
)

REPLAY_PRESETS = {
    "KWF2 · Oct 2022 Generator Fan Overload (68.4h early warning)": {
        "turbine": "KWF2",
        "start": "2022-10-22 00:00:00",
        "end": "2022-10-28 12:00:00",
        "initial_step": 95,
    },
    "KWF5 · Jul 2022 Heatwave Converter Over-Temp (7.6h early warning)": {
        "turbine": "KWF5",
        "start": "2022-07-17 00:00:00",
        "end": "2022-07-20 18:00:00",
        "initial_step": 52,
    },
    "KWF3 · Jul 2022 Heatwave Converter Over-Temp (14.9h early warning)": {
        "turbine": "KWF3",
        "start": "2022-07-17 00:00:00",
        "end": "2022-07-20 18:00:00",
        "initial_step": 54,
    },
}

st.caption(
    "Inspect bearing temperature vs NBM expectations, smoothed EWMA residuals, power curves, and step-by-step replay of real 2022 failure weeks."
)

ts_df = load_timeseries()
alerts_df = load_alerts()
events_df = load_outage_events()
curves_df = load_power_curves()
_, eval_meta = load_metrics()
threshold_c = float(eval_meta["threshold_c"])

mode = st.segmented_control(
    "View mode",
    options=["Replay failure week", "Explore date range"],
    default="Replay failure week",
    key="detail_mode",
)
if mode is None:
    mode = "Replay failure week"

if mode == "Replay failure week":
    preset_name = st.selectbox(
        "Failure case study",
        options=list(REPLAY_PRESETS.keys()),
        key="replay_preset",
    )
    preset = REPLAY_PRESETS[preset_name]
    turbine_id = preset["turbine"]
    w_start = pd.Timestamp(preset["start"], tz="UTC")
    w_end = pd.Timestamp(preset["end"], tz="UTC")

    ts_win = ts_df[
        (ts_df["turbine_id"] == turbine_id)
        & (ts_df["timestamp"] >= w_start)
        & (ts_df["timestamp"] <= w_end)
    ].sort_values("timestamp").reset_index(drop=True)
    al_win = alerts_df[
        (alerts_df["turbine_id"] == turbine_id)
        & (alerts_df["start_time"] >= w_start)
        & (alerts_df["start_time"] <= w_end)
    ].sort_values("start_time")
    ev_win = events_df[
        (events_df["turbine_id"] == turbine_id)
        & (events_df["event_start"] >= w_start)
        & (events_df["event_start"] <= w_end)
    ].sort_values("event_start")
    curve_sub = curves_df[curves_df["turbine_id"] == turbine_id]

    max_step = max(0, len(ts_win) - 1)
    if st.session_state.get("replay_last_preset") != preset_name:
        st.session_state.replay_last_preset = preset_name
        st.session_state.replay_idx = min(preset["initial_step"], max_step)
        st.session_state.replay_playing = False

    @st.fragment(run_every=0.5 if st.session_state.get("replay_playing", False) else None)
    def _replay_panel() -> None:
        if st.session_state.get("replay_playing", False):
            next_idx = st.session_state.get("replay_idx", 0) + 6  # +1 hour per tick
            if next_idx >= max_step:
                st.session_state.replay_idx = max_step
                st.session_state.replay_playing = False
            else:
                st.session_state.replay_idx = next_idx

        c_play, c_reset, c_slider = st.columns([0.9, 0.9, 5.2], vertical_alignment="bottom")
        is_playing = st.session_state.get("replay_playing", False)
        if c_play.button(
            "Pause" if is_playing else "Play",
            icon=":material/pause:" if is_playing else ":material/play_arrow:",
            key="replay_play_btn",
            width="stretch",
        ):
            st.session_state.replay_playing = not is_playing
            st.rerun()

        if c_reset.button("Reset", icon=":material/replay:", key="replay_reset_btn", width="stretch"):
            st.session_state.replay_idx = 12
            st.session_state.replay_playing = False
            st.rerun()

        step_idx = c_slider.slider(
            "Replay timeline (10-min SCADA steps)",
            min_value=6,
            max_value=max_step,
            key="replay_idx",
        )

        cursor_ts = ts_win.loc[step_idx, "timestamp"]
        cur_row = ts_win.loc[step_idx]
        active_alerts = al_win[al_win["start_time"] <= cursor_ts]
        occurred_stops = ev_win[ev_win["event_start"] <= cursor_ts]

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Replay clock (UTC)", cursor_ts.strftime("%b %d · %H:%M"))
        actual_v = cur_row["gen_bearing_front_temp"]
        exp_v = cur_row["predicted_temp"]
        s2.metric(
            "Bearing temp vs expected",
            f"{actual_v:.1f} °C" if pd.notna(actual_v) else "N/A",
            f"Expected {exp_v:.1f} °C" if pd.notna(exp_v) else "Stopped",
        )
        ewma_v = cur_row["ewma_residual"]
        s3.metric(
            "EWMA residual",
            f"{ewma_v:+.2f} °C" if pd.notna(ewma_v) else "N/A",
            f"Threshold +{threshold_c:.2f} °C",
        )
        if not occurred_stops.empty:
            s4.metric("Outage status", "STOP LOGGED", occurred_stops.iloc[-1]["message"][:28])
        elif not active_alerts.empty:
            s4.metric("Early warning", f"{len(active_alerts)} alert(s) active", "Before stop!")
        else:
            s4.metric("Status", "Monitoring", "No alert fired yet")

        st.plotly_chart(
            plot_temperature_comparison(ts_win, al_win, ev_win, replay_cursor=cursor_ts),
            width="stretch",
        )
        col_l, col_r = st.columns(2)
        col_l.plotly_chart(
            plot_residual_timeline(ts_win, threshold_c, ev_win, replay_cursor=cursor_ts),
            width="stretch",
        )
        col_r.plotly_chart(
            plot_power_curve(ts_win, curve_sub, replay_cursor=cursor_ts),
            width="stretch",
        )

    _replay_panel()

else:
    turbines = get_turbine_list()
    default_turbine = st.session_state.get("selected_turbine", "KWF2")
    default_idx = turbines.index(default_turbine) if default_turbine in turbines else 0
    c1, c2, c3 = st.columns([1.2, 1.5, 1.5])
    turbine_id = c1.selectbox("Turbine", turbines, index=default_idx, key="explore_turbine")
    st.session_state.selected_turbine = turbine_id

    min_d = ts_df["timestamp"].min().date()
    max_d = ts_df["timestamp"].max().date()
    start_d = c2.date_input("Start date", value=pd.Timestamp("2022-10-15").date(), min_value=min_d, max_value=max_d, key="explore_start")
    end_d = c3.date_input("End date", value=pd.Timestamp("2022-10-30").date(), min_value=min_d, max_value=max_d, key="explore_end")

    w_start = pd.Timestamp(start_d, tz="UTC")
    w_end = pd.Timestamp(end_d, tz="UTC") + pd.Timedelta(days=1)

    ts_win = ts_df[
        (ts_df["turbine_id"] == turbine_id)
        & (ts_df["timestamp"] >= w_start)
        & (ts_df["timestamp"] <= w_end)
    ].sort_values("timestamp")
    al_win = alerts_df[
        (alerts_df["turbine_id"] == turbine_id)
        & (alerts_df["start_time"] >= w_start)
        & (alerts_df["start_time"] <= w_end)
    ]
    ev_win = events_df[
        (events_df["turbine_id"] == turbine_id)
        & (events_df["event_start"] >= w_start)
        & (events_df["event_start"] <= w_end)
    ]
    curve_sub = curves_df[curves_df["turbine_id"] == turbine_id]

    if ts_win.empty:
        st.warning("No SCADA data in the selected date range.")
    else:
        st.plotly_chart(plot_temperature_comparison(ts_win, al_win, ev_win), width="stretch")
        col_l, col_r = st.columns(2)
        col_l.plotly_chart(plot_residual_timeline(ts_win, threshold_c, ev_win), width="stretch")
        col_r.plotly_chart(plot_power_curve(ts_win, curve_sub), width="stretch")
