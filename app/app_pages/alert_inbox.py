"""Alert inbox page: inspect alerts, SHAP feature drivers, and AI technician notes."""

from __future__ import annotations

import os

import streamlit as st
from charts import plot_shap_bar
from data_access import (
    build_alert_context_from_row,
    explain_alert_live,
    get_shap_series_for_alert,
    get_turbine_list,
    load_alert_notes,
    load_alert_shap,
    load_alerts,
    load_outage_events,
)

st.caption(
    "Prioritized alert queue with per-alert SHAP attributions and plain-language technician guidance."
)

alerts_df = load_alerts()
shap_df = load_alert_shap()
notes_df = load_alert_notes()
events_df = load_outage_events()

matched_ids = set(events_df["matched_alert_id"].dropna().astype(str).tolist())

f1, f2, f3, f4 = st.columns([1.1, 1.1, 1.3, 1.2], vertical_alignment="bottom")
sel_turbine = f1.selectbox("Turbine", ["All"] + get_turbine_list(), key="inbox_turbine")
sel_sev = f2.multiselect(
    "Severity",
    ["high", "medium", "low"],
    default=["high", "medium"],
    key="inbox_sev",
)
sel_type = f3.selectbox(
    "Alert type",
    ["All", "Thermal (NBM)", "Power Curve", "Combined (Thermal + Power)"],
    key="inbox_type",
)
only_pre_outage = f4.toggle("Preceded forced outage", value=False, key="inbox_pre_outage")

filtered = alerts_df.copy()
if sel_turbine != "All":
    filtered = filtered[filtered["turbine_id"] == sel_turbine]
if sel_sev:
    filtered = filtered[filtered["severity"].isin(sel_sev)]
if sel_type != "All":
    filtered = filtered[filtered["alert_type"] == sel_type]
if only_pre_outage:
    filtered = filtered[filtered["alert_id"].isin(matched_ids)]

if filtered.empty:
    st.info("No alerts match the current filters.")
else:
    left_pane, right_pane = st.columns([1.15, 1.35])

    with left_pane:
        st.subheader(f"Alerts ({len(filtered)})")
        show_df = filtered[
            [
                "alert_id",
                "turbine_id",
                "severity",
                "alert_type",
                "start_time",
                "duration_hours",
                "peak_residual_c",
            ]
        ].copy()
        show_df["pre_outage"] = show_df["alert_id"].isin(matched_ids)
        st.dataframe(
            show_df,
            hide_index=True,
            width="stretch",
            height=460,
            column_config={
                "alert_id": "ID",
                "turbine_id": "Turbine",
                "severity": "Severity",
                "alert_type": "Type",
                "start_time": st.column_config.DatetimeColumn("Start (UTC)", format="YYYY-MM-DD HH:mm"),
                "duration_hours": st.column_config.NumberColumn("Hours", format="%.1f"),
                "peak_residual_c": st.column_config.NumberColumn("Peak ΔT", format="%+.1f °C"),
                "pre_outage": st.column_config.CheckboxColumn("Pre-Stop"),
            },
        )

    with right_pane:
        id_options = filtered["alert_id"].tolist()
        default_id = (
            st.session_state.get("selected_alert_id")
            if st.session_state.get("selected_alert_id") in id_options
            else id_options[0]
        )
        chosen_id = st.selectbox(
            "Inspect alert",
            options=id_options,
            index=id_options.index(default_id),
            format_func=lambda aid: (
                f"{aid} · {filtered.loc[filtered['alert_id'] == aid, 'turbine_id'].iloc[0]} · "
                f"{filtered.loc[filtered['alert_id'] == aid, 'severity'].iloc[0].upper()} · "
                f"{filtered.loc[filtered['alert_id'] == aid, 'start_time'].iloc[0].strftime('%Y-%m-%d %H:%M')}"
            ),
            key="inbox_alert_pick",
        )
        st.session_state.selected_alert_id = chosen_id

        al_row = filtered[filtered["alert_id"] == chosen_id].iloc[0]
        sh_match = shap_df[shap_df["alert_id"] == chosen_id]
        sh_row = sh_match.iloc[0] if not sh_match.empty else None
        note_match = notes_df[notes_df["alert_id"] == chosen_id]
        note_row = note_match.iloc[0].to_dict() if not note_match.empty else None

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Actual temp", f"{al_row['actual_temp_at_peak']:.1f} °C")
        m2.metric("Expected temp", f"{al_row['expected_temp_at_peak']:.1f} °C")
        m3.metric("Peak residual", f"{al_row['peak_residual_c']:+.1f} °C", f"Thr +{al_row['threshold_c']:.1f} °C")
        m4.metric("Power curve dev", f"{al_row['mean_power_dev_pct']:+.1f}%", f"{al_row['duration_hours']:.1f} h")

        if sh_row is not None:
            shap_series = get_shap_series_for_alert(sh_row)
            st.plotly_chart(plot_shap_bar(shap_series), width="stretch")

        with st.container(border=True):
            st.markdown("#### Field technician note")
            env_key = os.getenv("GEMINI_API_KEY", "").strip()
            live_note_key = f"live_note_{chosen_id}"
            display_note = st.session_state.get(live_note_key, note_row)

            if display_note is not None:
                urg = str(display_note.get("urgency", "medium")).upper()
                urg_color = {"HIGH": "red", "MEDIUM": "orange", "LOW": "green"}.get(urg, "orange")
                st.markdown(
                    f"**Urgency:** :{urg_color}[{urg}] &nbsp;|&nbsp; "
                    f"**Provider:** `{display_note.get('provider', 'rule-based-template')}`"
                )
                st.markdown(f"**What is happening:** {display_note['what_is_happening']}")
                st.markdown(f"**Likely causes:** {display_note['likely_causes']}")
                st.markdown(f"**What to check first:** {display_note['what_to_check_first']}")

            with st.expander("Optional: generate live note via Gemini API", expanded=False):
                user_key = st.text_input(
                    "Gemini API key (leave empty to use environment / template fallback)",
                    value=env_key,
                    type="password",
                    key="inbox_gemini_key",
                )
                if st.button("Regenerate technician note", icon=":material/auto_awesome:", key="regen_note_btn"):
                    ctx = build_alert_context_from_row(al_row, sh_row)
                    live_note = explain_alert_live(ctx, api_key_override=user_key)
                    st.session_state[live_note_key] = live_note.to_dict()
                    st.rerun()
