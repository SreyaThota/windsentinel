"""Dark-themed Plotly chart builders for WindSentinel."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#0f172a",
    font=dict(family="Inter, Segoe UI, sans-serif", color="#e2e8f0", size=12),
    margin=dict(l=48, r=24, t=44, b=40),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)


def plot_temperature_comparison(
    ts_sub: pd.DataFrame,
    alerts_sub: pd.DataFrame,
    events_sub: pd.DataFrame,
    replay_cursor: pd.Timestamp | None = None,
) -> go.Figure:
    """Plot actual vs expected bearing temperature with alert and outage markers."""
    fig = go.Figure()
    ts_plot = ts_sub[ts_sub["timestamp"] <= replay_cursor] if replay_cursor is not None else ts_sub

    fig.add_trace(
        go.Scatter(
            x=ts_plot["timestamp"],
            y=ts_plot["predicted_temp"],
            name="Expected (NBM)",
            mode="lines",
            line=dict(color="#38bdf8", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts_plot["timestamp"],
            y=ts_plot["gen_bearing_front_temp"],
            name="Actual Bearing Temp",
            mode="lines",
            line=dict(color="#f8fafc", width=2),
        )
    )

    alert_pts = ts_plot[ts_plot["thermal_alert_active"]]
    if not alert_pts.empty:
        fig.add_trace(
            go.Scatter(
                x=alert_pts["timestamp"],
                y=alert_pts["gen_bearing_front_temp"],
                name="Active Thermal Alert",
                mode="markers",
                marker=dict(color="#f87171", size=6, symbol="circle"),
            )
        )

    for _, al in alerts_sub.iterrows():
        if replay_cursor is not None and al["start_time"] > replay_cursor:
            continue
        fig.add_vline(
            x=al["start_time"],
            line_dash="dot",
            line_color="#fbbf24",
            line_width=1.5,
        )
        fig.add_annotation(
            x=al["start_time"],
            y=1.0,
            yref="paper",
            text=f"Alert {al['alert_id']}",
            showarrow=False,
            xanchor="left",
            font=dict(color="#fbbf24", size=11),
            bgcolor="rgba(15,23,42,0.75)",
        )

    for _, ev in events_sub.iterrows():
        if replay_cursor is not None and ev["event_start"] > replay_cursor:
            continue
        fig.add_vline(
            x=ev["event_start"],
            line_dash="dash",
            line_color="#ef4444",
            line_width=2,
        )
        fig.add_annotation(
            x=ev["event_start"],
            y=0.90,
            yref="paper",
            text=f"STOP: {ev['message'][:26]}",
            showarrow=False,
            xanchor="left",
            font=dict(color="#f87171", size=11),
            bgcolor="rgba(15,23,42,0.85)",
        )

    fig.update_layout(
        **DARK_LAYOUT,
        title="Generator Bearing Front Temp: Actual vs NBM Expected",
        yaxis_title="Temperature (°C)",
        height=340,
    )
    fig.update_xaxes(gridcolor="#1e293b", range=[ts_sub["timestamp"].min(), ts_sub["timestamp"].max()])
    fig.update_yaxes(gridcolor="#1e293b")
    return fig


def plot_residual_timeline(
    ts_sub: pd.DataFrame,
    threshold_c: float,
    events_sub: pd.DataFrame,
    replay_cursor: pd.Timestamp | None = None,
) -> go.Figure:
    """Plot EWMA residual with validation-calibrated threshold line."""
    fig = go.Figure()
    ts_plot = ts_sub[ts_sub["timestamp"] <= replay_cursor] if replay_cursor is not None else ts_sub

    fig.add_trace(
        go.Scatter(
            x=ts_plot["timestamp"],
            y=ts_plot["residual_c"],
            name="Raw Residual",
            mode="lines",
            line=dict(color="rgba(148,163,184,0.35)", width=1),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts_plot["timestamp"],
            y=ts_plot["ewma_residual"],
            name="EWMA Residual (1h)",
            mode="lines",
            line=dict(color="#fbbf24", width=2.2),
        )
    )
    fig.add_hline(
        y=threshold_c,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"Threshold (+{threshold_c:.2f} °C)",
        annotation_position="top left",
        annotation_font_color="#f87171",
    )

    for _, ev in events_sub.iterrows():
        if replay_cursor is not None and ev["event_start"] > replay_cursor:
            continue
        fig.add_vline(x=ev["event_start"], line_dash="dash", line_color="#ef4444", line_width=2)

    fig.update_layout(
        **DARK_LAYOUT,
        title="Smoothed Temperature Residual (Actual − Expected)",
        yaxis_title="Residual (°C)",
        height=290,
    )
    fig.update_xaxes(gridcolor="#1e293b", range=[ts_sub["timestamp"].min(), ts_sub["timestamp"].max()])
    fig.update_yaxes(gridcolor="#1e293b")
    return fig


def plot_power_curve(
    ts_sub: pd.DataFrame,
    curve_sub: pd.DataFrame,
    replay_cursor: pd.Timestamp | None = None,
) -> go.Figure:
    """Plot empirical healthy power curve vs operating points in the selected window."""
    fig = go.Figure()
    ts_plot = ts_sub[ts_sub["timestamp"] <= replay_cursor] if replay_cursor is not None else ts_sub
    op = ts_plot[ts_plot["is_operating"] & ts_plot["wind_speed"].notna() & ts_plot["power_kw"].notna()]

    normal_pts = op[~op["power_alert_active"]]
    under_pts = op[op["power_alert_active"]]

    if len(normal_pts) > 2000:
        normal_pts = normal_pts.sample(2000, random_state=42)

    fig.add_trace(
        go.Scatter(
            x=normal_pts["wind_speed"],
            y=normal_pts["power_kw"],
            name="Operating Points",
            mode="markers",
            marker=dict(color="#38bdf8", size=5, opacity=0.45),
        )
    )
    if not under_pts.empty:
        fig.add_trace(
            go.Scatter(
                x=under_pts["wind_speed"],
                y=under_pts["power_kw"],
                name="Sustained Under-Performance",
                mode="markers",
                marker=dict(color="#f87171", size=7, opacity=0.85, symbol="diamond"),
            )
        )

    curve_sorted = curve_sub.sort_values("wind_bin")
    fig.add_trace(
        go.Scatter(
            x=curve_sorted["wind_bin"] + 0.25,
            y=curve_sorted["expected_power_kw"],
            name="Normal Curve (Median)",
            mode="lines",
            line=dict(color="#34d399", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=curve_sorted["wind_bin"] + 0.25,
            y=curve_sorted["p10_power_kw"],
            name="P10 Lower Bound",
            mode="lines",
            line=dict(color="#fbbf24", width=1.5, dash="dot"),
        )
    )

    layout = {**DARK_LAYOUT, "hovermode": "closest"}
    fig.update_layout(
        **layout,
        title="Power Curve vs Healthy Baseline (2021)",
        xaxis_title="Wind Speed (m/s)",
        yaxis_title="Active Power (kW)",
        height=320,
    )
    fig.update_xaxes(gridcolor="#1e293b")
    fig.update_yaxes(gridcolor="#1e293b")
    return fig


def plot_shap_bar(shap_df: pd.DataFrame) -> go.Figure:
    """Plot horizontal SHAP feature contribution bar chart for a single alert."""
    top_df = shap_df.tail(10)
    colors = ["#f87171" if v >= 0 else "#38bdf8" for v in top_df["shap_c"]]
    labels = [
        f"{row['label']} ({row['feature_value']:.1f})"
        if row["feature_value"] is not None
        else row["label"]
        for _, row in top_df.iterrows()
    ]

    fig = go.Figure(
        go.Bar(
            x=top_df["shap_c"],
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f} °C" for v in top_df["shap_c"]],
            textposition="outside",
        )
    )
    layout = {**DARK_LAYOUT, "hovermode": "y unified", "margin": dict(l=200, r=50, t=42, b=36)}
    fig.update_layout(
        **layout,
        title="Top NBM Expectation Drivers (SHAP °C)",
        xaxis_title="SHAP contribution to predicted temperature (°C)",
        height=360,
    )
    fig.update_xaxes(gridcolor="#1e293b", zeroline=True, zerolinecolor="#64748b")
    fig.update_yaxes(gridcolor="#1e293b")
    return fig


def plot_monthly_alerts(alerts_df: pd.DataFrame) -> go.Figure:
    """Plot monthly alert counts across the 2022 fleet stacked by severity."""
    df = alerts_df.copy()
    df["month"] = df["start_time"].dt.strftime("%Y-%m")
    counts = (
        df.groupby(["month", "severity"], as_index=False)
        .size()
        .pivot(index="month", columns="severity", values="size")
        .fillna(0)
    )
    fig = go.Figure()
    for sev, color in [("high", "#ef4444"), ("medium", "#fbbf24"), ("low", "#38bdf8")]:
        if sev in counts.columns:
            fig.add_trace(
                go.Bar(name=sev.capitalize(), x=counts.index, y=counts[sev], marker_color=color)
            )
    fig.update_layout(
        **DARK_LAYOUT,
        barmode="stack",
        title="2022 Fleet Alert Volume by Month & Severity",
        yaxis_title="Alerts",
        height=280,
    )
    fig.update_xaxes(gridcolor="#1e293b")
    fig.update_yaxes(gridcolor="#1e293b")
    return fig
