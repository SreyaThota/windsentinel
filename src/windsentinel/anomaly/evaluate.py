"""Honest event-based evaluation of early-warning alerts against logged outages."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

THERMAL_ELECTRICAL_KEYWORDS = (
    "generator",
    "converter",
    "temp",
    "fan",
    "drivetrain",
    "gear",
    "hydraulic",
    "overload",
)


@dataclass
class EvaluationSummary:
    """Honest alert evaluation summary over a held-out window."""

    eval_window: str
    eval_months: float
    n_turbines: int
    total_forced_outages: int
    detected_forced_outages: int
    detection_rate_pct: float
    thermal_drivetrain_outages: int
    detected_thermal_drivetrain: int
    thermal_detection_rate_pct: float
    median_lead_time_hours: float | None
    iqr_lead_time_hours: tuple[float, float] | None
    total_alerts: int
    alerts_preceding_forced_outage: int
    alerts_preceding_any_stop: int
    false_alerts_strict: int
    false_alerts_per_turbine_month_strict: float
    false_alerts_vs_any_stop: int
    false_alerts_per_turbine_month_vs_any_stop: float


def cluster_outage_events(
    status_logs: pd.DataFrame,
    iec_filter: str | None = "Forced outage",
    status_filter: list[str] | None = None,
    min_total_hours: float = 0.5,
    merge_gap_hours: float = 2.0,
) -> pd.DataFrame:
    """Cluster burst status rows on the same turbine within merge_gap_hours into episodes."""
    sub = status_logs.copy()
    if iec_filter is not None:
        sub = sub[sub["IEC category"] == iec_filter]
    if status_filter is not None:
        sub = sub[sub["Status"].isin(status_filter)]
    if sub.empty:
        return pd.DataFrame()

    sub = sub.dropna(subset=["ts_start"]).sort_values(["turbine_id", "ts_start"]).copy()
    sub["ts_end_eff"] = sub["ts_end"].fillna(
        sub["ts_start"] + pd.to_timedelta(sub["duration_hours"], unit="h")
    )

    episodes: list[dict] = []
    ev_counter = 1
    gap_td = pd.Timedelta(hours=merge_gap_hours)

    for turbine_id, grp in sub.groupby("turbine_id", sort=True):
        grp = grp.reset_index(drop=True)
        cur_start = grp.loc[0, "ts_start"]
        cur_end = grp.loc[0, "ts_end_eff"]
        msgs = [str(grp.loc[0, "Message"])]
        codes = [str(grp.loc[0, "Code"])]
        tot_dur = float(grp.loc[0, "duration_hours"])

        def _flush(
            tid: str,
            c_start: pd.Timestamp,
            c_end: pd.Timestamp,
            dur: float,
            m_list: list[str],
            c_list: list[str],
        ) -> None:
            nonlocal ev_counter
            span_h = max(dur, (c_end - c_start).total_seconds() / 3600.0)
            if span_h < min_total_hours:
                return
            joined_msg = "; ".join(dict.fromkeys(m_list))
            is_td = any(kw in joined_msg.lower() for kw in THERMAL_ELECTRICAL_KEYWORDS)
            episodes.append(
                {
                    "event_id": f"EVT-{ev_counter:04d}",
                    "turbine_id": tid,
                    "event_start": c_start,
                    "event_end": c_end,
                    "duration_hours": round(span_h, 2),
                    "message": joined_msg[:180],
                    "codes": ",".join(dict.fromkeys(c_list)),
                    "is_thermal_or_drivetrain": is_td,
                }
            )
            ev_counter += 1

        for i in range(1, len(grp)):
            s_i = grp.loc[i, "ts_start"]
            e_i = grp.loc[i, "ts_end_eff"]
            if s_i <= cur_end + gap_td:
                cur_end = max(cur_end, e_i)
                tot_dur += float(grp.loc[i, "duration_hours"])
                msgs.append(str(grp.loc[i, "Message"]))
                codes.append(str(grp.loc[i, "Code"]))
            else:
                _flush(turbine_id, cur_start, cur_end, tot_dur, msgs, codes)
                cur_start, cur_end = s_i, e_i
                tot_dur = float(grp.loc[i, "duration_hours"])
                msgs = [str(grp.loc[i, "Message"])]
                codes = [str(grp.loc[i, "Code"])]
        _flush(turbine_id, cur_start, cur_end, tot_dur, msgs, codes)

    if not episodes:
        return pd.DataFrame()
    return pd.DataFrame(episodes).sort_values("event_start").reset_index(drop=True)


def evaluate_alerts(
    alerts_df: pd.DataFrame,
    forced_outages_df: pd.DataFrame,
    any_stops_df: pd.DataFrame,
    eval_start: str,
    eval_end: str,
    eval_label: str,
    n_turbines: int = 6,
    lookback_hours: float = 72.0,
) -> tuple[EvaluationSummary, pd.DataFrame]:
    """Evaluate alerts against outage episodes within [eval_start, eval_end]."""
    t0 = pd.Timestamp(eval_start, tz="UTC")
    t1 = pd.Timestamp(eval_end, tz="UTC")
    eval_months = (t1 - t0).total_seconds() / (3600.0 * 24.0 * 30.4375)
    lookback_td = pd.Timedelta(hours=lookback_hours)

    ev_sub = forced_outages_df[
        (forced_outages_df["event_start"] >= t0) & (forced_outages_df["event_start"] <= t1)
    ].copy()
    al_sub = (
        alerts_df[(alerts_df["start_time"] >= t0) & (alerts_df["start_time"] <= t1)].copy()
        if not alerts_df.empty
        else pd.DataFrame()
    )
    st_sub = (
        any_stops_df[
            (any_stops_df["event_start"] >= t0)
            & (any_stops_df["event_start"] <= t1 + lookback_td)
        ].copy()
        if not any_stops_df.empty
        else pd.DataFrame()
    )

    event_rows: list[dict] = []
    lead_times: list[float] = []
    matched_alert_ids: set[str] = set()

    for _, ev in ev_sub.iterrows():
        ev_start = ev["event_start"]
        win_start = ev_start - lookback_td
        if al_sub.empty:
            matches = pd.DataFrame()
        else:
            matches = al_sub[
                (al_sub["turbine_id"] == ev["turbine_id"])
                & (al_sub["start_time"] < ev_start)
                & (al_sub["end_time"] >= win_start)
            ].sort_values("start_time")

        detected = not matches.empty
        lead_h: float | None = None
        alert_id: str | None = None
        if detected:
            first_al = matches.iloc[0]
            alert_id = str(first_al["alert_id"])
            lead_h = round(
                min(lookback_hours, (ev_start - first_al["start_time"]).total_seconds() / 3600.0),
                2,
            )
            lead_times.append(lead_h)
            for aid in matches["alert_id"]:
                matched_alert_ids.add(str(aid))

        event_rows.append(
            {
                **ev.to_dict(),
                "detected": detected,
                "matched_alert_id": alert_id,
                "lead_time_hours": lead_h,
            }
        )

    event_eval_df = pd.DataFrame(event_rows)

    # Check how many alerts precede ANY Stop/Warning outage within lookback_hours
    preceding_any_stop = 0
    if not al_sub.empty:
        for _, al in al_sub.iterrows():
            al_t = al["start_time"]
            if st_sub.empty:
                continue
            hit_stop = st_sub[
                (st_sub["turbine_id"] == al["turbine_id"])
                & (st_sub["event_start"] >= al_t)
                & (st_sub["event_start"] <= al["end_time"] + lookback_td)
            ]
            if not hit_stop.empty:
                preceding_any_stop += 1

    total_fo = len(ev_sub)
    det_fo = int(event_eval_df["detected"].sum()) if not event_eval_df.empty else 0
    td_sub = event_eval_df[event_eval_df["is_thermal_or_drivetrain"]] if not event_eval_df.empty else pd.DataFrame()
    total_td = len(td_sub)
    det_td = int(td_sub["detected"].sum()) if not td_sub.empty else 0

    total_alerts = len(al_sub)
    prec_fo = len(matched_alert_ids)
    fa_strict = max(0, total_alerts - prec_fo)
    fa_any = max(0, total_alerts - preceding_any_stop)

    med_lead = round(float(np.median(lead_times)), 2) if lead_times else None
    iqr_lead = (
        (round(float(np.percentile(lead_times, 25)), 2), round(float(np.percentile(lead_times, 75)), 2))
        if lead_times
        else None
    )

    denom = max(1e-6, n_turbines * eval_months)
    summary = EvaluationSummary(
        eval_window=eval_label,
        eval_months=round(eval_months, 2),
        n_turbines=n_turbines,
        total_forced_outages=total_fo,
        detected_forced_outages=det_fo,
        detection_rate_pct=round(100.0 * det_fo / total_fo, 1) if total_fo else 0.0,
        thermal_drivetrain_outages=total_td,
        detected_thermal_drivetrain=det_td,
        thermal_detection_rate_pct=round(100.0 * det_td / total_td, 1) if total_td else 0.0,
        median_lead_time_hours=med_lead,
        iqr_lead_time_hours=iqr_lead,
        total_alerts=total_alerts,
        alerts_preceding_forced_outage=prec_fo,
        alerts_preceding_any_stop=preceding_any_stop,
        false_alerts_strict=fa_strict,
        false_alerts_per_turbine_month_strict=round(fa_strict / denom, 2),
        false_alerts_vs_any_stop=fa_any,
        false_alerts_per_turbine_month_vs_any_stop=round(fa_any / denom, 2),
    )
    return summary, event_eval_df


def summary_to_dict(summary: EvaluationSummary) -> dict:
    """Convert EvaluationSummary dataclass to JSON-serializable dict."""
    return asdict(summary)
