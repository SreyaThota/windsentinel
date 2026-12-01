"""Deterministic rule-based technician note generator (zero-dependency fallback)."""

from __future__ import annotations

from windsentinel.explain.shap_explainer import AlertContext
from windsentinel.llm.base import TechnicianNote


class TemplateExplainerProvider:
    """Rule-based fallback explainer that never requires an external API key."""

    name = "rule-based-template"

    def explain(self, context: AlertContext) -> TechnicianNote:
        top_drivers = ", ".join(
            f"{d.label} = {d.value:g} (SHAP {d.shap_value_c:+.1f} °C)"
            for d in context.top_shap_features
        )

        is_thermal = "Thermal" in context.alert_type or "Combined" in context.alert_type
        is_power = "Power" in context.alert_type or "Combined" in context.alert_type

        if is_thermal and is_power:
            happening = (
                f"{context.turbine_id} shows both sustained bearing heating and power loss over "
                f"{context.duration_hours:.1f} h: {context.component} reached {context.actual_temp_c:.1f} °C "
                f"vs {context.expected_temp_c:.1f} °C expected (+{context.residual_c:.1f} °C residual, "
                f"threshold {context.threshold_c:.1f} °C; trend: {context.residual_trend}), while power "
                f"output averaged {context.power_curve_deviation_pct:+.1f}% ({context.power_deficit_kw:.0f} kW below curve)."
            )
            causes = (
                "Possible cooling-fan overload/airflow restriction, generator bearing lubrication wear, "
                "or derating/pitch control issue; exact mechanical root cause is uncertain from 10-min SCADA alone."
            )
            checks = (
                "1) Inspect generator cooling fan status/breakers and air intake filters; "
                "2) Check bearing lubrication/grease condition and listen for abnormal noise; "
                "3) Verify pitch/converter logs for active derating."
            )
        elif is_thermal:
            happening = (
                f"{context.turbine_id} {context.component} ran hotter than normal over "
                f"{context.duration_hours:.1f} h, peaking at {context.actual_temp_c:.1f} °C vs "
                f"{context.expected_temp_c:.1f} °C expected (+{context.residual_c:.1f} °C above model, "
                f"threshold {context.threshold_c:.1f} °C; trend: {context.residual_trend}). "
                f"Top model expectation drivers: {top_drivers}."
            )
            causes = (
                "Likely candidates include generator cooling fan degradation, clogged nacelle/generator filters, "
                "or early bearing friction/lubrication degradation. Exact cause is uncertain without physical inspection."
            )
            checks = (
                "1) Check generator cooling fan relays, fuses, and airflow ducts; "
                "2) Inspect generator front bearing housing temperature (IR gun) and grease lines; "
                "3) Review recent nacelle ambient vs converter temperature alarms."
            )
        else:
            happening = (
                f"{context.turbine_id} under-performed its healthy power curve over "
                f"{context.duration_hours:.1f} h, averaging {context.power_curve_deviation_pct:+.1f}% "
                f"({context.power_deficit_kw:.0f} kW below expected power at prevailing wind). "
                f"Bearing residual remained {context.residual_c:+.1f} °C ({context.residual_trend})."
            )
            causes = (
                "Possible blade pitch misalignment, yaw error, blade icing/soiling, or unreported grid curtailment; "
                "root cause is uncertain from power-curve deviation alone."
            )
            checks = (
                "1) Check SCADA pitch angle symmetry and yaw alignment logs; "
                "2) Verify whether an unlogged curtailment setpoint was active; "
                "3) Inspect anemometer readings against neighboring turbines."
            )

        urgency = context.severity if context.severity in {"low", "medium", "high"} else "medium"
        return TechnicianNote(
            alert_id=context.alert_id,
            what_is_happening=happening,
            likely_causes=causes,
            what_to_check_first=checks,
            urgency=urgency,
            provider=self.name,
        )
