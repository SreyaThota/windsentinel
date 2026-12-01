"""Unit tests for pluggable LLM explainer and rule-based template fallback."""

from __future__ import annotations

from unittest.mock import MagicMock

from windsentinel.explain.shap_explainer import AlertContext, ShapDriver
from windsentinel.llm.gemini import GeminiExplainerProvider, get_explainer
from windsentinel.llm.template import TemplateExplainerProvider


def _sample_context(alert_type: str = "Thermal (NBM)", severity: str = "high") -> AlertContext:
    return AlertContext(
        alert_id="ALT-0154",
        turbine_id="KWF2",
        alert_type=alert_type,
        peak_time="2022-10-25 14:20 UTC",
        start_time="2022-10-25 04:00 UTC",
        duration_hours=11.0,
        component="Generator Bearing Front Temp (°C)",
        expected_temp_c=42.3,
        actual_temp_c=63.1,
        residual_c=19.0,
        threshold_c=4.02,
        residual_trend="rising (+9.5 °C over prior 3h)",
        top_shap_features=[
            ShapDriver("nacelle_temp_roll_mean_1h", "1h avg nacelle temp (°C)", 23.7, 2.4),
            ShapDriver("power_kw_roll_mean_1h", "1h avg active power (kW)", 483.3, 1.4),
            ShapDriver("nacelle_ambient_temp_roll_mean_3h", "3h avg ambient temp (°C)", 14.9, -1.4),
        ],
        power_curve_deviation_pct=-3.2,
        power_deficit_kw=25.0,
        severity=severity,
    )


def test_template_explainer_covers_all_alert_types_and_states_uncertainty() -> None:
    provider = TemplateExplainerProvider()
    for alert_type in ["Thermal (NBM)", "Power Curve", "Combined (Thermal + Power)"]:
        note = provider.explain(_sample_context(alert_type=alert_type))
        assert note.alert_id == "ALT-0154"
        assert note.provider == "rule-based-template"
        assert note.urgency in {"low", "medium", "high"}
        assert "uncertain" in note.likely_causes.lower()
        assert len(note.what_is_happening) > 20
        assert len(note.what_to_check_first) > 20


def test_get_explainer_falls_back_to_template_when_no_api_key(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    explainer = get_explainer(prefer_gemini=True)
    assert isinstance(explainer, TemplateExplainerProvider)


def test_gemini_provider_falls_back_gracefully_on_api_error() -> None:
    provider = GeminiExplainerProvider(api_key="dummy-key", model="gemini-2.5-flash")
    provider.client = MagicMock()
    provider.client.models.generate_content.side_effect = RuntimeError("network offline")

    note = provider.explain(_sample_context())
    assert note.provider == "rule-based-template"
    assert note.urgency == "high"
    assert "KWF2" in note.what_is_happening
