"""Gemini LLM alert explainer with strict grounding prompt and automatic template fallback."""

from __future__ import annotations

import json
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from windsentinel.explain.shap_explainer import AlertContext
from windsentinel.llm.base import AlertExplainerProvider, TechnicianNote
from windsentinel.llm.template import TemplateExplainerProvider

SYSTEM_PROMPT = """You are WindSentinel, an assistant writing concise field-technician notes for wind turbine alerts.

Rules:
1. Use ONLY the telemetry facts provided in the JSON context. Never invent measurements, fault codes, maintenance history, or turbine parts not mentioned in the input.
2. When the root cause or next physical state cannot be determined with certainty from 10-minute SCADA data, explicitly say "uncertain".
3. Keep each field practical, concise (1-3 short sentences), and plain-spoken for a field technician.
4. Output valid JSON with exact keys:
   - "what_is_happening": string
   - "likely_causes": string
   - "what_to_check_first": string
   - "urgency": one of "low", "medium", "high"
"""


class GeminiExplainerProvider:
    """Gemini-backed alert explainer using google-genai with safe fallback."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        fallback: AlertExplainerProvider | None = None,
    ) -> None:
        self.model = model
        self.name = f"gemini:{model}"
        self.client = genai.Client(api_key=api_key)
        self.fallback = fallback or TemplateExplainerProvider()

    def explain(self, context: AlertContext) -> TechnicianNote:
        payload = json.dumps(context.to_prompt_dict(), indent=2)
        user_prompt = (
            "Generate a technician alert note strictly from this telemetry context:\n\n"
            f"{payload}"
        )
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.2,
                    response_mime_type="application/json",
                ),
            )
            raw_text = (response.text or "").strip()
            parsed = json.loads(raw_text)
            urgency = str(parsed.get("urgency", context.severity)).lower().strip()
            if urgency not in {"low", "medium", "high"}:
                urgency = context.severity if context.severity in {"low", "medium", "high"} else "medium"
            return TechnicianNote(
                alert_id=context.alert_id,
                what_is_happening=str(parsed.get("what_is_happening", "uncertain")),
                likely_causes=str(parsed.get("likely_causes", "uncertain")),
                what_to_check_first=str(parsed.get("what_to_check_first", "uncertain")),
                urgency=urgency,
                provider=self.name,
            )
        except Exception:
            return self.fallback.explain(context)


def get_explainer(prefer_gemini: bool = True) -> AlertExplainerProvider:
    """Return GeminiExplainerProvider if GEMINI_API_KEY is configured, else template fallback."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    if prefer_gemini and api_key:
        return GeminiExplainerProvider(api_key=api_key, model=model)
    return TemplateExplainerProvider()
