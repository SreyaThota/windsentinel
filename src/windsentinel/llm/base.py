"""Pluggable LLM explainer interface and technician note schema."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol

from windsentinel.explain.shap_explainer import AlertContext


@dataclass
class TechnicianNote:
    """Structured field-technician alert summary."""

    alert_id: str
    what_is_happening: str
    likely_causes: str
    what_to_check_first: str
    urgency: str  # low | medium | high
    provider: str

    def to_dict(self) -> dict:
        """Convert to plain dictionary."""
        return asdict(self)


class AlertExplainerProvider(Protocol):
    """Small pluggable interface for generating technician alert notes."""

    name: str

    def explain(self, context: AlertContext) -> TechnicianNote:
        """Generate a technician note grounded in the given alert context."""
        ...
