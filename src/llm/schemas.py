"""Validated Module 4 LLM payloads. Domain action labels live in src.config."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from src.config import ALLOWED_ACTIONS, RecommendedAction

ALLOWED_URGENCY = ("high", "medium", "low")
ALLOWED_CONFIDENCE = ("high", "medium", "low")
ALLOWED_TONES = ("professional",)


class LLMSchemaError(ValueError):
    """Raised when a model response does not match the Module 4 contract."""


def _require_str(payload: Mapping[str, Any], key: str) -> str:
    if key not in payload:
        raise LLMSchemaError(f"Missing field {key!r}")
    value = payload[key]
    if not isinstance(value, str) or not value.strip():
        raise LLMSchemaError(f"Field {key!r} must be a non-empty string")
    return value.strip()


def _require_str_list(payload: Mapping[str, Any], key: str) -> list[str]:
    if key not in payload:
        raise LLMSchemaError(f"Missing field {key!r}")
    value = payload[key]
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise LLMSchemaError(f"Field {key!r} must be a list of non-empty strings")
    return [item.strip() for item in value]


def normalize_action(raw: str) -> RecommendedAction:
    cleaned = " ".join(raw.strip().split())
    for allowed in ALLOWED_ACTIONS:
        if cleaned.lower() == allowed.lower():
            return allowed  # type: ignore[return-value]
    raise LLMSchemaError(
        f"Invalid recommended_action {raw!r}. Allowed: {list(ALLOWED_ACTIONS)}"
    )


@dataclass
class LeadExplanation:
    summary: str
    key_factors: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "LeadExplanation":
        return cls(
            summary=_require_str(payload, "summary"),
            key_factors=_require_str_list(payload, "key_factors"),
            caveats=_require_str_list(payload, "caveats"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "key_factors": list(self.key_factors),
            "caveats": list(self.caveats),
        }


@dataclass
class ActionRecommendation:
    recommended_action: RecommendedAction
    urgency: str
    rationale: str
    confidence: str

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "ActionRecommendation":
        action = normalize_action(_require_str(payload, "recommended_action"))
        urgency = _require_str(payload, "urgency").lower()
        confidence = _require_str(payload, "confidence").lower()
        if urgency not in ALLOWED_URGENCY:
            raise LLMSchemaError(f"Invalid urgency {urgency!r}")
        if confidence not in ALLOWED_CONFIDENCE:
            raise LLMSchemaError(f"Invalid confidence {confidence!r}")
        return cls(
            recommended_action=action,
            urgency=urgency,
            rationale=_require_str(payload, "rationale"),
            confidence=confidence,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommended_action": self.recommended_action,
            "urgency": self.urgency,
            "rationale": self.rationale,
            "confidence": self.confidence,
        }


@dataclass
class OutreachMessage:
    subject: str
    message: str
    tone: str = "professional"

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "OutreachMessage":
        tone = _require_str(payload, "tone").lower()
        if tone not in ALLOWED_TONES:
            raise LLMSchemaError(f"Invalid tone {tone!r}; only 'professional' is allowed")
        return cls(
            subject=_require_str(payload, "subject"),
            message=_require_str(payload, "message"),
            tone=tone,
        )

    def to_dict(self) -> dict[str, Any]:
        return {"subject": self.subject, "message": self.message, "tone": self.tone}
