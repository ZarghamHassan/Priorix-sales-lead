"""Deterministic mock LLM for tests and offline demos. No network."""

from __future__ import annotations

import json
from typing import Any

from typing import Any


def _labeled_json(user: str, label: str) -> dict[str, Any]:
    marker = label + "\n"
    index = user.find(marker)
    if index < 0:
        return {}
    start = user.find("{", index)
    parsed, _ = json.JSONDecoder().raw_decode(user[start:])
    if not isinstance(parsed, dict):
        return {}
    return parsed


def _choose_action(facts: dict[str, Any], models: dict[str, Any]) -> tuple[str, str, str]:
    probability = float(models.get("conversion_probability") or 0)
    priority = float(models.get("priority_score") or 0)
    category = str(models.get("priority_category") or "LOW")
    engagement = float(models.get("engagement_score") or 0)
    recency = float(models.get("recency_score") or 0)
    value = float(models.get("deal_value_score") or 0)
    demo = bool(facts.get("demo_requested"))
    budget = str(facts.get("budget_level") or "")

    if demo and probability >= 0.55 and category != "LOW":
        return "Schedule Demo", "high", "high"
    if value >= 85 and budget in {"enterprise", "high"} and priority >= 65:
        return "Senior Salesperson Review", "high", "medium"
    if probability >= 0.70 and recency >= 70:
        return "Call Today", "high", "high"
    if category == "LOW" and engagement < 40 and not demo:
        return "Do Not Prioritize", "low", "medium"
    if category == "LOW" and engagement < 45:
        return "Nurture", "low", "medium"
    if engagement >= 60 and priority >= 50:
        return "Send Personalized Email", "medium", "medium"
    if recency < 40 and priority >= 45:
        return "Follow Up", "medium", "medium"
    if demo:
        return "Follow Up", "medium", "medium"
    return "Send Personalized Email", "medium", "low"


class MockLLM:
    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        facts = _labeled_json(user, "FACTS (CRM)")
        models = _labeled_json(user, "MODEL OUTPUTS (application-computed; not customer statements)")
        if "explain why this lead is ranked" in user:
            return self._explain(facts, models)
        if "choose the next salesperson action" in user:
            return self._recommend(facts, models)
        if "draft a short professional B2B email" in user:
            return self._outreach(facts, models)
        raise RuntimeError("MockLLM could not identify the Module 4 task")

    def _explain(self, facts: dict[str, Any], models: dict[str, Any]) -> dict[str, Any]:
        priority = models.get("priority_score")
        probability = models.get("conversion_probability")
        pct = round(float(probability) * 100, 1) if probability is not None else "unavailable"
        factors = list(models.get("priority_factors") or [])
        if not factors:
            factors = ["only supplied model outputs were available"]
        return {
            "summary": (
                f"{facts.get('company_name', 'This lead')} is ranked "
                f"{models.get('priority_category', 'unavailable')} with priority score {priority} "
                f"and conversion probability {pct}%. "
                "Those numbers come from the application models, not from a live customer interview."
            ),
            "key_factors": factors[:6],
            "caveats": [
                "Prediction and ranking use synthetic MBA-demo CRM data, not a production customer database.",
                "Decision-maker name, pricing, and conversation history are unavailable and were not assumed.",
            ],
        }

    def _recommend(self, facts: dict[str, Any], models: dict[str, Any]) -> dict[str, Any]:
        action, urgency, confidence = _choose_action(facts, models)
        return {
            "recommended_action": action,
            "urgency": urgency,
            "confidence": confidence,
            "rationale": (
                f"Priority {models.get('priority_score')} ({models.get('priority_category')}) "
                f"and conversion probability {models.get('conversion_probability')} "
                f"with engagement {models.get('engagement_score')} and recency {models.get('recency_score')}. "
                f"Demo requested={facts.get('demo_requested')}; "
                f"decision maker identified={facts.get('decision_maker_identified')}. "
                f"Recommended action is {action} using only those supplied facts."
            ),
        }

    def _outreach(self, facts: dict[str, Any], models: dict[str, Any]) -> dict[str, Any]:
        company = facts.get("company_name", "your team")
        industry = facts.get("industry", "your industry")
        action = models.get("recommended_action", "a short follow-up")
        demo_line = (
            "Our records show a demo was requested, so I would like to find a time that works."
            if facts.get("demo_requested")
            else "I would welcome a brief conversation if exploring options is still useful."
        )
        visits = facts.get("website_visits")
        return {
            "subject": f"Next step with {company}",
            "message": (
                f"Hello {company} team,\n\n"
                f"I am reaching out from our sales team regarding your {industry} account. "
                f"{demo_line} "
                f"We have {visits} recorded website visits and "
                f"{facts.get('emails_opened')} of {facts.get('emails_sent')} emails opened. "
                f"Suggested next step from our internal ranking: {action}. "
                "I do not have a named contact, pricing discussion, or prior meeting notes on file, "
                "so please forward this to the right person if that is not you.\n\n"
                "Best regards,\nSales Team"
            ),
            "tone": "professional",
        }


# Deterministic mock LLM for tests and offline demos. No network.
