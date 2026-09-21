"""Deterministic mock LLM for tests and offline demos. No network."""

from __future__ import annotations

import json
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


_ACTION_NEXT_STEP = {
    "Schedule Demo": "scheduling a demo",
    "Call Today": "calling today",
    "Follow Up": "following up",
    "Send Personalized Email": "sending a personalized email",
    "Nurture": "nurturing this lead",
    "Do Not Prioritize": "not prioritizing this lead",
    "Senior Salesperson Review": "a senior salesperson review",
}


def _conversion_pct_label(models: dict[str, Any]) -> str | None:
    raw = models.get("conversion_probability")
    if raw is None:
        return None
    return f"{round(float(raw) * 100, 1)}%"


def _conversion_strength(probability: float) -> str:
    if probability >= 0.70:
        return "strong"
    if probability >= 0.55:
        return "solid"
    if probability >= 0.40:
        return "moderate"
    return "lower"


def _join_reasons(reasons: list[str]) -> str:
    if len(reasons) == 1:
        return reasons[0]
    if len(reasons) == 2:
        return f"{reasons[0]} and {reasons[1]}"
    return f"{reasons[0]}, {reasons[1]}, and {reasons[2]}"


def _positive_signals(facts: dict[str, Any], models: dict[str, Any]) -> list[str]:
    probability = float(models.get("conversion_probability") or 0)
    recency = float(models.get("recency_score") or 0)
    engagement = float(models.get("engagement_score") or 0)
    pct = _conversion_pct_label(models)
    signals: list[str] = []
    if pct:
        signals.append(f"it has a {_conversion_strength(probability)} conversion probability of {pct}")
    if facts.get("demo_requested"):
        signals.append("the prospect has already requested a demo")
    elif engagement >= 60:
        signals.append("engagement is already meaningful")
    elif recency >= 70:
        signals.append("activity has been recent")
    return signals[:2]


def _limitation(facts: dict[str, Any], models: dict[str, Any]) -> str | None:
    recency = float(models.get("recency_score") or 0)
    engagement = float(models.get("engagement_score") or 0)
    if not facts.get("decision_maker_identified"):
        return "the decision-maker has not yet been identified"
    if recency < 40:
        return "the last contact is not recent"
    if engagement < 40:
        return "engagement is still limited"
    if not facts.get("demo_requested") and float(models.get("conversion_probability") or 0) < 0.55:
        return "no demo has been requested"
    return None


def _support_clause(facts: dict[str, Any], models: dict[str, Any]) -> str:
    parts: list[str] = []
    recency = float(models.get("recency_score") or 0)
    probability = float(models.get("conversion_probability") or 0)
    if recency >= 70:
        parts.append("recent engagement")
    if probability >= 0.55:
        parts.append("high conversion likelihood")
    if facts.get("demo_requested") and "high conversion likelihood" not in parts:
        parts.append("the recorded demo request")
    if not parts:
        return "the recorded CRM activity"
    if len(parts) == 1:
        return parts[0]
    return f"{parts[0]} and {parts[1]}"


def _sales_explanation(facts: dict[str, Any], models: dict[str, Any]) -> str:
    """2–3 salesperson sentences from supplied facts and model outputs only."""
    signals = _positive_signals(facts, models)
    probability = float(models.get("conversion_probability") or 0)
    if signals:
        if probability >= 0.55 or facts.get("demo_requested"):
            opening = f"This lead is worth following up with because {_join_reasons(signals)}."
        else:
            opening = f"This lead is a lower priority because {_join_reasons(signals)}."
    else:
        opening = "This lead is ranked from the supplied CRM activity and conversion model only."

    limit = _limitation(facts, models)
    if limit:
        return (
            f"{opening} Although {limit}, the recorded activity still explains why it sits "
            "where it does in the queue."
        )
    return f"{opening} The ranking reflects recorded CRM activity rather than an assumed conversation."


def _sales_rationale(facts: dict[str, Any], models: dict[str, Any], action: str) -> str:
    """2–3 salesperson sentences explaining the recommended next step."""
    signals = _positive_signals(facts, models)
    probability = float(models.get("conversion_probability") or 0)
    next_step = _ACTION_NEXT_STEP.get(action, action.lower())
    deprioritize = action in {"Nurture", "Do Not Prioritize"}

    if deprioritize:
        reasons = _join_reasons(signals) if signals else "conversion likelihood and engagement are limited"
        opening = f"This lead should not take scarce sales time right now because {reasons}."
    elif signals:
        opening = f"This lead is worth following up with because {_join_reasons(signals)}."
    else:
        opening = "This lead can stay in the working set based on the supplied CRM activity."

    limit = _limitation(facts, models)
    if limit and not deprioritize:
        return (
            f"{opening} Although {limit}, the {_support_clause(facts, models)} "
            f"support {next_step} as the next step."
        )
    if limit and deprioritize:
        return f"{opening} That limitation is why {next_step} is the recommended next step."
    if probability >= 0.55 or facts.get("demo_requested"):
        return f"{opening} Those supplied signals support {next_step} as the next step."
    return f"{opening} The recommended next step is therefore {next_step}."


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
        factors = list(models.get("priority_factors") or [])
        if not factors:
            factors = ["only supplied model outputs were available"]
        return {
            "summary": _sales_explanation(facts, models),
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
            "rationale": _sales_rationale(facts, models, action),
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
