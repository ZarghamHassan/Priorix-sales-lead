"""Public Module 4 tools: explain, recommend, and draft outreach."""

from __future__ import annotations

from typing import Any, Mapping

from src.config import Lead, Recommendation
from src.llm.brief import CRM_FACT_FIELDS, build_brief
from src.llm.client import LLMClient, LLMResponseError, get_client
from src.llm.prompts import (
    EXPLAIN_INSTRUCTIONS,
    OUTREACH_INSTRUCTIONS,
    RECOMMEND_INSTRUCTIONS,
    SYSTEM_GROUNDING,
    format_user_prompt,
)
from src.llm.schemas import ActionRecommendation, LeadExplanation, OutreachMessage

_MAX_VALIDATE_ATTEMPTS = 2


def _complete_validated(
    client: LLMClient,
    brief: dict[str, Any],
    instructions: str,
    parser,
):
    user = format_user_prompt(brief, instructions)
    last_error: Exception | None = None
    for _ in range(_MAX_VALIDATE_ATTEMPTS):
        try:
            payload = client.complete_json(SYSTEM_GROUNDING, user)
            return parser(payload)
        except (LLMResponseError, ValueError) as exc:
            last_error = exc
    raise LLMResponseError(f"Could not validate LLM output: {last_error}") from last_error


def explain_lead(
    lead: Lead | Mapping[str, Any],
    *,
    client: LLMClient | None = None,
    artifacts_dir=None,
) -> LeadExplanation:
    brief = build_brief(lead, artifacts_dir=artifacts_dir)
    return _complete_validated(
        client or get_client(),
        brief,
        EXPLAIN_INSTRUCTIONS,
        LeadExplanation.from_mapping,
    )


def recommend_action(
    lead: Lead | Mapping[str, Any],
    *,
    client: LLMClient | None = None,
    artifacts_dir=None,
) -> ActionRecommendation:
    brief = build_brief(lead, artifacts_dir=artifacts_dir)
    return _complete_validated(
        client or get_client(),
        brief,
        RECOMMEND_INSTRUCTIONS,
        ActionRecommendation.from_mapping,
    )


def generate_outreach(
    lead: Lead | Mapping[str, Any],
    *,
    recommended_action: str | None = None,
    client: LLMClient | None = None,
    artifacts_dir=None,
) -> OutreachMessage:
    action = recommended_action
    if action is None:
        action = recommend_action(lead, client=client, artifacts_dir=artifacts_dir).recommended_action
    brief = build_brief(lead, recommended_action=action, artifacts_dir=artifacts_dir)
    return _complete_validated(
        client or get_client(),
        brief,
        OUTREACH_INSTRUCTIONS,
        OutreachMessage.from_mapping,
    )


def advise_lead(
    lead: Lead | Mapping[str, Any],
    *,
    client: LLMClient | None = None,
    artifacts_dir=None,
) -> Recommendation:
    """Fill the canonical Recommendation contract using the three tools."""
    from models.preprocessing import coerce_lead

    record = coerce_lead(lead)
    explanation = explain_lead(record, client=client, artifacts_dir=artifacts_dir)
    action = recommend_action(record, client=client, artifacts_dir=artifacts_dir)
    outreach = generate_outreach(
        record,
        recommended_action=action.recommended_action,
        client=client,
        artifacts_dir=artifacts_dir,
    )
    return Recommendation(
        lead_id=record.lead_id,
        explanation=explanation.summary,
        recommended_action=action.recommended_action,
        outreach_draft=outreach.message,
        urgency=action.urgency,
        subject=outreach.subject,
        tone=outreach.tone,
    )


def assert_brief_has_only_known_facts(brief: dict[str, Any]) -> None:
    extra = set(brief["facts"]) - set(CRM_FACT_FIELDS)
    if extra:
        raise RuntimeError(f"LLM brief contains unexpected fact keys: {sorted(extra)}")
