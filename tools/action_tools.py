"""Recording tool: human-approved write to lead_insights. No email send."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool
from langgraph.types import interrupt

from database.database import save_agent_recommendation


@tool
def record_agent_recommendation(
    lead_id: str,
    recommended_action: str,
    explanation_summary: str,
    outreach_message: str,
) -> dict[str, Any]:
    """Pause for human approval, then store the recommendation on lead_insights.

    Does not send email or change the canonical lead row. Approval values:
    APPROVE, CANCEL, or a dict with decision=EDIT and optional field overrides.
    """
    decision = interrupt(
        {
            "type": "approval",
            "lead": lead_id,
            "recommended_action": recommended_action,
            "explanation": explanation_summary,
            "outreach_draft": outreach_message,
            "prompt": "Record this recommendation? APPROVE / EDIT / CANCEL",
        }
    )

    action = "APPROVE"
    edits: dict[str, Any] = {}
    if isinstance(decision, str):
        action = decision.strip().upper()
    elif isinstance(decision, dict):
        action = str(decision.get("decision", "APPROVE")).strip().upper()
        edits = dict(decision.get("edits") or {})

    if action == "CANCEL":
        return {
            "status": "cancelled",
            "lead_id": lead_id,
            "recorded": False,
            "note": "Human cancelled. CRM insights were not updated.",
        }

    final_action = str(edits.get("recommended_action", recommended_action))
    final_explanation = str(edits.get("explanation_summary", explanation_summary))
    final_outreach = str(edits.get("outreach_message", outreach_message))

    stored = save_agent_recommendation(
        lead_id,
        explanation_summary=final_explanation,
        recommended_action=final_action,
        outreach_message=final_outreach,
    )
    return {
        "status": "recorded" if action != "EDIT" else "recorded_with_edits",
        "lead_id": lead_id,
        "recorded": True,
        "recommended_action": stored.get("recommended_action"),
    }
