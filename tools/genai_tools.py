"""Thin GenAI tools wrapping Module 4."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from database.database import get_lead_by_id
from src.llm.service import explain_lead as run_explain
from src.llm.service import generate_outreach as run_outreach
from src.llm.service import recommend_action as run_recommend


def _missing(lead_id: str) -> dict[str, Any]:
    return {"error": f"Unknown lead_id {lead_id}", "lead_id": lead_id}


@tool
def explain_lead(lead_id: str) -> dict[str, Any]:
    """Explain why a lead is ranked as it is, using Module 4 on CRM + model outputs."""
    lead = get_lead_by_id(lead_id)
    if lead is None:
        return _missing(lead_id)
    return run_explain(lead).to_dict()


@tool
def recommend_action(lead_id: str) -> dict[str, Any]:
    """Recommend the next allowed sales action using Module 4. Does not invent CRM facts."""
    lead = get_lead_by_id(lead_id)
    if lead is None:
        return _missing(lead_id)
    payload = run_recommend(lead).to_dict()
    payload["lead_id"] = lead_id
    return payload


@tool
def generate_outreach(lead_id: str) -> dict[str, Any]:
    """Draft outreach from verified CRM facts only. Does not send email."""
    lead = get_lead_by_id(lead_id)
    if lead is None:
        return _missing(lead_id)
    payload = run_outreach(lead).to_dict()
    payload["lead_id"] = lead_id
    return payload
