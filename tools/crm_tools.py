"""Thin CRM tools for the LangGraph sales agent."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from database.database import get_lead_by_id, search_leads as crm_search
from src.llm.brief import crm_facts
from src.priority_engine import email_open_rate


def _missing(lead_id: str) -> dict[str, Any]:
    return {"error": f"Unknown lead_id {lead_id}", "lead_id": lead_id}


@tool
def get_lead(lead_id: str) -> dict[str, Any]:
    """Retrieve one CRM lead by id. Returns an error if the id does not exist. Never invent a lead."""
    lead = get_lead_by_id(lead_id)
    if lead is None:
        return _missing(lead_id)
    facts = crm_facts(lead)
    facts["budget_level"] = lead.budget_level
    return facts


@tool
def search_leads(
    industry: str | None = None,
    location: str | None = None,
    budget_level: str | None = None,
    demo_requested: bool | None = None,
    limit: int = 25,
) -> dict[str, Any]:
    """Search CRM leads with optional filters. Use rank_top_leads for today's queue, not a full dump."""
    matches = crm_search(
        industry=industry,
        location=location,
        budget_level=budget_level,
        demo_requested=demo_requested,
    )
    capped = matches[: max(0, int(limit))]
    return {
        "count": len(capped),
        "total_matches": len(matches),
        "leads": [
            {
                "lead_id": lead.lead_id,
                "company_name": lead.company_name,
                "industry": lead.industry,
                "budget_level": lead.budget_level,
                "demo_requested": lead.demo_requested,
            }
            for lead in capped
        ],
    }


@tool
def get_customer_history(lead_id: str) -> dict[str, Any]:
    """Return recorded CRM activity for a lead. This CRM has no conversation transcripts."""
    lead = get_lead_by_id(lead_id)
    if lead is None:
        return _missing(lead_id)
    return {
        "lead_id": lead.lead_id,
        "emails_sent": lead.emails_sent,
        "emails_opened": lead.emails_opened,
        "email_open_rate": round(email_open_rate(lead.emails_opened, lead.emails_sent), 4),
        "previous_calls": lead.previous_calls,
        "demo_requested": lead.demo_requested,
        "days_since_last_contact": lead.days_since_last_contact,
        "note": "No conversation transcripts, buyer names, or prior promises are stored.",
    }
