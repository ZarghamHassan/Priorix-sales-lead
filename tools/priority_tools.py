"""Thin priority tools wrapping Module 3."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from database.database import get_all_leads, get_lead_by_id
from src.config import DEFAULT_DAILY_CAPACITY
from src.priority_engine import calculate_priority as run_priority
from src.priority_engine import rank_leads


@tool
def calculate_priority(lead_id: str) -> dict[str, Any]:
    """Calculate the deterministic Module 3 business priority for one lead."""
    lead = get_lead_by_id(lead_id)
    if lead is None:
        return {"error": f"Unknown lead_id {lead_id}", "lead_id": lead_id}
    result = run_priority(lead)
    return result.to_dict()


@tool
def rank_top_leads(limit: int = DEFAULT_DAILY_CAPACITY) -> dict[str, Any]:
    """Rank the CRM with Module 3. Use this before any GenAI when prioritizing many leads."""
    size = DEFAULT_DAILY_CAPACITY if limit is None else int(limit)
    ranked = rank_leads(get_all_leads(), limit=size)
    rows = []
    for item in ranked:
        lead = get_lead_by_id(item.lead_id)
        rows.append(
            {
                "lead_id": item.lead_id,
                "company_name": lead.company_name if lead else None,
                "conversion_probability": item.conversion_probability,
                "priority_score": item.priority_score,
                "priority_category": item.priority_category,
                "deal_value_score": item.deal_value_score,
                "engagement_score": item.engagement_score,
                "recency_score": item.recency_score,
            }
        )
    return {"limit": size, "count": len(rows), "leads": rows}
