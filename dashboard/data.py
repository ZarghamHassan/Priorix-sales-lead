"""Read-only dashboard data helpers. No scoring formulas live here."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import pandas as pd

from database.database import (
    count_leads,
    get_all_leads,
    get_lead_by_id,
    get_lead_insights,
    search_leads,
)
from models.predictor import predict_conversion
from src.config import DEFAULT_DAILY_CAPACITY, MODEL_ARTIFACTS_DIR
from src.llm.brief import crm_facts
from src.llm.client import LLMSettings
from src.llm.service import recommend_action
from src.priority_engine import calculate_priorities, email_open_rate, rank_leads
from src.bootstrap import ensure_crm


def llm_mode_label() -> str:
    return LLMSettings.from_env().mode.upper()


def model_name() -> str:
    path = MODEL_ARTIFACTS_DIR / "metadata.json"
    if not path.exists():
        return "unavailable"
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("model_name", "unavailable"))
    except json.JSONDecodeError:
        return "unavailable"


@lru_cache(maxsize=1)
def scored_table() -> pd.DataFrame:
    """Join CRM rows with Module 3 priority (uses Module 2 under the hood)."""
    ensure_crm()
    leads = get_all_leads()
    scored = calculate_priorities(leads)
    by_id = {item.lead_id: item for item in scored}
    rows = []
    for lead in leads:
        item = by_id[lead.lead_id]
        rows.append(
            {
                "lead_id": lead.lead_id,
                "company_name": lead.company_name,
                "industry": lead.industry,
                "location": lead.location,
                "company_size": lead.company_size,
                "annual_revenue_cr": lead.annual_revenue_cr,
                "budget_level": lead.budget_level,
                "decision_maker_identified": bool(lead.decision_maker_identified),
                "demo_requested": bool(lead.demo_requested),
                "website_visits": lead.website_visits,
                "emails_sent": lead.emails_sent,
                "emails_opened": lead.emails_opened,
                "email_open_rate": email_open_rate(lead.emails_opened, lead.emails_sent),
                "previous_calls": lead.previous_calls,
                "days_since_last_contact": lead.days_since_last_contact,
                "converted": int(lead.converted),
                "conversion_probability": item.conversion_probability,
                "priority_score": item.priority_score,
                "priority_category": item.priority_category,
                "deal_value_score": item.deal_value_score,
                "engagement_score": item.engagement_score,
                "recency_score": item.recency_score,
                "priority_factors": list(item.rationale_keys),
            }
        )
    return pd.DataFrame(rows)


def clear_data_cache() -> None:
    scored_table.cache_clear()


def kpis(frame: pd.DataFrame | None = None) -> dict[str, Any]:
    table = scored_table() if frame is None else frame
    total = int(len(table))
    converted = int(table["converted"].sum()) if total else 0
    return {
        "total_leads": total,
        "converted_leads": converted,
        "conversion_rate": (converted / total) if total else 0.0,
        "high_priority": int((table["priority_category"] == "HIGH").sum()) if total else 0,
        "medium_priority": int((table["priority_category"] == "MEDIUM").sum()) if total else 0,
        "low_priority": int((table["priority_category"] == "LOW").sum()) if total else 0,
        "predicted_conversions": float(table["conversion_probability"].sum()) if total else 0.0,
        "daily_capacity": DEFAULT_DAILY_CAPACITY,
        "crm_count": count_leads(),
        "model_name": model_name(),
        "llm_mode": llm_mode_label(),
    }


def top_priorities(limit: int | None = None) -> pd.DataFrame:
    table = scored_table()
    size = DEFAULT_DAILY_CAPACITY if limit is None else int(limit)
    ranked = table.sort_values(
        ["priority_score", "conversion_probability", "lead_id"],
        ascending=[False, False, True],
    ).head(size)
    ranked = ranked.copy()
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    ranked["stored_action"] = [
        (get_lead_insights(lead_id) or {}).get("recommended_action") or ""
        for lead_id in ranked["lead_id"]
    ]
    return ranked


def lead_detail(lead_id: str) -> dict[str, Any]:
    lead = get_lead_by_id(lead_id)
    if lead is None:
        raise KeyError(f"Unknown lead_id {lead_id}")
    table = scored_table()
    row = table.loc[table["lead_id"] == lead_id]
    if row.empty:
        raise KeyError(f"Lead {lead_id} is not in the scored table")
    record = row.iloc[0].to_dict()
    prediction = predict_conversion(lead)
    return {
        "facts": crm_facts(lead),
        "row": record,
        "prediction": prediction,
        "insights": get_lead_insights(lead_id) or {},
    }


def filter_leads(
    *,
    industry: str | None = None,
    location: str | None = None,
    budget_level: str | None = None,
    priority_category: str | None = None,
    demo_requested: bool | None = None,
    decision_maker_identified: bool | None = None,
    min_priority: float = 0.0,
    query: str = "",
) -> pd.DataFrame:
    table = scored_table()
    crm_hits = search_leads(
        industry=industry,
        location=location,
        budget_level=budget_level,
        demo_requested=demo_requested,
        decision_maker_identified=decision_maker_identified,
    )
    allowed = {lead.lead_id for lead in crm_hits}
    mask = table["lead_id"].isin(allowed) & (table["priority_score"] >= float(min_priority))
    if priority_category:
        mask &= table["priority_category"] == priority_category
    if query.strip():
        q = query.strip().lower()
        mask &= table["lead_id"].str.lower().str.contains(q, regex=False) | table[
            "company_name"
        ].str.lower().str.contains(q, regex=False)
    return table.loc[mask].sort_values("priority_score", ascending=False)


def prioritization_lead_snapshot(lead_id: str) -> dict[str, Any]:
    """Inspect one filtered lead using existing Module 2/3 scores and recommend_action."""
    detail = lead_detail(lead_id)
    lead = get_lead_by_id(lead_id)
    rec = recommend_action(lead)
    row = detail["row"]
    facts = detail["facts"]
    prediction = detail["prediction"]
    return {
        "lead_id": facts["lead_id"],
        "company_name": facts["company_name"],
        "industry": facts["industry"],
        "location": facts["location"],
        "budget_level": facts["budget_level"],
        "priority_score": float(row["priority_score"]),
        "priority_category": str(row["priority_category"]),
        "conversion_probability": float(prediction["probability"]),
        "engagement_score": float(row["engagement_score"]),
        "recency_score": float(row["recency_score"]),
        "recommended_action": rec.recommended_action,
    }


def agent_analyze_handoff(lead_id: str) -> dict[str, str]:
    """Map a selected lead onto the existing Agent task box. Does not run the graph."""
    if get_lead_by_id(lead_id) is None:
        raise KeyError(f"Unknown lead_id {lead_id}")
    return {
        "selected_lead_id": lead_id,
        "agent_task_input": (
            f"Analyze lead {lead_id} and tell me what the salesperson should do next."
        ),
        "nav": "AI Sales Agent",
    }


# Keep rank_leads import used as a sanity re-export for tests.
__all__ = [
    "scored_table",
    "kpis",
    "top_priorities",
    "lead_detail",
    "filter_leads",
    "prioritization_lead_snapshot",
    "agent_analyze_handoff",
    "clear_data_cache",
    "rank_leads",
]
