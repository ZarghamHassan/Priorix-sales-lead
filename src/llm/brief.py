"""Pack CRM + Module 2 + Module 3 into an LLM brief. No invented fields."""

from __future__ import annotations

from typing import Any, Mapping

from models.predictor import get_prediction_factors, predict_conversion
from models.preprocessing import coerce_lead
from src.config import Lead
from src.priority_engine import calculate_priority, email_open_rate

CRM_FACT_FIELDS = (
    "lead_id",
    "company_name",
    "industry",
    "location",
    "company_size",
    "annual_revenue_cr",
    "website_visits",
    "emails_sent",
    "emails_opened",
    "email_open_rate",
    "previous_calls",
    "demo_requested",
    "budget_level",
    "decision_maker_identified",
    "days_since_last_contact",
)

UNAVAILABLE_ITEMS = (
    "decision-maker name",
    "direct phone or personal email of a buyer",
    "product catalog and feature list",
    "pricing",
    "competitors",
    "prior conversation transcripts",
    "stated customer pain points",
    "commitments or promises already made",
)


def crm_facts(lead: Lead) -> dict[str, Any]:
    return {
        "lead_id": lead.lead_id,
        "company_name": lead.company_name,
        "industry": lead.industry,
        "location": lead.location,
        "company_size": lead.company_size,
        "annual_revenue_cr": lead.annual_revenue_cr,
        "website_visits": lead.website_visits,
        "emails_sent": lead.emails_sent,
        "emails_opened": lead.emails_opened,
        "email_open_rate": round(email_open_rate(lead.emails_opened, lead.emails_sent), 4),
        "previous_calls": lead.previous_calls,
        "demo_requested": bool(lead.demo_requested),
        "budget_level": lead.budget_level,
        "decision_maker_identified": bool(lead.decision_maker_identified),
        "days_since_last_contact": lead.days_since_last_contact,
    }


def build_brief(
    lead: Lead | Mapping[str, Any],
    *,
    recommended_action: str | None = None,
    artifacts_dir=None,
) -> dict[str, Any]:
    record = coerce_lead(lead)
    prediction = predict_conversion(record, artifacts_dir=artifacts_dir)
    factors = get_prediction_factors(record, artifacts_dir=artifacts_dir)
    priority = calculate_priority(
        record,
        conversion_probability=float(prediction["probability"]),
        artifacts_dir=artifacts_dir,
    )
    model_outputs: dict[str, Any] = {
        "conversion_probability": prediction["probability"],
        "predicted_class": prediction["predicted_class"],
        "model_name": prediction["model_name"],
        "prediction_factor_kind": factors.get("factor_kind"),
        "prediction_factors": factors.get("factors", []),
        "deal_value_score": priority.deal_value_score,
        "engagement_score": priority.engagement_score,
        "recency_score": priority.recency_score,
        "priority_score": priority.priority_score,
        "priority_category": priority.priority_category,
        "priority_factors": list(priority.rationale_keys),
        "data_note": "Synthetic MBA demo CRM and a model trained on that synthetic label.",
    }
    if recommended_action is not None:
        model_outputs["recommended_action"] = recommended_action
    return {
        "lead": record,
        "facts": crm_facts(record),
        "model_outputs": model_outputs,
        "unavailable": list(UNAVAILABLE_ITEMS),
        "prediction": prediction,
        "priority": priority,
    }
