"""CRM Management operations. Presentation stays in Streamlit; scoring stays in Modules 2–3."""

from __future__ import annotations

from datetime import date
from typing import Any, Mapping

from database.database import (
    clear_lead_insights,
    count_leads,
    delete_lead as db_delete_lead,
    get_lead_by_company_name,
    get_lead_by_id,
    insert_lead,
    next_lead_id,
    save_priority_insights,
    update_lead,
)
from models.predictor import predict_conversion
from src.bootstrap import initialize_crm
from src.config import REFERENCE_DATE, Lead
from src.data_cleaning import LeadValidationError, validate_leads
from src.priority_engine import calculate_priority

ADD_FIELDS = (
    "company_name",
    "industry",
    "location",
    "company_size",
    "annual_revenue_cr",
    "website_visits",
    "emails_sent",
    "emails_opened",
    "previous_calls",
    "demo_requested",
    "budget_level",
    "decision_maker_identified",
    "days_since_last_contact",
    "previous_conversion",
    "lead_created_date",
)


def _company_taken(company_name: str, *, exclude_lead_id: str | None = None) -> bool:
    found = get_lead_by_company_name(company_name)
    if found is None:
        return False
    if exclude_lead_id and found.lead_id == exclude_lead_id:
        return False
    return True


def add_lead(fields: Mapping[str, Any], *, converted: int = 0) -> Lead:
    """Create a lead with a generated id. Does not retrain the model."""
    company = str(fields.get("company_name") or "").strip()
    if not company:
        raise LeadValidationError(["company name is required"])
    if _company_taken(company):
        raise LeadValidationError([f"company name already exists: {company}"])

    lead_id = next_lead_id()
    if get_lead_by_id(lead_id) is not None:
        raise LeadValidationError([f"generated lead_id already exists: {lead_id}"])

    payload = {key: fields[key] for key in ADD_FIELDS if key in fields}
    payload["lead_id"] = lead_id
    payload["company_name"] = company
    payload["converted"] = converted
    if "lead_created_date" not in payload:
        payload["lead_created_date"] = REFERENCE_DATE
    lead = Lead.from_mapping(payload)
    validate_leads([lead], expected_count=1).raise_if_invalid()
    return insert_lead(lead)


def edit_lead(lead_id: str, fields: Mapping[str, Any]) -> Lead:
    """Update CRM fields, then drop stale insight rows for that lead."""
    current = get_lead_by_id(lead_id)
    if current is None:
        raise KeyError(f"No lead with id {lead_id!r}")
    if "company_name" in fields:
        company = str(fields["company_name"] or "").strip()
        if not company:
            raise LeadValidationError(["company name is required"])
        if _company_taken(company, exclude_lead_id=lead_id):
            raise LeadValidationError([f"company name already exists: {company}"])
    updated = update_lead(lead_id, dict(fields))
    clear_lead_insights(lead_id)
    return updated


def confirm_delete(lead_id: str, confirmed: bool) -> bool:
    """Delete only when confirmed=True. Cancel leaves CRM unchanged."""
    if not confirmed:
        return False
    db_delete_lead(lead_id)
    return True


def reset_demo_data() -> int:
    """Rebuild the seed-42 500-lead CRM via Module 1 generation."""
    return initialize_crm()


def score_lead(lead_id: str) -> dict[str, Any]:
    """Inference only: existing predict_conversion + calculate_priority."""
    lead = get_lead_by_id(lead_id)
    if lead is None:
        raise KeyError(f"No lead with id {lead_id!r}")
    prediction = predict_conversion(lead)
    priority = calculate_priority(lead, conversion_probability=prediction["probability"])
    save_priority_insights([priority])
    return {
        "lead_id": lead_id,
        "conversion_probability": prediction["probability"],
        "predicted_class": prediction["predicted_class"],
        "model_name": prediction["model_name"],
        "priority_score": priority.priority_score,
        "priority_category": priority.priority_category,
        "deal_value_score": priority.deal_value_score,
        "engagement_score": priority.engagement_score,
        "recency_score": priority.recency_score,
        "source": "Existing Module 2 model + Module 3 priority engine (no retraining).",
    }


def snapshot_crm() -> dict[str, int]:
    return {"lead_count": count_leads()}


def parse_created_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))
