"""MODULE 1 — validation and cleaning.

Invalid records are reported, not quietly rewritten. Type coercion from CSV
or SQLite into the Lead contract happens in ``Lead.from_mapping``; this
module only checks business rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from src.config import (
    DEFAULT_LEAD_COUNT,
    PROCESSED_LEADS_CSV,
    REFERENCE_DATE,
    Lead,
)
from src.data_generator import load_leads_csv, save_leads_csv

VALID_BUDGET_LEVELS = frozenset({"low", "medium", "high", "enterprise"})
VALID_INDUSTRIES = frozenset(
    {
        "SaaS",
        "Manufacturing",
        "Healthcare",
        "FinTech",
        "Retail",
        "Logistics",
        "Education",
        "Energy",
        "Professional Services",
        "Telecom",
    }
)


class LeadValidationError(ValueError):
    """Raised when a lead batch fails validation."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        message = "Lead validation failed:\n" + "\n".join(f"- {item}" for item in errors)
        super().__init__(message)


@dataclass
class ValidationReport:
    is_valid: bool
    record_count: int
    unique_lead_ids: int
    unique_company_names: int
    converted_count: int
    errors: list[str]

    def raise_if_invalid(self) -> None:
        if not self.is_valid:
            raise LeadValidationError(self.errors)


def default_processed_path() -> Path:
    return PROCESSED_LEADS_CSV


def _record_errors(lead: Lead, index: int) -> list[str]:
    label = f"row {index} ({lead.lead_id or 'missing-id'})"
    errors: list[str] = []

    if not lead.lead_id.strip():
        errors.append(f"{label}: lead_id is blank")
    if not lead.company_name.strip():
        errors.append(f"{label}: company_name is blank")
    if not lead.industry.strip():
        errors.append(f"{label}: industry is blank")
    if lead.industry not in VALID_INDUSTRIES:
        errors.append(f"{label}: unknown industry {lead.industry!r}")
    if not lead.location.strip():
        errors.append(f"{label}: location is blank")
    if lead.budget_level not in VALID_BUDGET_LEVELS:
        errors.append(f"{label}: budget_level must be one of {sorted(VALID_BUDGET_LEVELS)}")

    if lead.company_size < 0:
        errors.append(f"{label}: company_size is negative")
    if lead.annual_revenue_cr < 0:
        errors.append(f"{label}: annual_revenue_cr is negative")
    if lead.website_visits < 0:
        errors.append(f"{label}: website_visits is negative")
    if lead.emails_sent < 0:
        errors.append(f"{label}: emails_sent is negative")
    if lead.emails_opened < 0:
        errors.append(f"{label}: emails_opened is negative")
    if lead.previous_calls < 0:
        errors.append(f"{label}: previous_calls is negative")
    if lead.days_since_last_contact < 0:
        errors.append(f"{label}: days_since_last_contact is negative")

    if lead.emails_opened > lead.emails_sent:
        errors.append(
            f"{label}: emails_opened ({lead.emails_opened}) > emails_sent ({lead.emails_sent})"
        )
    if lead.converted not in (0, 1):
        errors.append(f"{label}: converted must be 0 or 1, got {lead.converted!r}")
    if not isinstance(lead.demo_requested, bool):
        errors.append(f"{label}: demo_requested must be boolean")
    if not isinstance(lead.decision_maker_identified, bool):
        errors.append(f"{label}: decision_maker_identified must be boolean")
    if not isinstance(lead.previous_conversion, bool):
        errors.append(f"{label}: previous_conversion must be boolean")

    if not isinstance(lead.lead_created_date, date):
        errors.append(f"{label}: lead_created_date is not a valid date")
    else:
        if lead.lead_created_date > REFERENCE_DATE:
            errors.append(f"{label}: lead_created_date {lead.lead_created_date} is in the future")
        age_days = (REFERENCE_DATE - lead.lead_created_date).days
        if lead.days_since_last_contact > age_days:
            errors.append(
                f"{label}: days_since_last_contact ({lead.days_since_last_contact}) "
                f"is greater than lead age ({age_days} days)"
            )
    return errors


def validate_leads(
    leads: list[Lead],
    expected_count: int | None = DEFAULT_LEAD_COUNT,
) -> ValidationReport:
    """Return a structured report. Does not change any lead."""
    errors: list[str] = []
    if expected_count is not None and len(leads) != expected_count:
        errors.append(f"expected {expected_count} leads, found {len(leads)}")

    ids = [lead.lead_id for lead in leads]
    companies = [lead.company_name for lead in leads]
    unique_ids = len(set(ids))
    unique_companies = len(set(companies))

    if unique_ids != len(ids):
        errors.append("lead_id values are not unique")
    if unique_companies != len(companies):
        errors.append("company_name values are not unique")

    for index, lead in enumerate(leads, start=1):
        errors.extend(_record_errors(lead, index))

    converted_count = sum(lead.converted for lead in leads)
    return ValidationReport(
        is_valid=len(errors) == 0,
        record_count=len(leads),
        unique_lead_ids=unique_ids,
        unique_company_names=unique_companies,
        converted_count=converted_count,
        errors=errors,
    )


def clean_leads(
    raw_path: Path,
    output_path: Path | None = None,
    expected_count: int | None = DEFAULT_LEAD_COUNT,
) -> Path:
    """Validate raw CSV and copy it to processed storage if it passes.

    Records are not imputed, clipped, or otherwise rewritten.
    """
    leads = load_leads_csv(raw_path)
    if not leads:
        raise LeadValidationError(["raw CSV contains no lead records"])
    report = validate_leads(leads, expected_count=expected_count)
    report.raise_if_invalid()
    return save_leads_csv(leads, output_path or PROCESSED_LEADS_CSV)
