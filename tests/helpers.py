"""Shared fixtures for Module 1 tests."""

from __future__ import annotations

from datetime import date

from src.config import Lead


def sample_lead(**overrides) -> Lead:
    values = dict(
        lead_id="LD-9999",
        company_name="Sample Robotics Pvt Ltd",
        industry="SaaS",
        location="Bengaluru, India",
        company_size=120,
        annual_revenue_cr=18.5,
        website_visits=22,
        emails_sent=8,
        emails_opened=5,
        previous_calls=2,
        demo_requested=True,
        budget_level="medium",
        decision_maker_identified=True,
        days_since_last_contact=12,
        previous_conversion=False,
        lead_created_date=date(2026, 3, 1),
        converted=0,
    )
    values.update(overrides)
    return Lead(**values)
