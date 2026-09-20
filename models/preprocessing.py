"""Feature frame + sklearn preprocessing for conversion prediction.

Excluded from the model (leakage / identifiers):
    lead_id, company_name, converted
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import REFERENCE_DATE, Lead

EXCLUDED_FIELDS = ("lead_id", "company_name", "converted")

CATEGORICAL_FEATURES = (
    "industry",
    "location",
    "budget_level",
)

BOOLEAN_FEATURES = (
    "demo_requested",
    "decision_maker_identified",
    "previous_conversion",
)

NUMERIC_FEATURES = (
    "company_size",
    "annual_revenue_cr",
    "website_visits",
    "emails_sent",
    "emails_opened",
    "previous_calls",
    "days_since_last_contact",
    "lead_age_days",
    "email_open_rate",
)

# Booleans are stored as 0/1 and scaled with the numeric block.
NUMERIC_MODEL_FEATURES = NUMERIC_FEATURES + BOOLEAN_FEATURES

FEATURE_COLUMNS = NUMERIC_MODEL_FEATURES + CATEGORICAL_FEATURES


def coerce_lead(lead: Lead | Mapping[str, Any]) -> Lead:
    """Accept a Lead or mapping. ``converted`` is not required for scoring."""
    if isinstance(lead, Lead):
        return lead
    row = dict(lead)
    if "converted" not in row:
        row["converted"] = 0
    return Lead.from_mapping(row)


def lead_to_feature_row(lead: Lead | Mapping[str, Any]) -> dict[str, Any]:
    record = coerce_lead(lead)
    emails_sent = int(record.emails_sent)
    open_rate = (record.emails_opened / emails_sent) if emails_sent else 0.0
    return {
        "company_size": record.company_size,
        "annual_revenue_cr": record.annual_revenue_cr,
        "website_visits": record.website_visits,
        "emails_sent": record.emails_sent,
        "emails_opened": record.emails_opened,
        "previous_calls": record.previous_calls,
        "days_since_last_contact": record.days_since_last_contact,
        "lead_age_days": (REFERENCE_DATE - record.lead_created_date).days,
        "email_open_rate": open_rate,
        "demo_requested": int(record.demo_requested),
        "decision_maker_identified": int(record.decision_maker_identified),
        "previous_conversion": int(record.previous_conversion),
        "industry": record.industry,
        "location": record.location,
        "budget_level": record.budget_level,
    }


def leads_to_frame(leads: Sequence[Lead | Mapping[str, Any]]) -> pd.DataFrame:
    """Build the model feature table. Identifiers and labels are not included."""
    frame = pd.DataFrame([lead_to_feature_row(lead) for lead in leads], columns=list(FEATURE_COLUMNS))
    return frame


def labels_from_leads(leads: Sequence[Lead]) -> pd.Series:
    return pd.Series([int(lead.converted) for lead in leads], name="converted")


def build_preprocessor() -> ColumnTransformer:
    """Scale numerics; one-hot categoricals; ignore unseen category levels."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, list(NUMERIC_MODEL_FEATURES)),
            ("cat", categorical, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def pretty_feature_name(raw_name: str) -> str:
    """Turn ColumnTransformer names into short labels for PPT / factors."""
    name = raw_name
    if name.startswith("num__"):
        name = name[len("num__") :]
    elif name.startswith("cat__"):
        name = name[len("cat__") :]
        for prefix in CATEGORICAL_FEATURES:
            token = f"{prefix}_"
            if name.startswith(token):
                return f"{prefix}={name[len(token):]}"
    return name
