"""Project configuration and shared contracts.

Keep settings and data shapes in one place so CRM, models, scoring, LLM,
and the future LangGraph agent all speak the same language.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal, Mapping

PROJECT_NAME = "AI Sales-Lead Prioritization and Action Recommender"
PROJECT_PHASE = "6-dashboard"

# Repository root (this file lives in src/)
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DATABASE_DIR = ROOT_DIR / "database"
MODELS_DIR = ROOT_DIR / "models"
MODEL_ARTIFACTS_DIR = MODELS_DIR / "artifacts"

RAW_LEADS_CSV = DATA_RAW_DIR / "leads.csv"
PROCESSED_LEADS_CSV = DATA_PROCESSED_DIR / "leads.csv"
SQLITE_PATH = DATABASE_DIR / "crm.db"

DEFAULT_LEAD_COUNT = 500
DEFAULT_SEED = 42
# Frozen "today" so generated dates stay stable across runs.
REFERENCE_DATE = date(2026, 9, 20)

LLM_MODE_DEFAULT = "mock"
LLM_PROVIDER_DEFAULT = "openai"
LLM_MODEL_DEFAULT = "gpt-4o-mini"
LLM_TEMPERATURE = 0.2
LLM_MAX_RETRIES = 2
ENV_FILE = ROOT_DIR / ".env"

BudgetLevel = Literal["low", "medium", "high", "enterprise"]

LeadStatus = Literal[
    "new",
    "contacted",
    "qualified",
    "proposal",
    "negotiation",
    "won",
    "lost",
]

ALLOWED_ACTIONS = (
    "Schedule Demo",
    "Call Today",
    "Send Personalized Email",
    "Follow Up",
    "Send Proposal Follow Up",
    "Nurture",
    "Do Not Prioritize",
    "Senior Salesperson Review",
)

RecommendedAction = Literal[
    "Schedule Demo",
    "Call Today",
    "Send Personalized Email",
    "Follow Up",
    "Send Proposal Follow Up",
    "Nurture",
    "Do Not Prioritize",
    "Senior Salesperson Review",
]


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(int(value))
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot interpret boolean value: {value!r}")


def _as_int(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid integer field value.")
    return int(value)


def _as_float(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid float field value.")
    return float(value)


def _as_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value.strip())
    raise ValueError(f"Cannot interpret date value: {value!r}")


def _as_converted(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    converted = int(value)
    if converted not in (0, 1):
        raise ValueError(f"converted must be 0 or 1, got {value!r}")
    return converted


@dataclass
class Lead:
    """Canonical CRM lead record used across every module.

    Module 1 persists this shape. Later modules add scores and text in a
    separate ``lead_insights`` table rather than competing lead classes.
    """

    lead_id: str
    company_name: str
    industry: str
    location: str
    company_size: int
    annual_revenue_cr: float
    website_visits: int
    emails_sent: int
    emails_opened: int
    previous_calls: int
    demo_requested: bool
    budget_level: str
    decision_maker_identified: bool
    days_since_last_contact: int
    previous_conversion: bool
    lead_created_date: date
    converted: int

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "Lead":
        """Build a Lead from a CSV row or SQLite mapping."""
        return cls(
            lead_id=str(row["lead_id"]).strip(),
            company_name=str(row["company_name"]).strip(),
            industry=str(row["industry"]).strip(),
            location=str(row["location"]).strip(),
            company_size=_as_int(row["company_size"]),
            annual_revenue_cr=_as_float(row["annual_revenue_cr"]),
            website_visits=_as_int(row["website_visits"]),
            emails_sent=_as_int(row["emails_sent"]),
            emails_opened=_as_int(row["emails_opened"]),
            previous_calls=_as_int(row["previous_calls"]),
            demo_requested=_as_bool(row["demo_requested"]),
            budget_level=str(row["budget_level"]).strip().lower(),
            decision_maker_identified=_as_bool(row["decision_maker_identified"]),
            days_since_last_contact=_as_int(row["days_since_last_contact"]),
            previous_conversion=_as_bool(row["previous_conversion"]),
            lead_created_date=_as_date(row["lead_created_date"]),
            converted=_as_converted(row["converted"]),
        )

    def to_csv_row(self) -> dict[str, str]:
        return {
            "lead_id": self.lead_id,
            "company_name": self.company_name,
            "industry": self.industry,
            "location": self.location,
            "company_size": str(self.company_size),
            "annual_revenue_cr": f"{self.annual_revenue_cr:.2f}",
            "website_visits": str(self.website_visits),
            "emails_sent": str(self.emails_sent),
            "emails_opened": str(self.emails_opened),
            "previous_calls": str(self.previous_calls),
            "demo_requested": "1" if self.demo_requested else "0",
            "budget_level": self.budget_level,
            "decision_maker_identified": "1" if self.decision_maker_identified else "0",
            "days_since_last_contact": str(self.days_since_last_contact),
            "previous_conversion": "1" if self.previous_conversion else "0",
            "lead_created_date": self.lead_created_date.isoformat(),
            "converted": str(self.converted),
        }

    def to_db_params(self) -> dict[str, Any]:
        row = self.to_csv_row()
        return {
            **row,
            "company_size": self.company_size,
            "annual_revenue_cr": round(self.annual_revenue_cr, 2),
            "website_visits": self.website_visits,
            "emails_sent": self.emails_sent,
            "emails_opened": self.emails_opened,
            "previous_calls": self.previous_calls,
            "demo_requested": int(self.demo_requested),
            "decision_maker_identified": int(self.decision_maker_identified),
            "days_since_last_contact": self.days_since_last_contact,
            "previous_conversion": int(self.previous_conversion),
            "converted": int(self.converted),
        }


LEAD_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(Lead))
UPDATABLE_LEAD_FIELDS = frozenset(name for name in LEAD_FIELDS if name != "lead_id")

# ---------------------------------------------------------------------------
# Module 3 — priority weights and caps (single source of truth)
# ---------------------------------------------------------------------------
# Frozen from the seed-42 500-lead CRM so a single outlier cannot dominate
# and so a one-lead score does not depend on whoever else is in the batch.
PRIORITY_WEIGHTS = {
    "conversion": 0.50,
    "deal_value": 0.20,
    "engagement": 0.15,
    "recency": 0.15,
}

PRIORITY_CATEGORY_THRESHOLDS = {
    "HIGH": 80.0,  # 80–100
    "MEDIUM": 50.0,  # 50–79.99; below MEDIUM is LOW
}

DEFAULT_DAILY_CAPACITY = 10

# Deal-value proxy: annual_revenue_cr, winsorized min-max using ~p5–p95.
DEAL_VALUE_CLIP_LOW_CR = 5.0
DEAL_VALUE_CLIP_HIGH_CR = 1300.0

# Engagement raw-count caps (~p95 of the synthetic CRM).
ENGAGEMENT_VISIT_CAP = 40.0
ENGAGEMENT_EMAILS_OPENED_CAP = 12.0
ENGAGEMENT_CALLS_CAP = 8.0
ENGAGEMENT_COMPONENT_WEIGHTS = {
    "website_visits": 0.20,
    "email_open_rate": 0.20,
    "emails_opened": 0.15,
    "previous_calls": 0.15,
    "demo_requested": 0.15,
    "decision_maker_identified": 0.15,
}

# Recency: 0 days since contact -> 100; RECENCY_HORIZON_DAYS or more -> 0.
RECENCY_HORIZON_DAYS = 120

# Structured fact labels (not salesperson prose) for Module 4.
PRIORITY_FACTOR_THRESHOLDS = {
    "high": 70.0,
    "low": 40.0,
}


@dataclass
class ConversionPrediction:
    """Output of Module 2 — a probability, not a decision."""

    lead_id: str
    conversion_probability: float
    model_version: str
    features_used: list[str] = field(default_factory=list)


@dataclass
class PriorityResult:
    """Output of Module 3 — transparent, rankable business priority.

    Component scores are 0–100. ``conversion_probability`` stays on 0–1
    so it matches Module 2. ``estimated_deal_value`` is the raw revenue
    proxy (crore INR). ``recency_weight`` is the 0–100 recency score
    under the original field name.
    """

    lead_id: str
    priority_score: float
    conversion_probability: float
    estimated_deal_value: float
    recency_weight: float
    deal_value_score: float
    engagement_score: float
    recency_score: float
    priority_category: str
    conversion_probability_score: float
    rationale_keys: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "lead_id": self.lead_id,
            "conversion_probability": self.conversion_probability,
            "deal_value_score": self.deal_value_score,
            "engagement_score": self.engagement_score,
            "recency_score": self.recency_score,
            "priority_score": self.priority_score,
            "priority_category": self.priority_category,
            "top_factors": list(self.rationale_keys),
        }


@dataclass
class Recommendation:
    """Aggregate Module 4 view for a later agent tool surface."""

    lead_id: str
    explanation: str
    recommended_action: RecommendedAction
    outreach_draft: str = ""
    urgency: str = ""
    subject: str = ""
    tone: str = "professional"


# ---------------------------------------------------------------------------
# Future LangGraph tool surface (contracts only — do not implement as tools)
# ---------------------------------------------------------------------------
# Module 1 implements the CRM functions that those tools will wrap later:
# get_lead_by_id, search_leads, update_lead. Agent wrappers stay in tools/.
FUTURE_AGENT_TOOLS = (
    "get_lead",
    "search_leads",
    "get_customer_history",
    "predict_conversion",
    "calculate_priority",
    "explain_lead",
    "recommend_action",
    "generate_outreach",
    "update_lead",
)
