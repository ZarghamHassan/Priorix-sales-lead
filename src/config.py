"""Project configuration and shared contracts.

Keep settings and data shapes in one place so CRM, models, scoring, LLM,
and the future LangGraph agent all speak the same language.

Nothing here trains a model, calls an LLM, or talks to a live CRM yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

PROJECT_NAME = "AI Sales-Lead Prioritization and Action Recommender"
PROJECT_PHASE = "0-architecture"

# Repository root (this file lives in src/)
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DATABASE_DIR = ROOT_DIR / "database"
MODELS_DIR = ROOT_DIR / "models"

# Default local SQLite CRM. Swap this path (or the backend) in Module 1
# without changing tool signatures.
SQLITE_PATH = DATABASE_DIR / "leads.db"

LeadStatus = Literal[
    "new",
    "contacted",
    "qualified",
    "proposal",
    "negotiation",
    "won",
    "lost",
]

RecommendedAction = Literal[
    "call",
    "email",
    "schedule_demo",
    "send_proposal",
    "nurture",
    "disqualify",
    "handoff",
]


@dataclass
class Lead:
    """Canonical lead record used across modules.

    Module 1 persists this shape. Later modules add scores and text
    without replacing the core identity fields.
    """

    lead_id: str
    company: str
    contact_name: str
    email: str
    industry: str
    company_size: int
    country: str
    source: str
    status: LeadStatus
    last_activity_days: int
    engagement_score: float
    estimated_deal_value: float
    notes: str = ""


@dataclass
class ConversionPrediction:
    """Output of Module 2 — a probability, not a decision."""

    lead_id: str
    conversion_probability: float
    model_version: str
    features_used: list[str] = field(default_factory=list)


@dataclass
class PriorityResult:
    """Output of Module 3 — rankable score plus the inputs that produced it."""

    lead_id: str
    priority_score: float
    conversion_probability: float
    estimated_deal_value: float
    recency_weight: float
    rationale_keys: list[str] = field(default_factory=list)


@dataclass
class Recommendation:
    """Output of Module 4 — explanation, next action, and optional outreach."""

    lead_id: str
    explanation: str
    recommended_action: RecommendedAction
    outreach_draft: str = ""


# ---------------------------------------------------------------------------
# Future LangGraph tool surface (contracts only — do not implement yet)
# ---------------------------------------------------------------------------
# The agent in Module 5 should call these capabilities as tools. Names are
# frozen early so each module can implement the body later without renaming.
#
#   get_lead(lead_id) -> Lead
#   search_leads(...) -> list[Lead]
#   get_customer_history(lead_id) -> list[dict]
#   predict_conversion(lead_id | Lead) -> ConversionPrediction
#   calculate_priority(lead, prediction) -> PriorityResult
#   explain_lead(lead, prediction, priority) -> str
#   recommend_action(lead, prediction, priority) -> RecommendedAction
#   generate_outreach(lead, action) -> str
#   update_lead(lead_id, fields) -> Lead
#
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
