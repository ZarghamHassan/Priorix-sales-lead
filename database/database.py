"""MODULE 1 — SQLite CRM.

``leads`` is the source of truth for CRM fields. Future AI outputs
(predicted_probability, priority_score, explanation, recommended action,
generated message) belong in ``lead_insights`` so scoring never overwrites
the original lead row.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from src.config import SQLITE_PATH, UPDATABLE_LEAD_FIELDS, Lead, PriorityResult
from src.data_cleaning import validate_leads

LEADS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS leads (
    lead_id TEXT PRIMARY KEY,
    company_name TEXT NOT NULL UNIQUE,
    industry TEXT NOT NULL,
    location TEXT NOT NULL,
    company_size INTEGER NOT NULL,
    annual_revenue_cr REAL NOT NULL,
    website_visits INTEGER NOT NULL,
    emails_sent INTEGER NOT NULL,
    emails_opened INTEGER NOT NULL,
    previous_calls INTEGER NOT NULL,
    demo_requested INTEGER NOT NULL CHECK (demo_requested IN (0, 1)),
    budget_level TEXT NOT NULL,
    decision_maker_identified INTEGER NOT NULL
        CHECK (decision_maker_identified IN (0, 1)),
    days_since_last_contact INTEGER NOT NULL,
    previous_conversion INTEGER NOT NULL CHECK (previous_conversion IN (0, 1)),
    lead_created_date TEXT NOT NULL,
    converted INTEGER NOT NULL CHECK (converted IN (0, 1))
);
"""

LEAD_INSIGHTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS lead_insights (
    lead_id TEXT PRIMARY KEY,
    predicted_probability REAL,
    priority_score REAL,
    deal_value_score REAL,
    engagement_score REAL,
    recency_score REAL,
    priority_category TEXT,
    ai_explanation TEXT,
    recommended_action TEXT,
    generated_message TEXT,
    model_version TEXT,
    updated_at TEXT,
    FOREIGN KEY (lead_id) REFERENCES leads(lead_id)
);
"""

INSIGHT_EXTRA_COLUMNS = (
    ("deal_value_score", "REAL"),
    ("engagement_score", "REAL"),
    ("recency_score", "REAL"),
    ("priority_category", "TEXT"),
)

INSERT_LEAD_SQL = """
INSERT INTO leads (
    lead_id, company_name, industry, location, company_size, annual_revenue_cr,
    website_visits, emails_sent, emails_opened, previous_calls, demo_requested,
    budget_level, decision_maker_identified, days_since_last_contact,
    previous_conversion, lead_created_date, converted
) VALUES (
    :lead_id, :company_name, :industry, :location, :company_size, :annual_revenue_cr,
    :website_visits, :emails_sent, :emails_opened, :previous_calls, :demo_requested,
    :budget_level, :decision_maker_identified, :days_since_last_contact,
    :previous_conversion, :lead_created_date, :converted
);
"""


def get_db_path(db_path: Path | None = None) -> Path:
    return Path(db_path) if db_path is not None else SQLITE_PATH


@contextmanager
def connect(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(db_path: Path | None = None, reset: bool = False) -> Path:
    """Create CRM tables. ``reset=True`` drops existing Module 1 tables."""
    path = get_db_path(db_path)
    with connect(path) as connection:
        if reset:
            connection.execute("DROP TABLE IF EXISTS lead_insights")
            connection.execute("DROP TABLE IF EXISTS leads")
        connection.execute(LEADS_TABLE_SQL)
        connection.execute(LEAD_INSIGHTS_TABLE_SQL)
        _ensure_insight_columns(connection)
    return path


def _ensure_insight_columns(connection: sqlite3.Connection) -> None:
    existing = {row[1] for row in connection.execute("PRAGMA table_info(lead_insights)")}
    for name, col_type in INSIGHT_EXTRA_COLUMNS:
        if name not in existing:
            connection.execute(f"ALTER TABLE lead_insights ADD COLUMN {name} {col_type}")


def _row_to_lead(row: Mapping[str, Any]) -> Lead:
    return Lead.from_mapping(row)


def insert_leads(leads: list[Lead], db_path: Path | None = None) -> int:
    """Insert validated leads. Does not invent or hard-code records."""
    report = validate_leads(leads, expected_count=len(leads))
    report.raise_if_invalid()
    with connect(db_path) as connection:
        connection.executemany(INSERT_LEAD_SQL, [lead.to_db_params() for lead in leads])
    return len(leads)


def count_leads(db_path: Path | None = None) -> int:
    with connect(db_path) as connection:
        row = connection.execute("SELECT COUNT(*) AS n FROM leads").fetchone()
    return int(row["n"])


def get_all_leads(db_path: Path | None = None) -> list[Lead]:
    with connect(db_path) as connection:
        rows = connection.execute("SELECT * FROM leads ORDER BY lead_id").fetchall()
    return [_row_to_lead(row) for row in rows]


def get_lead_by_id(lead_id: str, db_path: Path | None = None) -> Lead | None:
    with connect(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM leads WHERE lead_id = ?",
            (lead_id,),
        ).fetchone()
    return _row_to_lead(row) if row is not None else None


def search_leads(
    *,
    industry: str | None = None,
    location: str | None = None,
    budget_level: str | None = None,
    converted: int | None = None,
    demo_requested: bool | None = None,
    decision_maker_identified: bool | None = None,
    company_name: str | None = None,
    lead_id: str | None = None,
    min_company_size: int | None = None,
    max_days_since_last_contact: int | None = None,
    db_path: Path | None = None,
) -> list[Lead]:
    """Filter leads with AND semantics. All parameters are optional."""
    clauses: list[str] = []
    params: list[Any] = []

    if lead_id is not None:
        clauses.append("lead_id = ?")
        params.append(lead_id)
    if industry is not None:
        clauses.append("industry = ?")
        params.append(industry)
    if location is not None:
        clauses.append("location = ?")
        params.append(location)
    if budget_level is not None:
        clauses.append("budget_level = ?")
        params.append(budget_level)
    if converted is not None:
        clauses.append("converted = ?")
        params.append(int(converted))
    if demo_requested is not None:
        clauses.append("demo_requested = ?")
        params.append(int(demo_requested))
    if decision_maker_identified is not None:
        clauses.append("decision_maker_identified = ?")
        params.append(int(decision_maker_identified))
    if company_name is not None:
        clauses.append("company_name LIKE ?")
        params.append(f"%{company_name}%")
    if min_company_size is not None:
        clauses.append("company_size >= ?")
        params.append(min_company_size)
    if max_days_since_last_contact is not None:
        clauses.append("days_since_last_contact <= ?")
        params.append(max_days_since_last_contact)

    sql = "SELECT * FROM leads"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY lead_id"

    with connect(db_path) as connection:
        rows = connection.execute(sql, params).fetchall()
    return [_row_to_lead(row) for row in rows]


def update_lead(
    lead_id: str,
    fields: Mapping[str, Any],
    db_path: Path | None = None,
) -> Lead:
    """Update selected CRM columns. Unknown keys are rejected."""
    if "lead_id" in fields:
        raise ValueError("lead_id cannot be updated")
    unknown = [key for key in fields if key not in UPDATABLE_LEAD_FIELDS]
    if unknown:
        raise ValueError(f"Cannot update unknown fields: {unknown}")
    if not fields:
        raise ValueError("update_lead requires at least one field")

    current = get_lead_by_id(lead_id, db_path=db_path)
    if current is None:
        raise KeyError(f"No lead with id {lead_id!r}")

    merged = current.to_csv_row()
    merged.update({key: fields[key] for key in fields})
    updated = Lead.from_mapping(merged)
    report = validate_leads([updated], expected_count=1)
    report.raise_if_invalid()

    assignments = ", ".join(f"{name} = :{name}" for name in fields)
    params = updated.to_db_params()
    params["lead_id"] = lead_id

    with connect(db_path) as connection:
        connection.execute(
            f"UPDATE leads SET {assignments} WHERE lead_id = :lead_id",
            params,
        )
    refreshed = get_lead_by_id(lead_id, db_path=db_path)
    if refreshed is None:
        raise RuntimeError(f"Lead {lead_id} disappeared after update")
    return refreshed


def next_lead_id(db_path: Path | None = None) -> str:
    """Allocate the next LD-NNNN identifier from existing CRM ids."""
    with connect(db_path) as connection:
        rows = connection.execute("SELECT lead_id FROM leads").fetchall()
    max_n = 0
    for row in rows:
        text = str(row["lead_id"])
        if text.startswith("LD-") and text[3:].isdigit():
            max_n = max(max_n, int(text[3:]))
    return f"LD-{max_n + 1:04d}"


def get_lead_by_company_name(company_name: str, db_path: Path | None = None) -> Lead | None:
    with connect(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM leads WHERE lower(company_name) = lower(?) LIMIT 1",
            (company_name.strip(),),
        ).fetchone()
    return _row_to_lead(row) if row is not None else None


def insert_lead(lead: Lead, db_path: Path | None = None) -> Lead:
    """Insert one validated lead. Lead ids are not accepted from callers who skip next_lead_id."""
    insert_leads([lead], db_path=db_path)
    stored = get_lead_by_id(lead.lead_id, db_path=db_path)
    if stored is None:
        raise RuntimeError(f"Lead {lead.lead_id} was not stored")
    return stored


def clear_lead_insights(lead_id: str, db_path: Path | None = None) -> None:
    """Drop stored prediction/priority/GenAI rows for one lead."""
    with connect(db_path) as connection:
        connection.execute("DELETE FROM lead_insights WHERE lead_id = ?", (lead_id,))


def delete_lead(lead_id: str, db_path: Path | None = None) -> str:
    """Remove a lead and its insight row. Raises KeyError if missing."""
    if get_lead_by_id(lead_id, db_path=db_path) is None:
        raise KeyError(f"No lead with id {lead_id!r}")
    with connect(db_path) as connection:
        connection.execute("DELETE FROM lead_insights WHERE lead_id = ?", (lead_id,))
        connection.execute("DELETE FROM leads WHERE lead_id = ?", (lead_id,))
    return lead_id


UPSERT_INSIGHT_SQL = """
INSERT INTO lead_insights (
    lead_id,
    predicted_probability,
    priority_score,
    deal_value_score,
    engagement_score,
    recency_score,
    priority_category,
    model_version
) VALUES (
    :lead_id,
    :predicted_probability,
    :priority_score,
    :deal_value_score,
    :engagement_score,
    :recency_score,
    :priority_category,
    :model_version
)
ON CONFLICT(lead_id) DO UPDATE SET
    predicted_probability = excluded.predicted_probability,
    priority_score = excluded.priority_score,
    deal_value_score = excluded.deal_value_score,
    engagement_score = excluded.engagement_score,
    recency_score = excluded.recency_score,
    priority_category = excluded.priority_category,
    model_version = excluded.model_version
"""


def save_priority_insights(
    results: Sequence[PriorityResult],
    db_path: Path | None = None,
    model_version: str = "module3-priority-v1",
) -> int:
    """Write Module 2/3 scores into lead_insights. Does not touch leads."""
    if not results:
        return 0
    initialize_database(db_path, reset=False)
    payload = [
        {
            "lead_id": row.lead_id,
            "predicted_probability": row.conversion_probability,
            "priority_score": row.priority_score,
            "deal_value_score": row.deal_value_score,
            "engagement_score": row.engagement_score,
            "recency_score": row.recency_score,
            "priority_category": row.priority_category,
            "model_version": model_version,
        }
        for row in results
    ]
    with connect(db_path) as connection:
        connection.executemany(UPSERT_INSIGHT_SQL, payload)
    return len(payload)


def get_lead_insights(lead_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with connect(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM lead_insights WHERE lead_id = ?",
            (lead_id,),
        ).fetchone()
    return dict(row) if row is not None else None


UPSERT_AGENT_RECOMMENDATION_SQL = """
INSERT INTO lead_insights (
    lead_id,
    ai_explanation,
    recommended_action,
    generated_message,
    model_version
) VALUES (
    :lead_id,
    :ai_explanation,
    :recommended_action,
    :generated_message,
    :model_version
)
ON CONFLICT(lead_id) DO UPDATE SET
    ai_explanation = excluded.ai_explanation,
    recommended_action = excluded.recommended_action,
    generated_message = excluded.generated_message,
    model_version = excluded.model_version
"""


def save_agent_recommendation(
    lead_id: str,
    *,
    explanation_summary: str,
    recommended_action: str,
    outreach_message: str,
    db_path: Path | None = None,
    model_version: str = "module5-agent",
) -> dict[str, Any]:
    """Store agent-prepared copy on lead_insights. Does not change the lead row."""
    if get_lead_by_id(lead_id, db_path=db_path) is None:
        raise KeyError(f"No lead with id {lead_id!r}")
    initialize_database(db_path, reset=False)
    with connect(db_path) as connection:
        connection.execute(
            UPSERT_AGENT_RECOMMENDATION_SQL,
            {
                "lead_id": lead_id,
                "ai_explanation": explanation_summary,
                "recommended_action": recommended_action,
                "generated_message": outreach_message,
                "model_version": model_version,
            },
        )
    stored = get_lead_insights(lead_id, db_path=db_path)
    if stored is None:
        raise RuntimeError(f"Failed to store recommendation for {lead_id}")
    return stored
