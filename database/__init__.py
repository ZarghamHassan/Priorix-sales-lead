"""SQLite CRM access for Module 1."""

from database.database import (
    connect,
    count_leads,
    get_all_leads,
    get_db_path,
    get_lead_by_id,
    initialize_database,
    insert_leads,
    search_leads,
    update_lead,
    save_priority_insights,
    get_lead_insights,
    save_agent_recommendation,
)

__all__ = [
    "connect",
    "count_leads",
    "get_all_leads",
    "get_db_path",
    "get_lead_by_id",
    "initialize_database",
    "insert_leads",
    "search_leads",
    "update_lead",
    "save_priority_insights",
    "get_lead_insights",
    "save_agent_recommendation",
]
