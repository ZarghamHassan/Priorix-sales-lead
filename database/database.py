"""MODULE 1 — CRM / synthetic lead database (interface only).

Intended backend for the prototype: a local SQLite file at
``src.config.SQLITE_PATH``. That is enough for an MBA live demo and can be
replaced later without changing tool names.

Tables to introduce in Module 1 (not created in this phase):

    leads               — one row per Lead
    activities          — customer history for get_customer_history()
    lead_scores         — cached conversion + priority outputs
    outreach_log        — drafts and send status from generate_outreach()

Future agent tools this module will back:

    get_lead()
    search_leads()
    get_customer_history()
    update_lead()
"""

from __future__ import annotations

from pathlib import Path

from src.config import SQLITE_PATH


def get_db_path() -> Path:
    """Return the configured SQLite path. No connection is opened yet."""
    return SQLITE_PATH


def connect():
    """Open a SQLite connection.

    Module 1 will implement: create tables if missing, return a connection
    with row factory set. Not implemented in the architecture phase.
    """
    raise NotImplementedError(
        "Module 1: implement SQLite connect() and schema bootstrap."
    )


def init_schema() -> None:
    """Create CRM tables for leads, activities, scores, and outreach."""
    raise NotImplementedError("Module 1: implement init_schema().")
