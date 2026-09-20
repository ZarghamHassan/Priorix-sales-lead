"""Module 1 entry point: generate, validate, and load the CRM."""

from __future__ import annotations

import argparse

from database.database import count_leads, initialize_database, insert_leads
from src.config import (
    DEFAULT_LEAD_COUNT,
    DEFAULT_SEED,
    FUTURE_AGENT_TOOLS,
    PROCESSED_LEADS_CSV,
    PROJECT_NAME,
    PROJECT_PHASE,
    RAW_LEADS_CSV,
    SQLITE_PATH,
)
from src.data_cleaning import clean_leads, validate_leads
from src.data_generator import generate_leads, save_leads_csv


def initialize_crm(n: int = DEFAULT_LEAD_COUNT, seed: int = DEFAULT_SEED) -> None:
    print(PROJECT_NAME)
    print(f"Phase: {PROJECT_PHASE}")
    print()
    print(f"Generating {n} synthetic leads (seed={seed})...")
    leads = generate_leads(n=n, seed=seed)
    report = validate_leads(leads, expected_count=n)
    report.raise_if_invalid()
    print(
        f"Validated {report.record_count} leads "
        f"({report.converted_count} converted, "
        f"{report.unique_lead_ids} unique IDs, "
        f"{report.unique_company_names} unique companies)."
    )

    raw_path = save_leads_csv(leads, RAW_LEADS_CSV)
    print(f"Wrote raw CSV: {raw_path}")

    processed_path = clean_leads(raw_path, PROCESSED_LEADS_CSV, expected_count=n)
    print(f"Wrote processed CSV: {processed_path}")

    db_path = initialize_database(reset=True)
    inserted = insert_leads(leads, db_path=db_path)
    total = count_leads(db_path=db_path)
    print(f"Initialized SQLite CRM: {db_path}")
    print(f"Inserted {inserted} leads; table count = {total}")
    if total != n:
        raise RuntimeError(f"Expected {n} CRM rows, found {total}")


def show_architecture() -> None:
    print(PROJECT_NAME)
    print(f"Phase: {PROJECT_PHASE}")
    print()
    print("Planned LangGraph agent tools (wrappers not implemented yet):")
    for name in FUTURE_AGENT_TOOLS:
        print(f"  - {name}()")


def main() -> None:
    parser = argparse.ArgumentParser(description=PROJECT_NAME)
    parser.add_argument(
        "command",
        nargs="?",
        default="init",
        choices=("init", "status"),
        help="init = generate CSV + SQLite CRM (default); status = show phase",
    )
    args = parser.parse_args()
    if args.command == "status":
        show_architecture()
        print(f"SQLite path: {SQLITE_PATH} (exists={SQLITE_PATH.exists()})")
        if SQLITE_PATH.exists():
            print(f"Lead count: {count_leads()}")
        return
    initialize_crm()


if __name__ == "__main__":
    main()
