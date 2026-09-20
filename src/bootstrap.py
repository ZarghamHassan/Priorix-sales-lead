"""CRM bootstrap used by the dashboard and optional CLI reset."""

from __future__ import annotations

from database.database import count_leads, initialize_database, insert_leads
from src.config import DEFAULT_LEAD_COUNT, DEFAULT_SEED, PROCESSED_LEADS_CSV, RAW_LEADS_CSV, SQLITE_PATH
from src.data_cleaning import clean_leads, validate_leads
from src.data_generator import generate_leads, save_leads_csv


def initialize_crm(n: int = DEFAULT_LEAD_COUNT, seed: int = DEFAULT_SEED) -> int:
    leads = generate_leads(n=n, seed=seed)
    validate_leads(leads, expected_count=n).raise_if_invalid()
    save_leads_csv(leads, RAW_LEADS_CSV)
    clean_leads(RAW_LEADS_CSV, PROCESSED_LEADS_CSV, expected_count=n)
    initialize_database(reset=True)
    insert_leads(leads)
    total = count_leads()
    if total != n:
        raise RuntimeError(f"Expected {n} CRM rows, found {total}")
    return total


def ensure_crm() -> int:
    """Load existing SQLite CRM, or rebuild the seed-42 snapshot if missing.

    Does not reset just because the row count is no longer 500 — CRM
    Management can add or delete leads. Use ``initialize_crm`` / Reset
    Demo Data for the original snapshot.
    """
    try:
        if SQLITE_PATH.exists():
            total = count_leads()
            if total > 0:
                return total
    except Exception:
        pass
    return initialize_crm()


def main() -> None:
    total = initialize_crm()
    print(f"CRM initialized with {total} leads at {SQLITE_PATH}")


if __name__ == "__main__":
    main()
