"""MODULE 1 — data cleaning (interface only).

Turns raw synthetic (or exported CRM) files into a consistent table that
``database.database`` can load.

Typical steps for later implementation: drop duplicates, normalize
industry/source labels, clip outliers, fill missing numerics, validate
emails, write to ``data/processed/``.
"""

from __future__ import annotations

from pathlib import Path

from src.config import DATA_PROCESSED_DIR


def default_processed_path() -> Path:
    return DATA_PROCESSED_DIR / "leads.csv"


def clean_leads(raw_path: Path, output_path: Path | None = None) -> Path:
    """Clean a raw lead file and write the processed CSV."""
    raise NotImplementedError("Module 1: implement clean_leads().")
