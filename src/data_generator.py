"""MODULE 1 — synthetic lead generator (interface only).

Produces demo CRM data so the team does not need a real Salesforce export.
Output should land in ``data/raw/`` then be cleaned before load.

Keep generation deterministic (fixed seed) so scoring and the live demo
are reproducible.
"""

from __future__ import annotations

from pathlib import Path

from src.config import DATA_RAW_DIR


def default_raw_path() -> Path:
    return DATA_RAW_DIR / "synthetic_leads.csv"


def generate_leads(n: int = 200, seed: int = 42) -> Path:
    """Create ``n`` synthetic leads and write a raw CSV.

    Module 1 will implement column values that match ``src.config.Lead``.
    """
    raise NotImplementedError("Module 1: implement generate_leads().")
