"""MODULE 1 — synthetic B2B lead generator.

Creates a reproducible CRM snapshot. Conversion is probabilistic with
intentional noise so Module 2 has a real prediction problem — strong
signals raise the odds, they do not guarantee a win.
"""

from __future__ import annotations

import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path

from src.config import (
    DEFAULT_LEAD_COUNT,
    DEFAULT_SEED,
    LEAD_FIELDS,
    RAW_LEADS_CSV,
    REFERENCE_DATE,
    Lead,
)

INDUSTRIES = (
    "SaaS",
    "Manufacturing",
    "Healthcare",
    "FinTech",
    "Retail",
    "Logistics",
    "Education",
    "Energy",
    "Professional Services",
    "Telecom",
)

LOCATIONS = (
    "Mumbai, India",
    "Bengaluru, India",
    "Delhi NCR, India",
    "Hyderabad, India",
    "Pune, India",
    "Chennai, India",
    "Ahmedabad, India",
    "Kolkata, India",
    "Jaipur, India",
    "Singapore",
    "Dubai, UAE",
)

NAME_PREFIXES = (
    "Nimbus",
    "Helix",
    "Aether",
    "Cobalt",
    "Vertex",
    "Lumen",
    "Forge",
    "Summit",
    "Harbor",
    "Pulse",
    "Granite",
    "Aurora",
    "Cedar",
    "Ironclad",
    "Saffron",
    "Lotus",
    "Orbit",
    "Quanta",
    "Ridge",
    "Silverline",
    "Meridian",
    "Brightwell",
    "Northstar",
    "Kite",
    "Marigold",
    "Oakridge",
    "Bluepeak",
    "Redwood",
    "Cinder",
    "Vanguard",
    "Pinnacle",
    "Horizon",
    "Ember",
    "Atlas",
    "Nova",
    "Keystone",
    "Willow",
    "Copper",
    "Zenith",
    "Falcon",
)

NAME_CORES = (
    "Analytics",
    "Robotics",
    "Freight",
    "Health",
    "Payments",
    "Retail",
    "Energy",
    "Cloud",
    "Foods",
    "Chemicals",
    "Textiles",
    "Motors",
    "Pharma",
    "Insurance",
    "Media",
    "Steel",
    "Agri",
    "Logistics",
    "Software",
    "Biosciences",
    "Infra",
    "Mobility",
    "Security",
    "Diagnostics",
)

NAME_SUFFIXES = (
    "Pvt Ltd",
    "Ltd",
    "LLP",
    "Technologies",
    "Solutions",
    "Systems",
    "Labs",
    "Group",
    "Holdings",
    "Industries",
    "International",
    "Works",
)


def default_raw_path() -> Path:
    return RAW_LEADS_CSV


def _unique_company_names(n: int, rng: random.Random) -> list[str]:
    pool = [
        f"{prefix} {core} {suffix}"
        for prefix in NAME_PREFIXES
        for core in NAME_CORES
        for suffix in NAME_SUFFIXES
    ]
    if n > len(pool):
        raise ValueError(f"Need {n} unique names but only {len(pool)} combinations exist.")
    rng.shuffle(pool)
    return pool[:n]


def _sigmoid(value: float) -> float:
    value = max(-20.0, min(20.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def _draw_company_profile(rng: random.Random) -> tuple[int, float, str]:
    """Size, revenue (crore INR), and budget move together, with noise."""
    bucket = rng.choices(
        population=("micro", "small", "mid", "upper", "large"),
        weights=(0.12, 0.28, 0.32, 0.18, 0.10),
        k=1,
    )[0]
    if bucket == "micro":
        size = rng.randint(8, 40)
        revenue = round(rng.uniform(0.8, 8.0), 2)
        budget = rng.choices(("low", "medium"), weights=(0.75, 0.25))[0]
    elif bucket == "small":
        size = rng.randint(41, 150)
        revenue = round(rng.uniform(6.0, 35.0), 2)
        budget = rng.choices(("low", "medium", "high"), weights=(0.25, 0.55, 0.20))[0]
    elif bucket == "mid":
        size = rng.randint(151, 600)
        revenue = round(rng.uniform(25.0, 120.0), 2)
        budget = rng.choices(("medium", "high", "enterprise"), weights=(0.35, 0.50, 0.15))[0]
    elif bucket == "upper":
        size = rng.randint(601, 2500)
        revenue = round(rng.uniform(90.0, 450.0), 2)
        budget = rng.choices(("high", "enterprise"), weights=(0.45, 0.55))[0]
    else:
        size = rng.randint(2501, 12000)
        revenue = round(rng.uniform(350.0, 2200.0), 2)
        budget = rng.choices(("high", "enterprise"), weights=(0.20, 0.80))[0]
    return size, max(0.0, revenue), budget


def _draw_engagement(rng: random.Random, latent_interest: float) -> dict:
    """Engagement features are correlated with a hidden interest factor."""
    visits = int(rng.gammavariate(1.8 + 4.0 * latent_interest, 4.5))
    visits = min(120, visits)

    emails_sent = rng.randint(2, 18)
    open_p = 0.12 + 0.70 * latent_interest
    emails_opened = sum(1 for _ in range(emails_sent) if rng.random() < open_p)
    emails_opened = min(emails_opened, emails_sent)

    calls = int(rng.gammavariate(0.9 + 2.2 * latent_interest, 1.4))
    calls = min(14, calls)

    demo_p = 0.06 + 0.55 * latent_interest + 0.15 * (visits > 25)
    demo_requested = rng.random() < min(0.85, demo_p)

    dm_p = 0.10 + 0.40 * latent_interest + 0.18 * (calls >= 3) + 0.12 * demo_requested
    decision_maker_identified = rng.random() < min(0.90, dm_p)

    # Recent contact is more common for engaged leads, but stale high-intent
    # leads still appear.
    if latent_interest > 0.65:
        days = int(abs(rng.gauss(18, 16)))
    else:
        days = int(abs(rng.gauss(55, 40)))
    days_since_last_contact = min(240, days)

    previous_conversion = rng.random() < (0.06 + 0.16 * latent_interest)

    return {
        "website_visits": visits,
        "emails_sent": emails_sent,
        "emails_opened": emails_opened,
        "previous_calls": calls,
        "demo_requested": demo_requested,
        "decision_maker_identified": decision_maker_identified,
        "days_since_last_contact": days_since_last_contact,
        "previous_conversion": previous_conversion,
    }


def _conversion_probability(engagement: dict, budget: str, rng: random.Random) -> float:
    """Noisy logistic of observed signals. Not a trained model."""
    open_rate = engagement["emails_opened"] / max(1, engagement["emails_sent"])
    logit = (
        -2.35
        + 1.45 * float(engagement["demo_requested"])
        + 1.15 * float(engagement["decision_maker_identified"])
        + 0.85 * float(engagement["previous_conversion"])
        + 0.022 * min(engagement["website_visits"], 70)
        + 1.35 * open_rate
        + 0.09 * min(engagement["previous_calls"], 10)
        + 0.28 * (budget == "high")
        + 0.22 * (budget == "enterprise")
        - 0.28 * (budget == "low")
        - 0.009 * engagement["days_since_last_contact"]
        + rng.gauss(0.0, 1.05)
    )
    return _sigmoid(logit)


def _created_date(rng: random.Random, days_since_last_contact: int) -> date:
    max_age = 540
    min_age = max(days_since_last_contact, 5)
    age_days = rng.randint(min_age, max(min_age, max_age))
    return REFERENCE_DATE - timedelta(days=age_days)


def generate_leads(n: int = DEFAULT_LEAD_COUNT, seed: int = DEFAULT_SEED) -> list[Lead]:
    """Return ``n`` fictional B2B leads. Same seed → same dataset."""
    if n <= 0:
        raise ValueError("n must be a positive integer.")

    rng = random.Random(seed)
    names = _unique_company_names(n, rng)
    leads: list[Lead] = []

    for index, company_name in enumerate(names, start=1):
        latent_interest = rng.betavariate(2.0, 2.4)
        size, revenue, budget = _draw_company_profile(rng)
        engagement = _draw_engagement(rng, latent_interest)
        created = _created_date(rng, engagement["days_since_last_contact"])
        probability = _conversion_probability(engagement, budget, rng)
        converted = 1 if rng.random() < probability else 0

        leads.append(
            Lead(
                lead_id=f"LD-{index:04d}",
                company_name=company_name,
                industry=rng.choice(INDUSTRIES),
                location=rng.choice(LOCATIONS),
                company_size=size,
                annual_revenue_cr=revenue,
                website_visits=engagement["website_visits"],
                emails_sent=engagement["emails_sent"],
                emails_opened=engagement["emails_opened"],
                previous_calls=engagement["previous_calls"],
                demo_requested=engagement["demo_requested"],
                budget_level=budget,
                decision_maker_identified=engagement["decision_maker_identified"],
                days_since_last_contact=engagement["days_since_last_contact"],
                previous_conversion=engagement["previous_conversion"],
                lead_created_date=created,
                converted=converted,
            )
        )
    return leads


def save_leads_csv(leads: list[Lead], path: Path | None = None) -> Path:
    """Write leads to CSV. Does not modify records."""
    target = path or RAW_LEADS_CSV
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(LEAD_FIELDS))
        writer.writeheader()
        for lead in leads:
            writer.writerow(lead.to_csv_row())
    return target


def load_leads_csv(path: Path | None = None) -> list[Lead]:
    """Load leads from CSV into the canonical Lead contract."""
    source = path or RAW_LEADS_CSV
    if not source.exists():
        raise FileNotFoundError(f"Lead CSV not found: {source}")
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {source}")
        missing = [name for name in LEAD_FIELDS if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV is missing columns: {missing}")
        return [Lead.from_mapping(row) for row in reader]
