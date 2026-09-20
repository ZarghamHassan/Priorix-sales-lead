"""MODULE 3 — deterministic business priority scoring.

Does not call an LLM and does not retrain the conversion model.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from models.predictor import predict_conversion, predict_conversions
from models.preprocessing import coerce_lead
from src.config import (
    DEFAULT_DAILY_CAPACITY,
    DEAL_VALUE_CLIP_HIGH_CR,
    DEAL_VALUE_CLIP_LOW_CR,
    ENGAGEMENT_CALLS_CAP,
    ENGAGEMENT_COMPONENT_WEIGHTS,
    ENGAGEMENT_EMAILS_OPENED_CAP,
    ENGAGEMENT_VISIT_CAP,
    PRIORITY_CATEGORY_THRESHOLDS,
    PRIORITY_FACTOR_THRESHOLDS,
    PRIORITY_WEIGHTS,
    RECENCY_HORIZON_DAYS,
    Lead,
    PriorityResult,
)

_WEIGHT_SUM = sum(PRIORITY_WEIGHTS.values())
if abs(_WEIGHT_SUM - 1.0) > 1e-9:
    raise RuntimeError(f"PRIORITY_WEIGHTS must sum to 1.0, got {_WEIGHT_SUM}")

_ENGAGEMENT_WEIGHT_SUM = sum(ENGAGEMENT_COMPONENT_WEIGHTS.values())
if abs(_ENGAGEMENT_WEIGHT_SUM - 1.0) > 1e-9:
    raise RuntimeError(
        f"ENGAGEMENT_COMPONENT_WEIGHTS must sum to 1.0, got {_ENGAGEMENT_WEIGHT_SUM}"
    )


def _clip(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _round_score(value: float) -> float:
    return round(_clip(value), 2)


def _linear_0_100(value: float, low: float, high: float) -> float:
    """Winsorized min-max: values outside [low, high] pin to 0 or 100."""
    if high <= low:
        return 0.0
    clipped = min(max(float(value), low), high)
    return 100.0 * (clipped - low) / (high - low)


def conversion_score(probability: float) -> float:
    """Map Module 2's 0–1 probability onto 0–100."""
    return _round_score(100.0 * _clip(float(probability), 0.0, 1.0))


def deal_value_score(annual_revenue_cr: float) -> float:
    """Normalize revenue with clipped min-max (frozen p5–p95 of the CRM)."""
    return _round_score(
        _linear_0_100(
            float(annual_revenue_cr),
            DEAL_VALUE_CLIP_LOW_CR,
            DEAL_VALUE_CLIP_HIGH_CR,
        )
    )


def email_open_rate(emails_opened: int, emails_sent: int) -> float:
    if emails_sent <= 0:
        return 0.0
    return _clip(emails_opened / emails_sent, 0.0, 1.0)


def engagement_score(lead: Lead) -> float:
    """Weighted mix of normalized engagement signals (each 0–100)."""
    rate = email_open_rate(lead.emails_opened, lead.emails_sent)
    parts = {
        "website_visits": _linear_0_100(lead.website_visits, 0.0, ENGAGEMENT_VISIT_CAP),
        "email_open_rate": 100.0 * rate,
        "emails_opened": _linear_0_100(lead.emails_opened, 0.0, ENGAGEMENT_EMAILS_OPENED_CAP),
        "previous_calls": _linear_0_100(lead.previous_calls, 0.0, ENGAGEMENT_CALLS_CAP),
        "demo_requested": 100.0 if lead.demo_requested else 0.0,
        "decision_maker_identified": 100.0 if lead.decision_maker_identified else 0.0,
    }
    total = sum(parts[name] * weight for name, weight in ENGAGEMENT_COMPONENT_WEIGHTS.items())
    return _round_score(total)


def recency_score(days_since_last_contact: int) -> float:
    """0 days → 100; RECENCY_HORIZON_DAYS or more → 0. No system clock."""
    days = max(0.0, float(days_since_last_contact))
    if RECENCY_HORIZON_DAYS <= 0:
        return 0.0
    return _round_score(100.0 * (1.0 - min(days, RECENCY_HORIZON_DAYS) / RECENCY_HORIZON_DAYS))


def priority_category(score: float) -> str:
    if score >= PRIORITY_CATEGORY_THRESHOLDS["HIGH"]:
        return "HIGH"
    if score >= PRIORITY_CATEGORY_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    return "LOW"


def structured_factors(
    *,
    conversion_probability_score: float,
    deal_value: float,
    engagement: float,
    recency: float,
    lead: Lead,
) -> list[str]:
    """Short fact tags for Module 4 — not generated sales copy."""
    high = PRIORITY_FACTOR_THRESHOLDS["high"]
    low = PRIORITY_FACTOR_THRESHOLDS["low"]
    keys: list[str] = []
    if conversion_probability_score >= high:
        keys.append("high conversion probability")
    elif conversion_probability_score < low:
        keys.append("low conversion probability")
    if deal_value >= high:
        keys.append("high business value")
    elif deal_value < low:
        keys.append("low business value")
    if engagement >= high:
        keys.append("strong engagement")
    elif engagement < low:
        keys.append("weak engagement")
    if recency >= high:
        keys.append("recent contact")
    elif recency < low:
        keys.append("stale contact")
    if lead.demo_requested:
        keys.append("demo requested")
    if lead.decision_maker_identified:
        keys.append("decision maker identified")
    return keys


def combine_priority_score(
    conversion_probability_score: float,
    deal_value: float,
    engagement: float,
    recency: float,
) -> float:
    weighted = (
        PRIORITY_WEIGHTS["conversion"] * conversion_probability_score
        + PRIORITY_WEIGHTS["deal_value"] * deal_value
        + PRIORITY_WEIGHTS["engagement"] * engagement
        + PRIORITY_WEIGHTS["recency"] * recency
    )
    return _round_score(weighted)


def _result_from_lead(lead: Lead, probability: float) -> PriorityResult:
    conv_100 = conversion_score(probability)
    value_100 = deal_value_score(lead.annual_revenue_cr)
    engage_100 = engagement_score(lead)
    recency_100 = recency_score(lead.days_since_last_contact)
    score = combine_priority_score(conv_100, value_100, engage_100, recency_100)
    return PriorityResult(
        lead_id=lead.lead_id,
        priority_score=score,
        conversion_probability=round(float(probability), 6),
        estimated_deal_value=float(lead.annual_revenue_cr),
        recency_weight=recency_100,
        deal_value_score=value_100,
        engagement_score=engage_100,
        recency_score=recency_100,
        priority_category=priority_category(score),
        conversion_probability_score=conv_100,
        rationale_keys=structured_factors(
            conversion_probability_score=conv_100,
            deal_value=value_100,
            engagement=engage_100,
            recency=recency_100,
            lead=lead,
        ),
    )


def calculate_priority(
    lead: Lead | Mapping[str, Any],
    conversion_probability: float | None = None,
    artifacts_dir=None,
) -> PriorityResult:
    """Score one lead. Pass ``conversion_probability`` to freeze Module 2."""
    record = coerce_lead(lead)
    if conversion_probability is None:
        prediction = predict_conversion(record, artifacts_dir=artifacts_dir)
        probability = float(prediction["probability"])
    else:
        probability = float(conversion_probability)
    return _result_from_lead(record, probability)


def calculate_priorities(
    leads: Sequence[Lead | Mapping[str, Any]],
    artifacts_dir=None,
) -> list[PriorityResult]:
    """Score a batch with one Module 2 call."""
    records = [coerce_lead(lead) for lead in leads]
    if not records:
        return []
    predictions = predict_conversions(records, artifacts_dir=artifacts_dir)
    by_id = {item["lead_id"]: float(item["probability"]) for item in predictions}
    return [_result_from_lead(record, by_id[record.lead_id]) for record in records]


def _rank_key(result: PriorityResult) -> tuple:
    """Descending score, then probability; lead_id ascending as last tie-break."""
    return (-result.priority_score, -result.conversion_probability, result.lead_id)


def rank_leads(
    leads: Sequence[Lead | Mapping[str, Any]],
    limit: int | None = None,
    artifacts_dir=None,
) -> list[PriorityResult]:
    ranked = sorted(calculate_priorities(leads, artifacts_dir=artifacts_dir), key=_rank_key)
    if limit is None:
        return ranked
    if limit < 0:
        raise ValueError("limit must be >= 0")
    return ranked[:limit]


def daily_priority_queue(
    leads: Sequence[Lead | Mapping[str, Any]],
    capacity: int | None = None,
    artifacts_dir=None,
) -> list[PriorityResult]:
    """Top N leads a salesperson can cover today (default DEFAULT_DAILY_CAPACITY)."""
    size = DEFAULT_DAILY_CAPACITY if capacity is None else capacity
    return rank_leads(leads, limit=size, artifacts_dir=artifacts_dir)


def main() -> None:
    from database.database import get_all_leads, save_priority_insights

    leads = get_all_leads()
    if not leads:
        raise SystemExit("CRM is empty. Run `python3 -m src.bootstrap` first.")
    results = calculate_priorities(leads)
    save_priority_insights(results)
    top = rank_leads(leads, limit=DEFAULT_DAILY_CAPACITY)
    print(f"Scored {len(results)} leads. Daily capacity = {DEFAULT_DAILY_CAPACITY}.")
    print(
        f"{'lead_id':<10} {'p_conv':>7} {'value':>7} {'engage':>7} "
        f"{'recency':>7} {'priority':>8} {'cat':<6}"
    )
    for row in top:
        print(
            f"{row.lead_id:<10} {row.conversion_probability:7.3f} "
            f"{row.deal_value_score:7.2f} {row.engagement_score:7.2f} "
            f"{row.recency_score:7.2f} {row.priority_score:8.2f} {row.priority_category:<6}"
        )
    outside = [
        row.lead_id
        for row in results
        if not (0 <= row.priority_score <= 100)
        or not (0 <= row.deal_value_score <= 100)
        or not (0 <= row.engagement_score <= 100)
        or not (0 <= row.recency_score <= 100)
        or not (0 <= row.conversion_probability_score <= 100)
    ]
    print(f"Scores outside 0-100: {len(outside)}")


if __name__ == "__main__":
    main()
