"""Thin conversion-prediction tools wrapping Module 2."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from database.database import get_lead_by_id
from models.predictor import get_prediction_factors, predict_conversion as run_prediction


@tool
def predict_conversion(lead_id: str) -> dict[str, Any]:
    """Run the trained Module 2 conversion model for a lead. Do not invent a probability."""
    lead = get_lead_by_id(lead_id)
    if lead is None:
        return {"error": f"Unknown lead_id {lead_id}", "lead_id": lead_id}
    prediction = run_prediction(lead)
    factors = get_prediction_factors(lead)
    return {
        "lead_id": lead_id,
        "probability": prediction["probability"],
        "predicted_class": prediction["predicted_class"],
        "model_name": prediction["model_name"],
        "factor_kind": factors.get("factor_kind"),
        "factors": factors.get("factors", []),
    }
