"""Load saved artifacts and score leads. Callers do not need sklearn details."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np

from models.preprocessing import coerce_lead, leads_to_frame, pretty_feature_name
from src.config import MODEL_ARTIFACTS_DIR, Lead

_CACHE: dict[str, Any] = {}


class ModelNotTrainedError(FileNotFoundError):
    """Raised when Module 2 artifacts are missing."""


def _artifact_paths(artifacts_dir: Path | None = None) -> dict[str, Path]:
    root = Path(artifacts_dir) if artifacts_dir is not None else MODEL_ARTIFACTS_DIR
    return {
        "dir": root,
        "model": root / "model.joblib",
        "preprocessor": root / "preprocessor.joblib",
        "metadata": root / "metadata.json",
    }


def clear_artifact_cache() -> None:
    _CACHE.clear()


def load_artifacts(artifacts_dir: Path | None = None) -> dict[str, Any]:
    paths = _artifact_paths(artifacts_dir)
    cache_key = str(paths["dir"].resolve())
    if cache_key in _CACHE:
        return _CACHE[cache_key]
    missing = [
        str(paths[name])
        for name in ("model", "preprocessor", "metadata")
        if not paths[name].exists()
    ]
    if missing:
        raise ModelNotTrainedError(
            "Conversion model artifacts are missing: "
            + ", ".join(missing)
            + ". Train first with `python3 -m models.train_model`."
        )
    bundle = {
        "pipeline": joblib.load(paths["model"]),
        "preprocessor": joblib.load(paths["preprocessor"]),
        "metadata": json.loads(paths["metadata"].read_text(encoding="utf-8")),
        "paths": paths,
    }
    _CACHE[cache_key] = bundle
    return bundle


def _lead_id(lead: Lead | Mapping[str, Any]) -> str:
    if isinstance(lead, Lead):
        return lead.lead_id
    return str(lead.get("lead_id", ""))


def _score_frame(leads: Sequence[Lead | Mapping[str, Any]], artifacts_dir: Path | None = None):
    bundle = load_artifacts(artifacts_dir)
    frame = leads_to_frame(leads)
    pipeline = bundle["pipeline"]
    proba = pipeline.predict_proba(frame)[:, 1]
    threshold = float(bundle["metadata"].get("decision_threshold", 0.5))
    classes = (proba >= threshold).astype(int)
    return bundle, proba, classes


def predict_conversion(
    lead: Lead | Mapping[str, Any],
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Return conversion probability for one lead.

    Output is JSON-friendly for a future LangGraph tool:
    ``lead_id``, ``probability``, ``predicted_class``, ``model_name``.
    """
    coerce_lead(lead)
    bundle, proba, classes = _score_frame([lead], artifacts_dir=artifacts_dir)
    probability = float(np.clip(proba[0], 0.0, 1.0))
    return {
        "lead_id": _lead_id(lead),
        "probability": probability,
        "predicted_class": int(classes[0]),
        "model_name": bundle["metadata"]["model_name"],
    }


def predict_conversions(
    leads: Sequence[Lead | Mapping[str, Any]],
    artifacts_dir: Path | None = None,
) -> list[dict[str, Any]]:
    if not leads:
        return []
    bundle, proba, classes = _score_frame(leads, artifacts_dir=artifacts_dir)
    model_name = bundle["metadata"]["model_name"]
    results = []
    for lead, probability, predicted in zip(leads, proba, classes, strict=True):
        results.append(
            {
                "lead_id": _lead_id(lead),
                "probability": float(np.clip(probability, 0.0, 1.0)),
                "predicted_class": int(predicted),
                "model_name": model_name,
            }
        )
    return results


def get_prediction_factors(
    lead: Lead | Mapping[str, Any],
    artifacts_dir: Path | None = None,
    top_n: int = 8,
) -> dict[str, Any]:
    """Structured drivers for Module 4 — not natural-language copy.

    Logistic Regression: local log-odds contributions (coef × transformed value).
    Random Forest: global impurity importances (same ranking for every lead).
    """
    coerce_lead(lead)
    bundle = load_artifacts(artifacts_dir)
    pipeline = bundle["pipeline"]
    preprocessor = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    frame = leads_to_frame([lead])
    transformed = preprocessor.transform(frame)
    names = [pretty_feature_name(str(name)) for name in preprocessor.get_feature_names_out()]

    if hasattr(model, "coef_"):
        contributions = model.coef_[0] * np.asarray(transformed)[0]
        order = np.argsort(np.abs(contributions))[::-1][:top_n]
        factors = [
            {
                "feature": names[index],
                "contribution": round(float(contributions[index]), 4),
                "direction": "increases_conversion_odds"
                if contributions[index] >= 0
                else "decreases_conversion_odds",
            }
            for index in order
        ]
        kind = "logistic_log_odds_contributions"
    elif hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_)
        order = np.argsort(importances)[::-1][:top_n]
        factors = [
            {
                "feature": names[index],
                "contribution": round(float(importances[index]), 4),
                "direction": "global_importance",
            }
            for index in order
        ]
        kind = "random_forest_global_importances"
    else:
        factors = []
        kind = "unavailable"

    prediction = predict_conversion(lead, artifacts_dir=artifacts_dir)
    return {
        **prediction,
        "factor_kind": kind,
        "factors": factors,
    }
