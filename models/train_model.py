"""Train the conversion model from the Module 1 CRM and save artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from database.database import get_all_leads
from models.model_selection import select_and_fit
from models.preprocessing import (
    CATEGORICAL_FEATURES,
    EXCLUDED_FIELDS,
    FEATURE_COLUMNS,
    NUMERIC_MODEL_FEATURES,
    labels_from_leads,
    leads_to_frame,
)
from src.config import DEFAULT_LEAD_COUNT, DEFAULT_SEED, MODEL_ARTIFACTS_DIR, RAW_LEADS_CSV, REFERENCE_DATE, Lead
from src.data_generator import load_leads_csv


def load_training_leads() -> list[Lead]:
    """Load the CRM via Module 1. Fall back to the committed raw CSV snapshot."""
    leads: list[Lead] = []
    try:
        leads = get_all_leads()
    except Exception:
        leads = []
    if len(leads) == DEFAULT_LEAD_COUNT:
        return leads
    if RAW_LEADS_CSV.exists():
        csv_leads = load_leads_csv(RAW_LEADS_CSV)
        if len(csv_leads) == DEFAULT_LEAD_COUNT:
            return csv_leads
    raise RuntimeError(
        "Could not load 500 CRM leads. Run `python3 -m src.bootstrap` to initialize the database."
    )


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, float):
        return round(value, 6)
    return value


def save_artifacts(result: dict[str, Any], artifacts_dir: Path | None = None) -> dict[str, Path]:
    target = Path(artifacts_dir) if artifacts_dir is not None else MODEL_ARTIFACTS_DIR
    target.mkdir(parents=True, exist_ok=True)

    pipeline = result["pipeline"]
    preprocessor = result["preprocessor"]
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]

    model_path = target / "model.joblib"
    preprocessor_path = target / "preprocessor.joblib"
    metadata_path = target / "metadata.json"

    joblib.dump(pipeline, model_path)
    joblib.dump(preprocessor, preprocessor_path)

    metadata = {
        "model_name": result["selected_model_name"],
        "training_seed": result["seed"],
        "reference_date": REFERENCE_DATE.isoformat(),
        "decision_threshold": result["threshold"],
        "selection_rule": result["selection_rule"],
        "feature_names_raw": list(FEATURE_COLUMNS),
        "transformed_feature_names": feature_names,
        "numeric_features": list(NUMERIC_MODEL_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "excluded_fields": list(EXCLUDED_FIELDS),
        "train_size": result["train_size"],
        "test_size": result["test_size"],
        "class_counts": result["class_counts"],
        "cv_metrics": _json_ready(result["cv_metrics"]),
        "holdout_metrics": _json_ready(result["holdout_metrics"]),
        "selected_holdout_metrics": _json_ready(result["selected_holdout_metrics"]),
        "training_completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": (
            "Holdout metrics are a single final evaluation after model selection "
            "on training CV. Do not retune using the test set. "
            "The model is trained on synthetic CRM data; treat metrics as demo "
            "evidence, not production accuracy."
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {
        "model": model_path,
        "preprocessor": preprocessor_path,
        "metadata": metadata_path,
    }


def train_and_save(
    leads: list[Lead] | None = None,
    artifacts_dir: Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    records = leads if leads is not None else load_training_leads()
    if len(records) < 50:
        raise ValueError(f"Need a usable CRM extract to train; found {len(records)} leads.")
    frame = leads_to_frame(records)
    y = labels_from_leads(records).to_numpy()
    result = select_and_fit(frame, y, seed=seed)
    paths = save_artifacts(result, artifacts_dir=artifacts_dir)
    result["artifact_paths"] = {key: str(path) for key, path in paths.items()}
    return result


def main() -> None:
    result = train_and_save()
    name = result["selected_model_name"]
    cv = result["cv_metrics"][name]
    holdout = result["selected_holdout_metrics"]
    print(f"Selected model: {name}")
    print(f"Selection rule: {result['selection_rule']}")
    print()
    print("Training-set CV (used for selection):")
    for key, value in cv.items():
        print(f"  {key}: {value:.4f}")
    print()
    print("Holdout test (final evaluation, not used for selection):")
    for key, value in holdout.items():
        print(f"  {key}: {value:.4f}")
    print()
    print("Candidate CV ROC-AUC:")
    for model_name, metrics in result["cv_metrics"].items():
        marker = " <-- selected" if model_name == name else ""
        print(f"  {model_name}: {metrics['roc_auc']:.4f}{marker}")
    print()
    print("Artifacts:")
    for key, path in result["artifact_paths"].items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
