"""Train Logistic Regression and Random Forest; pick a winner from CV only."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from models.preprocessing import build_preprocessor
from src.config import DEFAULT_SEED

DECISION_THRESHOLD = 0.5
TEST_SIZE = 0.20
CV_FOLDS = 5

# Selection uses training-set CV only. Holdout metrics are recorded after
# the winner is locked and are never used to choose a model.
SELECTION_RULE = (
    "Select the candidate with the highest mean ROC-AUC from stratified "
    f"{CV_FOLDS}-fold cross-validation on the training split. "
    "Break ties with mean PR-AUC, then mean F1. "
    "Accuracy is reported but is not the selection criterion because this "
    "is a ranking / prioritization problem with a minority conversion class. "
    "The holdout test set is evaluated once after selection."
)


def _metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = DECISION_THRESHOLD) -> dict[str, float]:
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def _mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def candidate_estimators(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=seed,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        ),
    }


def build_model_pipeline(estimator) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ]
    )


def cross_validate(pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray, seed: int) -> dict[str, float]:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    fold_metrics: list[dict[str, float]] = []
    for train_idx, val_idx in cv.split(X, y):
        fold_model = clone(pipeline)
        fold_model.fit(X.iloc[train_idx], y[train_idx])
        proba = fold_model.predict_proba(X.iloc[val_idx])[:, 1]
        fold_metrics.append(_metrics(y[val_idx], proba))
    return _mean_metrics(fold_metrics)


def _selection_key(cv_metrics: dict[str, float]) -> tuple[float, float, float]:
    return (cv_metrics["roc_auc"], cv_metrics["pr_auc"], cv_metrics["f1"])


def select_and_fit(
    X: pd.DataFrame,
    y: np.ndarray,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compare candidates on training CV, fit the winner on all training rows."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=seed,
    )

    cv_metrics: dict[str, dict[str, float]] = {}
    fitted_on_train: dict[str, Pipeline] = {}

    for name, estimator in candidate_estimators(seed).items():
        pipeline = build_model_pipeline(estimator)
        cv_metrics[name] = cross_validate(pipeline, X_train, y_train, seed)
        trained = clone(pipeline)
        trained.fit(X_train, y_train)
        fitted_on_train[name] = trained

    selected_name = max(cv_metrics, key=lambda name: _selection_key(cv_metrics[name]))
    selected_pipeline = fitted_on_train[selected_name]

    holdout_metrics = {
        name: _metrics(y_test, model.predict_proba(X_test)[:, 1])
        for name, model in fitted_on_train.items()
    }

    return {
        "selected_model_name": selected_name,
        "pipeline": selected_pipeline,
        "preprocessor": selected_pipeline.named_steps["preprocess"],
        "cv_metrics": cv_metrics,
        "holdout_metrics": holdout_metrics,
        "selected_holdout_metrics": holdout_metrics[selected_name],
        "selection_rule": SELECTION_RULE,
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "class_counts": {
            "all": {"converted_0": int((y == 0).sum()), "converted_1": int((y == 1).sum())},
            "train": {
                "converted_0": int((y_train == 0).sum()),
                "converted_1": int((y_train == 1).sum()),
            },
            "test": {
                "converted_0": int((y_test == 0).sum()),
                "converted_1": int((y_test == 1).sum()),
            },
        },
        "threshold": DECISION_THRESHOLD,
        "seed": seed,
    }
