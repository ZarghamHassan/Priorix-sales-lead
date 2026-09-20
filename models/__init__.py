"""Module 2 — conversion prediction.

Public prediction API is ``predict_conversion`` / ``predict_conversions``.
Training lives in ``models.train_model`` and is not imported here so a
missing sklearn install does not break Module 1 imports.
"""

from __future__ import annotations

__all__ = ["predict_conversion", "predict_conversions", "get_prediction_factors"]


def __getattr__(name: str):
    if name in {"predict_conversion", "predict_conversions", "get_prediction_factors"}:
        from models.predictor import (
            get_prediction_factors,
            predict_conversion,
            predict_conversions,
        )

        mapping = {
            "predict_conversion": predict_conversion,
            "predict_conversions": predict_conversions,
            "get_prediction_factors": get_prediction_factors,
        }
        return mapping[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
