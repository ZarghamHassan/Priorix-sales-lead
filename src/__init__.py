"""AI Sales-Lead Prioritizer — shared application package.

This package holds configuration and the early data pipeline. Later modules
(prediction, scoring, LLM, agent tools) should import shared contracts from
here rather than inventing parallel schemas.
"""

from src.config import PROJECT_NAME, PROJECT_PHASE

__all__ = ["PROJECT_NAME", "PROJECT_PHASE"]
