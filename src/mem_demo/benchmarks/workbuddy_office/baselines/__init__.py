"""Baseline memory adapters for WorkBuddy Bench Office."""

from .comem_core import (
    COMEM_PROMPT_V5,
    OfficeCoMemCore,
    OpenAICompatibleSummarizer,
)

__all__ = [
    "COMEM_PROMPT_V5",
    "OfficeCoMemCore",
    "OpenAICompatibleSummarizer",
]
