"""Static, dataset-local integration helpers for WorkBuddy Bench Office."""

from .manifest import OfficeDataset, OfficeTask, load_office_dataset
from .report import OfficeScore, load_office_score

__all__ = [
    "OfficeDataset",
    "OfficeTask",
    "OfficeScore",
    "load_office_dataset",
    "load_office_score",
]
