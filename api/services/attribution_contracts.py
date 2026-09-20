"""Typed local EBM attribution contract shared by API orchestration services."""
from typing import TypedDict


class LocalAttribution(TypedDict):
    """One validated, local feature contribution without clinical policy semantics."""

    feature_name: str
    value: float | str
    weight: float
