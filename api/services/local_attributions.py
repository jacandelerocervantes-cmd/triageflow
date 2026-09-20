"""Fail-closed conversion of validated local EBM explanation payloads."""
import math
from collections.abc import Sequence
from numbers import Real

import numpy as np
import pandas as pd

from api.services.attribution_contracts import LocalAttribution


def build_local_attributions(
    names: Sequence[str], scores: Sequence[float | tuple[float, ...]],
    classes: Sequence[int], final_esi_level: int, values: pd.DataFrame,
) -> list[LocalAttribution]:
    """Return class-correct finite factors, or an empty set on invalid input."""
    if final_esi_level not in classes or len(names) != len(scores):
        return []
    class_index = tuple(classes).index(final_esi_level)
    factors: list[LocalAttribution] = []
    for name, score in zip(names, scores, strict=True):
        if not isinstance(name, str) or not name:
            return []
        if isinstance(score, tuple):
            if len(score) != len(classes) or class_index >= len(score):
                return []
            candidate = score[class_index]
        else:
            candidate = score
        if isinstance(candidate, bool) or not isinstance(candidate, Real) or not math.isfinite(float(candidate)):
            return []
        value: float | str = ""
        if name in values.columns:
            raw_value = values[name].iloc[0]
            value = float(raw_value) if isinstance(raw_value, (Real, np.number)) else str(raw_value)
        factors.append({"feature_name": name, "value": value, "weight": float(candidate)})
    factors.sort(key=lambda factor: abs(factor["weight"]), reverse=True)
    return factors
