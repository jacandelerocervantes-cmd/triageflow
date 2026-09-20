"""Safe construction of optional provider explanation inputs and outputs."""
from collections.abc import Sequence

from api.services.attribution_contracts import LocalAttribution
from core.fhir.risk_assessment import SupplementaryExplanation
from services.explanation_contracts import (
    ApprovedLocalFactor,
    ExplanationAudience,
    ExplanationLanguage,
    RelativeContribution,
    StructuredExplanationInput,
)
from services.featherless_service import ExplanationResult, FeatherlessClient


def add_supplementary_explanation(
    client: FeatherlessClient,
    local_attributions: Sequence[LocalAttribution],
    language: str,
) -> SupplementaryExplanation:
    """Translate only approved local factor directions for a clinician demo."""
    factors = tuple(
        ApprovedLocalFactor(
            name=attribution["feature_name"],
            contribution=_contribution_for_weight(attribution["weight"]),
        )
        for attribution in local_attributions
        if attribution["feature_name"] in _APPROVED_FACTOR_NAMES
    )
    explanation_input = StructuredExplanationInput(
        local_result_status="available",
        factors=factors,
        uncertainty_status="available",
        audience=ExplanationAudience.TRIAGE_CLINICIAN,
        language=ExplanationLanguage.GERMAN if language == "de" else ExplanationLanguage.ENGLISH,
        synthetic_demo=True,
    )
    result = client.explain(explanation_input)
    return _to_supplementary_explanation(result)


_APPROVED_FACTOR_NAMES = frozenset({
    "age", "consciousness", "diastolic_bp", "heart_rate", "pain_score",
    "respiratory_rate", "spo2", "systolic_bp", "temperature_c",
})


def _contribution_for_weight(weight: float) -> RelativeContribution:
    """Map a local additive weight to a non-numeric provider-safe direction."""
    if weight > 0:
        return RelativeContribution.INCREASES_PRIORITY
    if weight < 0:
        return RelativeContribution.DECREASES_PRIORITY
    return RelativeContribution.NEUTRAL


def _to_supplementary_explanation(result: ExplanationResult) -> SupplementaryExplanation:
    """Label the isolated explanation source without altering clinical output."""
    return SupplementaryExplanation(
        text=result.narrative,
        source="local_fallback" if result.used_local_fallback else "featherless",
        used_local_fallback=result.used_local_fallback,
    )
