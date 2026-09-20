"""Phase 3C tests for the typed Featherless boundary; no remote requests."""
import pytest
from pydantic import ValidationError

from services.explanation_contracts import (
    ApprovedLocalFactor,
    ExplanationAudience,
    ExplanationLanguage,
    RelativeContribution,
    StructuredExplanationInput,
)
from services.featherless_service import FeatherlessClient


def _input() -> StructuredExplanationInput:
    return StructuredExplanationInput(
        local_result_status="available",
        factors=(ApprovedLocalFactor(name="spo2", contribution=RelativeContribution.INCREASES_PRIORITY),),
        uncertainty_status="available",
        audience=ExplanationAudience.TRIAGE_CLINICIAN,
        language=ExplanationLanguage.ENGLISH,
        synthetic_demo=True,
    )


@pytest.mark.parametrize("field", ["patient_id", "encounter_id", "raw_note", "transcript", "prompt", "api_key"])
def test_explanation_input_rejects_phi_and_unbounded_text(field: str) -> None:
    payload = _input().model_dump()
    payload[field] = "rejected"
    with pytest.raises(ValidationError):
        StructuredExplanationInput.model_validate(payload)


def test_missing_configuration_uses_deterministic_local_fallback() -> None:
    result = FeatherlessClient().explain(_input())
    assert result.used_local_fallback is True
    assert result.narrative == "Local explanation available. Considered factors: spo2."


def test_provider_payload_is_not_requested_without_explicit_remote_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FeatherlessClient(api_key="local-key")
    monkeypatch.setattr(client, "_request_remote", lambda _: pytest.fail("network gateway must not be invoked"))
    assert client.explain(_input()).used_local_fallback is True
