"""Focused safety tests for the optional Featherless demo integration."""
import httpx
import pytest

import services.featherless_service as featherless_service
from api.featherless_config import (
    APPROVED_FEATHERLESS_BASE_URL,
    load_featherless_configuration,
)
from api.services.supplementary_explanation import add_supplementary_explanation
from services.explanation_contracts import (
    ApprovedLocalFactor,
    ExplanationAudience,
    ExplanationLanguage,
    RelativeContribution,
    StructuredExplanationInput,
)
from services.featherless_service import ExplanationResult, FeatherlessClient


def _safe_input() -> StructuredExplanationInput:
    return StructuredExplanationInput(
        local_result_status="available",
        factors=(ApprovedLocalFactor(name="spo2", contribution=RelativeContribution.INCREASES_PRIORITY),),
        uncertainty_status="available",
        audience=ExplanationAudience.TRIAGE_CLINICIAN,
        language=ExplanationLanguage.ENGLISH,
        synthetic_demo=True,
    )


def test_disabled_configuration_never_invokes_remote_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FEATHERLESS_API_KEY", raising=False)
    monkeypatch.setenv("FEATHERLESS_REMOTE_ENABLED", "true")
    client = load_featherless_configuration().create_client()
    monkeypatch.setattr(client, "_request_remote", lambda _: pytest.fail("httpx must not be invoked"))
    assert client.explain(_safe_input()).used_local_fallback is True


def test_unapproved_base_url_disables_remote_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FEATHERLESS_API_KEY", "demo-key-with-sufficient-length")
    monkeypatch.setenv("FEATHERLESS_REMOTE_ENABLED", "true")
    monkeypatch.setenv("FEATHERLESS_BASE_URL", "http://127.0.0.1:8080")
    configuration = load_featherless_configuration()
    assert configuration.remote_enabled is False
    assert configuration.configured is False
    assert configuration.create_client().is_configured is False


def test_enabled_client_uses_only_typed_zero_phi_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FeatherlessClient(api_key="demo-key-with-sufficient-length", allow_remote=True)
    received: list[StructuredExplanationInput] = []

    def capture(payload: StructuredExplanationInput) -> ExplanationResult:
        received.append(payload)
        return ExplanationResult("Supplied factors have documented local directions.", False)

    monkeypatch.setattr(client, "_request_remote", capture)
    client.explain(_safe_input())
    assert len(received) == 1
    payload = received[0].model_dump_json()
    for forbidden in ("patient", "encounter", "transcript", "complaint", "vital", "rationale", "esi", "queue"):
        assert forbidden not in payload.lower()


@pytest.mark.parametrize(
    "field",
    ["patient_id", "encounter_id", "name", "phone", "address", "transcript", "chief_complaint", "vitals", "fhir_payload"],
)
def test_typed_payload_rejects_forbidden_fields(field: str) -> None:
    payload = _safe_input().model_dump()
    payload[field] = "rejected"
    with pytest.raises(ValueError):
        StructuredExplanationInput.model_validate(payload)


@pytest.mark.parametrize(
    "narrative",
    ["", "Diagnosis is not available.", "Please wait 20 minutes.", "ESI-2 should change.", "You should take medication."],
)
def test_unsafe_provider_narratives_are_rejected(narrative: str) -> None:
    payload = {"choices": [{"message": {"content": narrative}}]}
    assert FeatherlessClient._extract_safe_narrative(payload) is None


def test_provider_failures_use_local_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FeatherlessClient(api_key="demo-key-with-sufficient-length", allow_remote=True)

    class TimeoutClient:
        def __init__(self, timeout: float) -> None:
            self.timeout = timeout

        def __enter__(self) -> "TimeoutClient":
            return self

        def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
            return

        def post(self, url: str, headers: dict[str, str], json: object) -> object:
            raise httpx.TimeoutException("simulated timeout")

    monkeypatch.setattr(featherless_service.httpx, "Client", TimeoutClient)
    result = client.explain(_safe_input())
    assert result.used_local_fallback is True


@pytest.mark.parametrize("payload", [{}, {"choices": []}, {"choices": [{"message": {}}]}])
def test_malformed_provider_json_uses_local_fallback(payload: object) -> None:
    assert FeatherlessClient._extract_safe_narrative(payload) is None


@pytest.mark.parametrize(
    ("status_code", "payload"),
    [
        (503, {"choices": [{"message": {"content": "Supplied factors have documented local directions."}}]}),
        (200, {}),
        (200, {"choices": [{"message": {"content": "Diagnosis should be confirmed."}}]}),
    ],
)
def test_non_success_or_unsafe_provider_output_uses_local_fallback(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    payload: object,
) -> None:
    class Response:
        def __init__(self) -> None:
            self.status_code = status_code

        def json(self) -> object:
            return payload

    class ResponseClient:
        def __init__(self, timeout: float) -> None:
            self.timeout = timeout

        def __enter__(self) -> "ResponseClient":
            return self

        def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
            return

        def post(self, url: str, headers: dict[str, str], json: object) -> Response:
            return Response()

    monkeypatch.setattr(featherless_service.httpx, "Client", ResponseClient)
    client = FeatherlessClient(api_key="demo-key-with-sufficient-length", allow_remote=True)
    assert client.explain(_safe_input()).used_local_fallback is True


def test_supplementary_text_is_isolated_from_local_rationale(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FeatherlessClient(api_key="demo-key-with-sufficient-length", allow_remote=True)
    monkeypatch.setattr(
        client,
        "_request_remote",
        lambda _: ExplanationResult("Supplied factors have documented local directions.", False),
    )
    supplementary = add_supplementary_explanation(
        client,
        [{"feature_name": "spo2", "value": 89.0, "weight": 1.2}],
        "en",
    )
    assert supplementary.source == "featherless"
    assert supplementary.used_local_fallback is False


@pytest.mark.anyio
async def test_request_opt_out_never_invokes_featherless(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api.main import app

    remote_client = FeatherlessClient(api_key="demo-key-with-sufficient-length", allow_remote=True)
    monkeypatch.setattr(remote_client, "_request_remote", lambda _: pytest.fail("provider must not be invoked"))
    monkeypatch.setattr(app.state, "featherless_client", remote_client)
    response = await client.post(
        "/api/v1/triage/assess",
        json={
            "patient_id": "SYNTHETIC-TEST-001",
            "age": 34,
            "gender": "unknown",
            "chief_complaint": "Synthetic test scenario",
            "heart_rate": 76,
            "systolic_bp": 121,
            "diastolic_bp": 79,
            "respiratory_rate": 16,
            "spo2": 98,
            "temperature_c": 36.8,
            "pain_score": 2,
            "consciousness": "Alert",
            "use_featherless": False,
        },
    )
    assert response.status_code == 200
    assert response.json()["prediction"]["supplementary_explanation"] is None


def test_approved_endpoint_constant_is_https() -> None:
    assert APPROVED_FEATHERLESS_BASE_URL == "https://api.featherless.ai/v1"
