"""Focused Phase 3C safety regression coverage; no network calls."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from api.services.local_attributions import build_local_attributions
from ml_engine import trusted_ebm_runtime as runtime
from services.featherless_service import FeatherlessClient


def _row() -> pd.DataFrame:
    return pd.DataFrame([{"spo2": 89.0, "heart_rate": 120.0}])


def test_multiclass_vector_uses_validated_final_esi_index() -> None:
    factors = build_local_attributions(
        ("spo2",), ((-1.0, -2.0, -3.0, -4.0, -5.0),), (1, 2, 3, 4, 5), 2, _row(),
    )
    assert factors == [{"feature_name": "spo2", "value": 89.0, "weight": -2.0}]


@pytest.mark.parametrize("scores,classes,esi", [
    ((float("nan"),), (1,), 1), ((True,), (1,), 1), (((1.0, 2.0),), (1, 2, 3), 1),
    ((1.0,), (1,), 2),
])
def test_invalid_explanation_shapes_fail_closed(
    scores: tuple[float | bool | tuple[float, ...], ...], classes: tuple[int, ...], esi: int,
) -> None:
    assert build_local_attributions(("spo2",), scores, classes, esi, _row()) == []


def test_mismatched_explanation_names_and_scores_fail_closed() -> None:
    assert build_local_attributions(("spo2", "heart_rate"), (1.0,), (1,), 1, _row()) == []


def test_offline_legacy_rationale_is_deterministic_and_provider_free(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FeatherlessClient(api_key="configured", allow_remote=True)
    monkeypatch.setattr(client, "_request_remote", lambda _: pytest.fail("offline method called provider"))
    first = client.generate_clinical_rationale(2, "Severe dyspnea", {}, (), "en")
    assert first == client.generate_clinical_rationale(2, "Severe dyspnea", {}, (), "en")
    assert "ESI-2" in first and "Severe dyspnea" in first


def test_phase3c_model_matches_phase3b_model_hash() -> None:
    phase3b = runtime.PHASE3B_ARTIFACT_DIRECTORY / "ebm_model.joblib"
    phase3c = runtime.APPROVED_ARTIFACT_DIRECTORY / "ebm_model.joblib"
    assert hashlib.sha256(phase3b.read_bytes()).hexdigest() == hashlib.sha256(phase3c.read_bytes()).hexdigest()


def test_phase3c_metadata_excludes_records_and_requires_validation_only() -> None:
    metadata = json.loads((runtime.APPROVED_ARTIFACT_DIRECTORY / "runtime_metadata.json").read_text(encoding="utf-8"))
    assert metadata["partition_role"] == "validation"
    forbidden = {"rows", "record_id", "notes", "triage_note", "predictions", "patient_id"}
    assert forbidden.isdisjoint(metadata)


def test_phase3b_directory_cannot_be_loaded_as_phase3c_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "APPROVED_ARTIFACT_DIRECTORY", runtime.PHASE3B_ARTIFACT_DIRECTORY)
    with pytest.raises(runtime.TrustedArtifactError):
        runtime.load_approved_conformal_predictor()


def test_extra_or_tampered_phase3c_artifact_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    copied = tmp_path / "runtime"
    copied.mkdir()
    for source in runtime.APPROVED_ARTIFACT_DIRECTORY.iterdir():
        if source.is_file():
            (copied / source.name).write_bytes(source.read_bytes())
    (copied / "unexpected.txt").write_text("unexpected", encoding="utf-8")
    monkeypatch.setattr(runtime, "APPROVED_ARTIFACT_DIRECTORY", copied)
    with pytest.raises(runtime.TrustedArtifactError):
        runtime.load_approved_conformal_predictor()
