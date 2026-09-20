"""Phase 3C tests for the fixed trusted local EBM loader; no network calls."""
import inspect

import pytest

from ml_engine import trusted_ebm_runtime as runtime


def test_runtime_has_no_caller_supplied_artifact_selector() -> None:
    """The only loading entry point has no path, version, or lineage parameters."""
    assert tuple(inspect.signature(runtime.load_approved_local_ebm).parameters) == ()


def test_tampered_model_is_rejected_before_deserialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed approved-path file must never reach joblib deserialization."""
    monkeypatch.setattr(runtime, "_sha256", lambda _: "changed")
    monkeypatch.setattr(runtime.joblib, "load", lambda _: pytest.fail("joblib must not load a changed artifact"))
    with pytest.raises(runtime.TrustedArtifactError):
        runtime.load_approved_local_ebm()


def test_mismatched_manifest_is_rejected_before_deserialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Manifest lineage mismatch blocks loading without exposing filesystem paths."""
    original_read_json = runtime._read_json

    def mismatched_read_json(path):
        payload = original_read_json(path)
        if path.name == "runtime_metadata.json":
            return {"source_manifest_fingerprint": "mismatch"}
        return payload

    monkeypatch.setattr(runtime, "_read_json", mismatched_read_json)
    monkeypatch.setattr(runtime.joblib, "load", lambda _: pytest.fail("joblib must not load mismatched lineage"))
    with pytest.raises(runtime.TrustedArtifactError):
        runtime.load_approved_local_ebm()


def test_untrusted_directory_allow_list_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unexpected artifact file rejects the fixed approved directory."""
    monkeypatch.setattr(runtime, "REQUIRED_ARTIFACT_NAMES", frozenset())
    with pytest.raises(runtime.TrustedArtifactError):
        runtime.load_approved_local_ebm()
