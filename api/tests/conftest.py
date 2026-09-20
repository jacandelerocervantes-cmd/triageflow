"""Test isolation for append-only audit storage and local development auth."""
import os
from typing import AsyncIterator

import httpx
import pytest

os.environ.setdefault("ENABLE_DEV_TOKEN", "true")
os.environ.setdefault("JWT_DEV_SECRET", "test-jwt-secret-key-clinical-triage-32bytes")
os.environ.setdefault("REQUIRE_ASSESSMENT_AUTH", "false")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    """Async HTTP client fixture with ASGITransport for modern test execution."""
    from api.main import app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as ac:
        yield ac


@pytest.fixture(autouse=True)
def isolated_audit_log(tmp_path, monkeypatch):
    """No test may append data to the repository audit trail."""
    from core.fhir.audit_event import audit_repository

    test_log = tmp_path / "audit_trail.jsonl"
    monkeypatch.setenv("AUDIT_LOG_PATH", str(test_log))
    audit_repository._log_path = test_log
    audit_repository._events.clear()
    yield
