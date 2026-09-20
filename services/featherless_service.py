"""The sole Featherless gateway, bounded by zero-PHI explanation contracts."""
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Optional

import httpx

from services.explanation_contracts import StructuredExplanationInput

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExplanationResult:
    """A narrative result that cannot modify local clinical decision state."""

    narrative: str
    used_local_fallback: bool


class FeatherlessClient:
    """Single provider gateway for supplemental clinician-facing explanations."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct",
        allow_remote: bool = False,
        timeout_seconds: float = 8.0,
        base_url: str = "https://api.featherless.ai/v1",
    ) -> None:
        self._api_key = api_key
        self.model = model
        self._allow_remote = allow_remote
        self._timeout_seconds = timeout_seconds
        self._base_url = base_url

    @property
    def is_configured(self) -> bool:
        """Report only explicit in-memory configuration, never environment values."""
        return (
            self._api_key is not None
            and len(self._api_key.strip()) > 5
            and self._base_url == "https://api.featherless.ai/v1"
        )

    @property
    def remote_enabled(self) -> bool:
        """Return the non-secret remote execution state."""
        return self.is_configured and self._allow_remote

    def explain(self, explanation_input: StructuredExplanationInput) -> ExplanationResult:
        """Use the local fallback unless remote use was explicitly enabled."""
        if not self.is_configured or not self._allow_remote:
            return ExplanationResult(self._local_fallback(explanation_input), True)
        return self._request_remote(explanation_input)

    def generate_clinical_rationale(
        self,
        esi_level: int,
        chief_complaint: str,
        vitals: Mapping[str, object],
        attributions: Sequence[Mapping[str, object]],
        language: str = "en",
    ) -> str:
        """Return deterministic local legacy rationale and never call a provider.

        The legacy arguments are accepted for caller compatibility but vital signs and
        attributions are intentionally not used or transmitted beyond this boundary.
        """
        del vitals, attributions
        summary = chief_complaint.strip()
        if not summary:
            summary = "No safe symptom summary supplied"
        if language == "de":
            return f"Lokale klinische Zusammenfassung: ESI-{esi_level}. Symptomzusammenfassung: {summary}."
        return f"Local clinical rationale: ESI-{esi_level}. Safe symptom summary: {summary}."

    def _request_remote(self, explanation_input: StructuredExplanationInput) -> ExplanationResult:
        """Call the provider only through this gateway using a closed structured payload."""
        payload = {"model": self.model, "messages": [{"role": "system", "content": "Explain only supplied local factor directions for a clinical professional. Do not add advice, diagnosis, priority, timing, or patient details."}, {"role": "user", "content": explanation_input.model_dump_json()}], "temperature": 0.0, "max_tokens": 100}
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        try:
            with httpx.Client(timeout=self._timeout_seconds) as client:
                response = client.post(f"{self._base_url}/chat/completions", headers=headers, json=payload)
            if response.status_code != 200:
                return ExplanationResult(self._local_fallback(explanation_input), True)
            narrative = self._extract_safe_narrative(response.json())
        except (httpx.HTTPError, TypeError, ValueError, KeyError, IndexError):
            return ExplanationResult(self._local_fallback(explanation_input), True)
        if narrative is None:
            return ExplanationResult(self._local_fallback(explanation_input), True)
        return ExplanationResult(narrative, False)

    @staticmethod
    def _extract_safe_narrative(payload: object) -> Optional[str]:
        """Accept only a concise provider narrative without prohibited clinical content."""
        if not isinstance(payload, dict):
            return None
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return None
        message = choices[0].get("message")
        if not isinstance(message, dict):
            return None
        content = message.get("content")
        if not isinstance(content, str):
            return None
        clean = content.strip()
        forbidden = (
            "diagnos", "treat", "discharge", "wait", "minute", "patient", "esi",
            "priority", "urgent", "triage", "prescrib", "medicat", "admit", "condition",
            "symptom", "individual", "person", "case", "you ", "your ", "their ",
        )
        if not clean or len(clean) > 300 or any(word in clean.lower() for word in forbidden):
            return None
        return clean

    @staticmethod
    def _local_fallback(explanation_input: StructuredExplanationInput) -> str:
        """Produce a deterministic factor-only explanation without external calls."""
        names = ", ".join(factor.name.replace("_", " ") for factor in explanation_input.factors)
        factors = names if names else "approved local factors"
        if explanation_input.language.value == "de":
            return f"Lokale Erklärung verfügbar. Berücksichtigte Faktoren: {factors}."
        return f"Local explanation available. Considered factors: {factors}."
