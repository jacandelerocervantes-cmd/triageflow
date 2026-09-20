"""Server-only configuration for the optional Featherless demo explanation."""
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from services.featherless_service import FeatherlessClient


APPROVED_FEATHERLESS_BASE_URL = "https://api.featherless.ai/v1"
DEFAULT_FEATHERLESS_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"


class FeatherlessConfiguration:
    """Validated provider settings that omit secrets from representations."""

    __slots__ = ("_api_key", "_base_url", "model", "remote_enabled")

    def __init__(self, api_key: str, model: str, remote_enabled: bool, base_url: str) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self.model = model
        self.remote_enabled = remote_enabled

    def __repr__(self) -> str:
        """Prevent accidental secret disclosure in logs or diagnostics."""
        return (
            "FeatherlessConfiguration("
            f"model={self.model!r}, remote_enabled={self.remote_enabled!r})"
        )

    @property
    def configured(self) -> bool:
        """Return whether a valid non-secret provider configuration is available."""
        return bool(self._api_key) and self._base_url == APPROVED_FEATHERLESS_BASE_URL

    def create_client(self) -> "FeatherlessClient":
        """Construct the sole provider gateway without exposing its credential."""
        from services.featherless_service import FeatherlessClient

        return FeatherlessClient(
            api_key=self._api_key,
            model=self.model,
            allow_remote=self.remote_enabled,
            base_url=self._base_url,
        )


def load_featherless_configuration() -> FeatherlessConfiguration:
    """Read process environment settings without loading dotenv files."""
    raw_key = os.getenv("FEATHERLESS_API_KEY")
    raw_model = os.getenv("FEATHERLESS_MODEL")
    raw_enabled = os.getenv("FEATHERLESS_REMOTE_ENABLED")
    raw_base_url = os.getenv("FEATHERLESS_BASE_URL")
    api_key = raw_key.strip() if raw_key else ""
    model = raw_model.strip() if raw_model and raw_model.strip() else DEFAULT_FEATHERLESS_MODEL
    base_url_valid = raw_base_url is None or raw_base_url == APPROVED_FEATHERLESS_BASE_URL
    base_url = APPROVED_FEATHERLESS_BASE_URL if base_url_valid else ""
    return FeatherlessConfiguration(
        api_key=api_key,
        model=model,
        remote_enabled=raw_enabled == "true" and bool(api_key) and base_url_valid,
        base_url=base_url,
    )
