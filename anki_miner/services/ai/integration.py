"""Adapters that connect the shared AI transport to GUI settings interfaces."""

from __future__ import annotations

import logging
from contextlib import suppress
from typing import Any, cast

from anki_miner.preview import PREVIEW_COMMIT

from .client import AIClient, ConnectionData, Provider

logger = logging.getLogger(__name__)

_KEYRING_SERVICE = "Anki Miner Preview AI" if PREVIEW_COMMIT else "Anki Miner AI"
_OS_KEYRING_MODULES = (
    "keyring.backends.Windows",
    "keyring.backends.macOS",
    "keyring.backends.SecretService",
    "keyring.backends.kwallet",
)


class AIClientBackend:
    """Adapt Settings → AI connection probes to the shared provider client."""

    @staticmethod
    def _connection(request: Any) -> ConnectionData:
        return ConnectionData(
            Provider(request.provider),
            request.base_url,
            request.model,
            request.api_key,
        )

    def fetch_models(self, request: Any) -> list[str]:
        client = AIClient(
            timeout=request.timeout_seconds,
            max_retries=request.max_retries,
            cancelled=request.cancel_check or (lambda: False),
        )
        return client.list_models(self._connection(request))

    def test_connection(self, request: Any) -> object:
        client = AIClient(
            timeout=request.timeout_seconds,
            max_retries=request.max_retries,
            cancelled=request.cancel_check or (lambda: False),
        )
        return client.test_connection(self._connection(request))


class OSKeyringCredentialBackend:
    """Persist provider keys only through an OS-backed keyring implementation."""

    def __init__(self, keyring_module: Any | None = None) -> None:
        if keyring_module is None:
            try:
                import keyring as keyring_module
            except ImportError:
                keyring_module = None
        self._keyring = keyring_module

    def is_secure_storage_available(self) -> bool:
        if self._keyring is None:
            return False
        try:
            backend = self._keyring.get_keyring()
            module = type(backend).__module__
            return getattr(backend, "priority", 0) > 0 and module.startswith(_OS_KEYRING_MODULES)
        except Exception as exc:
            logger.warning("Secure storage availability check failed (%s)", type(exc).__name__)
            return False

    def get_api_key(self, provider: str) -> str | None:
        keyring = self._keyring
        if keyring is None or not self.is_secure_storage_available():
            return None
        return cast(str | None, keyring.get_password(_KEYRING_SERVICE, provider))

    def set_api_key(self, provider: str, api_key: str) -> bool:
        keyring = self._keyring
        if keyring is None or not self.is_secure_storage_available():
            return False
        keyring.set_password(_KEYRING_SERVICE, provider, api_key)
        return True

    def delete_api_key(self, provider: str) -> None:
        keyring = self._keyring
        if keyring is None or not self.is_secure_storage_available():
            return
        with suppress(keyring.errors.PasswordDeleteError):
            keyring.delete_password(_KEYRING_SERVICE, provider)
