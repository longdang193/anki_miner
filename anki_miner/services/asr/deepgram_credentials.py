"""Deepgram credentials stored only by the existing OS-backed keyring."""

from __future__ import annotations

import os

from anki_miner.services.ai.integration import OSKeyringCredentialBackend

_PROVIDER_ID = "deepgram"
_ENV_NAME = "DEEPGRAM_API_KEY"


class CredentialError(RuntimeError):
    """Credential failure safe to display; never includes a key or backend error."""


def _validated_key(value: str) -> str:
    key = value.strip()
    if any(not 0x21 <= ord(char) <= 0x7E for char in key):
        raise CredentialError("The Deepgram API key contains unsupported characters or spaces.")
    return key


def _read_saved_key() -> str:
    try:
        key = OSKeyringCredentialBackend().get_api_key(_PROVIDER_ID)
    except Exception:
        raise CredentialError(
            "Could not read the Deepgram API key from the operating system credential store."
        ) from None
    return _validated_key(key or "")


def saved_api_key_present() -> bool:
    """Whether the OS store contains a usable key, independent of the environment."""
    return bool(_read_saved_key())


def save_api_key(value: str) -> None:
    """Save an explicit key, or clear the saved key when the input is blank."""
    key = _validated_key(value)
    failure = (
        "Could not save the Deepgram API key in the operating system credential store."
        if key
        else ("Could not remove the Deepgram API key from the operating system credential store.")
    )
    try:
        backend = OSKeyringCredentialBackend()
        available = backend.is_secure_storage_available()
        changed = False
        if available and key:
            changed = backend.set_api_key(_PROVIDER_ID, key)
        elif available:
            backend.delete_api_key(_PROVIDER_ID)
            # The shared backend treats a missing credential as an idempotent
            # delete. Do not claim a locked entry was removed if it is still visible.
            changed = not backend.get_api_key(_PROVIDER_ID) and backend.is_secure_storage_available()
    except Exception:
        raise CredentialError(failure) from None
    if not available:
        raise CredentialError("No supported operating system credential store is available.")
    if not changed:
        raise CredentialError(failure)


def resolve_api_key() -> str:
    """Use the OS key first, with a valid environment key as a fallback."""
    try:
        key = _read_saved_key()
    except CredentialError:
        fallback = _validated_key(os.environ.get(_ENV_NAME, ""))
        if fallback:
            return fallback
        raise
    return key or _validated_key(os.environ.get(_ENV_NAME, ""))
