from __future__ import annotations

import traceback
from unittest.mock import Mock

import pytest

from anki_miner.config import AnkiMinerConfig
from anki_miner.services.asr import deepgram, deepgram_credentials
from anki_miner.services.asr.long_audio import LongAudioStatus


@pytest.fixture
def backend(monkeypatch):
    """In-memory test double; never touch a developer's real credential store."""
    fake = Mock()
    fake.get_api_key.return_value = None
    fake.is_secure_storage_available.return_value = True
    fake.set_api_key.return_value = True
    monkeypatch.setattr(deepgram_credentials, "OSKeyringCredentialBackend", lambda: fake)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    return fake


def test_saved_os_key_precedes_optional_environment_key(monkeypatch, backend):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "environment-test")
    assert not deepgram_credentials.saved_api_key_present()
    assert deepgram_credentials.resolve_api_key() == "environment-test"
    backend.get_api_key.return_value = "vault-test"
    assert deepgram_credentials.saved_api_key_present()
    assert deepgram_credentials.resolve_api_key() == "vault-test"
    assert deepgram.api_key_present()
    backend.get_api_key.assert_called_with("deepgram")


def test_save_and_clear_are_separate_from_environment_and_settings(monkeypatch, backend):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "environment-test")
    deepgram_credentials.save_api_key("  new-test  ")
    backend.set_api_key.assert_called_once_with("deepgram", "new-test")
    deepgram_credentials.save_api_key("")
    backend.delete_api_key.assert_called_once_with("deepgram")
    assert not deepgram_credentials.saved_api_key_present()
    assert deepgram_credentials.resolve_api_key() == "environment-test"
    assert not any("deepgram_api_key" in name for name in AnkiMinerConfig.__dataclass_fields__)


def test_unsupported_vault_cannot_write_or_delete(backend):
    backend.is_secure_storage_available.return_value = False
    for candidate in ("test-token", ""):
        with pytest.raises(deepgram_credentials.CredentialError, match="No supported"):
            deepgram_credentials.save_api_key(candidate)
    backend.set_api_key.assert_not_called()
    backend.delete_api_key.assert_not_called()


def test_invalid_input_never_touches_vault(backend):
    for candidate in ("a test", "bad\r\nheader", "x\x01", "schön"):
        with pytest.raises(deepgram_credentials.CredentialError, match="unsupported"):
            deepgram_credentials.save_api_key(candidate)
    backend.set_api_key.assert_not_called()
    backend.delete_api_key.assert_not_called()


def test_vault_read_failure_uses_environment_or_sanitizes_error(monkeypatch, backend):
    backend.get_api_key.side_effect = RuntimeError("private-key-from-backend")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "environment-test")
    assert deepgram_credentials.resolve_api_key() == "environment-test"
    with pytest.raises(deepgram_credentials.CredentialError, match="Could not read"):
        deepgram_credentials.saved_api_key_present()
    monkeypatch.delenv("DEEPGRAM_API_KEY")
    with pytest.raises(deepgram_credentials.CredentialError, match="Could not read") as caught:
        deepgram_credentials.resolve_api_key()
    assert "private-key-from-backend" not in "".join(traceback.format_exception(caught.value))
    assert not deepgram.api_key_present()


def test_locked_delete_is_not_reported_as_success(backend):
    backend.get_api_key.return_value = "still-present"
    with pytest.raises(deepgram_credentials.CredentialError, match="Could not remove"):
        deepgram_credentials.save_api_key("")
    backend.delete_api_key.assert_called_once()


def test_vault_write_failure_is_sanitized(backend):
    backend.set_api_key.side_effect = RuntimeError("private-key-from-backend")
    with pytest.raises(deepgram_credentials.CredentialError, match="Could not save") as caught:
        deepgram_credentials.save_api_key("synthetic-secret")
    rendered = "".join(traceback.format_exception(caught.value))
    assert "private-key-from-backend" not in rendered
    assert "synthetic-secret" not in rendered


def test_saved_credential_reaches_transcribe_without_exposing_it(monkeypatch, tmp_path, backend):
    backend.get_api_key.return_value = "saved-test-only"
    extractor = Mock()
    extractor.extract_full_audio.return_value = True
    post = Mock()
    post.return_value = (200, b'{"results":{"channels":[{"alternatives":[{"transcript":"","words":[]}]}]}}')
    monkeypatch.setattr(deepgram, "_post_audio", post)
    config = AnkiMinerConfig(asr_provider="deepgram", media_temp_folder=tmp_path)
    result = deepgram.transcribe_media(config, extractor, tmp_path / "synthetic.wav", language="de")
    assert result.status == LongAudioStatus.OK
    assert post.call_args.kwargs["key"] == "saved-test-only"
