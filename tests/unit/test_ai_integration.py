from __future__ import annotations

from types import SimpleNamespace

import keyring

from anki_miner.services.ai import integration
from anki_miner.services.ai.client import Provider


class _FakeClient:
    def __init__(self, **options):
        self.options = options
        self.connection = None

    def list_models(self, connection):
        self.connection = connection
        return ["manual-alias"]

    def test_connection(self, connection):
        self.connection = connection
        return SimpleNamespace(text="OK")


def _request(**overrides):
    values = {
        "provider": "claude",
        "base_url": "https://api.anthropic.com/v1",
        "model": "claude-model",
        "api_key": "secret",
        "timeout_seconds": 120,
        "max_retries": 2,
        "cancel_check": lambda: False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_gui_backend_adapts_provider_request_without_changing_model(monkeypatch):
    instances = []

    def make_client(**options):
        client = _FakeClient(**options)
        instances.append(client)
        return client

    monkeypatch.setattr(integration, "AIClient", make_client)
    backend = integration.AIClientBackend()
    request = _request()

    assert backend.fetch_models(request) == ["manual-alias"]
    assert backend.test_connection(request).text == "OK"
    assert all(client.options["timeout"] == 120 for client in instances)
    assert all(client.options["max_retries"] == 2 for client in instances)
    assert all(client.options["cancelled"] is request.cancel_check for client in instances)
    assert all(client.connection.provider is Provider.CLAUDE for client in instances)
    assert all(client.connection.model == "claude-model" for client in instances)
    assert all(client.connection.credential == "secret" for client in instances)


def test_keyring_backend_uses_only_os_backends_and_round_trips_secret():
    class OSBackend:
        __module__ = "keyring.backends.Windows"
        priority = 5

    class FakeKeyring:
        errors = keyring.errors

        def __init__(self):
            self.values = {}

        def get_keyring(self):
            return OSBackend()

        def get_password(self, service, username):
            return self.values.get((service, username))

        def set_password(self, service, username, password):
            self.values[(service, username)] = password

        def delete_password(self, service, username):
            del self.values[(service, username)]

    store = integration.OSKeyringCredentialBackend(FakeKeyring())
    assert store.is_secure_storage_available()
    assert store.set_api_key("claude", "key-value")
    assert store.get_api_key("claude") == "key-value"
    store.delete_api_key("claude")
    assert store.get_api_key("claude") is None


def test_keyring_fallback_backend_is_not_treated_as_secure():
    class FileBackend:
        __module__ = "keyrings.alt.file"
        priority = 1

    fake = SimpleNamespace(get_keyring=lambda: FileBackend())
    store = integration.OSKeyringCredentialBackend(fake)
    assert not store.is_secure_storage_available()
    assert not store.set_api_key("openai", "must-not-be-persisted")
    assert store.get_api_key("openai") is None
