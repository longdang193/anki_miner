from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import requests

from anki_miner.services.ai.client import (
    AIClient,
    AIError,
    CancelledError,
    ConnectionData,
    Provider,
    normalize_base_url,
)


class Response:
    def __init__(self, status: int, data: Any, headers: dict[str, str] | None = None):
        self.status_code = status
        self.data = data
        self.headers = headers or {}

    def json(self) -> Any:
        return self.data


def _client(responses: list[Response], *, sleeper: Callable[[float], None] = lambda _: None, **kwargs: Any):
    calls: list[dict[str, Any]] = []

    def request(method: str, url: str, **options: Any) -> Response:
        calls.append({"method": method, "url": url, **options})
        response = responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response

    return AIClient(request=request, sleeper=sleeper, random_value=lambda: 0.5, **kwargs), calls


def test_normalizes_provider_urls_and_rejects_operation_paths():
    assert normalize_base_url("openai", "https://api.openai.com/v1/") == "https://api.openai.com/v1"
    assert normalize_base_url("gemini", "https://generativelanguage.googleapis.com/v1beta/openai") == (
        "https://generativelanguage.googleapis.com/v1beta/openai"
    )
    with pytest.raises(ValueError, match="base URL"):
        normalize_base_url("openai", "https://api.openai.com/v1/chat/completions")
    with pytest.raises(ValueError, match="query parameters"):
        normalize_base_url("custom", "https://gateway.example/v1?api_key=secret")


def test_discovers_models():
    client, calls = _client([Response(200, {"data": [{"id": "m1"}, {"id": "m2"}]})])
    assert client.list_models(ConnectionData(Provider.OPENAI, "https://api.openai.com", "", "secret")) == ["m1", "m2"]
    assert calls[0]["url"].endswith("/v1/models")
    assert calls[0]["headers"]["Authorization"] == "Bearer secret"


def test_model_discovery_failure_keeps_manual_model_usable():
    client, _ = _client([Response(401, {"error": "secret response"})])
    data = ConnectionData(Provider.OPENAI, "https://api.openai.com/v1", "manual-model", "secret")
    with pytest.raises(AIError) as error:
        client.list_models(data)
    assert "secret response" not in str(error.value)
    client, _ = _client([Response(200, {"choices": [{"message": {"content": "ok"}}]})])
    assert client.complete(data, [{"role": "user", "content": "hello"}]).text == "ok"


def test_parses_completion_and_usage():
    client, _ = _client(
        [
            Response(
                200,
                {
                    "choices": [{"message": {"content": "answer"}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                },
            )
        ]
    )
    result = client.complete(
        ConnectionData(Provider.OPENAI, "https://host/v1", "model-a", "secret"),
        [{"role": "user", "content": "private"}],
    )
    assert (result.text, result.provider, result.model, result.usage) == (
        "answer",
        Provider.OPENAI,
        "model-a",
        {"prompt_tokens": 3, "completion_tokens": 2},
    )


def test_test_connection_makes_a_small_completion():
    client, calls = _client([Response(200, {"choices": [{"message": {"content": "yes"}}]})])
    result = client.test_connection(ConnectionData(Provider.OPENAI, "https://host/v1", "m", "key"))
    assert result.text == "yes"
    assert calls[0]["url"].endswith("/chat/completions")
    assert calls[0]["json"]["max_tokens"] == 32


def test_claude_uses_messages_adapter_and_gemini_uses_compat_endpoint():
    client, calls = _client(
        [Response(200, {"content": [{"type": "text", "text": "hi"}], "usage": {"input_tokens": 1}})]
    )
    result = client.complete(
        ConnectionData(Provider.CLAUDE, "https://api.anthropic.com", "claude-x", "key"),
        [{"role": "user", "content": "hello"}],
    )
    assert result.text == "hi"
    assert calls[0]["url"].endswith("/v1/messages")
    assert calls[0]["headers"]["x-api-key"] == "key"

    client, calls = _client([Response(200, {"choices": [{"message": {"content": "hi"}}]})])
    client.complete(
        ConnectionData(Provider.GEMINI, "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-x", "key"),
        [{"role": "user", "content": "hello"}],
    )
    assert calls[0]["url"].endswith("/v1beta/openai/chat/completions")


def test_retries_network_429_and_server_errors_with_bounded_attempts():
    client, calls = _client(
        [Response(429, {}, {"Retry-After": "2"}), Response(503, {}, {}), Response(200, {"data": []})],
        max_retries=2,
        max_backoff=5,
    )
    delays: list[float] = []
    client.sleeper = delays.append
    client.list_models(ConnectionData(Provider.OPENAI, "https://host/v1", "", ""))
    assert len(calls) == 3
    assert sum(delays) == pytest.approx(4.5)

    client, calls = _client([requests.Timeout("x"), Response(200, {"data": []})], max_retries=1)
    client.list_models(ConnectionData(Provider.OPENAI, "https://host/v1", "", ""))
    assert len(calls) == 2


def test_does_not_retry_authentication_failure_or_leak_sensitive_data():
    client, calls = _client([Response(401, {"error": "secret-key private-body"})], max_retries=3)
    with pytest.raises(AIError) as error:
        client.complete(
            ConnectionData(Provider.OPENAI, "https://host/v1", "m", "secret-key"),
            [{"role": "user", "content": "private-body"}],
        )
    assert len(calls) == 1
    assert "secret-key" not in str(error.value) and "private-body" not in str(error.value)


def test_caps_retry_after_and_cancels_before_attempt_or_during_wait():
    client, calls = _client(
        [Response(429, {}, {"Retry-After": "9999"}), Response(200, {"data": []})], max_retries=1, max_backoff=3
    )
    delays: list[float] = []
    client.sleeper = delays.append
    client.list_models(ConnectionData(Provider.OPENAI, "https://host/v1", "", ""))
    assert sum(delays) == pytest.approx(3)

    client, calls = _client([Response(429, {}, {})], max_retries=1, cancelled=lambda: True)
    with pytest.raises(CancelledError):
        client.list_models(ConnectionData(Provider.OPENAI, "https://host/v1", "", ""))
    assert calls == []

    client, calls = _client([Response(429, {}, {})], max_retries=1)
    waits = 0

    def cancel_during_wait(_: float) -> None:
        nonlocal waits
        waits += 1
        client.cancelled = lambda: True

    client.sleeper = cancel_during_wait
    with pytest.raises(CancelledError):
        client.list_models(ConnectionData(Provider.OPENAI, "https://host/v1", "", ""))
    assert len(calls) == 1
    assert waits == 1
