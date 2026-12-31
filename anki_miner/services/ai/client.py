"""Small synchronous transport for OpenAI-compatible and Anthropic chat APIs.

Claude uses Anthropic's documented Messages API adapter; it is not routed through
an OpenAI-compatible endpoint. Gemini's published OpenAI compatibility endpoint
supports the shared models and chat-completions operations used here.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from enum import StrEnum
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests

DEFAULT_COMPLETION_OUTPUT_TOKENS = 1024


class Provider(StrEnum):
    OPENAI = "openai"
    CLAUDE = "claude"
    GEMINI = "gemini"
    CUSTOM = "custom"


PROVIDER_PRESETS: dict[Provider, str] = {
    Provider.OPENAI: "https://api.openai.com/v1",
    Provider.CLAUDE: "https://api.anthropic.com/v1",
    Provider.GEMINI: "https://generativelanguage.googleapis.com/v1beta/openai",
    Provider.CUSTOM: "",
}


class AIError(Exception):
    """Actionable provider/client failure without remote body or credential data."""


class ProviderTimeout(AIError):
    """The provider timed out; callers may have bounded batch-local recovery."""


class CancelledError(AIError):
    """The caller cancelled a request or a retry wait."""


@dataclass(frozen=True)
class ConnectionData:
    provider: Provider
    base_url: str
    model: str
    credential: str


@dataclass(frozen=True)
class Completion:
    text: str
    provider: Provider
    model: str
    usage: Mapping[str, int | float | str] | None = None


def normalize_base_url(provider: Provider | str, base_url: str | None = None) -> str:
    """Normalize an origin/API root, rejecting pasted operation URLs."""
    provider = Provider(provider)
    value = (base_url or PROVIDER_PRESETS[provider]).strip().rstrip("/")
    if not value:
        raise ValueError("Enter a provider base URL.")
    parts = urlsplit(value)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.netloc
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Enter a valid HTTP(S) base URL without credentials, query parameters, or fragments.")
    path = parts.path.rstrip("/")
    if path.endswith(("/chat/completions", "/messages", "/models")):
        raise ValueError("Enter the provider base URL, not a full operation path such as /chat/completions.")
    if provider in {Provider.OPENAI, Provider.CLAUDE} and path in {"", "/"}:
        path = "/v1"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


class AIClient:
    def __init__(
        self,
        *,
        request: Callable[..., Any] = requests.request,
        sleeper: Callable[[float], None] = time.sleep,
        random_value: Callable[[], float] = random.random,
        cancelled: Callable[[], bool] = lambda: False,
        timeout: float = 20,
        max_retries: int = 2,
        max_backoff: float = 8,
    ) -> None:
        if not 0 < timeout <= 300:
            raise ValueError("Timeout must be greater than 0 and at most 300 seconds.")
        if max_retries < 0 or max_backoff < 0:
            raise ValueError("Retry count and backoff cap cannot be negative.")
        self.request = request
        self.sleeper = sleeper
        self.random_value = random_value
        self.cancelled = cancelled
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_backoff = max_backoff

    def list_models(self, connection: ConnectionData) -> list[str]:
        payload = self._send(connection, "GET", self._url(connection, "models"))
        models = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            raise AIError("The provider returned an invalid model list.")
        return [model["id"] for model in models if isinstance(model, dict) and isinstance(model.get("id"), str)]

    def complete(self, connection: ConnectionData, messages: Sequence[Mapping[str, Any]]) -> Completion:
        return self._complete(connection, messages, max_tokens=DEFAULT_COMPLETION_OUTPUT_TOKENS)

    def complete_with_output_budget(
        self,
        connection: ConnectionData,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
    ) -> Completion:
        """Use a caller-planned response allowance without changing generic completion."""
        return self._complete(connection, messages, max_tokens=max_tokens)

    def _complete(
        self, connection: ConnectionData, messages: Sequence[Mapping[str, Any]], *, max_tokens: int
    ) -> Completion:
        if not connection.model.strip():
            raise ValueError("Enter a model ID; it can be entered manually when model discovery fails.")
        if not messages:
            raise ValueError("At least one chat message is required.")
        claude = connection.provider == Provider.CLAUDE
        endpoint = "messages" if claude else "chat/completions"
        body = (
            self._claude_body(connection, messages)
            if claude
            else {
                "model": connection.model,
                "messages": list(messages),
                "max_tokens": max_tokens,
            }
        )
        headers = self._headers(connection)
        if claude:
            body["max_tokens"] = max_tokens
        payload = self._send(connection, "POST", self._url(connection, endpoint), body, headers)
        text: object
        if claude:
            blocks = payload.get("content") if isinstance(payload, dict) else None
            text = "".join(
                block["text"]
                for block in blocks or []
                if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
            )
            usage = payload.get("usage")
        else:
            choices = payload.get("choices") if isinstance(payload, dict) else None
            message = choices[0].get("message") if choices and isinstance(choices[0], dict) else None
            text = message.get("content") if isinstance(message, dict) else None
            usage = payload.get("usage")
        if not isinstance(text, str):
            raise AIError("The provider returned an invalid chat completion.")
        safe_usage = (
            {
                key: value
                for key, value in usage.items()
                if isinstance(key, str) and isinstance(value, int | float | str)
            }
            if isinstance(usage, dict)
            else None
        )
        return Completion(text, connection.provider, connection.model, safe_usage)

    def test_connection(self, connection: ConnectionData) -> Completion:
        return self._complete(connection, [{"role": "user", "content": "Reply with OK."}], max_tokens=32)

    def _send(
        self,
        connection: ConnectionData,
        method: str,
        url: str,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            self._check_cancelled()
            try:
                response = self.request(
                    method,
                    url,
                    json=body,
                    headers=headers or self._headers(connection),
                    timeout=self.timeout,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt >= self.max_retries:
                    error = ProviderTimeout if isinstance(exc, requests.Timeout) else AIError
                    raise error("The provider could not be reached before the retry limit.") from None
                self._wait(attempt, None)
                continue
            status = response.status_code
            if status == 429 or 500 <= status <= 599:
                if attempt >= self.max_retries:
                    raise AIError(f"The provider returned HTTP {status} after {attempt + 1} attempts.")
                self._wait(attempt, response.headers.get("Retry-After"))
                continue
            if not 200 <= status < 300:
                raise AIError(f"The provider returned HTTP {status}; check the URL, credential, and model ID.")
            try:
                payload = response.json()
            except (ValueError, requests.JSONDecodeError):
                raise AIError("The provider returned invalid JSON.") from None
            if not isinstance(payload, dict):
                raise AIError("The provider returned an invalid response.")
            return payload
        raise AssertionError("unreachable")

    def _wait(self, attempt: int, retry_after: str | None) -> None:
        delay = min(self.max_backoff, (2**attempt) + self.random_value())
        if retry_after:
            try:
                server_delay = float(retry_after)
            except ValueError:
                try:
                    date = parsedate_to_datetime(retry_after)
                    if date.tzinfo is None:
                        date = date.replace(tzinfo=UTC)
                    server_delay = max(0, (date - datetime.now(UTC)).total_seconds())
                except (TypeError, ValueError, OverflowError):
                    server_delay = 0
            delay = min(self.max_backoff, max(delay, server_delay))
        while delay > 0:
            self._check_cancelled()
            interval = min(delay, 0.25)
            self.sleeper(interval)
            delay -= interval
        self._check_cancelled()

    def _check_cancelled(self) -> None:
        if self.cancelled():
            raise CancelledError("The provider request was cancelled.")

    @staticmethod
    def _headers(connection: ConnectionData) -> dict[str, str]:
        if connection.provider == Provider.CLAUDE:
            return {
                "x-api-key": connection.credential,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
        headers = {"content-type": "application/json"}
        if connection.credential:
            headers["Authorization"] = f"Bearer {connection.credential}"
        return headers

    @staticmethod
    def _url(connection: ConnectionData, endpoint: str) -> str:
        return f"{normalize_base_url(connection.provider, connection.base_url)}/{endpoint}"

    @staticmethod
    def _claude_body(connection: ConnectionData, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        system = [message["content"] for message in messages if message.get("role") == "system"]
        chat = [dict(message) for message in messages if message.get("role") != "system"]
        body: dict[str, Any] = {"model": connection.model, "messages": chat, "max_tokens": 1024}
        if system:
            body["system"] = "\n".join(str(content) for content in system)
        return body
