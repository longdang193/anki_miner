from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from anki_miner.services.ai.client import AIError, ConnectionData, Provider
from anki_miner.services.enrichment.cache import EnrichmentCache, EnrichmentCacheError
from anki_miner.services.enrichment.schemas import make_sentence
from anki_miner.services.enrichment.service import (
    PROMPT_VERSION,
    SCHEMA_VERSION,
    EnrichmentRunOptions,
    enrich_sentences,
)


class FakeClient:
    handler = None
    instances = []

    def __init__(self, *, cancelled=lambda: False, timeout=20, max_retries=2):
        self.cancelled = cancelled
        self.transport_options = (timeout, max_retries)
        type(self).instances.append(self)

    def complete(self, connection, messages):
        return type("Completion", (), {"text": type(self).handler(connection, messages, self.cancelled)})()


@pytest.fixture
def fake_client(monkeypatch):
    from anki_miner.services.enrichment import service

    FakeClient.instances = []
    monkeypatch.setattr(service, "AIClient", FakeClient)
    return FakeClient


@pytest.fixture
def cache(tmp_path: Path):
    return EnrichmentCache(tmp_path / "enrichment.sqlite3")


def options(**overrides: Any) -> EnrichmentRunOptions:
    values = {
        "connection": ConnectionData(Provider.CUSTOM, "https://example.test/v1", "model", "secret-credential"),
        "source_language": "en",
        "target_cefr": "B1",
        "explanation_language": "English",
        "batch_size": 1,
        "concurrency": 1,
        "run_id": "run-1",
    }
    values.update(overrides)
    return EnrichmentRunOptions(**values)


def reply(messages, records):
    payload = json.loads(messages[1]["content"])
    return json.dumps({"sentences": records(payload["sentences"])})


def valid_record(sentence, expression="test phrase"):
    return {
        "sentence_id": sentence["sentence_id"],
        "items": [
            {
                "expression": expression,
                "category": "collocation",
                "evidence_ranges": [{"start": 0, "end": 1}],
                "meaning": "meaning",
                "grammar_pattern": "pattern",
                "example_sentence": "example",
                "cefr": "B1",
                "learning_reason": "reason",
            }
        ],
    }


def test_valid_and_empty_results_are_cached_and_reused(fake_client, cache):
    fake_client.handler = lambda _c, messages, _cancel: reply(
        messages, lambda ss: [valid_record(ss[0]), {"sentence_id": ss[1]["sentence_id"], "items": []}]
    )
    sentences = [make_sentence("a", "hello world"), make_sentence("b", "bye now")]
    result = enrich_sentences(sentences, options(batch_size=2), cache)

    assert [entry.result.state for entry in result.sentences] == ["success", "success"]
    assert [entry.cache_state for entry in result.sentences] == ["succeeded", "succeeded"]
    assert result.sentences[1].result.items == ()
    fake_client.handler = lambda *_: pytest.fail("cached responses should not call the client")
    assert [entry.cache_state for entry in enrich_sentences(sentences, options(batch_size=2), cache).sentences] == [
        "succeeded",
        "succeeded",
    ]


def test_partial_response_keeps_valid_siblings_and_missing_is_never_empty_success(fake_client, cache):
    def records(ss):
        valid = valid_record(ss[0])
        valid["items"].append({"expression": "invalid", "category": "bad", "evidence_ranges": []})
        return [valid]

    fake_client.handler = lambda _c, messages, _cancel: reply(messages, records)
    result = enrich_sentences(
        [make_sentence("a", "hello world"), make_sentence("b", "bye now")], options(batch_size=2), cache
    )

    assert result.sentences[0].result.state == "partial"
    assert len(result.sentences[0].result.items) == 1
    assert result.sentences[0].cache_state == "partial"
    assert result.sentences[1].result.state == "missing"
    assert result.sentences[1].cache_state == "failed"


def test_retry_merges_valid_items_from_prior_partial_cache(fake_client, cache):
    sentence = make_sentence("a", "hello world")

    def partial(messages):
        record = valid_record(json.loads(messages[1]["content"])["sentences"][0])
        record["items"].append({"expression": "invalid", "category": "bad", "evidence_ranges": []})
        return json.dumps({"sentences": [record]})

    fake_client.handler = lambda _c, messages, _cancel: partial(messages)
    first = enrich_sentences([sentence], options(), cache)
    assert first.sentences[0].cache_state == "partial"

    fake_client.handler = lambda _c, messages, _cancel: reply(
        messages, lambda ss: [valid_record(ss[0], expression="second phrase")]
    )
    second = enrich_sentences([sentence], options(run_id="run-2"), cache)

    assert second.sentences[0].cache_state == "succeeded"
    assert {item.expression for item in second.sentences[0].result.items} == {"test phrase", "second phrase"}


def test_unscheduled_cancelled_sentences_do_not_claim_cache_attempts(fake_client, cache, monkeypatch):
    flag = threading.Event()
    claims = []
    original_claim = cache.claim

    def claim(*args, **kwargs):
        claims.append(args[1])
        return original_claim(*args, **kwargs)

    monkeypatch.setattr(cache, "claim", claim)

    def handler(_c, messages, _cancel):
        ss = json.loads(messages[1]["content"])["sentences"]
        flag.set()
        return json.dumps({"sentences": [valid_record(ss[0])]})

    fake_client.handler = handler
    result = enrich_sentences(
        [make_sentence(str(i), f"sentence {i}") for i in range(3)],
        options(concurrency=1),
        cache,
        cancelled=flag.is_set,
    )

    assert claims == ["0"]
    assert result.sentences[0].cache_state == "succeeded"


def test_input_order_is_preserved_when_batches_finish_out_of_order(fake_client, cache):
    def handler(_c, messages, _cancel):
        ss = json.loads(messages[1]["content"])["sentences"]
        if ss[0]["sentence_id"] == "first":
            time.sleep(0.04)
        return json.dumps({"sentences": [valid_record(ss[0])]})

    fake_client.handler = handler
    result = enrich_sentences(
        [make_sentence("first", "one two"), make_sentence("second", "two three")], options(concurrency=2), cache
    )
    assert [entry.sentence_id for entry in result.sentences] == ["first", "second"]


def test_concurrency_is_bounded(fake_client, cache):
    lock = threading.Lock()
    running = peak = 0

    def handler(_c, messages, _cancel):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.02)
        ss = json.loads(messages[1]["content"])["sentences"]
        with lock:
            running -= 1
        return json.dumps({"sentences": [valid_record(ss[0])]})

    fake_client.handler = handler
    inputs = [make_sentence(str(i), f"sentence {i}") for i in range(6)]
    enrich_sentences(inputs, options(concurrency=2), cache)
    assert peak == 2


def test_cancellation_keeps_completed_cache_and_marks_unsent_cancelled(fake_client, cache):
    flag = threading.Event()

    def handler(_c, messages, cancelled):
        ss = json.loads(messages[1]["content"])["sentences"]
        response = json.dumps({"sentences": [valid_record(ss[0])]})
        flag.set()
        assert cancelled()
        return response

    fake_client.handler = handler
    result = enrich_sentences(
        [make_sentence(str(i), f"sentence {i}") for i in range(3)],
        options(concurrency=1),
        cache,
        cancelled=flag.is_set,
    )
    assert result.sentences[0].cache_state == "succeeded"
    assert [entry.error_code for entry in result.sentences[1:]] == ["cancelled", "cancelled"]


def test_connection_error_stops_unsent_batches(fake_client, cache):
    calls = []

    def handler(_c, messages, _cancel):
        ss = json.loads(messages[1]["content"])["sentences"]
        calls.append(ss[0]["sentence_id"])
        raise AIError("The provider returned HTTP 401; check the URL, credential, and model ID.")

    fake_client.handler = handler
    result = enrich_sentences([make_sentence(str(i), f"sentence {i}") for i in range(5)], options(), cache)
    assert len(calls) == 1
    assert all(entry.error_code == "connection_error" for entry in result.sentences)


def test_cache_failures_warn_and_run_uncached(fake_client, cache, monkeypatch):
    def failed(*_args, **_kwargs):
        raise EnrichmentCacheError("cache down")

    monkeypatch.setattr(cache, "get_success", failed)
    monkeypatch.setattr(cache, "claim", failed)
    fake_client.handler = lambda _c, messages, _cancel: reply(messages, lambda ss: [valid_record(ss[0])])
    result = enrich_sentences([make_sentence("a", "hello world")], options(), cache)
    assert result.sentences[0].result.state == "success"
    assert result.sentences[0].cache_state == "uncached"
    assert "cache_unavailable" in result.warning_codes


def test_credential_never_enters_cache_key_material(fake_client, cache, monkeypatch):
    from anki_miner.services.enrichment import service

    captured = {}
    original = service.enrichment_cache_key

    def inspect_key(**kwargs):
        captured.update(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(service, "enrichment_cache_key", inspect_key)
    fake_client.handler = lambda _c, messages, _cancel: reply(messages, lambda ss: [valid_record(ss[0])])
    enrich_sentences([make_sentence("a", "hello world")], options(), cache)
    assert "secret-credential" not in repr(captured)
    assert "credential" not in captured


def test_configured_transport_timeout_and_retry_count_are_used(fake_client, cache):
    fake_client.handler = lambda _c, messages, _cancel: reply(messages, lambda ss: [valid_record(ss[0])])
    enrich_sentences([make_sentence("a", "hello world")], options(timeout_seconds=75, max_retries=1), cache)

    assert fake_client.instances[-1].transport_options == (75, 1)


def test_empty_category_selection_is_successful_empty_without_provider_call(fake_client, cache):
    fake_client.handler = lambda *_: pytest.fail("No request is needed when no categories are selected")
    sentences = [make_sentence("a", "hello")]

    result = enrich_sentences(sentences, options(categories=()), cache)

    assert result.sentences[0].result.state == "success"
    assert result.sentences[0].result.items == ()
    assert result.sentences[0].cache_state == "succeeded"
    assert enrich_sentences(sentences, options(categories=()), cache).sentences[0].cache_state == "succeeded"


def test_cache_can_be_disabled_without_skipping_provider_enrichment(fake_client, cache, monkeypatch):
    monkeypatch.setattr(cache, "get_success", lambda *_args, **_kwargs: pytest.fail("cache should be unused"))
    monkeypatch.setattr(cache, "claim", lambda *_args, **_kwargs: pytest.fail("cache should be unused"))
    fake_client.handler = lambda _c, messages, _cancel: reply(messages, lambda ss: [valid_record(ss[0])])

    result = enrich_sentences([make_sentence("a", "hello world")], options(cache_enabled=False), cache)

    assert result.sentences[0].result.state == "success"
    assert result.sentences[0].cache_state == "uncached"
    assert "cache_unavailable" not in result.sentences[0].warning_codes


def test_changed_sentence_does_not_reuse_prior_success(fake_client, cache):
    calls = 0

    def handler(_c, messages, _cancel):
        nonlocal calls
        calls += 1
        return reply(messages, lambda ss: [valid_record(ss[0], f"reusable phrase {calls}")])

    fake_client.handler = handler
    enrich_sentences([make_sentence("a", "hello world")], options(), cache)
    result = enrich_sentences([make_sentence("a", "hello world!")], options(), cache)
    assert calls == 2
    assert result.sentences[0].result.items[0].expression == "reusable phrase 2"


def test_standalone_single_words_are_suppressed_and_prompt_schema_versions_bumped(fake_client, cache):
    assert PROMPT_VERSION == "sentence-enrichment/v2"
    assert SCHEMA_VERSION == "sentence-enrichment-schema/v2"
    fake_client.handler = lambda _c, messages, _cancel: reply(
        messages,
        lambda ss: [
            {
                "sentence_id": ss[0]["sentence_id"],
                "items": [
                    {
                        "expression": "besteigen",
                        "category": "collocation",
                        "evidence_ranges": [{"start": 3, "end": 3}],
                    },
                    {
                        "expression": "nicht in Frage kommen",
                        "category": "idiom",
                        "evidence_ranges": [{"start": 5, "end": 7}],
                    },
                ],
            }
        ],
    )
    sentence = make_sentence("de-1", "Er will es besteigen, kommt nicht in Frage.")
    result = enrich_sentences([sentence], options(source_language="de"), cache)

    assert result.state == "completed"
    assert result.sentences[0].cache_state == "succeeded"
    assert [item.expression for item in result.sentences[0].result.items] == ["nicht in Frage kommen"]
