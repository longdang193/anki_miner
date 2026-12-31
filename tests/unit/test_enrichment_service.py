from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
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


@pytest.mark.parametrize("unsupported", [-1, 11, 100, True])
def test_extraction_options_reject_item_limits_outside_supported_range(unsupported):
    with pytest.raises(ValueError, match="max_items must be an integer from 0 to 10"):
        options(max_items=unsupported)


def test_largest_supported_singleton_fits_extraction_output_ceiling():
    from anki_miner.services.enrichment import service

    caps = service._EXTRACTION_OUTPUT_ENVELOPE + service._estimate_extraction_output(
        {
            "sentence_id": "reading-" + "x" * 91,
            "text": "a" * 10_000,
            "request_sentence_translation": True,
            "study_sentence_forms": ("a",),
        },
        options(max_items=10).max_items,
        item_reply_units=service.DEFAULT_ITEM_REPLY_UNITS,
    )
    assert caps <= service._MAX_EXTRACTION_OUTPUT_TOKENS
    assert options(max_items=0).max_items == 0


def test_output_aware_extraction_avoids_truncated_wire_replies(monkeypatch, cache):
    from anki_miner.services.ai.client import AIClient
    from anki_miner.services.enrichment import service

    requests = []

    class Response:
        status_code = 200
        headers = {}

        def __init__(self, content):
            self.content = content

        def json(self):
            return {"choices": [{"message": {"content": self.content}}]}

    def request(method, url, **kwargs):
        del method, url
        body = kwargs["json"]
        payload = json.loads(body["messages"][-1]["content"])
        ids = [row["sentence_id"] for row in payload["sentences"]]
        requests.append((ids, body["max_tokens"], "correction_request" in payload))
        rows = [
            {
                "sentence_id": row["sentence_id"],
                "items": [],
                **(
                    {"sentence_translation": "A useful translation. " * 22}
                    if row.get("request_sentence_translation")
                    else {}
                ),
            }
            for row in payload["sentences"]
        ]
        content = json.dumps({"sentences": rows}, ensure_ascii=False)
        return Response(content[: body["max_tokens"] * 3])  # Deterministic reply truncation.

    class WireClient(AIClient):
        def __init__(self, **kwargs):
            super().__init__(request=request, **kwargs)

    monkeypatch.setattr(service, "AIClient", WireClient)
    sentences = [
        replace(make_sentence(str(i), f"This is the source sentence for row {i}."), translation_requested=i < 3)
        for i in range(10)
    ]
    result = enrich_sentences(sentences, options(batch_size=10, max_items=10), cache)
    assert 1 < len(requests) < len(sentences)
    assert [sid for ids, _, _ in requests for sid in ids] == [sentence.sentence_id for sentence in sentences]
    assert all(1024 < budget <= 4096 and not repair for _, budget, repair in requests)
    assert all(item.result.state == "success" for item in result.sentences)
    assert [item.result.sentence_translation is not None for item in result.sentences] == [True] * 3 + [False] * 7

    requests.clear()
    cached = enrich_sentences(sentences, options(batch_size=10, max_items=10), cache)
    assert not requests
    assert [item.result.sentence_translation for item in cached.sentences] == [
        item.result.sentence_translation for item in result.sentences
    ]

    light = [replace(sentence, translation_requested=False) for sentence in sentences]
    enrich_sentences(light, options(batch_size=10, max_items=1, cache_enabled=False), None)
    assert len(requests) == 1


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


def test_missing_response_is_corrected_and_valid_siblings_are_retained(fake_client, cache):
    def records(ss):
        return [valid_record(ss[0])]

    def handler(_c, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        if "correction_request" in payload:
            return json.dumps({"sentences": [valid_record(payload["sentences"][0])]})
        return reply(messages, records)

    fake_client.handler = handler
    result = enrich_sentences(
        [make_sentence("a", "hello world"), make_sentence("b", "bye now")], options(batch_size=2), cache
    )

    assert result.sentences[0].result.state == "success"
    assert len(result.sentences[0].result.items) == 1
    assert result.sentences[0].cache_state == "succeeded"
    assert result.sentences[1].result.state == "success"
    assert result.sentences[1].cache_state == "succeeded"
    assert result.sentences[1].error_code is None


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


def test_uncached_success_is_reused_for_matching_source(fake_client, cache):
    calls = 0

    def handler(_c, messages, _cancel):
        nonlocal calls
        calls += 1
        return reply(messages, lambda ss: [valid_record(ss[0])])

    fake_client.handler = handler
    sentence = make_sentence("a", "hello world")
    first = enrich_sentences([sentence], options(cache_enabled=False), cache)
    resumed = enrich_sentences(
        [sentence],
        options(cache_enabled=False, run_id="after-restart"),
        cache,
        prior_results={"a": first.sentences[0]},
    )

    assert calls == 1
    assert resumed.sentences[0].result == first.sentences[0].result
    assert resumed.sentences[0].cache_state == "uncached"


def test_uncached_partial_items_are_retained_on_resume(fake_client, cache, monkeypatch):
    sentence = make_sentence("a", "hello world")

    def cache_unavailable(*_args, **_kwargs):
        raise EnrichmentCacheError("cache unavailable")

    monkeypatch.setattr(cache, "get_entry", cache_unavailable)
    monkeypatch.setattr(cache, "claim", cache_unavailable)

    def partial_handler(_c, messages, _cancel):
        record = valid_record(json.loads(messages[1]["content"])["sentences"][0], "kept phrase")
        record["items"].append({"expression": "invalid", "category": "bad", "evidence_ranges": []})
        return json.dumps({"sentences": [record]})

    fake_client.handler = partial_handler
    first = enrich_sentences([sentence], options(), cache)
    assert first.sentences[0].cache_state == "uncached"
    assert first.sentences[0].result.state == "partial"

    fake_client.handler = lambda _c, messages, _cancel: reply(
        messages, lambda ss: [valid_record(ss[0], "added phrase")]
    )
    resumed = enrich_sentences(
        [sentence],
        options(run_id="after-restart"),
        cache,
        prior_results={"a": first.sentences[0]},
    )

    assert {item.expression for item in resumed.sentences[0].result.items} == {"kept phrase", "added phrase"}


def test_changed_sentence_does_not_reuse_prior_success(fake_client, cache):
    calls = 0

    def handler(_c, messages, _cancel):
        nonlocal calls
        calls += 1
        return reply(messages, lambda ss: [valid_record(ss[0], f"reusable phrase {calls}")])

    fake_client.handler = handler
    first = enrich_sentences([make_sentence("a", "hello world")], options(), cache)
    result = enrich_sentences(
        [make_sentence("a", "hello world!")],
        options(),
        cache,
        prior_results={"a": first.sentences[0]},
    )
    assert calls == 2
    assert result.sentences[0].result.items[0].expression == "reusable phrase 2"


def test_standalone_single_words_are_suppressed_and_prompt_schema_versions_bumped(fake_client, cache):
    assert PROMPT_VERSION == "sentence-enrichment/v4"
    assert SCHEMA_VERSION == "sentence-enrichment-schema/v4"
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
                        "meaning": "be out of the question",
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


def test_conversational_intent_prompt_preserves_original_dialogue_tokens(fake_client, cache):
    sentence = make_sentence("hedge", "Da bin ich mir nicht so sicher.")

    def handler(_connection, messages, _cancel):
        prompt = messages[0]["content"]
        assert PROMPT_VERSION in prompt
        assert "Do not reduce a whole formula" in prompt
        assert "a negative into a positive" in prompt
        record = json.loads(messages[1]["content"])["sentences"][0]
        assert "local_hints" not in record
        assert record["text"] == sentence.text
        assert [token["text"] for token in record["tokens"]] == [token.text for token in sentence.tokens]
        return json.dumps(
            {
                "sentences": [
                    {
                        "sentence_id": "hedge",
                        "items": [
                            {
                                "expression": "Da bin ich mir nicht so sicher",
                                "category": "conversational_chunk",
                                "meaning": "Expresses a reservation politely.",
                                "evidence_ranges": [{"start": 0, "end": 6}],
                            }
                        ],
                    }
                ],
            }
        )

    fake_client.handler = handler
    result = enrich_sentences([sentence], options(source_language="de"), cache)
    (item,) = result.sentences[0].result.items
    assert item.category == "conversational_chunk"
    assert item.evidence[0].surface_text == sentence.text


def test_translation_fallback_is_shared_cached_and_independent_of_empty_items(fake_client, cache):
    requests = []

    def handler(_connection, messages, _cancel):
        sent = json.loads(messages[1]["content"])["sentences"][0]
        requests.append(sent["request_sentence_translation"])
        return json.dumps(
            {"sentences": [{"sentence_id": sent["sentence_id"], "items": [], "sentence_translation": "Hello there"}]}
        )

    fake_client.handler = handler
    result = enrich_sentences(
        [replace(make_sentence("occurrence-1", "Guten Morgen."), translation_requested=True)],
        options(),
        cache,
    )
    item = result.sentences[0]
    assert item.result.state == "success"
    assert item.result.items == ()
    assert item.result.sentence_translation == "Hello there"
    assert item.cache_state == "succeeded"

    # A second source occurrence reuses the AI translation but keeps extraction occurrence-bound.
    second = enrich_sentences(
        [replace(make_sentence("occurrence-2", "Guten Morgen."), translation_requested=True)],
        options(run_id="run-2"),
        cache,
    )
    assert second.sentences[0].result.sentence_translation == "Hello there"
    assert requests == [True, False]


def test_translation_omission_is_non_blocking_and_does_not_correct(fake_client, cache):
    calls = []

    def handler(_connection, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        calls.append("correction_request" in payload)
        sent = payload["sentences"][0]
        return json.dumps({"sentences": [valid_record(sent)]})

    fake_client.handler = handler
    result = enrich_sentences(
        [replace(make_sentence("needs-translation", "make a choice"), translation_requested=True)],
        options(),
        cache,
    )
    sentence = result.sentences[0]
    assert sentence.result.state == "success"
    assert sentence.cache_state == "succeeded"
    assert sentence.result.items
    assert sentence.result.sentence_translation is None
    assert "translation_unavailable" in sentence.warning_codes
    assert calls == [False]


def test_correction_and_resume_keep_first_valid_translation(fake_client, cache):
    calls = []

    def handler(_connection, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        calls.append("correction_request" in payload)
        sent = payload["sentences"][0]
        if "correction_request" in payload:
            corrected = valid_record(sent, "corrected phrase")
            corrected["sentence_translation"] = ""
            return json.dumps({"sentences": [corrected]})
        invalid = valid_record(sent, "bad phrase")
        invalid["items"][0]["evidence_ranges"] = [{"start": 99, "end": 100}]
        invalid["sentence_translation"] = "original translation"
        return json.dumps({"sentences": [invalid]})

    fake_client.handler = handler
    sentence = replace(make_sentence("correction-translation", "make a choice"), translation_requested=True)
    result = enrich_sentences([sentence], options(), cache)
    item = result.sentences[0]
    assert item.result.state == "success"
    assert item.result.sentence_translation == "original translation"
    assert calls == [False, True]

    fake_client.handler = lambda *_: pytest.fail("successful resumed work should be a cache hit")
    resumed = enrich_sentences([sentence], options(run_id="after-resume"), cache)
    assert resumed.sentences[0].result.sentence_translation == "original translation"
    assert resumed.sentences[0].result.items[0].expression == "corrected phrase"


def test_response_isolation_keeps_valid_siblings_and_unknown_ids_create_no_cache_or_correction(
    fake_client, cache
) -> None:
    calls: list[list[str]] = []

    def handler(_c, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        sent_ids = [s["sentence_id"] for s in payload["sentences"]]
        calls.append(sent_ids)
        if "correction_request" in payload:
            return json.dumps({"sentences": [valid_record(payload["sentences"][0], "corrected phrase")]})
        return json.dumps(
            {
                "sentences": [
                    valid_record(payload["sentences"][0], "valid one"),
                    {
                        "sentence_id": "s2",
                        "items": [
                            valid_record(payload["sentences"][1], "kept two")["items"][0],
                            {"expression": "bad", "category": "invalid_cat", "evidence_ranges": []},
                        ],
                    },
                    {
                        "sentence_id": "provider-unknown-secret",
                        "items": [valid_record(payload["sentences"][0])["items"][0]],
                    },
                ]
            }
        )

    fake_client.handler = handler
    sentences = [
        make_sentence("s1", "hello world"),
        make_sentence("s2", "second sentence here"),
        make_sentence("s3", "missing sentence here"),
    ]
    result = enrich_sentences(sentences, options(batch_size=3, max_items=2), cache)

    # Known invalid and missing sentences receive one correction; valid siblings and unknown IDs do not.
    assert calls[0] == ["s1", "s2", "s3"]
    assert len(calls) == 3
    assert {tuple(call) for call in calls[1:]} == {("s2",), ("s3",)}
    assert result.sentences[0].cache_state == "succeeded"
    assert [i.expression for i in result.sentences[0].result.items] == ["valid one"]
    assert result.sentences[1].cache_state == "succeeded"
    assert {i.expression for i in result.sentences[1].result.items} == {"kept two", "corrected phrase"}
    assert result.sentences[2].cache_state == "succeeded"
    assert [i.expression for i in result.sentences[2].result.items] == ["corrected phrase"]
    assert "unknown_sentence_id" in result.warning_codes
    assert "unknown_sentence_id" not in result.sentences[0].warning_codes
    assert all("provider-unknown-secret" not in repr(d) for d in result.diagnostics)
    import sqlite3

    with sqlite3.connect(cache.path) as db:
        stored_ids = {row[0] for row in db.execute("SELECT sentence_id FROM sentences").fetchall()}
    assert stored_ids == {"s1", "s2", "s3"}


def test_unparseable_batch_response_gets_one_correction_for_known_sentence(fake_client, cache) -> None:
    calls: list[dict[str, Any]] = []

    def handler(_c, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        if "correction_request" in payload:
            sentence = payload["sentences"][0]
            return json.dumps({"sentences": [valid_record(sentence, "recovered phrase")]})
        return '{"sentences": [secret dialogue'

    fake_client.handler = handler
    result = enrich_sentences([make_sentence("s1", "hello world")], options(), cache)

    assert len(calls) == 2
    assert "correction_request" in calls[1]
    assert result.sentences[0].cache_state == "succeeded"
    assert [item.expression for item in result.sentences[0].result.items] == ["recovered phrase"]
    assert all("secret dialogue" not in repr(diagnostic) for diagnostic in result.diagnostics)


@pytest.mark.parametrize("retry_returns_partial", [False, True])
def test_unreadable_batch_retries_bounded_groups_after_untouched_work(fake_client, cache, retry_returns_partial):
    sentences = [make_sentence(str(i), f"test phrase {i}") for i in range(8)]
    calls = []

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[-1]["content"])
        ids = [row["sentence_id"] for row in payload["sentences"]]
        is_retry = "correction_request" in payload
        calls.append((ids, is_retry))
        if not is_retry and ids[0] == "0":
            # Keep the first complete result; nothing in the broken suffix is usable.
            first = json.dumps(valid_record(payload["sentences"][0]))
            return '{"sentences":[' + first + ',{"sentence_id":"1","items":[{"expression":"test'
        if is_retry and retry_returns_partial and len(ids) > 1:
            return reply(messages, lambda rows: [valid_record(row) for row in rows if row["sentence_id"] != "2"])
        return reply(messages, lambda rows: [valid_record(row) for row in rows])

    fake_client.handler = handler
    opts = options(batch_size=6, max_items=1)
    result = enrich_sentences(sentences, opts, cache)
    assert calls == [
        (["0", "1", "2", "3", "4", "5"], False),
        (["6", "7"], False),
        (["1", "2", "3", "4"], True),
        (["5"], True),
    ]
    assert [row.correction_attempted for row in result.sentences] == [False, True, True, True, True, True, False, False]
    assert [row.sentence_id for row in result.sentences if row.result.items] == [
        str(i) for i in range(8) if not (retry_returns_partial and i == 2)
    ]
    assert result.state == ("partial" if retry_returns_partial else "completed")
    for i, sentence in enumerate(sentences):
        from anki_miner.services.enrichment import service

        key = service._cache_key(sentence, opts, "https://example.test/v1")
        assert cache.has_correction_budget_consumed(key, sentence.sentence_id, opts.run_id) == (0 < i < 6)


def test_grouped_response_recovery_excludes_rows_with_unavailable_budget(fake_client, cache, monkeypatch):
    sentences = [make_sentence(str(i), f"test phrase {i}") for i in range(3)]
    consumed = cache.try_consume_correction_budget
    calls = []

    def spend(cache_key, sid, **kwargs):
        if sid == "1":
            raise EnrichmentCacheError("fixture cannot secure retry budget")
        return consumed(cache_key, sid, **kwargs)

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[-1]["content"])
        ids = [row["sentence_id"] for row in payload["sentences"]]
        calls.append(ids)
        if "correction_request" not in payload:
            return "{}"
        assert ids == ["0", "2"]
        return reply(messages, lambda rows: [valid_record(row) for row in rows])

    monkeypatch.setattr(cache, "try_consume_correction_budget", spend)
    fake_client.handler = handler
    result = enrich_sentences(sentences, options(batch_size=3, max_items=1), cache)
    assert calls == [["0", "1", "2"], ["0", "2"]]
    assert [row.correction_attempted for row in result.sentences] == [True, False, True]
    assert [row.sentence_id for row in result.sentences if row.result.items] == ["0", "2"]
    assert "cache_unavailable" in result.sentences[1].warning_codes


def test_empty_correction_resolves_validation_and_preserves_prior_valid_items(fake_client, cache) -> None:
    calls: list[dict[str, Any]] = []

    def handler(_c, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        if "correction_request" in payload:
            return json.dumps({"sentences": [{"sentence_id": "s1", "items": []}]})
        rec = valid_record(payload["sentences"][0], "valid initial")
        rec["items"].append({"expression": "bad", "category": "unsupported", "evidence_ranges": []})
        return json.dumps({"sentences": [rec]})

    fake_client.handler = handler
    result = enrich_sentences([make_sentence("s1", "hello world")], options(), cache)

    assert len(calls) == 2
    assert "correction_request" in calls[1]
    assert calls[1]["correction_request"]["validation_errors"][0]["code"] == "invalid_item"
    assert calls[1]["correction_request"]["validation_errors"][0]["item_index"] == 1
    assert result.state == "completed"
    assert result.sentences[0].cache_state == "succeeded"
    assert [i.expression for i in result.sentences[0].result.items] == ["valid initial"]
    assert result.sentences[0].diagnostics == ()


def test_malformed_correction_stays_partial_with_safe_diagnostics_and_no_second_correction(fake_client, cache) -> None:
    calls: list[dict[str, Any]] = []

    def handler(_c, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        if "correction_request" in payload:
            return "{not valid json secret-dialogue"
        rec = valid_record(payload["sentences"][0], "kept item")
        rec["items"].append({"expression": "bad", "category": "bad_cat", "evidence_ranges": []})
        return json.dumps({"sentences": [rec]})

    fake_client.handler = handler
    first = enrich_sentences([make_sentence("s1", "hello world")], options(run_id="run-logical-1"), cache)

    assert len(calls) == 2
    assert first.state == "partial"
    assert first.sentences[0].cache_state == "partial"
    assert first.sentences[0].correction_attempted is True
    assert [i.expression for i in first.sentences[0].result.items] == ["kept item"]
    assert first.sentences[0].diagnostics
    assert all("secret-dialogue" not in d.message for d in first.sentences[0].diagnostics)

    # Resuming the same logical run runs ordinary retry analysis, NEVER a second correction.
    calls.clear()

    def resume_handler(_c, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        return json.dumps(
            {
                "sentences": [
                    {
                        "sentence_id": "s1",
                        "items": [
                            valid_record(payload["sentences"][0], "kept item")["items"][0],
                            {"expression": "still bad", "category": "bad_cat", "evidence_ranges": []},
                        ],
                    }
                ]
            }
        )

    fake_client.handler = resume_handler
    resumed = enrich_sentences(
        [make_sentence("s1", "hello world")],
        options(run_id="run-logical-1"),
        cache,
        prior_results={first.sentences[0].sentence_id: first.sentences[0]},
    )
    assert len(calls) == 1
    assert "correction_request" not in calls[0]
    assert resumed.sentences[0].cache_state == "partial"
    assert [i.expression for i in resumed.sentences[0].result.items] == ["kept item"]


def test_persisted_valid_items_and_budget_survive_interrupted_correction_on_resume(fake_client, cache) -> None:
    calls: list[dict[str, Any]] = []

    def handler(_c, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        if "correction_request" in payload:
            raise AIError("The provider returned HTTP 503 after 3 attempts.")
        rec = valid_record(payload["sentences"][0], "persisted before dispatch")
        rec["items"].append({"expression": "bad", "category": "bad_cat", "evidence_ranges": []})
        return json.dumps({"sentences": [rec]})

    fake_client.handler = handler
    sentence = make_sentence("s1", "hello world")
    interrupted = enrich_sentences([sentence], options(run_id="run-int-1"), cache)

    assert len(calls) == 2
    assert interrupted.sentences[0].cache_state == "partial"
    assert [i.expression for i in interrupted.sentences[0].result.items] == ["persisted before dispatch"]

    # Resume same logical run: ordinary retry still runs, budget remains consumed (no correction dispatch).
    calls.clear()

    def resume_int_handler(_c, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        return json.dumps(
            {
                "sentences": [
                    {
                        "sentence_id": "s1",
                        "items": [{"expression": "still bad", "category": "bad_cat", "evidence_ranges": []}],
                    }
                ]
            }
        )

    fake_client.handler = resume_int_handler
    resumed = enrich_sentences([sentence], options(run_id="process-restarted-run-id"), cache)
    assert len(calls) == 1
    assert "correction_request" not in calls[0]
    assert resumed.sentences[0].cache_state == "partial"
    assert [i.expression for i in resumed.sentences[0].result.items] == ["persisted before dispatch"]
    assert resumed.sentences[0].logical_run_id == "run-int-1"

    calls.clear()

    def explicit_retry_handler(_c, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        sentence_payload = payload["sentences"][0]
        if "correction_request" in payload:
            return json.dumps({"sentences": [valid_record(sentence_payload, "fresh run correction")]})
        bad = valid_record(sentence_payload, "first attempt this run")
        bad["items"].append({"expression": "invalid", "category": "bad_cat", "evidence_ranges": []})
        return json.dumps({"sentences": [bad]})

    fake_client.handler = explicit_retry_handler
    fresh_run = enrich_sentences(
        [sentence],
        options(run_id="explicit-new-logical-run"),
        cache,
        explicit_retry=True,
    )
    assert len(calls) == 2
    assert "correction_request" in calls[1]
    assert fresh_run.sentences[0].cache_state == "succeeded"
    assert fresh_run.sentences[0].logical_run_id == "explicit-new-logical-run"


def test_correction_uses_bounded_transport_retries_with_single_correction_budget(monkeypatch, cache) -> None:
    from types import SimpleNamespace

    from anki_miner.services.enrichment import service as enrich_svc

    http_calls = []

    def fake_request(method, url, **_kwargs):
        del method, url
        idx = len(http_calls)
        http_calls.append(idx)
        if idx == 0:
            body = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "sentences": [
                                        {
                                            "sentence_id": "s1",
                                            "items": [
                                                valid_record({"sentence_id": "s1"}, "initial valid")["items"][0],
                                                {"expression": "bad", "category": "bad_cat", "evidence_ranges": []},
                                            ],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            }
            return SimpleNamespace(status_code=200, headers={}, json=lambda: body)
        if idx == 1:
            return SimpleNamespace(status_code=503, headers={}, json=lambda: {})
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"sentences": [valid_record({"sentence_id": "s1"}, "recovered after transport retry")]}
                        )
                    }
                }
            ]
        }
        return SimpleNamespace(status_code=200, headers={}, json=lambda: body)

    monkeypatch.setattr(
        enrich_svc,
        "AIClient",
        lambda **kw: __import__("anki_miner.services.ai.client", fromlist=["AIClient"]).AIClient(
            request=fake_request, sleeper=lambda _s: None, random_value=lambda: 0.0, **kw
        ),
    )
    result = enrich_sentences([make_sentence("s1", "hello world")], options(max_retries=1), cache)
    assert len(http_calls) == 3  # 1 initial + 1 failed transport attempt + 1 transport retry for the 1 correction
    assert result.state == "completed"
    assert {i.expression for i in result.sentences[0].result.items} == {
        "initial valid",
        "recovered after transport retry",
    }


def test_cancellation_or_provider_stop_prevents_correction_dispatch_and_budget_consumption(fake_client, cache) -> None:
    flag = threading.Event()
    calls: list[dict[str, Any]] = []

    def cancel_handler(_c, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        flag.set()
        rec = valid_record(payload["sentences"][0], "valid before cancel")
        rec["items"].append({"expression": "bad", "category": "bad_cat", "evidence_ranges": []})
        return json.dumps({"sentences": [rec]})

    fake_client.handler = cancel_handler
    res = enrich_sentences(
        [make_sentence("s1", "hello world")],
        options(run_id="run-cancel-corr"),
        cache,
        cancelled=flag.is_set,
    )
    assert len(calls) == 1
    assert res.sentences[0].cache_state == "partial"
    assert res.sentences[0].correction_attempted is False


def test_correction_is_not_dispatched_when_budget_cannot_be_persisted(fake_client, cache, monkeypatch) -> None:
    calls = []

    def handler(_c, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        if "correction_request" in payload:
            pytest.fail("correction must not run without durable budget")
        record = valid_record(payload["sentences"][0])
        record["items"].append({"expression": "invalid", "category": "bad", "evidence_ranges": []})
        return json.dumps({"sentences": [record]})

    monkeypatch.setattr(
        cache, "try_consume_correction_budget", lambda *_a, **_kw: (_ for _ in ()).throw(EnrichmentCacheError("secret"))
    )
    fake_client.handler = handler
    result = enrich_sentences([make_sentence("s1", "hello world")], options(), cache)

    assert len(calls) == 1
    assert result.sentences[0].cache_state == "partial"
    assert result.sentences[0].correction_attempted is False
    assert "cache_unavailable" in result.sentences[0].warning_codes


def test_aggregate_item_limit_across_correction_and_retry_keeps_existing_and_omits_excess(fake_client, cache) -> None:
    def handler(_c, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        s = payload["sentences"][0]
        if "correction_request" in payload:
            return json.dumps(
                {
                    "sentences": [
                        {
                            "sentence_id": "s1",
                            "items": [
                                valid_record(s, "item two")["items"][0],
                                valid_record(s, "item three omitted")["items"][0],
                            ],
                        }
                    ]
                }
            )
        return json.dumps(
            {
                "sentences": [
                    {
                        "sentence_id": "s1",
                        "items": [
                            valid_record(s, "item one")["items"][0],
                            {"expression": "bad", "category": "bad_cat", "evidence_ranges": []},
                        ],
                    }
                ]
            }
        )

    fake_client.handler = handler
    result = enrich_sentences([make_sentence("s1", "one two three")], options(max_items=2), cache)

    assert result.state == "completed"
    assert result.sentences[0].cache_state == "succeeded"
    assert [i.expression for i in result.sentences[0].result.items] == ["item one", "item two"]


def test_over_cap_correction_resolves_by_deterministic_item_limit(fake_client, cache):
    def handler(_c, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        sentence = payload["sentences"][0]
        if "correction_request" in payload:
            items = [valid_record(sentence, f"corrected {index}")["items"][0] for index in range(3)]
        else:
            items = [
                valid_record(sentence, "initial kept")["items"][0],
                {"expression": "invalid", "category": "bad", "evidence_ranges": []},
            ]
        return json.dumps({"sentences": [{"sentence_id": "s1", "items": items}]})

    fake_client.handler = handler
    result = enrich_sentences([make_sentence("s1", "one two")], options(max_items=1), cache)

    assert result.sentences[0].cache_state == "succeeded"
    assert result.sentences[0].result.state == "success"
    assert len(result.sentences[0].result.items) == 1


def test_resume_eligibility_matrix_and_exception_redaction(fake_client, cache, monkeypatch) -> None:
    from anki_miner.services.enrichment import service as enrich_svc

    sentences = [
        make_sentence("s_pending", "one two"),
        make_sentence("s_stale", "one two"),
        make_sentence("s_active", "one two"),
        make_sentence("s_done", "one two"),
        make_sentence("s_partial", "one two"),
        make_sentence("s_retry_fail", "one two"),
        make_sentence("s_auth_fail", "one two"),
        make_sentence("s_cancelled", "one two"),
    ]
    endpoint = "https://example.test/v1"
    keys = {s.sentence_id: enrich_svc._cache_key(s, options(), endpoint) for s in sentences}
    tokens = ("one", "two")

    cache.enqueue(keys["s_pending"], "s_pending", tokens)
    cache.claim(keys["s_stale"], "s_stale", tokens, owner_id="dead-run")
    import sqlite3

    with sqlite3.connect(cache.path) as db:
        db.execute("UPDATE sentences SET updated_at = 1 WHERE sentence_id = 's_stale'")
    cache.claim(keys["s_active"], "s_active", tokens, owner_id="live-run")
    cache.claim(keys["s_done"], "s_done", tokens, owner_id="old-run")
    cache.finish(keys["s_done"], "s_done", owner_id="old-run", state="succeeded")
    cache.claim(keys["s_partial"], "s_partial", tokens, owner_id="old-run")
    cache.finish(keys["s_partial"], "s_partial", owner_id="old-run", state="partial", error_code="invalid_item")
    cache.claim(keys["s_retry_fail"], "s_retry_fail", tokens, owner_id="old-run")
    cache.finish(keys["s_retry_fail"], "s_retry_fail", owner_id="old-run", state="failed", error_code="provider_error")
    cache.claim(keys["s_auth_fail"], "s_auth_fail", tokens, owner_id="old-run")
    cache.finish(keys["s_auth_fail"], "s_auth_fail", owner_id="old-run", state="failed", error_code="connection_error")
    cache.claim(keys["s_cancelled"], "s_cancelled", tokens, owner_id="old-run")
    cache.finish(keys["s_cancelled"], "s_cancelled", owner_id="old-run", state="cancelled", error_code="cancelled")

    requested: list[str] = []

    def handler(_c, messages, _cancel):
        ss = json.loads(messages[1]["content"])["sentences"]
        requested.extend(s["sentence_id"] for s in ss)
        return json.dumps({"sentences": [valid_record(s) for s in ss]})

    fake_client.handler = handler
    resumed_no_cancel = enrich_sentences(
        sentences,
        options(batch_size=10, run_id="resume-1"),
        cache,
        explicit_retry=False,
        resume_cancelled=False,
    )
    assert set(requested) == {"s_pending", "s_stale", "s_partial", "s_retry_fail"}
    by_sid = {s.sentence_id: s for s in resumed_no_cancel.sentences}
    assert by_sid["s_active"].cache_state == "in_progress"
    assert by_sid["s_done"].cache_state == "succeeded"
    assert by_sid["s_auth_fail"].cache_state == "failed"
    assert by_sid["s_auth_fail"].error_code == "connection_error"
    assert by_sid["s_cancelled"].cache_state == "cancelled"

    # Explicit retry / user-resumed cancelled schedules s_auth_fail and s_cancelled too.
    requested.clear()
    enrich_sentences(
        sentences,
        options(batch_size=10, run_id="resume-2"),
        cache,
        explicit_retry=True,
        resume_cancelled=True,
    )
    assert set(requested) == {"s_auth_fail", "s_cancelled"}

    # Unexpected exception text containing sensitive dialogue/secret must never leak into diagnostics or error_detail.
    monkeypatch.setattr(
        enrich_svc,
        "validate_enrichment_response",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("RAW_DIALOGUE secret-credential sk-leak123456")),
    )
    err_run = enrich_sentences([make_sentence("s_boom", "hello world")], options(cache_enabled=False), None)
    assert "RAW_DIALOGUE" not in err_run.error_detail
    assert "secret-credential" not in err_run.error_detail
    assert "sk-leak123456" not in err_run.error_detail
    assert all("RAW_DIALOGUE" not in d.message for d in err_run.diagnostics)


def test_translation_cache_respects_current_context_and_model(fake_client, cache):
    calls = []

    def handler(connection, messages, _cancel):
        sentence = json.loads(messages[1]["content"])["sentences"][0]
        calls.append((connection.model, sentence.get("translation_context")))
        return json.dumps(
            {
                "sentences": [
                    {
                        "sentence_id": sentence["sentence_id"],
                        "items": [],
                        "sentence_translation": f"translation {len(calls)}",
                    }
                ]
            }
        )

    fake_client.handler = handler
    sentence = replace(
        make_sentence("same-id", "The bank is closed."),
        translation_requested=True,
        translation_context="money",
    )
    old = options()
    changed = replace(sentence, translation_context="river")
    for run_input, run_options, translation in [
        (sentence, old, "translation 1"),
        (changed, old, "translation 2"),
        (changed, old, "translation 2"),
        (changed, replace(old, connection=replace(old.connection, model="updated")), "translation 3"),
    ]:
        result = enrich_sentences([run_input], run_options, cache)
        assert result.sentences[0].result.sentence_translation == translation
    assert calls == [("model", "money"), ("model", "river"), ("updated", "river")]


def test_retry_retains_matching_uncached_translation_but_not_changed_settings(fake_client):
    calls = []

    def handler(connection, messages, _cancel):
        sentence = json.loads(messages[1]["content"])["sentences"][0]
        calls.append(connection.model)
        return json.dumps(
            {
                "sentences": [
                    {
                        **valid_record(sentence, expression=connection.model),
                        "sentence_translation": f"{connection.model} translation",
                    }
                ]
            }
        )

    fake_client.handler = handler
    sentence = replace(make_sentence("resume", "make a choice"), translation_requested=True)
    old = options(cache_enabled=False)
    first = enrich_sentences([sentence], old, None).sentences[0]
    retry_kwargs = {"prior_results": {first.sentence_id: first}}
    same = enrich_sentences([sentence], old, None, **retry_kwargs).sentences[0]
    assert same.result.sentence_translation == "model translation"
    assert calls == ["model"]
    new = replace(old, connection=replace(old.connection, model="new model"))
    changed = enrich_sentences([sentence], new, None, **retry_kwargs).sentences[0]
    assert changed.result.sentence_translation == "new model translation"
    assert [item.expression for item in changed.result.items] == ["new model"]
    assert calls == ["model", "new model"]


def test_enabling_translation_reopens_uncached_success(fake_client):
    calls = []

    def handler(_connection, messages, _cancel):
        sentence = json.loads(messages[1]["content"])["sentences"][0]
        calls.append(sentence["request_sentence_translation"])
        result = valid_record(sentence)
        if sentence["request_sentence_translation"]:
            result["sentence_translation"] = "English translation"
        return json.dumps({"sentences": [result]})

    fake_client.handler = handler
    original = make_sentence("retry", "make a choice")
    run_options = options(cache_enabled=False)
    previous = enrich_sentences([original], run_options, None).sentences[0]
    result = enrich_sentences(
        [replace(original, translation_requested=True)],
        run_options,
        None,
        prior_results={previous.sentence_id: previous},
    )
    assert result.sentences[0].result.sentence_translation == "English translation"
    assert calls == [False, True]


@pytest.mark.parametrize("status", [400, 422])
def test_request_rejection_does_not_stop_later_batches_and_can_resume(status, fake_client, cache):
    calls = []

    def handler(_connection, messages, _cancel):
        sentence = json.loads(messages[1]["content"])["sentences"][0]
        sid = sentence["sentence_id"]
        calls.append(sid)
        if calls == ["invalid-request"]:
            raise AIError(f"The provider returned HTTP {status}; check the URL, credential, and model ID.")
        return json.dumps({"sentences": [valid_record(sentence)]})

    fake_client.handler = handler
    inputs = [make_sentence("invalid-request", "make a choice"), make_sentence("good", "take the lead")]
    first = enrich_sentences(inputs, options(), cache)
    assert first.sentences[0].error_code == "provider_error"
    assert first.sentences[1].result.state == "success"
    assert calls == ["invalid-request", "good"]
    retried = enrich_sentences(inputs, options(run_id="resume"), cache)
    assert retried.state == "completed"
    assert calls == ["invalid-request", "good", "invalid-request"]


def test_translation_recovered_from_other_occurrence_clears_previous_warning(fake_client, cache):
    fake_client.handler = lambda _c, messages, _cancel: reply(messages, lambda ss: [valid_record(ss[0])])
    source = replace(make_sentence("old-id", "make a choice"), translation_requested=True)
    prior = enrich_sentences([source], options(), cache).sentences[0]
    assert "translation_unavailable" in prior.warning_codes

    fake_client.handler = lambda _c, messages, _cancel: reply(
        messages,
        lambda ss: [
            {
                **valid_record(ss[0]),
                "sentence_translation": "English translation",
            }
        ],
    )
    enrich_sentences([replace(source, sentence_id="new-id")], options(), cache)
    fake_client.handler = lambda *_: pytest.fail("a matching cached translation should satisfy the retry")
    retried = enrich_sentences([source], options(), cache, prior_results={source.sentence_id: prior}).sentences[0]
    assert retried.result.sentence_translation == "English translation"
    assert "translation_unavailable" not in retried.warning_codes


def test_filters_category_before_cap_and_keeps_translation_through_correction(fake_client, cache):
    calls = []

    def handler(_connection, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        if "correction_request" in payload:
            return json.dumps({"sentences": [{"sentence_id": "a", "items": []}]})
        valid = valid_record(payload["sentences"][0], "eine Entscheidung treffen")
        valid["sentence_translation"] = "We make a decision."
        valid["items"][0]["evidence_ranges"] = [{"start": 1, "end": 3}]
        valid["items"].insert(0, {**valid["items"][0], "category": "idiom"})
        return json.dumps({"sentences": [valid]})

    fake_client.handler = handler
    sentence = replace(make_sentence("a", "Wir treffen eine Entscheidung."), translation_requested=True)
    opt = options(source_language="de", categories=("collocation",), max_items=1)
    result = enrich_sentences([sentence], opt, cache).sentences[0]
    assert [item.expression for item in result.result.items] == ["eine Entscheidung treffen"]
    assert result.result.sentence_translation == "We make a decision."
    assert len(calls) == 2  # existing bounded correction, no separate translation call
    assert calls[1]["sentences"][0]["request_sentence_translation"] is False
    fake_client.handler = lambda *_: pytest.fail("validated phrase and translation should both be cached")
    assert enrich_sentences([sentence], opt, cache).sentences[0].result == result.result


def test_oversized_sentence_is_flagged_locally_without_blocking_neighbors(fake_client, cache):
    from anki_miner.services.enrichment.service import _MAX_BATCH_CHARS

    sent = []
    progress = []

    def handler(_connection, messages, _cancel):
        assert len(messages[1]["content"]) <= _MAX_BATCH_CHARS

        def records(ss):
            sent.extend(s["sentence_id"] for s in ss)
            return [valid_record(s) for s in ss]

        return reply(messages, records)

    fake_client.handler = handler
    sentences = [
        make_sentence("start", "small phrase"),
        make_sentence("long", " ".join(["word"] * 1000)),
        make_sentence("end", "another phrase"),
    ]
    result = enrich_sentences(sentences, options(batch_size=8), cache, progress_callback=progress.append)
    assert sent == ["start", "end"]
    assert [row.cache_state for row in result.sentences] == ["succeeded", "failed", "succeeded"]
    assert result.sentences[1].error_code == "sentence_payload_too_large"
    assert result.state == "partial"
    assert progress[-1].completed_sentences == 3
    assert progress[-1].failed_sentences == 1


def test_correction_that_cannot_fit_does_not_consume_its_retry_budget(fake_client, cache, monkeypatch):
    from anki_miner.services.enrichment import service

    sentence = make_sentence("s1", "valid phrase")
    size = len(
        service._encode_payload(
            {
                "sentences": [service._provider_sentence_payload(sentence, request_translation=False)],
            }
        )
    )
    monkeypatch.setattr(service, "_MAX_BATCH_CHARS", size)

    def handler(_connection, messages, _cancel):
        payload = json.loads(messages[1]["content"])
        assert "correction_request" not in payload
        valid = valid_record(payload["sentences"][0])
        valid["items"].append({"expression": "bad item"})
        return json.dumps({"sentences": [valid]})

    fake_client.handler = handler
    result = enrich_sentences([sentence], options(), cache).sentences[0]
    assert len(result.result.items) == 1
    assert result.cache_state == "partial"
    assert result.correction_attempted is False
    assert "correction_payload_too_large" in result.warning_codes


def test_correction_checks_exact_limit_after_removing_the_last_detail(fake_client, monkeypatch):
    from anki_miner.services.enrichment import service

    sentence = make_sentence("s1", "valid phrase")
    corrections = []

    def handler(_connection, messages, _cancel):
        content = messages[1]["content"]
        assert len(content) <= service._MAX_BATCH_CHARS
        payload = json.loads(content)
        if "correction_request" in payload:
            corrections.append(payload)
            return json.dumps({"sentences": [{"sentence_id": "s1", "items": []}]})
        valid = valid_record(payload["sentences"][0])
        valid["items"].append({"expression": "bad item"})
        return json.dumps({"sentences": [valid]})

    fake_client.handler = handler
    run_options = options(cache_enabled=False)
    initial = enrich_sentences([sentence], run_options, None).sentences[0]
    assert initial.correction_attempted
    (normal_request,) = corrections
    assert len(normal_request["correction_request"]["validation_errors"]) == 1
    normal_request["correction_request"]["validation_errors"].clear()
    limit = len(service._encode_payload(normal_request))

    corrections.clear()
    monkeypatch.setattr(service, "_MAX_BATCH_CHARS", limit)
    result = enrich_sentences([sentence], run_options, None).sentences[0]
    assert corrections == [normal_request]
    assert result.correction_attempted
    assert result.result.state == "success"
    assert len(result.result.items) == 1

    corrections.clear()
    monkeypatch.setattr(service, "_MAX_BATCH_CHARS", limit - 1)
    skipped = enrich_sentences([sentence], run_options, None).sentences[0]
    assert corrections == []
    assert not skipped.correction_attempted
    assert "correction_payload_too_large" in skipped.warning_codes
    assert len(skipped.result.items) == 1


@pytest.mark.parametrize("record_count", [1, 2])
@pytest.mark.parametrize("spare", [-1, 0, 1, 2])
def test_batch_size_limit_matches_the_actual_json_envelope(fake_client, monkeypatch, record_count, spare):
    from anki_miner.services.enrichment import service

    sentences = [make_sentence(str(i), 'Er sagt: "Gr\u00fc\u00df dich!"') for i in range(record_count)]
    records = [service._provider_sentence_payload(sentence, request_translation=False) for sentence in sentences]
    combined = service._encode_payload({"sentences": records})
    limit = len(combined) + spare
    monkeypatch.setattr(service, "_MAX_BATCH_CHARS", limit)
    requests = []

    def handler(_connection, messages, _cancel):
        content = messages[1]["content"]
        requests.append(content)
        return reply(messages, lambda batch: [{"sentence_id": row["sentence_id"], "items": []} for row in batch])

    fake_client.handler = handler
    result = enrich_sentences(sentences, options(batch_size=2, cache_enabled=False), None)
    if spare >= 0:
        assert requests == [combined]
        assert result.state == "completed"
    elif record_count == 1:
        assert requests == []
        assert result.sentences[0].error_code == "sentence_payload_too_large"
    else:
        assert requests == [service._encode_payload({"sentences": [record]}) for record in records]
        assert result.state == "completed"
    assert all(len(request) <= limit for request in requests)


def test_german_dialogue_context_changes_meaning_and_translation_cache_identity(fake_client, cache):
    target = make_sentence("target", "Das bricht ihm das Genick.")
    figurative = replace(
        target,
        dialogue_context=("Der Skandal kommt morgen raus.", "Dann verliert er seinen Job."),
        translation_requested=True,
    )
    literal = replace(
        figurative,
        dialogue_context=("Er ist von der Leiter gefallen.", "Ruf schnell den Notarzt!"),
    )
    calls = []

    def handler(_connection, messages, _cancel):
        prompt = messages[0]["content"]
        assert "figurative from literal" in prompt
        assert "Only the target text and its tokens are evidence." in prompt
        assert "refusing, repairing or teasing" in prompt
        assert "valency frame" in prompt
        [record] = json.loads(messages[1]["content"])["sentences"]
        assert record["text"] == target.text
        assert [token["text"] for token in record["tokens"]] == [t.text for t in target.tokens]
        calls.append(record["dialogue_context"])
        result = {"sentence_id": "target", "items": [], "sentence_translation": "It will break his neck."}
        if "Skandal" in record["dialogue_context"]["before"]:
            result["items"] = [
                {
                    "expression": "jemandem das Genick brechen",
                    "category": "idiom",
                    "evidence_ranges": [{"start": 1, "end": 4}],
                    "meaning": "To ruin someone's prospects.",
                }
            ]
            result["sentence_translation"] = "That will ruin him."
        return json.dumps({"sentences": [result]})

    fake_client.handler = handler
    params = options(source_language="de")
    first = enrich_sentences([figurative], params, cache).sentences[0]
    assert first.result.items[0].category == "idiom"
    assert first.result.items[0].evidence[0].surface_text == "bricht ihm das Genick."
    assert first.result.sentence_translation == "That will ruin him."
    second = enrich_sentences([literal], params, cache, prior_results={"target": first}).sentences[0]
    assert not second.result.items
    assert second.result.sentence_translation == "It will break his neck."
    assert first.source_fingerprint == second.source_fingerprint
    assert first.request_fingerprint != second.request_fingerprint
    assert len(calls) == 2  # one request per uncached interpretation, no extra pass
    fake_client.handler = lambda *_: pytest.fail("matching context must reuse cache")
    again = enrich_sentences([figurative], params, cache).sentences[0]
    assert again.result.sentence_translation == first.result.sentence_translation
    assert again.result.items == first.result.items


def test_optional_dialogue_context_drops_before_budget_and_cache_identity(fake_client, monkeypatch):
    from anki_miner.services.enrichment import service

    sentence = make_sentence("target", "Das war nicht so gemeint.")
    encoded = service._encode_payload(
        {
            "sentences": [service._provider_sentence_payload(sentence, request_translation=False)],
        }
    )
    monkeypatch.setattr(service, "_MAX_BATCH_CHARS", len(encoded))
    requests = []

    def handler(_connection, messages, _cancel):
        requests.append(messages[1]["content"])
        return json.dumps({"sentences": [{"sentence_id": "target", "items": []}]})

    fake_client.handler = handler
    params = options(source_language="de", cache_enabled=False)
    first = enrich_sentences([sentence], params, None).sentences[0]
    changed = replace(sentence, dialogue_context=("Ich bin beleidigt.", "Tut mir leid!"))
    second = enrich_sentences([changed], params, None, prior_results={"target": first}).sentences[0]
    assert requests == [encoded]
    assert first.request_fingerprint == second.request_fingerprint
    assert second.result.state == "success"


@pytest.mark.parametrize("repair_succeeds", [True, False])
def test_selected_extraction_corrects_all_off_target_results_not_legitimate_empty(fake_client, cache, repair_succeeds):
    sentences = [
        replace(
            make_sentence("a", "Ich habe keine Ahnung, aber er steht unter Druck."), pattern_target_ranges=((3, 3),)
        ),
        replace(make_sentence("b", "Ich sehe einen Tisch."), pattern_target_ranges=((3, 3),)),
    ]
    calls = []

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[-1]["content"])
        ids = [row["sentence_id"] for row in payload["sentences"]]
        calls.append(ids)
        if correction := payload.get("correction_request"):
            assert ids == ["a"]
            assert correction["validation_errors"][0]["code"] == "off_target_patterns"
            if repair_succeeds:
                return reply(
                    messages,
                    lambda rows: [
                        {
                            "sentence_id": "a",
                            "items": [
                                {
                                    "expression": "keine Ahnung",
                                    "category": "fixed_expression",
                                    "meaning": "No idea.",
                                    "evidence_ranges": [{"start": 2, "end": 3}],
                                }
                            ],
                        }
                    ],
                )
            return json.dumps({"sentences": [off_target]})
        return json.dumps({"sentences": [off_target, {"sentence_id": "b", "items": []}]})

    off_target = {
        "sentence_id": "a",
        "items": [
            {
                "expression": "unter Druck",
                "category": "collocation",
                "meaning": "Under pressure.",
                "evidence_ranges": [{"start": 7, "end": 8}],
            }
        ],
    }

    run_options = options(source_language="de", batch_size=2)
    fake_client.handler = handler
    result = enrich_sentences(sentences, run_options, cache)
    assert calls == [["a", "b"], ["a"]]
    assert result.sentences[1].result.items == ()
    if not repair_succeeds:
        rejected = result.sentences[0]
        assert rejected.cache_state == "partial"
        assert rejected.result.items == ()
        assert [flag.code for flag in rejected.result.flags] == ["off_target_patterns"]
        return
    assert [item.expression for item in result.sentences[0].result.items] == ["keine Ahnung"]

    fake_client.handler = lambda *_: pytest.fail("Do not resend genuine empty or corrected rows")
    reused = enrich_sentences(sentences, run_options, cache)
    assert [entry.cache_state for entry in reused.sentences] == ["succeeded", "succeeded"]


def test_off_target_recovery_batches_across_primary_replies_and_keeps_per_row_budget(fake_client, cache):
    sentences = [
        replace(
            make_sentence(str(i), f"Ich habe keine Ahnung, aber er steht unter Druck. {i}"),
            pattern_target_ranges=((3, 3),),
        )
        for i in range(12)
    ]
    ordinary, correction = [], []

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[-1]["content"])
        ids = [row["sentence_id"] for row in payload["sentences"]]
        if repair := payload.get("correction_request"):
            correction.append(ids)
            assert repair["validation_errors"][0]["code"] == "off_target_patterns"
            assert "empty items array" in repair["instruction"]
            assert "pattern_target_ranges" in repair["instruction"]
            rows = [
                {
                    "sentence_id": sid,
                    "items": (
                        [
                            {
                                "expression": "keine Ahnung",
                                "category": "fixed_expression",
                                "meaning": "No idea.",
                                "evidence_ranges": [{"start": 2, "end": 3}],
                            }
                        ]
                        if int(sid) % 4 != 2
                        else []
                    ),
                }
                for sid in ids
            ]
        else:
            ordinary.append(ids)
            rows = [
                {
                    "sentence_id": sid,
                    "items": (
                        [
                            {
                                "expression": "unter Druck",
                                "category": "collocation",
                                "meaning": "Under pressure.",
                                "evidence_ranges": [{"start": 7, "end": 8}],
                            }
                        ]
                        if int(sid) % 3
                        else []
                    ),
                }
                for sid in ids
            ]
        return json.dumps({"sentences": rows})

    fake_client.handler = handler
    params = options(source_language="de", batch_size=4, max_items=1)
    result = enrich_sentences(sentences, params, cache)
    assert ordinary == [["0", "1", "2", "3"], ["4", "5", "6", "7"], ["8", "9", "10", "11"]]
    assert correction == [["1", "2", "4", "5"], ["7", "8", "10", "11"]]
    assert all(row.result.state == "success" for row in result.sentences)
    assert [row.correction_attempted for row in result.sentences] == [i % 3 != 0 for i in range(12)]
    assert [len(row.result.items) for row in result.sentences] == [int(i % 3 != 0 and i % 4 != 2) for i in range(12)]

    fake_client.handler = lambda *_: pytest.fail("Do not resend corrected or legitimate empty rows")
    reused = enrich_sentences(sentences, params, cache)
    assert [row.result.items for row in reused.sentences] == [row.result.items for row in result.sentences]


def test_grounding_only_failure_gets_one_cited_correction_and_reuses_result(fake_client, cache):
    sentence = make_sentence("grounding-repair", "Entscheidung treffen Fehler vermeiden")
    run_options = options(source_language="de")
    calls = []

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        record = valid_record(payload["sentences"][0], "Entscheidung treffen")
        item = {
            **record["items"][0],
            "expression": "Fehler vermeiden",
            "evidence_ranges": (
                [{"start": 2, "end": 3}] if "correction_request" in payload else [{"start": 0, "end": 1}]
            ),
        }
        record["items"].append(item)
        return json.dumps({"sentences": [record]})

    fake_client.handler = handler
    result = enrich_sentences([sentence], run_options, cache).sentences[0]
    assert len(calls) == 2
    correction = calls[1]["correction_request"]
    assert [flag["code"] for flag in correction["validation_errors"]] == ["ungrounded_expression"]
    assert correction["validation_errors"][0]["item_index"] == 1
    assert "exact words in the supplied tokens" in correction["instruction"]
    assert "Do not cite neighboring context" in correction["instruction"]
    assert result.correction_attempted
    assert result.cache_state == "succeeded"
    assert result.warning_codes == ()
    assert [item.expression for item in result.result.items] == ["Entscheidung treffen", "Fehler vermeiden"]

    fake_client.handler = lambda *_: pytest.fail("A repaired sentence must use its validated cache")
    reused = enrich_sentences([sentence], run_options, cache).sentences[0]
    assert reused.cache_state == "succeeded"
    assert {item.expression for item in reused.result.items} == {"Entscheidung treffen", "Fehler vermeiden"}


@pytest.mark.parametrize("repair", ["still_ungrounded", "empty", "echo", "capped", "unrelated"])
def test_unrepaired_grounding_stays_partial_and_preserves_valid_items(fake_client, cache, repair):
    sentence = make_sentence("grounding-partial", "Entscheidung treffen Fehler vermeiden")
    run_options = options(source_language="de", max_items=1 if repair == "capped" else 3)
    calls = []

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        record = valid_record(payload["sentences"][0], "Entscheidung treffen")
        if "correction_request" in payload and repair in {"empty", "echo"}:
            if repair == "empty":
                record["items"].clear()
        else:
            record["items"].append(
                {
                    **record["items"][0],
                    "expression": (
                        "Fehler vermeiden"
                        if repair == "capped" or (repair == "unrelated" and "correction_request" in payload)
                        else "Rechnung bezahlen"
                    ),
                    "evidence_ranges": (
                        [{"start": 0, "end": 1}]
                        if repair == "capped" and "correction_request" not in payload
                        else [{"start": 2, "end": 3}]
                    ),
                }
            )
        return json.dumps({"sentences": [record]})

    fake_client.handler = handler
    result = enrich_sentences([sentence], run_options, cache).sentences[0]
    assert len(calls) == 2
    assert result.correction_attempted
    assert result.cache_state == "partial"
    assert "ungrounded_expression" in result.warning_codes
    expected = ["Entscheidung treffen", "Fehler vermeiden"] if repair == "unrelated" else ["Entscheidung treffen"]
    assert [item.expression for item in result.result.items] == expected

    # A resumed run can retry the regular extraction, but cannot spend a
    # second repair for the same sentence in this logical run.
    calls.clear()
    resumed = enrich_sentences([sentence], run_options, cache).sentences[0]
    assert len(calls) == 1
    assert "correction_request" not in calls[0]
    assert resumed.cache_state == "partial"
    assert resumed.correction_attempted
    assert [item.expression for item in resumed.result.items] == expected


@pytest.mark.parametrize("batch_retry", ["echo", "missing", "malformed"])
def test_resume_preserves_cached_grounding_diagnostics_without_rejected_identity(
    fake_client,
    cache,
    batch_retry,
):
    sentence = make_sentence("cached-grounding", "Entscheidung treffen Fehler vermeiden")
    options_before = options(source_language="de", run_id="before-repair")
    stopped = threading.Event()

    def legacy_partial(_connection, messages, _cancelled):
        payload = json.loads(messages[1]["content"])
        assert "correction_request" not in payload
        record = valid_record(payload["sentences"][0], "Entscheidung treffen")
        record["items"].append(
            {
                **record["items"][0],
                "expression": "Rechnung bezahlen",
                "evidence_ranges": [{"start": 2, "end": 3}],
            }
        )
        stopped.set()  # Persist a partial cache with no correction budget used.
        return json.dumps({"sentences": [record]})

    fake_client.handler = legacy_partial
    previous = enrich_sentences([sentence], options_before, cache, cancelled=stopped.is_set).sentences[0]
    assert previous.cache_state == "partial"
    assert not previous.correction_attempted
    assert "ungrounded_expression" in previous.warning_codes

    calls = []

    def resumed_provider(_connection, messages, _cancelled):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        record = valid_record(payload["sentences"][0], "Entscheidung treffen")
        if "correction_request" not in payload:
            if batch_retry == "missing":
                return json.dumps({"sentences": []})
            if batch_retry == "malformed":
                return "{"
        else:
            assert "exact words in the supplied tokens" in payload["correction_request"]["instruction"]
            assert "ungrounded_expression" in {
                flag["code"] for flag in payload["correction_request"]["validation_errors"]
            }
            record["items"].append(
                {
                    **record["items"][0],
                    "expression": "Fehler vermeiden",
                    "evidence_ranges": [{"start": 2, "end": 3}],
                }
            )
        return json.dumps({"sentences": [record]})

    fake_client.handler = resumed_provider
    resumed = enrich_sentences(
        [sentence],
        replace(options_before, run_id="resume-repair"),
        cache,
        prior_results={sentence.sentence_id: previous},
    ).sentences[0]
    assert [("correction_request" in payload) for payload in calls] == [False, True]
    assert resumed.logical_run_id == options_before.run_id
    assert resumed.cache_state == "partial"
    assert resumed.correction_attempted
    assert "ungrounded_expression" in resumed.warning_codes
    assert [item.expression for item in resumed.result.items] == ["Entscheidung treffen", "Fehler vermeiden"]


def test_grounding_correction_clears_only_the_same_expression_and_category(fake_client, cache):
    sentence = make_sentence("grounding-mixed", "Entscheidung treffen Fehler vermeiden Termine planen Kunden beraten")
    calls = []

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        record = valid_record(payload["sentences"][0], "Entscheidung treffen")
        template = record["items"][0]
        if "correction_request" in payload:
            record["items"] = [
                {**template, "expression": "Fehler vermeiden", "evidence_ranges": [{"start": 2, "end": 3}]},
                {**template, "expression": "Kunden beraten", "evidence_ranges": [{"start": 6, "end": 7}]},
            ]
        else:
            record["items"].extend(
                [
                    {**template, "expression": "Fehler vermeiden"},
                    {**template, "expression": "Termine planen", "evidence_ranges": [{"start": 6, "end": 7}]},
                ]
            )
        return json.dumps({"sentences": [record]})

    fake_client.handler = handler
    result = enrich_sentences([sentence], options(source_language="de"), cache).sentences[0]
    assert len(calls) == 2
    assert result.correction_attempted
    assert result.cache_state == "partial"
    assert [flag.item_index for flag in result.diagnostics if flag.code == "ungrounded_expression"] == [2]
    assert [item.expression for item in result.result.items] == [
        "Entscheidung treffen",
        "Fehler vermeiden",
        "Kunden beraten",
    ]


def test_bulk_study_sentence_uses_same_batch_and_separate_versioned_cache(fake_client, cache):
    from anki_miner.services.enrichment import service

    original = "Sonderangebote. Wir liefern neue Gerate zu gunstigen Preisen."
    eligible = replace(make_sentence("eligible", original), study_sentence_forms=("Preisen",))
    ordinary = make_sentence("ordinary", "Wir liefern gute Ware.")
    suggestion = "Wir liefern neue Gerate zu gunstigen Preisen."
    run_options = options(source_language="de", batch_size=2, max_items=2)
    calls = []

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        assert [row["sentence_id"] for row in payload["sentences"]] == ["eligible", "ordinary"]
        assert payload["sentences"][0]["study_sentence_forms"] == ["Preisen"]
        assert "study_sentence_forms" not in payload["sentences"][1]
        assert "do not add facts" in messages[0]["content"].lower()
        assert "Only when a target record includes study_sentence_forms" in messages[0]["content"]
        return json.dumps(
            {
                "sentences": [
                    {"sentence_id": "eligible", "items": [], "study_sentence": suggestion},
                    {"sentence_id": "ordinary", "items": [], "study_sentence": "Wir liefern Ware."},
                ]
            }
        )

    fake_client.handler = handler
    before = (eligible, ordinary)
    result = enrich_sentences(before, run_options, cache)
    assert len(calls) == 1
    assert [entry.result.study_sentence for entry in result.sentences] == [suggestion, None]
    assert eligible.text == original
    key = service._study_sentence_cache_key(eligible, run_options, "https://example.test/v1")
    assert cache.get_study_sentences([key]) == {key: suggestion}
    assert key != service._study_sentence_cache_key(
        replace(eligible, study_sentence_forms=("Gerate",)),
        run_options,
        "https://example.test/v1",
    )

    fake_client.handler = lambda *_: pytest.fail("A valid bulk result must be reused")
    reused = enrich_sentences(before, run_options, EnrichmentCache(cache.path))
    assert [entry.result.study_sentence for entry in reused.sentences] == [suggestion, None]


@pytest.mark.parametrize(
    "reply_study",
    [
        "Wir liefern neue Gerate zu gunstigen Preisen. Noch heute.",
        "Wir liefern neue Gerate zu gunstigen Preisen fur 3 Euro.",
        "Wir liefern neue Gerate zu gunstigen Preisen und Reifen zu Preisen.\\n",
        "Wir liefern neue Gerate zu Werkpreisen.",
        {"text": "Wir liefern neue Gerate zu gunstigen Preisen."},
        None,
    ],
)
def test_bad_optional_study_sentence_does_not_invalidate_good_extraction(fake_client, cache, reply_study):
    original = "Wir liefern neue Gerate zu gunstigen Preisen."
    source = replace(make_sentence("optional", original), study_sentence_forms=("Gerate", "Preisen"))
    calls = []

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        record = valid_record(payload["sentences"][0], "zu gunstigen Preisen")
        record["items"][0]["evidence_ranges"] = [{"start": 4, "end": 6}]
        record["study_sentence"] = reply_study
        return json.dumps({"sentences": [record]})

    fake_client.handler = handler
    run_options = options(source_language="de")
    result = enrich_sentences([source], run_options, cache).sentences[0]
    assert len(calls) == 1
    assert result.cache_state == "succeeded"
    assert len(result.result.items) == 1
    assert result.result.study_sentence is None
    fake_client.handler = lambda *_: pytest.fail("An optional omission must not trigger a retry")
    reused = enrich_sentences([source], run_options, cache).sentences[0]
    assert reused.result.study_sentence is None


def test_study_only_request_does_not_require_extraction_categories(fake_client, cache):
    source = replace(
        make_sentence("only-study", "Hinweis. Wir liefern neue Gerate zu gunstigen Preisen."),
        study_sentence_forms=("Preisen",),
    )
    calls = []

    def handler(_connection, messages, _cancelled):
        calls.append(json.loads(messages[1]["content"]))
        return json.dumps(
            {
                "sentences": [
                    {
                        "sentence_id": source.sentence_id,
                        "items": [],
                        "study_sentence": "Wir liefern neue Gerate zu gunstigen Preisen.",
                    }
                ]
            }
        )

    fake_client.handler = handler
    result = enrich_sentences([source], options(source_language="de", categories=()), cache).sentences[0]
    assert len(calls) == 1
    assert result.cache_state == "succeeded"
    assert result.result.study_sentence == "Wir liefern neue Gerate zu gunstigen Preisen."


def test_study_unicode_anchors_and_numeric_guards():
    from anki_miner.services.enrichment.study_sentence import validated_study_sentence

    target = ("Preisen",)
    original = "Kategorie 9: Die Firma bietet 30 Geräte zu günstigen Preisen an. Kontakt telefonisch."
    assert validated_study_sentence(
        "Die Firma bietet 30 Geräte zu günstigen Preisen an.",
        "de",
        target,
        source_text=original,
    )
    assert (
        validated_study_sentence(
            "Die Firma bietet Geräte zu günstigen Preisen an.",
            "de",
            target,
            source_text=original,
        )
        is None
    )
    assert (
        validated_study_sentence(
            "Die Firma bietet 40 Geräte zu günstigen Preisen an.",
            "de",
            target,
            source_text=original,
        )
        is None
    )
    assert (
        validated_study_sentence(
            "Die Firma bietet 30 Geräte zu Sonderpreisen an.",
            "de",
            target,
            source_text=original,
        )
        is None
    )
    assert (
        validated_study_sentence(
            "Die Firma bietet Geräte zu günstigen Preisen an.",
            "de",
            target,
            source_text="Die Firma bietet keine Geräte zu günstigen Preisen an.",
        )
        is None
    )


def test_study_retry_is_explicit_and_never_replaces_extraction(fake_client, cache):
    source = replace(
        make_sentence("retry", "Heading: We sell used laptops at low prices."), study_sentence_forms=("laptops",)
    )
    generated = "We sell used laptops at low prices."
    calls = []

    def extraction_reply(_connection, messages, _cancel):
        calls.append("extraction")
        record = valid_record(json.loads(messages[1]["content"])["sentences"][0])
        return json.dumps({"sentences": [record]})

    fake_client.handler = extraction_reply
    first = enrich_sentences([source], options(), cache).sentences[0]
    assert first.study_retry_available
    assert not first.study_retry_attempted
    assert first.result.state == "success"
    assert first.result.items
    default_reopen = enrich_sentences([source], options(run_id="reopen"), cache).sentences[0]
    assert default_reopen.result.items == first.result.items
    assert default_reopen.study_retry_available
    assert calls == ["extraction"]

    def study_reply(_connection, messages, _cancel):
        calls.append("study")
        records = json.loads(messages[1]["content"])["sentences"]
        assert [record["sentence_id"] for record in records] == ["retry"]
        assert records[0]["study_sentence_forms"] == ["laptops"]
        assert "tokens" not in records[0]
        assert records[0].get("request_sentence_translation") is not True
        assert "study sentence only" in messages[0]["content"]
        # The provider must not be able to replace any original extraction.
        bad_record = valid_record(records[0], expression="different response")
        bad_record["study_sentence"] = generated
        return json.dumps({"sentences": [bad_record]})

    fake_client.handler = study_reply
    retried = enrich_sentences([source], options(run_id="retry"), cache, retry_study_sentences=True).sentences[0]
    assert retried.study_retry_attempted
    assert not retried.study_retry_available
    assert retried.cache_state == "succeeded"
    assert retried.result.study_sentence == generated
    assert retried.result.items == first.result.items
    assert FakeClient.instances[-1].transport_options[1] == 0
    replayed = enrich_sentences([source], options(run_id="replay"), cache, retry_study_sentences=True).sentences[0]
    assert replayed.result == retried.result
    assert calls == ["extraction", "study"]


@pytest.mark.parametrize("cached", [True, False])
def test_bad_explicit_study_response_consumes_one_budget_but_keeps_success(fake_client, cache, cached):
    source = replace(
        make_sentence("failed-study", "Heading: We sell used laptops at low prices."), study_sentence_forms=("laptops",)
    )
    run_options = options(cache_enabled=cached)
    stored = cache if cached else None
    fake_client.handler = lambda _c, m, _cancel: reply(m, lambda rows: [valid_record(rows[0])])
    first = enrich_sentences([source], run_options, stored).sentences[0]
    assert first.study_retry_available

    calls = []

    def invalid_study(_connection, messages, _cancel):
        calls.append("study")
        return reply(
            messages,
            lambda rows: [
                {"sentence_id": rows[0]["sentence_id"], "items": [], "study_sentence": "The supermarket is closed."}
            ],
        )

    fake_client.handler = invalid_study
    prior = {first.sentence_id: first}
    automatic = enrich_sentences([source], run_options, stored, prior_results=prior).sentences[0]
    assert calls == []
    assert automatic.study_retry_available

    retry_run = enrich_sentences(
        [source],
        replace(run_options, run_id="retry"),
        stored,
        prior_results=prior,
        retry_study_sentences=True,
    )
    retried = retry_run.sentences[0]
    assert retried.result == first.result
    assert retried.error_code is None
    assert retried.study_retry_attempted
    assert not retried.study_retry_available
    assert "study_sentence_retry_unavailable" in retry_run.warning_codes

    # Cache mode survives a full restart; no-cache mode is bounded by the
    # retained immutable result passed back by the explicit button.
    retry_prior = {retried.sentence_id: retried} if not cached else None
    replayed = enrich_sentences(
        [source],
        replace(run_options, run_id="retry-again"),
        stored,
        prior_results=retry_prior,
        retry_study_sentences=True,
    ).sentences[0]
    assert replayed.result == first.result
    assert not replayed.study_retry_available
    assert calls == ["study"]


def test_study_only_retry_does_not_start_new_extraction(fake_client, cache):
    source = replace(make_sentence("new", "We sell used laptops."), study_sentence_forms=("laptops",))
    fake_client.handler = lambda *_: pytest.fail("study-only retry must not start new extraction")
    retried = enrich_sentences([source], options(), cache, retry_study_sentences=True).sentences[0]
    assert retried.error_code == "study_retry_requires_successful_extraction"
    assert not retried.study_retry_attempted


def test_unknown_negation_guard_rejects_french_rewrite_but_accepts_verbatim_source_excerpt():
    from anki_miner.services.enrichment.study_sentence import validated_study_sentence

    source = "Elle ne peut pas vendre son ordinateur. Il est trop ancien."
    assert (
        validated_study_sentence(
            "Elle peut vendre son ordinateur.",
            "fr",
            ("ordinateur",),
            source_text=source,
        )
        is None
    )
    assert (
        validated_study_sentence(
            "Elle ne peut pas vendre son ordinateur.",
            "fr",
            ("ordinateur",),
            source_text=source,
        )
        == "Elle ne peut pas vendre son ordinateur."
    )
    assert (
        validated_study_sentence(
            "Elle ne peut pas vendre son ordinateur?",
            "fr",
            ("ordinateur",),
            source_text=source,
        )
        is None
    )


def test_study_retry_cache_assigns_one_batch_claim_and_preserves_valid_values(fake_client, cache, monkeypatch):
    first = replace(make_sentence("a", "Ad: We sell used laptops."), study_sentence_forms=("laptops",))
    second = replace(make_sentence("b", "Notice: We offer free pickup."), study_sentence_forms=("pickup",))
    fake_client.handler = lambda _c, m, _cancel: reply(m, lambda rows: [valid_record(row) for row in rows])
    run_options = options(batch_size=2)
    enrich_sentences([first, second], run_options, cache)
    calls = []
    reserve = cache.try_consume_study_retries

    def track_reservation(keys):
        calls.append(tuple(keys))
        return reserve(keys)

    monkeypatch.setattr(cache, "try_consume_study_retries", track_reservation)
    fake_client.handler = lambda _c, m, _cancel: reply(
        m,
        lambda rows: [
            {
                "sentence_id": row["sentence_id"],
                "items": [],
                "study_sentence": "We sell used laptops." if row["sentence_id"] == "a" else "We offer free pickup.",
            }
            for row in rows
        ],
    )
    retry = enrich_sentences([first, second], run_options, cache, retry_study_sentences=True)
    assert [len(keys) for keys in calls] == [2]
    assert all(item.result.study_sentence for item in retry.sentences)

    def unavailable(_keys):
        raise EnrichmentCacheError("budget unavailable")

    monkeypatch.setattr(cache, "get_study_retry_attempts", unavailable)
    fake_client.handler = lambda *_: pytest.fail("valid values must remain reusable if the retry budget is unreadable")
    replay = enrich_sentences([first, second], options(batch_size=2, run_id="replay"), cache)
    assert [item.result for item in retry.sentences] == [item.result for item in replay.sentences]
    assert not any(item.study_retry_available for item in replay.sentences)


def test_failed_study_claim_does_not_dispatch_or_invalidate_extraction(fake_client, cache, monkeypatch):
    source = replace(make_sentence("line", "Ad: We sell used laptops."), study_sentence_forms=("laptops",))
    fake_client.handler = lambda _c, m, _cancel: reply(m, lambda rows: [valid_record(rows[0])])
    first = enrich_sentences([source], options(), cache).sentences[0]

    def unavailable(_keys):
        raise EnrichmentCacheError("budget unavailable")

    monkeypatch.setattr(cache, "try_consume_study_retries", unavailable)
    fake_client.handler = lambda *_: pytest.fail("do not dispatch an unreserved retry")
    retried = enrich_sentences([source], options(), cache, retry_study_sentences=True).sentences[0]
    assert retried.result == first.result
    assert not retried.study_retry_available
    assert not retried.study_retry_attempted


def test_complete_enrichment_with_redundant_closing_tokens_does_not_spend_correction(fake_client, cache):
    sentences = [make_sentence("ad", "gute Preise"), make_sentence("retail", "breite Auswahl")]
    calls = []

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[1]["content"])
        calls.append(payload)
        records = [
            valid_record(record, phrase)
            for record, phrase in zip(payload["sentences"], ("gute Preise", "breite Auswahl"), strict=True)
        ]
        return json.dumps({"sentences": records}) + "]}"

    fake_client.handler = handler
    result = enrich_sentences(sentences, options(source_language="de", batch_size=2), cache)
    assert len(calls) == 1
    assert "correction_request" not in calls[0]
    assert [entry.cache_state for entry in result.sentences] == ["succeeded", "succeeded"]
    assert all(not entry.correction_attempted for entry in result.sentences)

    fake_client.handler = lambda *_: pytest.fail("A validated recovered reply must be reused")
    reused = enrich_sentences(sentences, options(source_language="de", batch_size=2), cache)
    assert [entry.cache_state for entry in reused.sentences] == ["succeeded", "succeeded"]


@pytest.mark.parametrize(("citation", "expected"), [((1, 2), "noch heute"), ((0, 1), None)])
def test_success_cache_revalidates_legacy_german_citations(fake_client, cache, citation, expected):
    from anki_miner.services.enrichment import service

    sentence = make_sentence("s1", "Finden Sie noch heute passende Angebote!")
    run_options = options(source_language="de")
    key = service._cache_key(sentence, run_options, "https://example.test/v1")
    assert cache.claim(key, "s1", tuple(t.text for t in sentence.tokens), owner_id="previous")
    start, end = citation
    cache.merge_items(
        key,
        "s1",
        items={
            "legacy": {
                "expression": "noch heute",
                "category": "fixed_expression",
                "evidence": [{"start": start, "end": end}],
                "meaning": "today",
            },
        },
        owner_id="previous",
    )
    cache.finish(key, "s1", owner_id="previous", state="succeeded")
    fake_client.handler = lambda *_: pytest.fail("Legacy extraction should be revalidated without a model call")

    result = enrich_sentences([sentence], run_options, cache)
    (outcome,) = result.sentences
    if expected is not None:
        assert outcome.cache_state == "succeeded"
        assert outcome.result.items[0].evidence[0].surface_text == expected
        assert not result.diagnostics
    else:
        assert outcome.cache_state == "partial"
        assert not outcome.result.items
        assert [flag.code for flag in result.diagnostics] == ["ungrounded_expression"]


def test_complete_only_override_buckets_extraction_and_correction_to_actual_wire_limit(monkeypatch, cache):
    from anki_miner.services.ai.client import DEFAULT_COMPLETION_OUTPUT_TOKENS, AIClient
    from anki_miner.services.enrichment import service

    requests = []
    overridden = []

    def request(method, url, **kwargs):
        del method, url
        wire = kwargs["json"]
        payload = json.loads(wire["messages"][-1]["content"])
        records = payload["sentences"]
        repair = "correction_request" in payload
        estimate = service._EXTRACTION_OUTPUT_ENVELOPE + sum(
            service._estimate_extraction_output(record, 3) for record in records
        )
        assert wire["max_tokens"] == DEFAULT_COMPLETION_OUTPUT_TOKENS
        assert estimate <= wire["max_tokens"]
        requests.append(([record["sentence_id"] for record in records], repair))
        rows = [valid_record(record, "phrase one") for record in records if repair or record["sentence_id"] != "1"]
        return SimpleNamespace(
            status_code=200,
            headers={},
            json=lambda: {"choices": [{"message": {"content": json.dumps({"sentences": rows})}}]},
        )

    class LegacyOverride(AIClient):
        def __init__(self, **kwargs):
            super().__init__(request=request, **kwargs)

        def complete(self, connection, messages):
            overridden.append(True)
            return super().complete(connection, messages)

    monkeypatch.setattr(service, "AIClient", LegacyOverride)
    sentences = [make_sentence(str(idx), "The source has words") for idx in range(6)]
    result = enrich_sentences(sentences, options(batch_size=10, max_items=3, concurrency=1), cache)
    batch_ids = [sid for ids, repair in requests if not repair for sid in ids]
    assert batch_ids == [sentence.sentence_id for sentence in sentences]
    assert [(ids, repair) for ids, repair in requests if repair] == [(["1"], True)]
    assert len(requests) == len(overridden) == 4
    assert all(item.result.state == "success" for item in result.sentences)


def test_complete_only_singleton_beyond_output_capacity_is_reported_without_sending(cache):
    from anki_miner.services.enrichment import service

    class LegacyOnly:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _connection, messages):
            payload = json.loads(messages[-1]["content"])
            assert [record["sentence_id"] for record in payload["sentences"]] == ["fits"]
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "sentences": [valid_record(payload["sentences"][0], "two words")],
                    }
                )
            )

    results = []
    run_options = options(max_items=7, batch_size=10, concurrency=1)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(service, "AIClient", LegacyOnly)
        outgoing = [
            replace(make_sentence("reply-overflow", "word " * 120), translation_requested=True),
            make_sentence("input-overflow", "word " * 8000),
            make_sentence("fits", "two words"),
        ]
        run = enrich_sentences(outgoing, run_options, cache, progress_callback=results.append)
    reply, incoming, fits = run.sentences
    assert reply.error_code == "sentence_output_budget_exceeded"
    assert reply.diagnostics[0].code == reply.error_code
    assert not reply.correction_attempted
    assert incoming.error_code == "sentence_payload_too_large"
    assert fits.result.state == "success"
    assert results[0].state == "queued"
    assert results[0].failed_sentences == 2
    assert set(results[0].error_codes) == {"sentence_output_budget_exceeded", "sentence_payload_too_large"}

    class BudgetCapable(LegacyOnly):
        def complete_with_output_budget(self, _connection, messages, *, max_tokens):
            payload = json.loads(messages[-1]["content"])
            [record] = payload["sentences"]
            assert record["sentence_id"] == "reply-overflow"
            assert max_tokens > 1024
            row = {**valid_record(record, "two words"), "sentence_translation": "A translation."}
            return SimpleNamespace(text=json.dumps({"sentences": [row]}))

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(service, "AIClient", BudgetCapable)
        retry = enrich_sentences(outgoing, run_options, cache)
    assert retry.sentences[0].result.sentence_translation == "A translation."
    assert retry.sentences[0].cache_state == "succeeded"
    assert retry.sentences[1].error_code == "sentence_payload_too_large"
    assert retry.sentences[2].cache_state == "succeeded"


def test_dynamic_mock_attributes_do_not_advertise_extraction_transport_support():
    from unittest.mock import MagicMock

    from anki_miner.services.ai.client import AIClient
    from anki_miner.services.enrichment import service

    client = MagicMock(spec=AIClient)
    assert service._budgeted_completion(client) is None
    client.complete_with_output_budget = lambda *_args, **_kwargs: None
    assert service._budgeted_completion(client) is client


def _max_length_study_sentence():
    return "We sell used laptops " + "in town " * 34 + "abroad."


@pytest.mark.parametrize("stage", ["native-retry", "phrase-recovery"])
@pytest.mark.parametrize("legacy", [True, False])
def test_study_only_uses_wire_output_budget_before_claiming(monkeypatch, cache, stage, legacy):
    from anki_miner.services.ai.client import DEFAULT_COMPLETION_OUTPUT_TOKENS, AIClient
    from anki_miner.services.enrichment import service
    from anki_miner.services.enrichment.study_sentence import MAX_STUDY_SENTENCE_CHARS

    generated = _max_length_study_sentence()
    assert len(generated) == MAX_STUDY_SENTENCE_CHARS
    sentences = [
        replace(
            make_sentence(str(idx), f"Section {chr(65 + idx)}: " + ("Offers " * 18) + generated),
            study_sentence_forms=("used laptops",),
        )
        for idx in range(10)
    ]
    requests = []
    ordinary_dispatch = []
    per_run_options = options(batch_size=20, max_items=0, categories=())
    seeding = stage == "native-retry"

    def request(method, url, **kwargs):
        del method, url
        wire = kwargs["json"]
        records = json.loads(wire["messages"][-1]["content"])["sentences"]
        if seeding:
            rows = [{"sentence_id": record["sentence_id"], "items": []} for record in records]
        else:
            assert "study sentence only" in wire["messages"][0]["content"]
            assert all("tokens" not in record for record in records)
            minimum = service._EXTRACTION_OUTPUT_ENVELOPE + sum(
                service._estimate_extraction_output(record, 0) for record in records
            )
            assert minimum <= wire["max_tokens"]
            if legacy:
                assert wire["max_tokens"] == DEFAULT_COMPLETION_OUTPUT_TOKENS
            requests.append((wire["max_tokens"], [record["sentence_id"] for record in records]))
            rows = [
                {
                    "sentence_id": record["sentence_id"],
                    "items": [],
                    "study_sentence": generated,
                }
                for record in records
            ]
        content = json.dumps({"sentences": rows}, ensure_ascii=False)[: wire["max_tokens"]]
        return SimpleNamespace(
            status_code=200,
            headers={},
            json=lambda: {"choices": [{"message": {"content": content}}]},
        )

    class FakeHttpClient(AIClient):
        def __init__(self, **kwargs):
            super().__init__(request=request, **kwargs)

    class LegacyOverride(FakeHttpClient):
        def complete(self, connection, messages):
            if not seeding:
                ordinary_dispatch.append(True)
            return super().complete(connection, messages)

    monkeypatch.setattr(service, "AIClient", LegacyOverride if legacy else FakeHttpClient)

    def invoke():
        if stage == "native-retry":
            result = enrich_sentences(sentences, per_run_options, cache, retry_study_sentences=True)
            assert all(entry.study_retry_attempted and not entry.study_retry_available for entry in result.sentences)
            return {entry.sentence_id: entry.result.study_sentence for entry in result.sentences}
        return service.repair_phrase_study_sentences(sentences, per_run_options, cache, cancelled=lambda: False)

    if seeding:
        result = enrich_sentences(sentences, per_run_options, cache)
        assert all(entry.study_retry_available for entry in result.sentences)
        seeding = False

    expected = {sentence.sentence_id: generated for sentence in sentences}
    assert invoke() == expected
    assert [sid for _, batch in requests for sid in batch] == list(expected)
    if legacy:
        assert len(requests) == len(ordinary_dispatch) == 5
    else:
        assert len(requests) == 1
        assert requests[0][0] > DEFAULT_COMPLETION_OUTPUT_TOKENS
        assert not ordinary_dispatch

    prior_requests = requests.copy()
    assert invoke() == expected
    assert requests == prior_requests


@pytest.mark.parametrize("stage", ["translation-only", "mixed-extraction", "mixed-correction"])
@pytest.mark.parametrize("legacy", [False, True])
def test_translation_reply_allowance_uses_supported_bound(monkeypatch, cache, stage, legacy):
    from anki_miner.services.ai.client import DEFAULT_COMPLETION_OUTPUT_TOKENS, AIClient
    from anki_miner.services.enrichment import service
    from anki_miner.services.enrichment.schemas import MAX_SENTENCE_TRANSLATION_CHARS

    requests = []
    generated = _max_length_study_sentence()
    source = replace(
        make_sentence("limits", "Heading: " + generated),
        translation_requested=True,
        study_sentence_forms=("used laptops",) if stage != "translation-only" else (),
    )

    def request(method, url, **kwargs):
        del method, url
        wire = kwargs["json"]
        payload = json.loads(wire["messages"][-1]["content"])
        [record] = payload["sentences"]
        correction = "correction_request" in payload
        advertised = record.get("max_sentence_translation_chars")
        if legacy:
            assert 0 < advertised < MAX_SENTENCE_TRANSLATION_CHARS
            assert wire["max_tokens"] == DEFAULT_COMPLETION_OUTPUT_TOKENS
            assert "rather than truncating" in wire["messages"][0]["content"]
        else:
            assert advertised is None
            assert wire["max_tokens"] > MAX_SENTENCE_TRANSLATION_CHARS
        limit = advertised if legacy else MAX_SENTENCE_TRANSLATION_CHARS
        translation = "\u6f22" * limit
        requests.append((correction, translation))
        rows = []
        if stage != "mixed-correction" or correction:
            row = {
                "sentence_id": record["sentence_id"],
                "items": [],
                "sentence_translation": translation,
            }
            if stage != "translation-only":
                row["study_sentence"] = generated
            rows.append(row)
        content = json.dumps({"sentences": rows}, ensure_ascii=False)
        # One token per character in deterministic fake transport. This is
        # not a promise about any real model's tokenization.
        content = content[: wire["max_tokens"]]
        return SimpleNamespace(
            status_code=200,
            headers={},
            json=lambda: {"choices": [{"message": {"content": content}}]},
        )

    class FakeHttpClient(AIClient):
        def __init__(self, **kwargs):
            super().__init__(request=request, **kwargs)

    class LegacyOverride(FakeHttpClient):
        def complete(self, connection, messages):
            return super().complete(connection, messages)

    monkeypatch.setattr(service, "AIClient", LegacyOverride if legacy else FakeHttpClient)
    run_options = options(max_items=1 if stage != "translation-only" else 0)
    first = enrich_sentences([source], run_options, cache).sentences[0]
    assert first.result.state == "success"
    assert first.result.sentence_translation == requests[-1][1]
    if stage != "translation-only":
        assert first.result.study_sentence == generated
    assert [correction for correction, _ in requests] == ([False, True] if stage == "mixed-correction" else [False])
    saved = requests.copy()
    replay = enrich_sentences([source], run_options, cache).sentences[0]
    assert replay.result.sentence_translation == first.result.sentence_translation
    assert requests == saved


@pytest.mark.parametrize(
    "language,target,expected_sizes",
    [
        ("de", "English", [3, 3]),
        ("de", "Japanese", [1] * 6),
        ("en", "English", [1] * 6),
    ],
)
def test_short_german_translation_packing_uses_the_same_wire_and_planning_limits(
    monkeypatch,
    cache,
    language,
    target,
    expected_sizes,
):
    from anki_miner.services.ai.client import AIClient
    from anki_miner.services.enrichment import service

    requests = []
    writes = []
    translation = "A" * 512
    original_write = cache.put_ai_translations

    def write(translations):
        writes.append(len(translations))
        original_write(translations)

    def send(method, url, **kwargs):
        wire = kwargs["json"]
        records = json.loads(wire["messages"][-1]["content"])["sentences"]
        prompt = wire["messages"][0]["content"]
        limits = [record.get("max_sentence_translation_chars") for record in records]
        if len(records) > 1:
            assert limits == [512] * len(records)
            assert "rather than truncating it" in prompt
        else:
            assert limits == [None]
        estimated = service._EXTRACTION_OUTPUT_ENVELOPE + sum(
            service._estimate_extraction_output(record, 3, item_reply_units=service.DEFAULT_ITEM_REPLY_UNITS)
            for record in records
        )
        assert estimated <= wire["max_tokens"] <= service._MAX_EXTRACTION_OUTPUT_TOKENS
        requests.append(len(records))
        rows = [{"sentence_id": r["sentence_id"], "items": [], "sentence_translation": translation} for r in records]
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({"sentences": rows}),
                        }
                    }
                ]
            },
        )

    class TestClient(AIClient):
        def __init__(self, **kwargs):
            super().__init__(request=send, **kwargs)

    monkeypatch.setattr(cache, "put_ai_translations", write)
    monkeypatch.setattr(service, "AIClient", TestClient)
    inputs = [
        replace(make_sentence(str(i), f"Das ist der Satz mit Nummer {i}."), translation_requested=True)
        for i in range(6)
    ]
    setup = options(source_language=language, explanation_language=target, max_items=3, batch_size=10)
    result = enrich_sentences(inputs, setup, cache)
    assert all(r.result.sentence_translation == translation.strip() for r in result.sentences)
    assert requests == writes == expected_sizes
    assert enrich_sentences(inputs, setup, cache).sentences[0].result.sentence_translation == translation.strip()
    assert requests == expected_sizes


@pytest.mark.parametrize("text", ["Ein Satz. " * 30, "Die Notiz enthält この文."])
def test_short_translation_reserve_does_not_apply_to_long_or_non_latin_input(text):
    from anki_miner.services.enrichment import service

    records = [
        {
            "text": text,
            "sentence_id": str(i),
            "request_sentence_translation": True,
        }
        for i in range(2)
    ]
    assert all(service._short_translation_reserve(record) is None for record in records)
    for record in records:
        assert service._with_compact_translation_limit(record) is record


def test_cut_short_translation_batch_recovers_only_missing_rows_with_full_budget(monkeypatch, cache):
    from anki_miner.services.ai.client import AIClient
    from anki_miner.services.enrichment import service

    requests = []
    long_translation = "A" * 2000

    def send(method, url, **kwargs):
        wire = kwargs["json"]
        payload = json.loads(wire["messages"][-1]["content"])
        records = payload["sentences"]
        ids = [row["sentence_id"] for row in records]
        requests.append(ids)
        # The first row obeys the contract and must survive the cut.
        rows = [
            {"sentence_id": sid, "items": [], "sentence_translation": "A" * 512 if sid == "0" else long_translation}
            for sid in ids
        ]
        content = json.dumps({"sentences": rows}, separators=(",", ":"))[: wire["max_tokens"]]
        return SimpleNamespace(status_code=200, json=lambda: {"choices": [{"message": {"content": content}}]})

    class TestClient(AIClient):
        def __init__(self, **kwargs):
            super().__init__(request=send, **kwargs)

    monkeypatch.setattr(service, "AIClient", TestClient)
    inputs = [
        replace(make_sentence(str(i), f"Das ist die Zeile mit Nummer {i}."), translation_requested=True)
        for i in range(3)
    ]
    result = enrich_sentences(inputs, options(source_language="de", max_items=3, batch_size=10), cache)
    assert [r.result.sentence_translation for r in result.sentences] == ["A" * 512, long_translation, long_translation]
    assert requests[0] == ["0", "1", "2"]
    assert all(len(batch) == 1 for batch in requests[1:])
    assert {sid for batch in requests[1:] for sid in batch} == {"1", "2"}
    assert len(requests) == 3  # Retain row 0; recover only the two over-budget rows.


@pytest.mark.parametrize("fallback_fails", [False, True])
def test_compact_translation_omission_does_not_repeat_or_undo_extraction(monkeypatch, cache, fallback_fails):
    from anki_miner.services.ai.client import AIClient
    from anki_miner.services.enrichment import service

    requests = []
    long_translation = "T" * 2000

    def send(method, url, **kwargs):
        wire = kwargs["json"]
        records = json.loads(wire["messages"][-1]["content"])["sentences"]
        requests.append(records)
        if len(records) > 1:
            assert wire["max_tokens"] <= 4096
            assert all(row["max_sentence_translation_chars"] == 512 for row in records)
            rows = [
                {**valid_record(records[0], "two words"), "sentence_translation": "A" * 512},
                valid_record(records[1], "two words"),
                {**valid_record(records[2], "two words"), "sentence_translation": "O" * 513},
            ]
        else:
            [record] = records
            assert record["tokens"] == []
            assert "max_sentence_translation_chars" not in record
            assert "correction_request" not in json.loads(wire["messages"][-1]["content"])
            assert "2000 Unicode characters" in wire["messages"][0]["content"]
            rows = (
                []
                if fallback_fails
                else [
                    {
                        "sentence_id": record["sentence_id"],
                        "items": [],
                        "sentence_translation": long_translation,
                    }
                ]
            )
        content = json.dumps({"sentences": rows}, separators=(",", ":"))
        assert len(content) <= wire["max_tokens"]
        return SimpleNamespace(status_code=200, json=lambda: {"choices": [{"message": {"content": content}}]})

    class TestClient(AIClient):
        def __init__(self, **kwargs):
            super().__init__(request=send, **kwargs)

    monkeypatch.setattr(service, "AIClient", TestClient)
    inputs = [replace(make_sentence(str(i), f"two words number {i}"), translation_requested=True) for i in range(3)]
    setup = options(source_language="de", max_items=3, batch_size=10)
    result = enrich_sentences(inputs, setup, cache)
    assert [len(batch) for batch in requests] == [3, 1, 1]
    assert {batch[0]["sentence_id"] for batch in requests[1:]} == {"1", "2"}
    assert all(r.result.state == "success" and r.result.items and not r.correction_attempted for r in result.sentences)
    assert [r.result.sentence_translation for r in result.sentences] == (
        ["A" * 512] + [None if fallback_fails else long_translation] * 2
    )
    assert [r.result.translation_warning for r in result.sentences] == (
        [None] + ["translation_unavailable" if fallback_fails else None] * 2
    )
    if not fallback_fails:
        replay = enrich_sentences(inputs, setup, cache)
        assert [r.result.sentence_translation for r in replay.sentences] == [
            "A" * 512,
            long_translation,
            long_translation,
        ]
        assert len(requests) == 3


@pytest.mark.parametrize("correction_translates", [False, True])
def test_compact_partial_keeps_translation_fallback_until_after_correction(monkeypatch, cache, correction_translates):
    from anki_miner.services.ai.client import AIClient
    from anki_miner.services.enrichment import service

    requests = []

    def send(method, url, **kwargs):
        payload = json.loads(kwargs["json"]["messages"][-1]["content"])
        records = payload["sentences"]
        if len(records) > 1:
            requests.append("batch")
            first, second = [valid_record(record, "two words") for record in records]
            first["items"].append({})
            second["sentence_translation"] = "Already translated."
            rows = [first, second]
        else:
            [record] = records
            assert record["sentence_id"] == "0" and "max_sentence_translation_chars" not in record
            if "correction_request" in payload:
                requests.append("correction")
                row = valid_record(record, "two words")
                if correction_translates:
                    row["sentence_translation"] = "Full translation."
            else:
                requests.append("translation")
                assert not record["tokens"]
                row = {"sentence_id": "0", "items": [], "sentence_translation": "Full translation."}
            rows = [row]
        content = json.dumps({"sentences": rows})
        return SimpleNamespace(status_code=200, json=lambda: {"choices": [{"message": {"content": content}}]})

    class TestClient(AIClient):
        def __init__(self, **kwargs):
            super().__init__(request=send, **kwargs)

    monkeypatch.setattr(service, "AIClient", TestClient)
    inputs = [replace(make_sentence(str(i), f"two words number {i}"), translation_requested=True) for i in range(2)]
    updates = []
    result = enrich_sentences(
        inputs,
        options(source_language="de", max_items=3, batch_size=2, concurrency=2),
        cache,
        progress_callback=updates.append,
    )
    expected_stages = ["extraction", "pattern_correction"]
    if not correction_translates:
        expected_stages.append("translation_recovery")
    assert [event.stage for event in updates] == expected_stages + ["finalizing", "extraction"]
    for event in updates[1:-2]:
        assert event.completed_batches == event.total_batches == 1
        assert event.completed_stage_requests == 0
        assert event.active_stage_requests == 1
    assert requests == ["batch", "correction"] + ([] if correction_translates else ["translation"])
    first, second = result.sentences
    assert first.correction_attempted and first.result.items and first.result.state == "success"
    assert first.result.sentence_translation == "Full translation."
    assert second.result.sentence_translation == "Already translated."


def test_optional_translation_connection_failure_does_not_stop_queued_correction(monkeypatch, cache):
    from anki_miner.services.ai.client import AIClient
    from anki_miner.services.enrichment import service

    allow_second_batch = threading.Event()
    real_wait = service.wait
    requests = []

    def ordered_wait(active, *, return_when):
        if not allow_second_batch.is_set():
            for kind_to_finish in ("batch", "translation"):
                for future, (kind, sentences) in active.items():
                    if kind == kind_to_finish and sentences[0].sentence_id == "0":
                        result = real_wait((future,), return_when=return_when)
                        if kind == "translation":
                            allow_second_batch.set()
                        return result
            # A fixed scheduler waits on required work before dispatching optional requests.
            allow_second_batch.set()
        return real_wait(active, return_when=return_when)

    def send(method, url, **kwargs):
        payload = json.loads(kwargs["json"]["messages"][-1]["content"])
        records = payload["sentences"]
        sid = records[0]["sentence_id"]
        if len(records) > 1:
            if sid == "2":
                assert allow_second_batch.wait(timeout=5)
            first, second = [valid_record(record, "two words") for record in records]
            second["sentence_translation"] = "Second translation."
            if sid == "2":
                first["items"].append({})
                first["sentence_translation"] = "Third translation."
            rows = [first, second]
        elif "correction_request" in payload:
            requests.append(("correction", sid))
            rows = [valid_record(records[0], "two words")]
        else:
            requests.append(("translation", sid))
            raise AIError("The provider returned HTTP 401; check the credential.")
        content = json.dumps({"sentences": rows})
        return SimpleNamespace(status_code=200, json=lambda: {"choices": [{"message": {"content": content}}]})

    class TestClient(AIClient):
        def __init__(self, **kwargs):
            super().__init__(request=send, **kwargs)

    monkeypatch.setattr(service, "AIClient", TestClient)
    monkeypatch.setattr(service, "wait", ordered_wait)
    inputs = [replace(make_sentence(str(i), f"two words number {i}"), translation_requested=True) for i in range(4)]
    result = enrich_sentences(inputs, options(source_language="de", batch_size=2, concurrency=2), cache)
    assert requests == [("correction", "2"), ("translation", "0")]
    assert result.sentences[2].correction_attempted and result.sentences[2].result.state == "success"
    assert result.sentences[0].result.state == "success"
    assert result.sentences[0].result.translation_warning == "translation_unavailable"


def test_legacy_translation_over_requested_limit_does_not_replace_valid_extraction(cache, monkeypatch):
    from anki_miner.services.enrichment import service

    requests = []

    class LegacyOnly:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _connection, messages):
            [record] = json.loads(messages[-1]["content"])["sentences"]
            requests.append(record)
            row = {
                **valid_record(record, "two words"),
                "sentence_translation": "x" * (record["max_sentence_translation_chars"] + 1),
            }
            return SimpleNamespace(text=json.dumps({"sentences": [row]}))

    monkeypatch.setattr(service, "AIClient", LegacyOnly)
    source = replace(make_sentence("cap", "two words"), translation_requested=True)
    [result] = enrich_sentences([source], options(max_items=1), cache).sentences
    assert len(requests) == 1
    assert result.result.state == "success" and result.result.items
    assert not result.correction_attempted
    assert result.result.sentence_translation is None
    assert "translation_unavailable" in result.warning_codes


@pytest.mark.parametrize("legacy", [False, True])
def test_full_item_envelopes_batch_without_truncating_discontinuous_evidence(monkeypatch, cache, legacy):
    from anki_miner.services.ai.client import AIClient
    from anki_miner.services.enrichment import service
    from anki_miner.services.enrichment.schemas import (
        DEFAULT_ITEM_REPLY_UNITS,
        LEGACY_ITEM_REPLY_UNITS,
        compact_reply_units,
    )

    requests = []
    budget_per_item = LEGACY_ITEM_REPLY_UNITS if legacy else DEFAULT_ITEM_REPLY_UNITS

    def boundary_item(start, expression):
        item = {
            "expression": expression,
            "category": "collocation",
            "evidence_ranges": [{"start": start, "end": start}, {"start": start + 2, "end": start + 2}],
            "meaning": "fits ",
            "grammar_pattern": "two distinct source parts",
            "example_sentence": "A compact example.",
            "cefr": "B1",
            "learning_reason": "Useful in replies",
        }
        remaining = budget_per_item * 3 - len(json.dumps(item, separators=(",", ":")))
        item["meaning"] += "x" * remaining
        assert compact_reply_units(item) == budget_per_item
        return item

    items = [
        boundary_item(start, expression)
        for start, expression in (
            (0, "Alpha beta"),
            (3, "gamma delta"),
            (6, "epsilon zeta"),
        )
    ]

    def request(method, url, **kwargs):
        del method, url
        wire = kwargs["json"]
        payload = json.loads(wire["messages"][-1]["content"])
        ids = [row["sentence_id"] for row in payload["sentences"]]
        requests.append((ids, wire["max_tokens"], "correction_request" in payload))
        rows = [{"sentence_id": sid, "items": items} for sid in ids]
        content = json.dumps({"sentences": rows}, separators=(",", ":"))
        content = content[: wire["max_tokens"] * 3]
        return SimpleNamespace(
            status_code=200,
            headers={},
            json=lambda: {
                "choices": [{"message": {"content": content}}],
            },
        )

    class FakeHttpClient(AIClient):
        def __init__(self, **kwargs):
            super().__init__(request=request, **kwargs)

    class LegacyOverride(FakeHttpClient):
        def complete(self, connection, messages):
            return super().complete(connection, messages)

    monkeypatch.setattr(service, "AIClient", LegacyOverride if legacy else FakeHttpClient)
    sentences = [
        make_sentence(str(idx), f"Alpha and beta gamma and delta epsilon and zeta {idx}.") for idx in range(10)
    ]
    first = enrich_sentences(sentences, options(batch_size=10, max_items=3), cache)
    assert [len(ids) for ids, _, _ in requests] == ([2] * 5 if legacy else [8, 2])
    assert all(not repair and budget <= 4096 for _, budget, repair in requests)
    assert all(len(entry.result.items) == 3 and entry.result.state == "success" for entry in first.sentences)
    assert all(len(item.evidence) == 2 for entry in first.sentences for item in entry.result.items)
    requests.clear()
    replay = enrich_sentences(sentences, options(batch_size=10, max_items=3), cache)
    for reused, original in zip(replay.sentences, first.sentences, strict=True):
        assert {item.expression: item for item in reused.result.items} == {
            item.expression: item for item in original.result.items
        }
    assert requests == []


def test_provider_item_over_budget_preserves_good_sibling_and_uses_one_correction(fake_client, cache):
    calls = []

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[-1]["content"])
        calls.append(payload)
        short = valid_record(payload["sentences"][0], "two words")["items"][0]
        if "correction_request" in payload:
            items = [short]
        else:
            long = {**short, "meaning": "x" * 2000}
            poisoned = {**short, "evidence_ranges": [{"start": 0, "end": 1}] * 100}
            items = [long, poisoned, short]
        return json.dumps({"sentences": [{"sentence_id": "s1", "items": items}]})

    fake_client.handler = handler
    source = make_sentence("s1", "two words")
    outcome = enrich_sentences([source], options(max_items=3), cache).sentences[0]
    assert outcome.result.state == "success" and len(outcome.result.items) == 1
    assert outcome.result.items[0].meaning == "meaning"
    assert outcome.correction_attempted and len(calls) == 2
    assert [error["code"] for error in calls[-1]["correction_request"]["validation_errors"]] == [
        "invalid_item",
        "invalid_item",
    ]


@pytest.mark.parametrize("repair_succeeds", [True, False])
def test_incomplete_batch_keeps_valid_prefix_and_retries_only_missing_row(fake_client, cache, repair_succeeds):
    sentences = [make_sentence("a", "gute Preise"), make_sentence("b", "breite Auswahl")]
    calls = []

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[-1]["content"])
        ids = [row["sentence_id"] for row in payload["sentences"]]
        calls.append(ids)
        if "correction_request" in payload:
            return (
                reply(messages, lambda rows: [valid_record(row, "breite Auswahl") for row in rows])
                if repair_succeeds
                else "{}"
            )
        first = json.dumps(valid_record(payload["sentences"][0], "gute Preise"))
        return '{"sentences":[' + first + ',{"sentence_id":"b","items":[{"expression":"breite'

    fake_client.handler = handler
    result = enrich_sentences(sentences, options(source_language="de", batch_size=2), cache)
    assert calls == [["a", "b"], ["b"]]
    kept, retried = result.sentences
    assert kept.cache_state == "succeeded"
    assert [item.expression for item in kept.result.items] == ["gute Preise"]
    if not repair_succeeds:
        assert result.state == "partial"
        assert not retried.result.items
        return
    assert retried.cache_state == "succeeded"
    assert [item.expression for item in retried.result.items] == ["breite Auswahl"]

    fake_client.handler = lambda *_: pytest.fail("Do not resend recovered or corrected rows")
    reused = enrich_sentences(sentences, options(source_language="de", batch_size=2), cache)
    assert [entry.cache_state for entry in reused.sentences] == ["succeeded", "succeeded"]


def test_selected_pattern_limit_prefers_distinct_targets_to_redundant_findings(fake_client, cache):
    sentence = replace(
        make_sentence("s1", "She made a choice and took a break."),
        pattern_target_ranges=((3, 3), (7, 7)),
    )
    items = [
        {
            "expression": expr,
            "category": category,
            "meaning": "Short meaning.",
            "evidence_ranges": [{"start": start, "end": end}],
        }
        for expr, category, start, end in [
            ("make a choice", "collocation", 1, 3),
            ("a choice", "fixed_expression", 2, 3),
            ("take a break", "collocation", 5, 7),
        ]
    ]
    calls = []

    def handler(_connection, messages, _cancelled):
        calls.append(json.loads(messages[-1]["content"]))
        return json.dumps({"sentences": [{"sentence_id": "s1", "items": items}]})

    fake_client.handler = handler
    opts = options(max_items=2)
    result = enrich_sentences([sentence], opts, cache)
    assert len(calls) == 1
    assert {item.expression for item in result.sentences[0].result.items} == {"make a choice", "take a break"}


def test_selected_pattern_correction_broadens_full_partial_result_and_cache(fake_client, cache):
    sentence = replace(
        make_sentence("s1", "She made a choice and took a break."),
        pattern_target_ranges=((3, 3), (7, 7)),
    )

    def item(expr, category, start, end):
        return {
            "expression": expr,
            "category": category,
            "meaning": "Short meaning.",
            "evidence_ranges": [{"start": start, "end": end}],
        }

    calls = []

    def handler(_connection, messages, _cancelled):
        request = json.loads(messages[-1]["content"])
        calls.append((request, messages[0]["content"]))
        rows = (
            [item("take a break", "collocation", 5, 7)]
            if "correction_request" in request
            else [
                item("make a choice", "collocation", 1, 3),
                item("a choice", "fixed_expression", 2, 3),
                {"expression": "Malformed extra"},
            ]
        )
        return json.dumps({"sentences": [{"sentence_id": "s1", "items": rows}]})

    fake_client.handler = handler
    opts = options(max_items=2)
    result = enrich_sentences([sentence], opts, cache)
    assert len(calls) == 2  # Existing invalid-item repair, not another call per target.
    assert "uncovered selected targets" in calls[0][1]
    assert len(calls[0][0]["sentences"]) == 1
    assert result.sentences[0].cache_state == "succeeded"
    expressions = {"make a choice", "take a break"}
    assert {item.expression for item in result.sentences[0].result.items} == expressions

    fake_client.handler = lambda *_: pytest.fail("A balanced successful result must be reused")
    reused = enrich_sentences([sentence], opts, cache)
    assert reused.sentences[0].cache_state == "succeeded"
    assert {item.expression for item in reused.sentences[0].result.items} == expressions


def test_warm_extraction_does_not_open_two_sqlite_connections_per_sentence(fake_client, cache, monkeypatch):
    from anki_miner.services.enrichment import cache as cache_module

    sentences = [make_sentence(str(i), f"test phrase {i}") for i in range(20)]
    fake_client.handler = lambda _c, m, _cancel: reply(m, lambda rows: [valid_record(row) for row in rows])
    opts = options(batch_size=8)
    first = enrich_sentences(sentences, opts, cache)
    calls = []
    connect = cache_module.sqlite3.connect

    def counted(path, *args, **kwargs):
        if path == cache.path:
            calls.append(path)
        return connect(path, *args, **kwargs)

    monkeypatch.setattr(cache_module.sqlite3, "connect", counted)
    fake_client.handler = lambda *_: pytest.fail("warm work must not invoke AI")
    warm = enrich_sentences(sentences, opts, cache)
    assert [row.result for row in warm.sentences] == [row.result for row in first.sentences]
    assert len(calls) <= 2


def test_bulk_cache_error_does_not_discard_healthy_sibling_hits(fake_client, cache, monkeypatch):
    sentences = [make_sentence("a", "test phrase one"), make_sentence("b", "test phrase two")]
    fake_client.handler = lambda _c, m, _cancel: reply(m, lambda rows: [valid_record(row) for row in rows])
    opts = options(batch_size=2)
    first = enrich_sentences(sentences, opts, cache)
    read = cache.get_entries

    def reject_multi(keys, **kwargs):
        if len(keys) > 1:
            raise EnrichmentCacheError("fixture bulk read failure")
        return read(keys, **kwargs)

    monkeypatch.setattr(cache, "get_entries", reject_multi)
    fake_client.handler = lambda *_: pytest.fail("healthy rows must be reused after a failed bulk read")
    warm = enrich_sentences(sentences, opts, cache)
    assert [row.result for row in warm.sentences] == [row.result for row in first.sentences]
    assert "cache_unavailable" in warm.warning_codes


def test_fast_enrichment_updates_are_coalesced_but_terminal_counts_are_exact(fake_client, monkeypatch):
    from anki_miner.services.enrichment import service

    monkeypatch.setattr(service, "monotonic", lambda: 10.0, raising=False)
    fake_client.handler = lambda _c, m, _cancel: reply(m, lambda rows: [valid_record(row) for row in rows])
    updates = []
    sentences = [make_sentence(str(i), f"test phrase {i}") for i in range(30)]
    result = enrich_sentences(sentences, options(cache_enabled=False), None, progress_callback=updates.append)
    assert [(event.state, event.stage) for event in updates] == [
        ("queued", "extraction"),
        ("in_progress", "extraction"),
        ("in_progress", "finalizing"),
        ("completed", "extraction"),
    ]
    assert updates[-1].completed_sentences == updates[-1].succeeded_sentences == len(result.sentences)
    assert updates[-1].completed_batches == len(sentences)


def test_live_correction_counts_advance_without_inflating_primary_batch_totals(fake_client, monkeypatch):
    from anki_miner.services.enrichment import service

    ticks = iter(range(50))
    monkeypatch.setattr(service, "monotonic", lambda: next(ticks))

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[-1]["content"])
        rows = [valid_record(record, "two words") for record in payload["sentences"]]
        if "correction_request" not in payload:
            for row in rows:
                row["items"].append({})
        return json.dumps({"sentences": rows})

    fake_client.handler = handler
    updates = []
    result = enrich_sentences(
        [make_sentence(str(i), f"two words number {i}") for i in range(2)],
        options(batch_size=2, cache_enabled=False),
        None,
        progress_callback=updates.append,
    )

    corrections = [event for event in updates if event.stage == "pattern_correction"]
    assert [(event.completed_stage_requests, event.active_stage_requests) for event in corrections] == [(0, 1), (1, 1)]
    assert all(event.completed_batches == event.total_batches == 1 for event in corrections)
    assert result.state == updates[-1].state == "completed"
    assert updates[-1].completed_sentences == 2


def test_failed_correction_with_an_existing_finding_counts_only_once(fake_client, monkeypatch):
    from anki_miner.services.enrichment import service

    tick = iter(range(50))
    monkeypatch.setattr(service, "monotonic", lambda: next(tick), raising=False)

    def handler(_connection, messages, _cancelled):
        payload = json.loads(messages[-1]["content"])
        if "correction_request" in payload:
            raise AIError("fixture provider error")
        row = valid_record(payload["sentences"][0])
        row["items"].append({"expression": "bad item"})
        return json.dumps({"sentences": [row]})

    fake_client.handler = handler
    updates = []
    result = enrich_sentences(
        [make_sentence("s1", "test phrase")],
        options(cache_enabled=False),
        None,
        progress_callback=updates.append,
    )
    assert result.sentences[0].result.items
    assert [event.stage for event in updates] == ["extraction", "pattern_correction", "finalizing", "extraction"]
    assert updates[1].active_stage_requests == 1
    assert all(event.completed_sentences <= event.total_sentences for event in updates)
    assert updates[-2].completed_sentences == updates[-2].partial_sentences == 1
    assert updates[-2].failed_sentences == updates[-1].failed_sentences == 0
