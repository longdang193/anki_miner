"""Keep selected-word repair near its source before applying it as a study default."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from anki_miner.models.word import TokenizedWord
from anki_miner.services.enrichment import pipeline, service
from anki_miner.services.enrichment.cache import EnrichmentCache
from anki_miner.services.enrichment.schemas import make_sentence
from anki_miner.services.enrichment.selected_words import build_selected_word_plan
from anki_miner.services.enrichment.study_sentence import validated_selected_study_sentence
from tests.unit.test_enrichment_pipeline import CredentialBackend, configured
from tests.unit.test_enrichment_service import options


@pytest.mark.parametrize("mode", ["reading", "video", "audiobook"])
@pytest.mark.parametrize(
    ("language", "source", "term", "good", "bad"),
    [
        (
            "de",
            "Verkäufer hat dem Kunden den Kaufpreis erstattet",
            "Kaufpreis",
            "Der Verkäufer hat dem Kunden den Kaufpreis erstattet.",
            "Der Kunde hat dem Verkäufer den Kaufpreis erstattet.",
        ),
        (
            "de",
            "Reiniger ist für stark verschmutzte Flächen gut geeignet",
            "Flächen",
            "Der Reiniger ist für stark verschmutzte Flächen gut geeignet.",
            "Der Reiniger ist für verschmutzte Flächen stark geeignet.",
        ),
        (
            "de",
            "Der Rabatt beträgt 50 Prozent",
            "Rabatt",
            "Der Rabatt beträgt 50 %.",
            "Der Rabatt beträgt 50 Euro.",
        ),
        (
            "en",
            "Customer says the refund to the customer has arrived",
            "refund",
            "The customer says the refund to the customer has arrived.",
            "The customer says the refund the customer sent has already arrived.",
        ),
        (
            "en",
            "Refund the customer sent has arrived",
            "refund",
            "The refund the customer sent has arrived.",
            "The refund to the customer has arrived today.",
        ),
        (
            "en",
            "Refund to the customer has arrived",
            "refund",
            "The refund to the customer has arrived.",
            "The refund the customer has sent has already arrived.",
        ),
        (
            "en",
            "Refund from the customer was due on Monday",
            "refund",
            "The refund from the customer was due on Monday.",
            "The refund to the customer was due on Monday.",
        ),
        (
            "de",
            "Die Erstattung vom Kunden ist bereits angekommen und wird geprüft",
            "Erstattung",
            "Die Erstattung von dem Kunden ist bereits angekommen und wird geprüft.",
            "Die Erstattung an den Kunden ist bereits angekommen und wird geprüft.",
        ),
    ],
)
def test_selected_repair_leaves_original_when_meaning_changes(
    mode,
    language,
    source,
    term,
    good,
    bad,
    tmp_path,
    monkeypatch,
):
    end = 0.0 if mode == "reading" else 4.0
    entry = (0.0, end, source)
    offset = source.lower().index(term.lower())
    surface = source[offset : offset + len(term)]
    word = TokenizedWord(
        surface,
        term.lower(),
        "",
        source,
        0.0,
        end,
        end,
        surface_start=offset,
        surface_end=offset + len(term),
    )
    plan = build_selected_word_plan([word], [entry], language)
    [repair] = plan.repair_inputs
    assert not plan.pattern_examples
    # The independent application boundary also rejects a proposal not
    # passed through the transport validator, such as a saved result.
    assert plan.apply([word], {repair.sentence_id: bad}) == [word]
    requests = []
    replies = iter([bad, good])

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            [record] = json.loads(messages[-1]["content"])["sentences"]
            requests.append(record)
            assert record["text"] == source
            assert "pattern_target_ranges" not in record
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "sentences": [
                            {
                                "sentence_id": record["sentence_id"],
                                "items": [],
                                "study_sentence": next(replies),
                            }
                        ]
                    }
                )
            )

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path), ai_cache_enabled=True)

    def enrich():
        return pipeline.enrich_subtitle_entries(
            cfg,
            source_key=mode,
            episode=mode,
            source_language=language,
            entries=[entry],
            merge_cues=False,
            reading_units=mode == "reading",
            selected_word_plan=plan,
            credential_backend=CredentialBackend(),
            prefer_ai_study_examples=True,
        )

    rejected = enrich()
    assert not rejected.selected_word_repairs
    assert rejected.phrase_repair_counts["no_usable_result"] == 1
    assert not rejected.candidates
    for _ in range(2):
        retried = enrich()
        [reviewed] = plan.apply([word], retried.selected_word_repairs)
        assert reviewed.sentence == source
        assert reviewed.study_sentence == good
        assert reviewed.study_sentence_source == "ai"
        assert not retried.candidates
    assert len(requests) == 2  # Failed attempt, correction, then cached reuse.


def test_repair_does_not_make_fragment_usable_by_adding_a_period():
    assert (
        validated_selected_study_sentence(
            "Eine eingebaute Lupe für die genaue Arbeit.",
            "de",
            ("Lupe",),
            source_text="eine eingebaute Lupe für die genaue Arbeit",
        )
        is None
    )
    assert validated_selected_study_sentence(
        "Es gibt eine eingebaute Lupe für die genaue Arbeit.",
        "de",
        ("Lupe",),
        source_text="eine eingebaute Lupe für die genaue Arbeit",
    )


@pytest.mark.parametrize(
    "revision",
    [
        "The refund to the customer has arrived.",
        "The refund from the office to the customer has already arrived.",
    ],
)
def test_selected_repair_rejects_reversing_direction_of_same_dependent(revision):
    assert (
        validated_selected_study_sentence(
            revision,
            "en",
            ("refund",),
            source_text="The refund from the customer has already arrived",
        )
        is None
    )


@pytest.mark.parametrize(
    ("source", "revision"),
    [
        (
            "They agreed to collect the refund from the customer",
            "They agreed to collect the refund for the customer.",
        ),
        (
            "They want to refund from the customer for the damaged order",
            "They want to refund the customer for the damaged order.",
        ),
    ],
)
def test_selected_repair_rejects_losing_attested_origin(source, revision):
    assert validated_selected_study_sentence(revision, "en", ("refund",), source_text=source) is None


def test_selected_repair_adds_article_without_rebinding_infinitive():
    revision = "The scheduled delivery was already expected to arrive on Monday morning."
    assert (
        validated_selected_study_sentence(
            revision,
            "en",
            ("delivery",),
            source_text="Scheduled delivery was already expected to arrive on Monday morning",
        )
        == revision
    )


@pytest.mark.parametrize(
    ("text", "bad", "good"),
    [
        (
            "a refund for customers with damaged orders",
            "There was a refund for customers with damaged orders.",
            "There is a refund for customers with damaged orders.",
        ),
        (
            "Refund from the customer was due on Monday",
            "The refund to the customer was due on Monday.",
            "The refund from the customer was due on Monday.",
        ),
        (
            "Refund to the customer has arrived",
            "The refund the customer has sent has already arrived.",
            "The refund to the customer has arrived.",
        ),
    ],
)
def test_cached_selected_repair_is_revalidated_for_direction(text, bad, good, tmp_path, monkeypatch):
    cache = EnrichmentCache(tmp_path / "cache.sqlite3")
    cfg = options(source_language="en")
    sentence = replace(make_sentence("target", text), study_sentence_forms=("refund",))
    endpoint = service.normalize_base_url(cfg.connection.provider, cfg.connection.base_url)
    key = service._study_sentence_cache_key(sentence, cfg, endpoint, version=service._SELECTED_REPAIR_VERSION)
    cache.put_study_sentences({key: bad})
    request = Mock(return_value={"target": good})
    monkeypatch.setattr(service, "_request_study_only", request)

    for _ in range(2):
        assert service.repair_phrase_study_sentences(
            [sentence],
            cfg,
            cache,
            cancelled=lambda: False,
            selected_words=True,
        ) == {"target": good}
    request.assert_called_once()
    assert cache.get_study_sentences([key]) == {key: good}


def test_selected_repair_preserves_an_infinitive():
    revision = "The plan is to refund the customer on Monday."
    assert (
        validated_selected_study_sentence(
            revision,
            "en",
            ("refund",),
            source_text="Plan is to refund the customer on Monday",
        )
        == revision
    )


def test_selected_repair_preserves_a_german_nominal_destination():
    source = "Erstattung an den H\u00e4ndler ist angekommen und wird gepr\u00fcft"
    assert (
        validated_selected_study_sentence(
            "Die Erstattung, die der H\u00e4ndler geschickt hat, ist angekommen und wird gepr\u00fcft.",
            "de",
            ("Erstattung",),
            source_text=source,
        )
        is None
    )
    good = "Die Erstattung an den H\u00e4ndler ist angekommen und wird gepr\u00fcft."
    assert validated_selected_study_sentence(good, "de", ("Erstattung",), source_text=source) == good


@pytest.mark.parametrize(
    ("source", "revision"),
    [
        (
            "The customer says the refund to the customer has already arrived for review",
            "To the customer, the refund the customer sent has already arrived for review.",
        ),
        (
            "Customer says the refund to the customer has arrived",
            "The customer says the refund to the customer has already arrived; the customer can check.",
        ),
    ],
)
def test_selected_repair_rejects_rebinding_an_explicit_role_to_another_occurrence(source, revision):
    assert validated_selected_study_sentence(revision, "en", ("refund",), source_text=source) is None


@pytest.mark.parametrize(
    ("source", "proposal"),
    [
        ("The refund to Berlin has arrived", "The refund Berlin sent has arrived."),
        ("The customer got the refund", "The customer gave the refund."),
        ("The customer got the refund", "The angry customer got the refund."),
        ("The customer got the refund", "The customer got the refund and left."),
        ("The customer was upset about the refund", "The customer is upset about the refund."),
    ],
)
def test_selected_repairs_do_not_replace_or_invent_lexical_content(source, proposal):
    assert validated_selected_study_sentence(proposal, "en", ("refund",), source_text=source) is None


def test_selected_repair_can_use_neutral_existential_frame_without_changing_conditions():
    source = "eine R\u00fcckerstattung des Kaufpreises, wenn Sie unzufrieden sind"
    good = "Es gibt eine R\u00fcckerstattung des Kaufpreises, wenn Sie unzufrieden sind."
    bad = "Sie erhalten eine R\u00fcckerstattung des Kaufpreises, wenn Sie unzufrieden sind."
    assert validated_selected_study_sentence(good, "de", ("Kaufpreises",), source_text=source) == good
    assert validated_selected_study_sentence(bad, "de", ("Kaufpreises",), source_text=source) is None


@pytest.mark.parametrize(
    ("language", "term", "source", "proposal"),
    [
        ("en", "Paris", "John in Paris", "John was in Paris."),
        ("en", "Paris", "John in Paris", "John is in Paris."),
        ("en", "Paris", "John in Paris", "There is John in Paris."),
        ("en", "Paris", "John in Paris", "There is a John in Paris."),
        ("en", "refund", "refund if eligible", "There was a refund if eligible."),
        ("de", "Paris", "Hans in Paris", "Hans war in Paris."),
        ("de", "Reiniger", "Der Reiniger gut geeignet ist", "Der Reiniger ist gut geeignet."),
    ],
)
def test_selected_repairs_do_not_invent_or_move_auxiliaries(language, term, source, proposal):
    assert validated_selected_study_sentence(proposal, language, (term,), source_text=source) is None


def test_selected_repair_can_neutrally_complete_a_common_noun_phrase():
    proposed = "There is a refund if you qualify for the offer."
    assert (
        validated_selected_study_sentence(
            proposed,
            "en",
            ("refund",),
            source_text="a refund if you qualify for the offer",
        )
        == proposed
    )


@pytest.mark.parametrize(
    ("language", "source", "proposal"),
    [
        ("de", "Hans in Paris mit seinem Bruder", "Es gibt einen Hans in Paris mit seinem Bruder."),
        ("de", "hans in Paris mit seinem Bruder", "Es gibt einen Hans in Paris mit seinem Bruder."),
        ("en", "john in Paris with his brother", "There is a John in Paris with his brother."),
    ],
)
def test_selected_repair_cannot_invent_nominal_evidence_for_bare_caption(language, source, proposal):
    offset = source.index("Paris")
    word = TokenizedWord(
        "Paris", "paris", "", source, 0.0, 0.0, 0.0, surface_start=offset, surface_end=offset + len("Paris")
    )
    plan = build_selected_word_plan([word], [(0.0, 0.0, source)], language)
    [request] = plan.repair_inputs
    assert validated_selected_study_sentence(proposal, language, ("Paris",), source_text=source) is None
    assert plan.apply([word], {request.sentence_id: proposal}) == [word]


@pytest.mark.parametrize("mode", ["reading", "video", "audiobook"])
@pytest.mark.parametrize("status", [401, 403, 429])
def test_provider_rejection_does_not_exhaust_selected_repairs(tmp_path, monkeypatch, mode, status):
    from anki_miner.services.ai.client import AIClient

    source = "Refund from the customer was due on Monday"
    expected = "The refund from the customer was due on Monday."
    end = 0.0 if mode == "reading" else 4.0
    entry = (0.0, end, source)
    word = TokenizedWord("Refund", "refund", "", source, 0.0, end, end, surface_start=0, surface_end=6)
    plan = build_selected_word_plan([word], [entry], "en")
    assert len(plan.repair_inputs) == 1
    assert not plan.pattern_examples
    statuses = iter([status, status, 200])
    calls = []

    def request(_method, _url, **kwargs):
        code = next(statuses)
        calls.append(code)
        if code != 200:
            return SimpleNamespace(status_code=code, headers={})
        [record] = json.loads(kwargs["json"]["messages"][-1]["content"])["sentences"]
        content = json.dumps(
            {
                "sentences": [
                    {
                        "sentence_id": record["sentence_id"],
                        "items": [],
                        "study_sentence": expected,
                    }
                ]
            }
        )
        return SimpleNamespace(
            status_code=200,
            headers={},
            json=lambda: {"choices": [{"message": {"content": content}}]},
        )

    class FakeHttpClient(AIClient):
        def __init__(self, **kwargs):
            super().__init__(request=request, **kwargs)

    monkeypatch.setattr(service, "AIClient", FakeHttpClient)
    cfg = replace(configured(tmp_path), ai_cache_enabled=True)

    def enrich():
        return pipeline.enrich_subtitle_entries(
            cfg,
            source_key=mode,
            episode=mode,
            source_language="en",
            entries=[entry],
            merge_cues=False,
            reading_units=mode == "reading",
            selected_word_plan=plan,
            credential_backend=CredentialBackend(),
            prefer_ai_study_examples=True,
        )

    for attempt in (1, 2):
        rejected = enrich()
        assert not rejected.selected_word_repairs
        assert rejected.phrase_repair_counts["provider_failed"] == 1
        assert len(calls) == attempt  # Never retry automatically after a provider rejection.
    for _ in range(2):
        result = enrich()
        assert plan.apply([word], result.selected_word_repairs)[0].study_sentence == expected
        assert not result.candidates
    assert calls == [status, status, 200]


@pytest.mark.parametrize("safe", [False, True])
def test_repair_uses_result_published_before_claim(tmp_path, monkeypatch, safe):
    path = tmp_path / "cache.sqlite3"
    reader = EnrichmentCache(path)
    writer = EnrichmentCache(path)
    cfg = options(source_language="en")
    sentence = replace(
        make_sentence("target", "Refund from the customer was due on Monday"),
        study_sentence_forms=("refund",),
    )
    endpoint = service.normalize_base_url(cfg.connection.provider, cfg.connection.base_url)
    key = service._study_sentence_cache_key(sentence, cfg, endpoint, version=service._SELECTED_REPAIR_VERSION)
    proposal = (
        "The refund from the customer was due on Monday." if safe else "The refund to the customer was due on Monday."
    )
    claim = reader.claim_phrase_study_attempts
    dispatched = Mock(side_effect=AssertionError("must not dispatch a second request"))

    def publish_then_claim(*args, **kwargs):
        assert writer.claim_phrase_study_attempts([key], owner_id="writer", lease_seconds=60) == {key}
        writer.finish_phrase_study_attempts([key], owner_id="writer", valid={key: proposal}, observed={})
        return claim(*args, **kwargs)

    monkeypatch.setattr(reader, "claim_phrase_study_attempts", publish_then_claim)
    monkeypatch.setattr(service, "_request_study_only", dispatched)
    counts = {}
    assert service.repair_phrase_study_sentences(
        [sentence],
        cfg,
        reader,
        cancelled=lambda: False,
        selected_words=True,
        repair_counts=counts,
    ) == ({"target": proposal} if safe else {})
    dispatched.assert_not_called()
    assert counts["cached"] == int(safe)
    assert counts["attempted"] == 0
    assert counts["not_attempted"] == int(not safe)
