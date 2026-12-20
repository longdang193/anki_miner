"""A partial extraction can still have fillable examples for grounded phrases."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from anki_miner.gui.widgets.dialogs.word_curation_dialog import WordCurationDialog
from anki_miner.languages.registry import get_profile
from anki_miner.models.curation import resolve_candidate
from anki_miner.services.ai.client import AIError, CancelledError, ProviderTimeout
from anki_miner.services.enrichment import cache as cache_module
from anki_miner.services.enrichment import pipeline, service
from anki_miner.services.enrichment.candidates import learning_candidates, repair_missing_phrase_examples
from anki_miner.services.enrichment.schemas import make_sentence, validate_enrichment_response
from anki_miner.services.reading.example_sentence import german_feature_field_span, is_usable_single_sentence
from tests.unit.test_enrichment_pipeline import CredentialBackend, configured
from tests.unit.test_enrichment_service import options

# Synthetic transcription-shaped fixture; no user book text or provider logs.
_AD = (
    "leistungsstark auf allen B\u00f6den angenehm leise sicheres Navigieren mit System reinigt unter Betten, Sofas "
    "und anderen niedrigen M\u00f6beln passend f\u00fcr R\u00e4ume mit einem gro\u00dfen Grundriss einfache Wartung "
    "der Filter ist leicht zug\u00e4nglich Ersatzteile sind einzeln bestellbar "
    "Mein Preis: 329,90 Euro Sie k\u00f6nnen das Ger\u00e4t an der Servicetheke oder im Onlineshop bestellen."
)
_EXAMPLE = "Angenehm leise reinigt der Staubsaugroboter."


@pytest.fixture
def harness(tmp_path, monkeypatch):
    calls = []
    examples = {}

    def extraction(sentences, *_args, **_kwargs):
        outcomes = []
        for source in sentences:
            heading = source.text.startswith("Einsatz")
            form = "Einsatz f\u00fcr Vereine" if heading else "angenehm leise"
            words = form.split()
            start = next(i for i, t in enumerate(source.tokens) if t.text == words[0])
            end = start + len(words) - 1
            response = {
                "sentences": [
                    {
                        "sentence_id": source.sentence_id,
                        "items": [
                            {
                                "expression": form,
                                "category": "collocation",
                                "meaning": "commitment to clubs" if heading else "pleasantly quiet",
                                "example_sentence": examples.get(source.text),
                                "evidence_ranges": [{"start": start, "end": end}],
                            },
                            {
                                "expression": "ein Haus kaufen",
                                "category": "collocation",
                                "meaning": "buy a house",
                                "evidence_ranges": [{"start": start, "end": end}],
                            },
                        ],
                    }
                ]
            }
            validated = validate_enrichment_response(response, [source], source_language="de")
            outcomes.append(
                SimpleNamespace(
                    sentence_id=source.sentence_id,
                    result=validated.sentences[0],
                    cache_state="partial",
                    error_code="ungrounded_expression",
                    warning_codes=(),
                )
            )
        return SimpleNamespace(sentences=outcomes, warning_codes=())

    monkeypatch.setattr(pipeline, "enrich_sentences", extraction)

    def run(
        *sources,
        reply=_EXAMPLE,
        opt_in=True,
        retry_native=False,
        batch_size=8,
        cache=True,
        cancelled=lambda: False,
        initial_example=None,
        malformed=False,
    ):
        examples.update(dict.fromkeys(sources, initial_example))

        class Client:
            def __init__(self, *, max_retries, **_kwargs):
                assert max_retries == 0

            def complete(self, _connection, messages):
                records = json.loads(messages[-1]["content"])["sentences"]
                calls.append(records)
                if isinstance(reply, Exception):
                    raise reply
                if malformed:
                    return SimpleNamespace(text='{"sentences":[]} trailing data')
                assert all("tokens" not in record and not record["request_sentence_translation"] for record in records)
                results = [{"sentence_id": r["sentence_id"], "items": [], "study_sentence": reply} for r in records]
                return SimpleNamespace(text=json.dumps({"sentences": results}))

        monkeypatch.setattr(service, "AIClient", Client)
        config = replace(configured(tmp_path), ai_cache_enabled=cache, ai_batch_size=batch_size)
        return pipeline.enrich_subtitle_entries(
            config,
            source_key="reported-book",
            episode="manual-test",
            source_language="de",
            entries=[(float(i), float(i), text) for i, text in enumerate(sources)],
            credential_backend=CredentialBackend(),
            prefer_ai_study_examples=opt_in,
            retry_study_sentences=retry_native,
            cancelled=cancelled,
        )

    return run, calls


def test_reporting_ad_gets_default_example_and_retains_original(harness):
    run, calls = harness
    result = run(_AD)
    [candidate] = result.candidates
    assert candidate.study_sentence == _EXAMPLE
    assert candidate.study_sentence_source == "ai"
    assert candidate.example is None
    assert candidate.source_sentence == _AD
    assert candidate.source_spans == ((4, 5),)
    assert candidate.occurrences[0].source_sentence == _AD
    assert candidate.occurrences[0].learning.study_example == _EXAMPLE
    assert resolve_candidate(candidate).study_sentence == _EXAMPLE
    original = resolve_candidate(candidate, study_choice="original")
    assert original.study_sentence is None
    assert original.source_sentence == _AD
    assert "ungrounded_expression" in candidate.review_flags
    assert "study_example_needs_review" not in candidate.review_flags
    assert result.sentences[0].result.state == "partial"
    [[sent]] = calls
    assert sent["study_sentence_forms"] == ["angenehm leise"]
    assert "329,90" not in sent["text"]
    assert run(_AD).candidates[0].study_sentence == _EXAMPLE
    assert len(calls) == 1


@pytest.mark.parametrize(
    "reply",
    [
        "Unangenehm laut reinigt der Staubsaugroboter.",
        "Angenehm leise reinigt er f\u00fcr 5 Euro.",
        None,
        AIError("fake"),
    ],
)
def test_bad_or_missing_example_keeps_original_and_stops_after_recovery(harness, reply):
    run, calls = harness
    for _i in range(3):
        [candidate] = run(_AD, reply=reply).candidates
        assert candidate.study_sentence is None
        assert candidate.source_sentence == _AD
        assert "study_example_needs_review" in candidate.review_flags
    assert len(calls) == 2


def test_no_extra_work_for_good_original_opt_out_native_retry_or_cancel(harness):
    run, calls = harness
    assert run("Der Staubsaugroboter reinigt angenehm leise.").candidates[0].study_sentence is None
    assert run(_AD, opt_in=False).candidates[0].study_sentence is None
    assert run(_AD, retry_native=True).candidates[0].study_sentence is None
    assert run(_AD, cancelled=lambda: True).candidates[0].study_sentence is None
    assert calls == []


def test_target_scope_still_preserves_numbers_and_negation(harness):
    run, calls = harness
    source = "angenehm leise reinigt er nicht mit 2 Motoren Mein Preis: 499,90 Euro"
    [candidate] = run(source, reply="Angenehm leise reinigt er.").candidates
    assert candidate.study_sentence is None
    assert "nicht mit 2 Motoren" in calls[0][0]["text"]


def test_repairs_are_batched_and_deduplicate_the_same_target(harness):
    run, calls = harness
    second = _AD.replace("leistungsstark", "innovativ")
    result = run(_AD, _AD, second)
    assert len(calls) == 1
    assert len(calls[0]) == 2
    assert len(result.candidates[0].occurrences) == 3
    assert all(occ.learning.study_example == _EXAMPLE for occ in result.candidates[0].occurrences)


def test_repaired_example_is_default_in_the_real_curation_dialog(harness, qtbot):
    run, _calls = harness
    [candidate] = run(_AD).candidates
    dialog = WordCurationDialog([candidate], content_style=get_profile("de").content_style)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.table.setCurrentCell(0, 4)
    dialog._on_row_focus_changed()
    dialog._on_focus_timer_fired()
    assert dialog.study_choice_combo.currentData() == "suggested"
    [chosen] = dialog.get_curation_decisions().candidates
    assert chosen.study_sentence == _EXAMPLE
    dialog.study_choice_combo.setCurrentIndex(dialog.study_choice_combo.findData("original"))
    [chosen] = dialog.get_curation_decisions().candidates
    assert chosen.study_sentence is None
    assert chosen.source_sentence == _AD


def test_an_existing_valid_example_does_not_trigger_a_second_request(harness):
    run, calls = harness
    [candidate] = run(_AD, initial_example=_EXAMPLE).candidates
    assert candidate.study_sentence == _EXAMPLE
    assert candidate.example == _EXAMPLE
    assert calls == []


@pytest.mark.parametrize("price_label", ["Mein Preis:", "Unser Preis:"])
@pytest.mark.parametrize("has_initial", [False, True])
def test_short_flattened_ad_does_not_make_detached_price_part_of_a_sentence(harness, price_label, has_initial):
    run, calls = harness
    context = "angenehm leise reinigt der Staubsaugroboter den verschmutzten Boden"
    source = f"{context} {price_label} 329,90 Euro Sie erhalten das Gerät in unserem Shop."
    expected = "Angenehm leise reinigt der Staubsaugroboter den Boden."
    fixed = expected if has_initial else None
    [candidate] = run(source, initial_example=fixed, reply=expected).candidates
    assert candidate.study_sentence == expected
    assert candidate.study_sentence_source == "ai"
    original = resolve_candidate(candidate, study_choice="original")
    assert original.study_sentence is None
    assert original.source_sentence == source
    assert original.source_spans == ((0, 1),)
    if has_initial:
        assert calls == []
    else:
        [[requested]] = calls
        assert requested["text"] == context


def test_complete_sentence_before_price_label_is_used_without_repair(harness):
    run, calls = harness
    text = "Der Staubsaugroboter reinigt angenehm leise."
    source = f"{text} Mein Preis: 329,90 Euro."
    [candidate] = run(source).candidates
    assert candidate.study_sentence == text
    assert candidate.study_sentence_source == "source_excerpt"
    assert candidate.source_sentence == source
    assert calls == []


def test_an_unlabeled_price_inside_the_phrase_context_is_not_discarded(harness):
    run, calls = harness
    source = "angenehm leise reinigt der Staubsaugroboter zum Preis: 499,90 Euro"
    [candidate] = run(source, reply=_EXAMPLE).candidates
    assert candidate.study_sentence is None
    assert "499,90" in calls[0][0]["text"]


def test_missing_examples_respect_the_configured_batch_size(harness):
    run, calls = harness
    run(_AD, _AD.replace("leistungsstark", "innovativ"), batch_size=1)
    assert [len(batch) for batch in calls] == [1, 1]


def test_detached_heading_does_not_invent_an_example(harness):
    run, calls = harness
    source = "Einsatz f\u00fcr Vereine Wie kann man die Kosten senken?"
    initial = "Einsatz f\u00fcr Vereine ist wichtig."
    [bare] = run(source, reply=initial).candidates
    [with_initial] = run(source, initial_example=initial).candidates
    for candidate in (bare, with_initial):
        assert candidate.study_sentence is None
        assert candidate.example is None
        assert candidate.source_sentence == source
        assert candidate.source_spans == ((0, 2),)
        assert candidate.occurrences[0].learning.study_example_needs_review
        assert "study_example_needs_review" in candidate.review_flags
    assert calls == []
    [without_default] = run(source, initial_example=initial, opt_in=False).candidates
    assert without_default.example == initial
    assert without_default.study_sentence is None
    assert "study_example_needs_review" not in without_default.review_flags


def test_target_in_question_below_heading_uses_exact_excerpt(harness):
    run, calls = harness
    excerpt = "Wie kann der Motor angenehm leise laufen?"
    [candidate] = run("Motoren f\u00fcr Boote " + excerpt).candidates
    assert candidate.study_sentence == excerpt
    assert candidate.study_sentence_source == "source_excerpt"
    assert candidate.source_sentence == "Motoren f\u00fcr Boote " + excerpt
    assert calls == []


def test_repeated_literal_in_same_block_is_not_guessed(harness):
    run, calls = harness
    [candidate] = run(_AD + " Empfehlung angenehm leise").candidates
    assert candidate.study_sentence is None
    assert calls == []


@pytest.mark.parametrize("malformed", [False, True])
def test_a_later_opt_in_can_recover_after_an_unusable_initial_reply(harness, malformed):
    run, calls = harness
    [first] = run(_AD, reply=None, malformed=malformed).candidates
    assert first.study_sentence is None
    assert len(calls) == 1  # Never immediately send the recovery in the same run.
    [second] = run(_AD).candidates
    assert second.study_sentence == _EXAMPLE
    assert second.source_sentence == _AD
    [cached] = run(_AD, reply=AIError("unexpected extra request")).candidates
    assert cached.study_sentence == _EXAMPLE
    assert len(calls) == 2


def test_phrase_recovery_cannot_race_the_initial_attempt(tmp_path):
    cache = cache_module.EnrichmentCache(tmp_path / "cache.sqlite3")
    key = "test-key"
    assert cache.claim_phrase_study_attempts([key], owner_id="initial", lease_seconds=60) == {key}
    assert cache.claim_phrase_study_attempts([key], owner_id="racing", lease_seconds=60) == set()
    cache.finish_phrase_study_attempts([key], owner_id="initial", valid={}, observed={})
    assert cache.claim_phrase_study_attempts([key], owner_id="retry", lease_seconds=60) == {key}
    assert cache.claim_phrase_study_attempts([key], owner_id="racing", lease_seconds=60) == set()
    cache.finish_phrase_study_attempts([key], owner_id="retry", valid={}, observed={})
    assert cache.claim_phrase_study_attempts([key], owner_id="third", lease_seconds=60) == set()


def test_expired_phrase_attempts_are_recovered_and_stale_owner_is_fenced(tmp_path, monkeypatch):
    clock = Mock(return_value=100.0)
    monkeypatch.setattr(cache_module.time, "time", clock)
    path = tmp_path / "cache.sqlite3"
    cache = cache_module.EnrichmentCache(path)
    key = "test-key"
    assert cache.claim_phrase_study_attempts([key], owner_id="initial", lease_seconds=60) == {key}
    clock.return_value = 150
    cache.renew_phrase_study_attempts("initial", 60)
    clock.return_value = 190
    assert cache_module.EnrichmentCache(path).claim_phrase_study_attempts(
        [key], owner_id="still-active", lease_seconds=60,
    ) == set()

    clock.return_value = 211
    assert cache_module.EnrichmentCache(path).claim_phrase_study_attempts(
        [key], owner_id="retry", lease_seconds=60,
    ) == {key}
    cache.finish_phrase_study_attempts([key], owner_id="initial", valid={key: "Stale."}, observed={})
    assert cache.get_study_sentences([key]) == {}

    clock.return_value = 272
    assert cache.claim_phrase_study_attempts([key], owner_id="last", lease_seconds=60) == {key}
    cache.abandon_undispatched_phrase_study_attempts("last")
    assert cache.claim_phrase_study_attempts([key], owner_id="last-restart", lease_seconds=60) == {key}
    clock.return_value = 333
    assert cache.claim_phrase_study_attempts([key], owner_id="unbounded", lease_seconds=60) == set()


def test_phrase_claim_does_not_repeat_a_concurrently_published_result(tmp_path):
    cache = cache_module.EnrichmentCache(tmp_path / "cache.sqlite3")
    assert cache.claim_phrase_study_attempts(["key"], owner_id="writer", lease_seconds=60) == {"key"}
    cache.finish_phrase_study_attempts(["key"], owner_id="writer", valid={"key": "Saved."}, observed={})
    assert cache.claim_phrase_study_attempts(["key"], owner_id="stale-reader", lease_seconds=60, observed={}) == set()


@pytest.mark.parametrize(
    ("errors", "expected_calls", "expected_results"),
    [
        ([None, ProviderTimeout("synthetic timeout"), None, None], 4, 5),
        ([None, ProviderTimeout("synthetic timeout"), AIError("HTTP 503"), None], 3, 2),
        ([None, AIError("HTTP 429"), None], 2, 2),
        ([None, AIError("HTTP 401"), None], 2, 2),
        ([None, CancelledError("cancelled"), None], 2, 2),
    ],
)
def test_phrase_retry_retains_earlier_results_and_does_not_fan_out(
    tmp_path, monkeypatch, errors, expected_calls, expected_results,
):
    cache = cache_module.EnrichmentCache(tmp_path / "cache.sqlite3")
    calls = []
    example = "Der Staubsaugroboter arbeitet angenehm leise."

    def request(_client, _options, requested, *, phrase):
        assert phrase
        error = errors[len(calls)]
        calls.append(tuple(item.sentence_id for item in requested))
        if error is not None:
            raise error
        return {item.sentence_id: example for item in requested}

    monkeypatch.setattr(service, "_request_study_only", request)
    texts = [
        replace(make_sentence(letter, f"{example} Etikett {letter}"), study_sentence_forms=("angenehm leise",))
        for letter in "ABCDEFG"
    ]
    counts = {}
    got = service.repair_phrase_study_sentences(
        texts, options(source_language="de", batch_size=2), cache, cancelled=lambda: False,
        repair_counts=counts,
    )
    assert len(calls) == expected_calls
    assert len(got) == expected_results
    assert set(got.values()) == {example}
    assert len({sid for batch in calls for sid in batch}) == sum(map(len, calls))
    assert counts["eligible"] == 7
    assert counts["attempted"] == sum(map(len, calls))
    assert counts["accepted"] == expected_results
    assert counts["not_attempted"] == 7 - counts["attempted"]
    assert counts["no_usable_result"] == 0
    assert counts["transient_failed"] + counts["provider_failed"] + counts["cancelled_after_dispatch"] == (
        counts["attempted"] - len(got)
    )


# Synthetic ad with the same flattened field structure, not the user's saved text.
_PHOTO_AD = (
    "Leuchtende Farben und gestochen scharfe Bilder Glattes Papier und feste Umschläge "
    "Einfache Gestaltung mit unserer App Schnelle Lieferung innerhalb von 48 Stunden "
    "95% Zufriedenheitsgarantie und 24/7 Kundenservice Erstellen Sie heute ein Album!"
)
_QUALITY = "gestochen scharfe Bilder"
_DURATION = "innerhalb von 48 Stunden"
_QUALITY_EXAMPLE = "Die Drucke zeigen leuchtende Farben und gestochen scharfe Bilder."
_DURATION_EXAMPLE = "Die Lieferung erfolgt innerhalb von 48 Stunden."


def _photo_cached_candidates(source):
    sentence = make_sentence("photo", source)
    payloads = {}
    for expression, extra in ((_QUALITY, 0), (_DURATION, 1)):
        start = next(i for i, t in enumerate(sentence.tokens) if t.start == source.index(expression))
        payloads[expression] = {
            "expression": expression,
            "category": "fixed_expression",
            "meaning": "Learning gloss",
            "evidence": [{"start": start, "end": start + len(expression.split()) - 1 + extra}],
        }
    restored = service._cached_result(sentence, payloads, source_language="de")
    return sentence, learning_candidates(
        [sentence], [restored], source="exercise", episode="photo", timings={},
        source_language="de", prefer_ai_study_examples=True,
    )


def test_flattened_photo_ad_repairs_both_cached_rows_in_one_bounded_request():
    sentence, candidates = _photo_cached_candidates(_PHOTO_AD)
    assert [candidate.surface for candidate in candidates] == [_QUALITY, _DURATION]
    assert not is_usable_single_sentence(_PHOTO_AD, "de")
    assert all("study_example_needs_review" in candidate.review_flags for candidate in candidates)

    def request(records):
        assert [r.study_sentence_forms for r in records] == [(_QUALITY,), (_DURATION,)]
        assert [r.text for r in records] == [
            "Leuchtende Farben und gestochen scharfe Bilder",
            "Schnelle Lieferung innerhalb von 48 Stunden",
        ]
        return {r.sentence_id: example for r, example in zip(records, [_QUALITY_EXAMPLE, _DURATION_EXAMPLE], strict=True)}

    citations = [c.source_spans for c in candidates]
    repair_missing_phrase_examples(candidates, [sentence], "de", request)
    assert [c.study_sentence for c in candidates] == [_QUALITY_EXAMPLE, _DURATION_EXAMPLE]
    assert [c.source_spans for c in candidates] == citations
    for candidate in candidates:
        assert candidate.study_sentence_source == "ai"
        assert candidate.source_sentence == candidate.occurrences[0].source_sentence == _PHOTO_AD
        assert resolve_candidate(candidate, study_choice="original").study_sentence is None


def test_photo_repair_keeps_claimed_duration_and_negation_inside_the_field():
    source = _PHOTO_AD.replace("Lieferung innerhalb", "Lieferung nicht innerhalb")
    sentence, candidates = _photo_cached_candidates(source)
    delivery = next(c for c in candidates if c.canonical_expression == _DURATION)

    def request(records):
        [record] = records
        assert record.text == "Schnelle Lieferung nicht innerhalb von 48 Stunden"
        return {record.sentence_id: _DURATION_EXAMPLE}

    repair_missing_phrase_examples([delivery], [sentence], "de", request)
    assert delivery.study_sentence is None


@pytest.mark.parametrize(
    "source",
    [
        _PHOTO_AD.replace("Stunden 95%", "Stunden nur bei 95%"),
        (
            "Leuchtende Farben und gestochen scharfe Bilder sind Standard. Glattes Papier und feste Umschläge "
            "sind erhältlich. Einfache Gestaltung mit unserer App ist möglich. Schnelle Lieferung innerhalb von "
            "48 Stunden ist optional; dazu gibt es 95% Zufriedenheitsgarantie. Erstellen Sie heute ein Album!"
        ),
    ],
)
def test_feature_boundaries_do_not_strip_related_qualifiers_or_slice_natural_prose(source):
    start = source.index(_DURATION)
    assert german_feature_field_span(source, start, start + len(_DURATION)) is None
