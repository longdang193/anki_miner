"""A partial extraction can still have fillable examples for grounded phrases."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from anki_miner.gui.widgets.dialogs.word_curation_dialog import WordCurationDialog
from anki_miner.languages.registry import get_profile
from anki_miner.models.curation import resolve_candidate
from anki_miner.models.export import RichExportPolicy
from anki_miner.services.ai.client import AIError, CancelledError, ProviderTimeout
from anki_miner.services.candidate_matching import merge_occurrence_group
from anki_miner.services.enrichment import cache as cache_module
from anki_miner.services.enrichment import pipeline, service
from anki_miner.services.enrichment.candidates import learning_candidates, repair_missing_phrase_examples
from anki_miner.services.enrichment.schemas import make_sentence, validate_enrichment_response
from anki_miner.services.enrichment.study_sentence import (
    project_phrase_study_target,
    validated_phrase_study_sentence,
    validated_study_sentence,
)
from anki_miner.services.reading.example_sentence import german_feature_field_span, is_usable_single_sentence
from anki_miner.services.rich_export import write_rich_export
from tests.unit._curation_harness import choose_study, current_study, study_keys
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
            catalog = "Buchen Sie noch heute" in source.text
            form = "Buchen Sie noch heute" if catalog else "Einsatz f\u00fcr Vereine" if heading else "angenehm leise"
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
                                "meaning": (
                                    "book today"
                                    if catalog
                                    else "commitment to clubs" if heading else "pleasantly quiet"
                                ),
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
        reading_units=False,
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
            reading_units=reading_units,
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
    assert current_study(dialog) == "suggested"
    [chosen] = dialog.get_curation_decisions().candidates
    assert chosen.study_sentence == _EXAMPLE
    choose_study(dialog, "original")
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


def test_reading_window_keeps_local_excerpt_and_repairs_only_the_unresolved_neighbor(harness, qtbot):
    run, calls = harness
    listing = "günstige Flitzer moderne Kombis u.v.m. Buchen Sie noch heute Ihr Mietauto bequem online!"
    exact = "Buchen Sie noch heute Ihr Mietauto bequem online!"
    result = run(listing, _AD, reading_units=True)
    by_expression = {candidate.canonical_expression: candidate for candidate in result.candidates}
    assert by_expression["Buchen Sie noch heute"].study_sentence == exact
    assert by_expression["angenehm leise"].study_sentence == _EXAMPLE
    assert result.phrase_repair_counts["attempted"] == 1
    [[attempt]] = calls
    assert attempt["study_sentence_forms"] == ["angenehm leise"]

    dialog = WordCurationDialog([by_expression["Buchen Sie noch heute"]], content_style=get_profile("de").content_style)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.table.setCurrentCell(0, 4)
    dialog._on_row_focus_changed()
    dialog._on_focus_timer_fired()
    assert current_study(dialog) == "suggested"
    [chosen] = dialog.get_curation_decisions().candidates
    assert chosen.study_sentence == exact and chosen.source_sentence == listing


def test_study_repair_still_honors_a_legacy_spent_recovery(tmp_path, monkeypatch):
    cache = cache_module.EnrichmentCache(tmp_path / "cache.sqlite3")
    config = options(source_language="de")
    sentence = replace(make_sentence("target", "Saugt angenehm leise"), study_sentence_forms=("angenehm leise",))
    endpoint = service.normalize_base_url(config.connection.provider, config.connection.base_url)
    key = service._study_sentence_cache_key(sentence, config, endpoint, version="phrase-study/v1")
    assert cache.try_consume_study_retries([f"phrase-recovery:{key}"])
    automatic_request = Mock(side_effect=AssertionError("spent recovery must not call the provider"))
    monkeypatch.setattr(service, "_request_study_only", automatic_request)

    counts = {}
    assert (
        service.repair_phrase_study_sentences(
            [sentence],
            config,
            cache,
            cancelled=lambda: False,
            repair_counts=counts,
        )
        == {}
    )
    automatic_request.assert_not_called()
    assert counts["attempted"] == 0 and counts["not_attempted"] == 1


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
    assert (
        cache_module.EnrichmentCache(path).claim_phrase_study_attempts(
            [key],
            owner_id="still-active",
            lease_seconds=60,
        )
        == set()
    )

    clock.return_value = 211
    assert cache_module.EnrichmentCache(path).claim_phrase_study_attempts(
        [key],
        owner_id="retry",
        lease_seconds=60,
    ) == {key}
    cache.finish_phrase_study_attempts([key], owner_id="initial", valid={key: "Stale."}, observed={})
    assert cache.get_study_sentences([key]) == {}

    clock.return_value = 272
    assert cache.claim_phrase_study_attempts([key], owner_id="last", lease_seconds=60) == {key}
    cache.refund_phrase_study_attempts("last")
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
    tmp_path,
    monkeypatch,
    errors,
    expected_calls,
    expected_results,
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
        texts,
        options(source_language="de", batch_size=2),
        cache,
        cancelled=lambda: False,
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
        [sentence],
        [restored],
        source="exercise",
        episode="photo",
        timings={},
        source_language="de",
        prefer_ai_study_examples=True,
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
        return {
            r.sentence_id: example for r, example in zip(records, [_QUALITY_EXAMPLE, _DURATION_EXAMPLE], strict=True)
        }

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


def _one_cached_phrase(source, expression, citation, proposal=None):
    sentence = make_sentence("semantics", source)
    begin = source.index(citation)
    end = begin + len(citation) - 1
    first = next(i for i, t in enumerate(sentence.tokens) if t.start == begin)
    last = next(i for i, t in enumerate(sentence.tokens) if t.end == end)
    result = service._cached_result(
        sentence,
        {
            "item": {
                "expression": expression,
                "category": "collocation",
                "meaning": "Learning gloss",
                "example_sentence": proposal,
                "evidence": [{"start": first, "end": last}],
            }
        },
        source_language="de",
    )
    [candidate] = learning_candidates(
        [sentence],
        [result],
        source="exercise",
        episode="sample",
        timings={},
        source_language="de",
        prefer_ai_study_examples=True,
    )
    return sentence, candidate


def test_checked_local_ocr_repair_keeps_original_and_citable_surface():
    source = "Der Reiniger ist auch für stark verschmutzte Flächen gooignet."
    expression = "für stark verschmutzte Flächen geeignet sein"
    citation = "für stark verschmutzte Flächen gooignet."
    _, candidate = _one_cached_phrase(source, expression, citation)
    assert candidate.surface == citation
    assert candidate.study_sentence == source.replace("gooignet", "geeignet")
    assert "study_example_needs_review" in candidate.review_flags
    assert "study_example_inferred_spelling" in candidate.review_flags
    assert "study_example_inferred_spelling" in resolve_candidate(candidate).review_flags
    assert candidate.source_sentence == candidate.occurrences[0].source_sentence == source
    assert resolve_candidate(candidate, study_choice="original").study_sentence is None


def test_remote_ocr_repair_keeps_review_flag_through_selection_and_export(tmp_path, qtbot):
    expression = "für stark verschmutzte Flächen geeignet sein"
    source = "Der Reiniger ist auch für stark verschmutzte Flächen gooignet"
    sentence, candidate = _one_cached_phrase(source, expression, "für stark verschmutzte Flächen gooignet")
    proposal = "Der Reiniger ist auch für stark verschmutzte Flächen geeignet."

    def answer(records):
        [record] = records
        assert record.text == source.replace("gooignet", "geeignet")
        return {record.sentence_id: proposal}

    old_spans = candidate.source_spans
    repair_missing_phrase_examples([candidate], [sentence], "de", answer)
    assert candidate.study_sentence == proposal
    assert "study_example_needs_review" in candidate.review_flags
    assert "study_example_inferred_spelling" in candidate.review_flags
    assert candidate.source_spans == old_spans

    dialog = WordCurationDialog([candidate], content_style=get_profile("de").content_style)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.table.setCurrentCell(0, 4)
    dialog._on_row_focus_changed()
    dialog._on_focus_timer_fired()
    assert "inferred spelling" in dialog.study_review_label.text().lower()
    [accepted] = dialog.get_curation_decisions().candidates
    assert accepted.study_sentence == proposal
    assert accepted.source_sentence == source

    output = tmp_path / "study.json"
    write_rich_export(
        output,
        [accepted],
        "json",
        ("study_sentence", "source_sentence"),
        policy=RichExportPolicy(json_scope="full_provenance"),
    )
    [record] = json.loads(output.read_text(encoding="utf-8"))["records"]
    assert record["study_sentence"] == proposal and record["source_sentence"] == source
    assert "study_example_inferred_spelling" in record["review_flags"]

    choose_study(dialog, "original")
    [chosen_original] = dialog.get_curation_decisions().candidates
    assert chosen_original.study_sentence is None and chosen_original.source_sentence == source
    assert "inferred" in dialog.study_review_label.text().lower()
    assert "no safe" not in dialog.study_review_label.text().lower()
    choose_study(dialog, "suggested")
    [chosen_again] = dialog.get_curation_decisions().candidates
    assert (chosen_again.study_sentence, chosen_again.source_sentence) == (proposal, source)
    assert "study_example_inferred_spelling" in chosen_again.review_flags

    verified_source = "Der Reiniger ist für stark verschmutzte Flächen geeignet."
    _, verified = _one_cached_phrase(verified_source, expression, "für stark verschmutzte Flächen geeignet.")
    joined = merge_occurrence_group([verified, candidate])
    assert "study_example_inferred_spelling" not in joined.review_flags
    assert "study_example_needs_review" not in joined.review_flags
    assert "study_example_inferred_spelling" not in resolve_candidate(joined, occurrence_index=0).review_flags
    inferred = resolve_candidate(joined, occurrence_index=1, study_choice="suggested")
    assert inferred.study_sentence == proposal
    assert "study_example_inferred_spelling" in inferred.review_flags


def test_checked_ocr_projection_cannot_drop_the_dangling_qualified_alternatives():
    source = (
        "Reinigt überall gooignet auch für stark verschmutzte Flächen ob Haare oder Staub "
        "Rückerstattung, wenn Sie unzufrieden sind Mein Preis: 70 Euro Bestellen Sie online."
    )
    sentence, candidate = _one_cached_phrase(
        source,
        "für stark verschmutzte Flächen geeignet sein",
        "gooignet auch für stark verschmutzte Flächen ob",
    )

    def request(records):
        [record] = records
        assert record.study_sentence_forms == ("für stark verschmutzte Flächen", "geeignet")
        assert "ob Haare oder Staub" in record.text and "wenn Sie unzufrieden sind" in record.text
        assert "gooignet" not in record.text and "geeignet" in record.text
        return {record.sentence_id: "Der Reiniger ist auch für stark verschmutzte Flächen geeignet."}

    repair_missing_phrase_examples([candidate], [sentence], "de", request)
    assert candidate.study_sentence is None
    assert "study_example_needs_review" in candidate.review_flags
    assert candidate.source_sentence == source


@pytest.mark.parametrize("typo", ["reinigt", "verwendet", "gooiqnet", "geeigneten"])
def test_do_not_guess_a_new_word_or_inflection_from_weak_overlap(typo):
    source = f"Der Reiniger ist auch für stark verschmutzte Flächen {typo}."
    assert (
        project_phrase_study_target(
            source,
            0,
            len(source),
            "für stark verschmutzte Flächen geeignet sein",
            "de",
        )
        is None
    )


def test_plausible_word_with_doubled_vowel_is_not_an_ocr_correction():
    source = "Sie wohnen weit unten bei vielen Moortieren."
    assert (
        project_phrase_study_target(
            source,
            0,
            len(source),
            "weit unten bei vielen Meertieren",
            "de",
        )
        is None
    )


def test_displaced_idiom_uses_exact_anchors_without_requiring_heading_or_quote_punctuation():
    source = 'REISEN UND MUSIK Fahren Sie mit uns von Hamburg "ins Blaue"'
    sentence, candidate = _one_cached_phrase(
        source,
        "ins Blaue fahren",
        'Fahren Sie mit uns von Hamburg "ins Blaue"',
    )
    proposal = "Fahren Sie mit uns von Hamburg ins Blaue!"

    def request(records):
        [record] = records
        assert record.study_sentence_forms == ("ins Blaue", "Fahren")
        return {record.sentence_id: proposal}

    old_surfaces = candidate.source_spans
    repair_missing_phrase_examples([candidate], [sentence], "de", request)
    assert candidate.study_sentence == proposal
    assert "study_example_needs_review" not in candidate.review_flags
    assert "study_example_inferred_spelling" not in candidate.review_flags
    assert candidate.source_spans == old_surfaces
    assert candidate.source_sentence == source


@pytest.mark.parametrize(
    ("language", "source", "proposal", "required"),
    [
        ("en", "You can book a room if you pay today.", "You can book a room unless you pay today.", "book a room"),
        (
            "de",
            "Sie können nur heute günstige Karten buchen.",
            "Sie können heute günstige Karten buchen.",
            "günstige Karten",
        ),
        ("de", "Nur heute liefern wir das Gerät.", "Heute liefern wir das Gerät.", "liefern wir das Gerät"),
        (
            "de",
            "Die Öffnungszeiten gelten außer sonntags für alle Gäste.",
            "Die Öffnungszeiten gelten sonntags für alle Gäste.",
            "Öffnungszeiten",
        ),
        (
            "de",
            "Sie darf den Kurs nur buchen, wenn er beginnt.",
            "Sie darf den Kurs buchen, wenn er nur beginnt.",
            "den Kurs",
        ),
        ("de", "Sie darf nur morgen den Kurs buchen.", "Sie darf morgen nur den Kurs buchen.", "den Kurs"),
    ],
)
def test_study_rewrite_keeps_condition_and_focus_operators(language, source, proposal, required):
    assert validated_phrase_study_sentence(proposal, language, (required,), source_text=source) is None
    assert validated_study_sentence(proposal, language, (required,), source_text=source) is None


def test_exact_complete_source_excerpt_can_leave_unrelated_condition_behind():
    source = "Nur heute liefern wir kostenlos. Die Bücher sind schon verpackt."
    excerpt = "Die Bücher sind schon verpackt."
    assert validated_study_sentence(excerpt, "de", ("Bücher",), source_text=source) == excerpt


@pytest.mark.parametrize(
    ("qualifier", "replacement", "accepted"),
    [
        ("bis zu", "bis zu ", True),
        ("mehr als", "mehr als ", True),
        ("weniger als", "weniger als ", True),
        ("bis zu", "", False),
        ("mehr als", "", False),
        ("weniger als", "", False),
        ("bis zu", "mehr als ", False),
        ("mehr als", "weniger als ", False),
    ],
)
def test_german_quantity_qualifier_stays_attached_in_candidate_curation(qualifier, replacement, accepted):
    source = f"Auf diese Ware gibt es {qualifier} 50 Prozent Rabatt."
    proposal = f"Heute gibt es auf diese Ware {replacement}50 Prozent Rabatt."
    _, candidate = _one_cached_phrase(source, "Prozent Rabatt", "Prozent Rabatt.", proposal)
    selected = resolve_candidate(candidate)
    assert selected.study_sentence == (proposal if accepted else None)
    assert selected.source_sentence == source


@pytest.mark.parametrize(
    ("proposal", "accepted"),
    [
        ("Die Aktion gilt bis zu 12 Tage und gewährt 50 Prozent Rabatt.", True),
        ("Die Aktion gilt 12 Tage und gewährt bis zu 50 Prozent Rabatt.", False),
        ("Die Aktion gilt bis zu 12 Tage und gewährt mehr als 50 Prozent Rabatt.", False),
    ],
)
def test_german_numeric_qualifier_cannot_move_to_the_other_number(proposal, accepted):
    source = "Die Aktion läuft bis zu 12 Tage und gewährt 50 Prozent Rabatt."
    _, candidate = _one_cached_phrase(source, "Prozent Rabatt", "Prozent Rabatt.", proposal)
    assert resolve_candidate(candidate).study_sentence == (proposal if accepted else None)


def test_german_qualifier_in_an_independent_sentence_may_be_left_out_of_exact_excerpt():
    source = "Auf ausgewählte Ware gibt es bis zu 50 Prozent Rabatt. Die Bücher sind schon verpackt."
    excerpt = "Die Bücher sind schon verpackt."
    assert validated_study_sentence(excerpt, "de", ("Bücher",), source_text=source) == excerpt


def test_german_numeric_qualifier_stays_on_the_same_occurrence_of_a_repeated_number():
    source = "Die Aktion läuft bis zu 12 Tage und gewährt 12 Prozent Rabatt."
    proposal = "Die Aktion gilt 12 Tage und gewährt bis zu 12 Prozent Rabatt."
    _, candidate = _one_cached_phrase(source, "Prozent Rabatt", "Prozent Rabatt.", proposal)
    assert resolve_candidate(candidate).study_sentence is None


def test_german_dropped_quantity_limit_is_not_offered_in_the_actual_curator(qtbot):
    source = "Für diese Reise gibt es bis zu 50 Prozent Rabatt."
    proposal = "Bei dieser Reise gibt es 50 Prozent Rabatt."
    _, candidate = _one_cached_phrase(source, "Prozent Rabatt", "Prozent Rabatt.", proposal)
    dialog = WordCurationDialog([candidate], content_style=get_profile("de").content_style)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.table.setCurrentCell(0, 4)
    dialog._on_row_focus_changed()
    dialog._on_focus_timer_fired()

    [selected] = dialog.get_curation_decisions().candidates
    assert selected.study_sentence is None
    assert selected.source_sentence == source
    assert "suggested" not in study_keys(dialog)


@pytest.mark.parametrize(
    ("original_unit", "new_unit", "accepted"),
    [
        (" Euro", " Prozent", False),
        (" Euro", "", False),
        ("%", " Prozentpunkte", False),
        (" Euro", " €", True),
        (" EUR", " Euro", True),
        ("%", " Prozent", True),
    ],
)
def test_german_qualified_quantity_preserves_recognized_unit_through_curation(original_unit, new_unit, accepted):
    source = f"Mit dieser Karte erhalten Sie bei der Buchung bis zu 50{original_unit} Rabatt."
    proposal = f"Mit dieser Karte erhalten Sie bei der Buchung jetzt bis zu 50{new_unit} Rabatt."
    _, candidate = _one_cached_phrase(source, "bei der Buchung", "bei der Buchung", proposal)
    selected = resolve_candidate(candidate)
    assert selected.study_sentence == (proposal if accepted else None)
    assert selected.source_sentence == source


def test_german_qualified_time_unit_accepts_normal_inflection_but_not_a_different_unit():
    source = "Sie erhalten bei der Buchung einen Aufschub von bis zu 50 Tagen."
    harmless = "Bei der Buchung erhalten Sie bis zu 50 Tage Aufschub."
    changed = "Sie erhalten bei der Buchung einen Aufschub von bis zu 50 Wochen."
    for proposal, accepted in [(harmless, True), (changed, False)]:
        _, candidate = _one_cached_phrase(source, "bei der Buchung", "bei der Buchung", proposal)
        assert resolve_candidate(candidate).study_sentence == (proposal if accepted else None)


def test_german_unit_signature_does_not_fingerprint_ordinary_following_words():
    source = "Für den Besuch kommen bis zu 50 Gäste zur Führung."
    proposal = "Für den Besuch kommen bis zu 50 Besucher zur Führung."
    _, candidate = _one_cached_phrase(source, "zur Führung", "zur Führung.", proposal)
    assert resolve_candidate(candidate).study_sentence == proposal


def test_german_qualified_value_cannot_be_truncated_to_another_mentioned_number():
    source = "Mit diesem Tarif sparen Sie bis zu 50.000 Euro und erhalten 50 Euro zurück."
    proposal = "Mit diesem Tarif sparen Sie bis zu 50."
    _, candidate = _one_cached_phrase(source, "mit diesem Tarif", "Mit diesem Tarif", proposal)
    assert resolve_candidate(candidate).study_sentence is None


def test_german_ordinary_rewrite_already_cannot_borrow_a_different_mentioned_value():
    source = "Für Sie sind bis zu 50 Euro Rabatt möglich und das kostet regulär 75 Euro."
    proposal = "Für Sie sind bis zu 75 Euro Rabatt möglich."
    _, candidate = _one_cached_phrase(source, "Euro Rabatt", "Euro Rabatt", proposal)
    assert resolve_candidate(candidate).study_sentence is None


def test_german_currency_unit_change_is_not_offered_in_the_actual_curator(qtbot):
    source = "Mit dieser Karte erhalten Sie bei der Buchung bis zu 50 Euro Rabatt."
    proposal = "Mit dieser Karte erhalten Sie bei der Buchung jetzt bis zu 50 Prozent Rabatt."
    _, candidate = _one_cached_phrase(source, "bei der Buchung", "bei der Buchung", proposal)
    dialog = WordCurationDialog([candidate], content_style=get_profile("de").content_style)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.table.setCurrentCell(0, 4)
    dialog._on_row_focus_changed()
    dialog._on_focus_timer_fired()

    [selected] = dialog.get_curation_decisions().candidates
    assert selected.study_sentence is None
    assert selected.source_sentence == source
    assert "suggested" not in study_keys(dialog)
