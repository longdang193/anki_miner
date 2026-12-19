from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from anki_miner.models.word import TokenizedWord
from anki_miner.services.ai.client import AIError, CancelledError, ConnectionData, Provider
from anki_miner.services.enrichment import example_selection

_CONNECTION = ConnectionData(Provider.CUSTOM, "https://example.invalid", "mock", "")


def _word(sentence="I ran home.", *, target="run", surface="ran"):
    return TokenizedWord(surface, target, "", sentence, 1, 2, 1, mined_form_override=target)


def _provider(monkeypatch, response, *, after=None):
    observed = []

    class StubClient:
        def __init__(self, *, cancelled, timeout, max_retries):
            assert not cancelled()
            assert 0 < timeout <= 20
            assert max_retries == 0

        def complete(self, connection, messages):
            assert connection is _CONNECTION
            observed.append(messages)
            if after is not None:
                after()
            return SimpleNamespace(text=response)

    monkeypatch.setattr(example_selection, "AIClient", StubClient)
    return observed


def test_recommends_original_occurrence_object_without_mutating_current_word(monkeypatch):
    word = _word()
    other = replace(word, sentence="They ran to the station.", start_time=4, end_time=5, video_file=Path("other.mp4"))
    word.sentence_candidates.extend([replace(word, sentence=" I  ran home. "), other])
    observed = _provider(monkeypatch, '{"original_index":1}')
    result = example_selection.suggest_example(word, _CONNECTION, "en")
    assert result.recommended is other and result.generated is None
    assert (word.sentence, word.start_time, word.video_file) == ("I ran home.", 1, None)
    payload = json.loads(observed[0][1]["content"])
    assert payload["occurrences"] == [
        {"index": 0, "surface": "ran", "sentence": "I ran home."},
        {"index": 1, "surface": "ran", "sentence": "They ran to the station."},
    ]


def test_bounds_candidates_and_excludes_other_forms_without_truncating_context(monkeypatch):
    word = _word()
    word.sentence_candidates.extend(
        [_word("It was rainy.", target="rain", surface="rainy"), _word("x" * 1001)]
        + [_word(f"We ran in stadium number {i}.") for i in range(20)]
    )
    observed = _provider(monkeypatch, '{"original_index":0}')
    assert example_selection.suggest_example(word, _CONNECTION, "en").recommended is word
    [messages] = observed
    payload = json.loads(messages[1]["content"])
    assert len(payload["occurrences"]) == 8
    assert len({candidate["sentence"] for candidate in payload["occurrences"]}) == 8
    assert all("ran" in candidate["sentence"] for candidate in payload["occurrences"])


@pytest.mark.parametrize("generated", ["We run around the lake.", "She ran to catch the bus."])
def test_accepts_exact_form_or_current_surface_in_generated_fallback(monkeypatch, generated):
    _provider(monkeypatch, json.dumps({"generated": generated}))
    result = example_selection.suggest_example(_word(), _CONNECTION, "en")
    assert result == example_selection.ExampleRecommendation(generated=generated)


@pytest.mark.parametrize(
    "response",
    [
        '{"original_index":true}',
        '{"original_index":-1}',
        '{"original_index":1}',
        '{"original_index":0,"original_index":0}',
        '{"original_index":0,"generated":"She ran home."}',
        '{"generated":"She ran home.","other":1}',
        '{"generated":"She outran the bus."}',
        '{"generated":"She can run-like sprinting."}',
        '{"generated":"She ran home"}',
        '{"generated":"She ran home. Then she ate."}',
        '{"generated":"I ran home."}',
        '{"generated":"She <b>ran</b> home."}',
        "null",
        "[]",
        "not JSON",
    ],
)
def test_invalid_or_nonverifiable_output_fails_closed(monkeypatch, response):
    _provider(monkeypatch, response)
    with pytest.raises(AIError, match="valid example recommendation") as error:
        example_selection.suggest_example(_word(), _CONNECTION, "en")
    assert response not in str(error.value)


@pytest.mark.parametrize(
    ("generated", "accepted"),
    [
        ("\u3042\u306e\u732b\u304c\u5bdd\u3066\u3044\u308b\u3002", True),
        ("\u732b\u80cc\u306f\u5982\u4f55\u306b\u6cbb\u3059\u304b\u3002", False),
    ],
)
def test_japanese_boundary_accepts_particle_but_not_kanji_compound(monkeypatch, generated, accepted):
    _provider(monkeypatch, json.dumps({"generated": generated}))
    word = _word("\u732b\u304c\u3044\u308b\u3002", target="\u732b", surface="\u732b")
    if accepted:
        assert example_selection.suggest_example(word, _CONNECTION, "ja").generated == generated
    else:
        with pytest.raises(AIError):
            example_selection.suggest_example(word, _CONNECTION, "ja")


def test_cancellation_before_and_after_completion(monkeypatch):
    cancelled = False

    def stop():
        nonlocal cancelled
        cancelled = True

    observed = _provider(monkeypatch, '{"original_index":0}', after=stop)
    with pytest.raises(CancelledError):
        example_selection.suggest_example(_word(), _CONNECTION, "en", cancel_check=lambda: cancelled)
    assert len(observed) == 1
    with pytest.raises(CancelledError):
        example_selection.suggest_example(_word(), _CONNECTION, "en", cancel_check=lambda: cancelled)
    assert len(observed) == 1


def test_no_provider_request_when_original_context_is_unavailable(monkeypatch):
    observed = _provider(monkeypatch, '{"original_index":0}')
    assert example_selection.suggest_example(_word(""), _CONNECTION, "en") == example_selection.ExampleRecommendation()
    assert not observed


def test_sampled_originals_do_not_block_a_reviewable_generated_fallback(monkeypatch):
    word = _word()
    word.sentence_candidates.extend(_word(f"We ran in stadium number {i}.") for i in range(20))
    observed = _provider(monkeypatch, '{"generated":"She ran home from school."}')
    result = example_selection.suggest_example(word, _CONNECTION, "en")
    assert result.generated == "She ran home from school."
    payload = json.loads(observed[0][1]["content"])
    assert payload["originals_sampled"] and payload["generation_allowed"]


def test_overlong_current_context_does_not_hide_best_original(monkeypatch):
    original = _word("x" * 1400 + " ran " + "y" * 1400)
    good = _word("They ran home together.")
    original.sentence_candidates.extend([_word("ran — fragment " + str(i)) for i in range(200)] + [good])
    observed = _provider(monkeypatch, '{"original_index":0}')
    assert example_selection.suggest_example(original, _CONNECTION, "en").recommended is good
    payload = json.loads(observed[0][1]["content"])
    assert len(payload["current_context"]) <= 1000 and " ran " in payload["current_context"]
    assert all(len(entry["sentence"]) <= 1000 for entry in payload["occurrences"])


def test_empty_original_can_find_alternative_but_cannot_guess_sense(monkeypatch):
    original = _word("")
    good = _word("They ran home together.")
    original.sentence_candidates.append(good)
    observed = _provider(monkeypatch, '{"original_index":0}')
    assert example_selection.suggest_example(original, _CONNECTION, "en").recommended is good
    assert not json.loads(observed[0][1]["content"])["generation_allowed"]


def test_tokenizer_is_authority_for_inflection_and_length_is_checked_first(monkeypatch):
    generated = "She runs home from school."
    calls = []

    def verify(text):
        calls.append(text)
        return True

    _provider(monkeypatch, json.dumps({"generated": generated}))
    result = example_selection.suggest_example(_word(), _CONNECTION, "en", verify_target=verify)
    assert result.generated == generated
    with pytest.raises(AIError):
        example_selection.suggest_example(
            _word(),
            _CONNECTION,
            "en",
            verify_target=verify,
            max_sentence_chars=10,
        )
    assert calls == [generated]


@pytest.mark.parametrize("stale_text", ["The bus came late.", "She outran the bus."])
def test_stale_current_text_cannot_be_recommended_or_anchor_generation(monkeypatch, stale_text):
    word = _word(stale_text)
    valid = _word("They ran home together.")
    invalid = _word("They missed the train.")
    word.sentence_candidates.extend([invalid, valid])
    observed = _provider(monkeypatch, '{"original_index":0}')
    assert example_selection.suggest_example(word, _CONNECTION, "en").recommended is valid
    [request] = observed
    payload = json.loads(request[1]["content"])
    assert not payload["current_context"]
    assert not payload["generation_allowed"]
    assert [row["sentence"] for row in payload["occurrences"]] == [valid.sentence]


def test_german_question_is_an_exact_original_excerpt_and_keeps_source_location(monkeypatch):
    header = "Engagement f\u00fcr Jugendliche "
    question = "Wie soll es nach dem Schulabschluss weitergehen?"
    text = header + question
    surface = "Schulabschluss"
    word = replace(
        _word(text, target=surface, surface=surface),
        surface_start=text.index(surface),
        surface_end=text.index(surface) + len(surface),
        position_label="Absatz 12",
        sentence_translation="A translation of the full block.",
        sentence_translation_source="subtitle",
    )
    observed = _provider(monkeypatch, '{"original_index":0}')

    result = example_selection.suggest_example(word, _CONNECTION, "de")

    recommended = result.recommended
    assert recommended is not None
    assert recommended.sentence == question
    assert recommended.position_label == word.position_label
    assert recommended.sentence[recommended.surface_start : recommended.surface_end] == surface
    assert recommended.sentence_translation == ""
    assert recommended.start_time == word.start_time
    assert not recommended.example_is_generated and result.generated is None
    assert word.sentence == text
    assert json.loads(observed[0][1]["content"])["occurrences"] == [
        {"index": 0, "surface": surface, "sentence": question}
    ]


_CATALOG = (
    "preiswerte Kleinwagen ger\u00e4umige Kleinbusse, praktische Kombis chice Cabrios "
    "luxuri\u00f6se Oberklasse u.v.m. Buchen Sie noch heute Ihr Wunschauto ganz bequem online!"
)


def test_catalogue_fragment_is_only_context_for_one_generated_fallback(monkeypatch):
    word = _word(_CATALOG, target="Kleinwagen", surface="Kleinwagen")
    generated = "Ein Kleinwagen passt problemlos in diese kleine Garage."
    observed = _provider(monkeypatch, json.dumps({"generated": generated}))

    result = example_selection.suggest_example(word, _CONNECTION, "de")

    assert result.generated == generated and result.recommended is None
    payload = json.loads(observed[0][1]["content"])
    assert payload["current_context"] == _CATALOG
    assert payload["generation_allowed"] and payload["occurrences"] == []
    assert len(observed) == 1
    assert word.sentence == _CATALOG


@pytest.mark.parametrize("response", [{"original_index": 0}, {"generated": _CATALOG}])
def test_provider_cannot_recommend_or_repeat_the_whole_catalogue(monkeypatch, response):
    _provider(monkeypatch, json.dumps(response))
    word = _word(_CATALOG, target="Kleinwagen", surface="Kleinwagen")
    with pytest.raises(AIError):
        example_selection.suggest_example(word, _CONNECTION, "de")


def test_catalogue_target_in_a_real_sentence_offers_only_that_sentence(monkeypatch):
    word = _word(_CATALOG, target="Wunschauto", surface="Wunschauto")
    _provider(monkeypatch, '{"original_index":0}')

    result = example_selection.suggest_example(word, _CONNECTION, "de")

    assert result.recommended is not None
    assert result.recommended.sentence == "Buchen Sie noch heute Ihr Wunschauto ganz bequem online!"


def test_repeated_target_in_later_clause_does_not_replace_the_anchored_heading_occurrence(monkeypatch):
    text = "Jugendliche Wie sollen Jugendliche nach dem Schulabschluss weiterkommen?"
    word = replace(_word(text, target="Jugendliche", surface="Jugendliche"), surface_start=0, surface_end=11)
    observed = _provider(monkeypatch, '{"original_index":null}')

    assert example_selection.suggest_example(word, _CONNECTION, "de").recommended is None
    assert json.loads(observed[0][1]["content"])["occurrences"] == []


def test_timed_block_is_not_relabelled_as_an_exact_clip_when_text_would_be_cropped(monkeypatch):
    word = replace(_word("We were late. We ran to the station."), video_file=Path("episode.mp4"))
    observed = _provider(monkeypatch, '{"original_index":null}')

    assert example_selection.suggest_example(word, _CONNECTION, "en").recommended is None
    assert json.loads(observed[0][1]["content"])["occurrences"] == []
    assert word.sentence == "We were late. We ran to the station."


def test_only_the_anchored_sentence_is_offered_out_of_multiple_sentences(monkeypatch):
    word = _word("We took a break. We ran to the station. They waited for us.")
    _provider(monkeypatch, '{"original_index":0}')
    result = example_selection.suggest_example(word, _CONNECTION, "en")

    assert result.recommended is not None
    assert result.recommended.sentence == "We ran to the station."


def test_parser_surface_span_grounds_an_authentic_example_without_spaces(monkeypatch):
    word = _word("\u4ed6\u770b\u4e66\u3002", target="\u770b", surface="\u770b")
    word = replace(word, surface_start=1, surface_end=2)
    _provider(monkeypatch, '{"original_index":0}')
    assert example_selection.suggest_example(word, _CONNECTION, "zh").recommended is word
