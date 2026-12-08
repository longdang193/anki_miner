import json

import pytest

from anki_miner.services.enrichment.schemas import (
    ALLOWED_CATEGORIES,
    make_sentence,
    tokenize_whitespace,
    validate_enrichment_response,
)


def _item(start: int = 0, end: int = 0, **extra: object) -> dict[str, object]:
    return {
        "expression": "  normalized expression  ",
        "category": "collocation",
        "evidence_ranges": [{"start": start, "end": end}],
        **extra,
    }


def _response(*records: dict[str, object]) -> str:
    return json.dumps({"sentences": records})


def test_whitespace_tokens_keep_exact_inclusive_character_spans_for_short_dialogue() -> None:
    sentence = make_sentence("dialogue-1", "  Keine   Ahnung.\n")

    assert [(token.text, token.start, token.end) for token in sentence.tokens] == [
        ("Keine", 2, 6),
        ("Ahnung.", 10, 16),
    ]
    assert [(token.text, token.start, token.end) for token in tokenize_whitespace("Hi!")] == [("Hi!", 0, 2)]
    assert make_sentence("short", "Hi!").tokens[0].end == 2


def test_discontinuous_evidence_uses_exact_source_slices_and_allows_overlapping_items() -> None:
    sentence = make_sentence("s1", "Streu bitte das Salz ein!")
    result = validate_enrichment_response(
        _response(
            {
                "sentence_id": "s1",
                "items": [_item(0, 0), _item(0, 4, evidence_ranges=[{"start": 0, "end": 0}, {"start": 4, "end": 4}])],
            },
        ),
        [sentence],
    )

    assert result.sentences[0].state == "success"
    assert result.sentences[0].items[0].evidence[0].surface_text == "Streu"
    assert [span.surface_text for span in result.sentences[0].items[1].evidence] == ["Streu", "ein!"]
    assert result.sentences[0].items[1].expression == "normalized expression"


@pytest.mark.parametrize(
    "ranges",
    [
        [{"start": -1, "end": 0}],
        [{"start": 0, "end": 2}],
        [{"start": True, "end": 0}],
        [{"start": 1, "end": 0}],
        [{"start": 1.0, "end": 1}],
        [{"start": 1, "end": 1}, {"start": 0, "end": 0}],
        [],
    ],
)
def test_invalid_bounds_and_types_reject_only_malformed_item(ranges: list[dict[str, object]]) -> None:
    sentence = make_sentence("s1", "one two")
    result = validate_enrichment_response(
        _response({"sentence_id": "s1", "items": [_item(evidence_ranges=ranges)]}), [sentence]
    )

    assert result.sentences[0].state == "partial"
    assert result.sentences[0].items == ()
    assert result.sentences[0].flags[0].code == "invalid_item"


def test_unknown_duplicate_and_missing_ids_are_reported_without_position_matching() -> None:
    sentences = [make_sentence("a", "one"), make_sentence("b", "two"), make_sentence("c", "three")]
    result = validate_enrichment_response(
        _response(
            {"sentence_id": "b", "items": [_item()]},
            {"sentence_id": "unknown", "items": []},
            {"sentence_id": "b", "items": []},
        ),
        sentences,
    )

    assert [entry.state for entry in result.sentences] == ["missing", "partial", "missing"]
    assert [entry.sentence_id for entry in result.sentences] == ["a", "b", "c"]
    assert {flag.code for flag in result.flags} >= {"unknown_sentence_id"}
    assert {flag.code for flag in result.sentences[1].flags} >= {"duplicate_sentence_id"}


def test_present_empty_array_is_success_and_missing_record_is_not_empty_success() -> None:
    result = validate_enrichment_response(
        _response({"sentence_id": "a", "items": []}), [make_sentence("a", "Hi"), make_sentence("b", "Bye")]
    )

    assert result.sentences[0].state == "success"
    assert result.sentences[0].items == ()
    assert result.sentences[1].state == "missing"


def test_invalid_items_are_isolated_and_optional_fields_get_review_flags() -> None:
    sentence = make_sentence("s", "short dialogue")
    valid = _item(0, 1)
    result = validate_enrichment_response(
        _response({"sentence_id": "s", "items": [valid, {**_item(), "category": "unsupported"}]}), [sentence]
    )

    assert result.sentences[0].state == "partial"
    assert len(result.sentences[0].items) == 1
    assert {flag.code for flag in result.sentences[0].items[0].flags} == {
        "missing_meaning",
        "missing_grammar_pattern",
        "missing_example_sentence",
        "missing_cefr",
        "missing_learning_reason",
    }
    assert result.sentences[0].flags[0].code == "invalid_item"
    assert set(ALLOWED_CATEGORIES) == {
        "collocation",
        "idiom",
        "fixed_expression",
        "conversational_chunk",
        "verb_preposition",
        "grammar_pattern",
        "sentence_structure",
        "modal_particle_usage",
    }


def test_max_items_keeps_first_valid_items_and_flags_excess() -> None:
    sentence = make_sentence("s", "one two three")
    result = validate_enrichment_response(
        _response({"sentence_id": "s", "items": [_item(0), _item(1, 1), _item(2, 2)]}), [sentence], max_items=2
    )

    assert len(result.sentences[0].items) == 2
    assert result.sentences[0].state == "partial"
    assert "excess_items" in {flag.code for flag in result.sentences[0].flags}


def test_prompt_is_versioned_and_declares_placeholders_and_source_safety() -> None:
    from pathlib import Path

    prompt = Path("anki_miner/services/enrichment/prompts/sentence_enrichment.md").read_text(encoding="utf-8")
    assert "sentence-enrichment/v1" in prompt
    assert all(
        value in prompt
        for value in ("{target_cefr}", "{explanation_language}", "{max_items_per_sentence}", "{allowed_categories}")
    )
    assert "JSON only" in prompt
    assert "timestamps" in prompt.lower()
    assert "media" in prompt.lower()
