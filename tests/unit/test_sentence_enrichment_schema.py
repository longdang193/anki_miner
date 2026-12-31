import json
from dataclasses import replace

import pytest

from anki_miner.services.enrichment.schemas import (
    ALLOWED_CATEGORIES,
    LEGACY_ITEM_REPLY_UNITS,
    MAX_DIAGNOSTIC_MESSAGE_LENGTH,
    MAX_DIAGNOSTICS_PER_SENTENCE,
    SentenceDiagnostic,
    ValidationFlag,
    bound_sentence_diagnostics,
    bound_validation_flags,
    make_sentence,
    tokenize_whitespace,
    validate_enrichment_response,
)


def _item(start: int = 0, end: int = 1, **extra: object) -> dict[str, object]:
    return {
        "expression": "  normalized expression  ",
        "category": "collocation",
        "evidence_ranges": [{"start": start, "end": end}],
        **extra,
    }


def _response(*records: dict[str, object]) -> str:
    return json.dumps({"sentences": records})


def test_target_balance_counts_only_cited_ranges_not_their_gaps():
    sentence = replace(
        make_sentence("s1", "one two three four five six"),
        pattern_target_ranges=((1, 1), (2, 2), (4, 4)),
    )
    items = [
        _item(expression="two and five", evidence_ranges=[{"start": 1, "end": 1}, {"start": 4, "end": 4}]),
        _item(3, 4, expression="four five"),
        _item(2, 3, expression="three four"),
    ]
    reply = _response({"sentence_id": "s1", "items": items})
    results = validate_enrichment_response(reply, [sentence], max_items=2)
    assert [item.expression for item in results.sentences[0].items] == ["two and five", "three four"]
    # Ordinary extraction still follows the provider's rank.
    unscoped = validate_enrichment_response(reply, [replace(sentence, pattern_target_ranges=())], max_items=2)
    assert [item.expression for item in unscoped.sentences[0].items] == ["two and five", "four five"]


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
                "items": [_item(0, 1), _item(0, 4, evidence_ranges=[{"start": 0, "end": 0}, {"start": 4, "end": 4}])],
            },
        ),
        [sentence],
    )

    assert result.sentences[0].state == "success"
    assert result.sentences[0].items[0].evidence[0].surface_text == "Streu bitte"
    assert [span.surface_text for span in result.sentences[0].items[1].evidence] == ["Streu", "ein!"]
    assert result.sentences[0].items[1].expression == "normalized expression"


def test_evidence_ranges_follow_source_order_without_filling_gaps() -> None:
    sentence = make_sentence("s1", "Dagegen werden wir Widerstand mit allen Kräften leisten.")
    ranges = [{"start": i, "end": i} for i in (3, 7, 0)]
    result = validate_enrichment_response(
        _response({"sentence_id": "s1", "items": [_item(expression="Widerstand leisten", evidence_ranges=ranges)]}),
        [sentence],
    )
    (record,) = result.sentences
    assert record.state == "success"
    (item,) = record.items
    assert [(span.start, span.end, span.surface_text) for span in item.evidence] == [
        (0, 0, "Dagegen"),
        (3, 3, "Widerstand"),
        (7, 7, "leisten."),
    ]


def test_overlaps_merge_but_adjacent_ranges_and_unicode_source_slices_are_preserved() -> None:
    sentence = make_sentence("s1", "  Viele Menschen dürfen Kritik\tüben  und danach Ideen sammeln.")
    ranges = [{"start": start, "end": end} for start, end in [(7, 8), (2, 3), (3, 4), (3, 3), (6, 6), (7, 8)]]
    result = validate_enrichment_response(
        _response({"sentence_id": "s1", "items": [_item(expression="Kritik üben", evidence_ranges=ranges)]}),
        [sentence],
    )
    assert result.sentences[0].state == "success"
    (item,) = result.sentences[0].items
    assert [(span.start, span.end, span.surface_text) for span in item.evidence] == [
        (2, 4, "dürfen Kritik\tüben"),
        (6, 6, "danach"),
        (7, 8, "Ideen sammeln."),
    ]
    assert {i for span in item.evidence for i in range(span.start, span.end + 1)} == {2, 3, 4, 6, 7, 8}


@pytest.mark.parametrize(
    "ranges",
    [
        [{"start": -1, "end": 0}],
        [{"start": 0, "end": 2}],
        [{"start": True, "end": 0}],
        [{"start": 1, "end": 0}],
        [{"start": 1.0, "end": 1}],
        [{"start": 0, "end": True}],
        [{"start": 0, "end": 1}, {"start": 1, "end": 2}],
        [{"start": 0, "end": 1}, {"start": 1, "end": 0}],
        [{"start": 0, "end": 1}, {"start": "1", "end": 1}],
        [{"start": 0, "end": 1}, {"start": 0}],
        [{"start": 0, "end": 1}, [0, 1]],
        [],
    ],
)
def test_invalid_bounds_and_types_reject_only_malformed_item(ranges: list[object]) -> None:
    sentence = make_sentence("s1", "one two")
    result = validate_enrichment_response(
        _response({"sentence_id": "s1", "items": [_item(evidence_ranges=ranges)]}), [sentence]
    )

    assert result.sentences[0].state == "partial"
    assert result.sentences[0].items == ()
    assert result.sentences[0].flags[0].code == "invalid_item"


def test_unknown_duplicate_and_missing_ids_are_reported_without_position_matching() -> None:
    sentences = [make_sentence("a", "one"), make_sentence("b", "two words"), make_sentence("c", "three")]
    result = validate_enrichment_response(
        _response(
            {"sentence_id": "b", "items": [_item(0, 1)]},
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
    sentence = make_sentence("s", "one two three four")
    result = validate_enrichment_response(
        _response({"sentence_id": "s", "items": [_item(0, 1), _item(1, 2), _item(2, 3)]}), [sentence], max_items=2
    )

    assert len(result.sentences[0].items) == 2
    assert result.sentences[0].state == "partial"
    assert "excess_items" in {flag.code for flag in result.sentences[0].flags}


def test_prompt_is_versioned_and_declares_placeholders_and_source_safety() -> None:
    from pathlib import Path

    prompt = Path("anki_miner/services/enrichment/prompts/sentence_enrichment.md").read_text(encoding="utf-8")
    from anki_miner.services.enrichment.service import PROMPT_VERSION

    assert PROMPT_VERSION in prompt.splitlines()[0]
    assert all(
        value in prompt
        for value in ("{target_cefr}", "{explanation_language}", "{max_items_per_sentence}", "{allowed_categories}")
    )
    assert "JSON only" in prompt
    assert "timestamps" in prompt.lower()
    assert "media" in prompt.lower()


def test_suppresses_standalone_single_word_items_while_keeping_multiword_and_success_state() -> None:
    sentence = make_sentence("de-1", "Du willst dreimal liebend einen Berg besteigen und nicht in Frage kommen.")
    result = validate_enrichment_response(
        _response(
            {
                "sentence_id": "de-1",
                "items": [
                    {
                        "expression": "dreimal",
                        "category": "fixed_expression",
                        "evidence_ranges": [{"start": 2, "end": 2}],
                    },
                    {"expression": "liebend", "category": "collocation", "evidence_ranges": [{"start": 3, "end": 3}]},
                    {
                        "expression": "besteigen",
                        "category": "verb_preposition",
                        "evidence_ranges": [{"start": 6, "end": 6}],
                    },
                    {
                        "expression": "etwas besteigen",
                        "category": "verb_preposition",
                        "evidence_ranges": [{"start": 6, "end": 6}],
                    },
                    {
                        "expression": "nicht in Frage kommen",
                        "category": "idiom",
                        "meaning": "be out of the question",
                        "evidence_ranges": [{"start": 8, "end": 11}],
                    },
                ],
            }
        ),
        [sentence],
        source_language="de",
    )

    assert result.sentences[0].state == "success"
    assert [item.expression for item in result.sentences[0].items] == ["nicht in Frage kommen"]

    only_low_value = validate_enrichment_response(
        _response(
            {
                "sentence_id": "de-1",
                "items": [
                    {"expression": "besteigen", "category": "collocation", "evidence_ranges": [{"start": 6, "end": 6}]}
                ],
            }
        ),
        [sentence],
        source_language="de",
    )
    assert only_low_value.sentences[0].state == "success"
    assert only_low_value.sentences[0].items == ()


def test_modal_particle_usage_requires_meaning_and_grammar_pattern() -> None:
    sentence = make_sentence("de-2", "Komm doch mal her!")
    result = validate_enrichment_response(
        _response(
            {
                "sentence_id": "de-2",
                "items": [
                    {
                        "expression": "doch",
                        "category": "modal_particle_usage",
                        "evidence_ranges": [{"start": 1, "end": 1}],
                    },
                    {
                        "expression": "mal",
                        "category": "modal_particle_usage",
                        "evidence_ranges": [{"start": 2, "end": 2}],
                        "meaning": "softens an imperative request",
                        "grammar_pattern": "imperative + modal particle mal",
                    },
                ],
            }
        ),
        [sentence],
        source_language="de",
    )

    assert result.sentences[0].state == "success"
    assert [item.expression for item in result.sentences[0].items] == ["mal"]


def test_unspaced_languages_preserve_single_token_expressions() -> None:
    sentence = make_sentence("ja-1", "そんなこと気にするな。")
    result = validate_enrichment_response(
        _response(
            {
                "sentence_id": "ja-1",
                "items": [
                    {
                        "expression": "気にする",
                        "category": "collocation",
                        "evidence_ranges": [{"start": 0, "end": 0}],
                    }
                ],
            }
        ),
        [sentence],
        source_language="ja",
    )

    assert result.sentences[0].state == "success"
    assert [item.expression for item in result.sentences[0].items] == ["気にする"]


def test_diagnostics_never_interpolate_provider_values_dialogue_or_exception_text() -> None:
    secret_dialogue = "Geheimer Dialog sk-1234567890"
    malformed_json = f'{{"sentences":[{{"sentence_id":"{secret_dialogue}"'
    json_res = validate_enrichment_response(malformed_json, [make_sentence("s1", "Hallo Welt")])
    assert json_res.sentences[0].state == "missing"
    assert [f.code for f in json_res.flags] == ["invalid_json"]
    assert "sk-1234567890" not in json_res.flags[0].message
    assert "Geheimer" not in json_res.flags[0].message

    unknown_provider_id = "provider-id-secret-xyz"
    unknown_res = validate_enrichment_response(
        _response(
            {"sentence_id": "s1", "items": [_item(0, 1)]},
            {"sentence_id": unknown_provider_id, "items": []},
        ),
        [make_sentence("s1", "Hallo Welt")],
    )
    assert unknown_res.sentences[0].state == "success"
    assert unknown_res.sentences[0].flags == ()
    assert [f.code for f in unknown_res.flags] == ["unknown_sentence_id"]
    assert unknown_provider_id not in unknown_res.flags[0].message


def test_diagnostics_are_bounded_in_count_and_message_length() -> None:
    long_msg = "x" * (MAX_DIAGNOSTIC_MESSAGE_LENGTH + 80)
    raw_flags = [ValidationFlag(f"code_{i}", long_msg, item_index=i) for i in range(MAX_DIAGNOSTICS_PER_SENTENCE + 5)]
    bounded_flags = bound_validation_flags([*raw_flags, *raw_flags])
    assert len(bounded_flags) == MAX_DIAGNOSTICS_PER_SENTENCE
    assert all(len(flag.message) == MAX_DIAGNOSTIC_MESSAGE_LENGTH for flag in bounded_flags)

    raw_diags = [
        SentenceDiagnostic("s1", f"code_{i}", long_msg, item_index=i) for i in range(MAX_DIAGNOSTICS_PER_SENTENCE + 5)
    ]
    bounded_diags = bound_sentence_diagnostics([*raw_diags, *raw_diags])
    assert len(bounded_diags) == MAX_DIAGNOSTICS_PER_SENTENCE
    assert all(len(diag.message) == MAX_DIAGNOSTIC_MESSAGE_LENGTH for diag in bounded_diags)


def test_german_phrase_grounding_rejects_unrelated_bounds_but_accepts_inflected_discontinuous_evidence():
    sentence = make_sentence("a", "Wir haben eine Entscheidung sehr schnell getroffen.")
    record = {
        "sentence_id": "a",
        "items": [
            {
                "expression": "ins Gras bei\u00dfen",
                "category": "idiom",
                "meaning": "die",
                "evidence_ranges": [{"start": 2, "end": 3}],
            },
            {
                "expression": "eine Entscheidung treffen",
                "category": "collocation",
                "meaning": "make a decision",
                "evidence_ranges": [{"start": 2, "end": 3}, {"start": 6, "end": 6}],
            },
        ],
    }
    result = validate_enrichment_response(_response(record), [sentence], source_language="de", max_items=1)
    (validated,) = result.sentences
    assert [item.expression for item in validated.items] == ["eine Entscheidung treffen"]
    assert [(span.start, span.end) for span in validated.items[0].evidence] == [(2, 3), (6, 6)]
    assert [flag.code for flag in validated.flags] == ["ungrounded_expression"]


def test_german_phrase_without_gloss_is_not_exportable():
    sentence = make_sentence("a", "Wir treffen eine Entscheidung.")
    record = {
        "sentence_id": "a",
        "items": [
            {
                "expression": "eine Entscheidung treffen",
                "category": "collocation",
                "evidence_ranges": [{"start": 1, "end": 3}],
            }
        ],
    }
    result = validate_enrichment_response(_response(record), [sentence], source_language="de")
    (validated,) = result.sentences
    assert not validated.items
    assert [flag.code for flag in validated.flags] == ["missing_meaning"]


def test_neighbor_words_do_not_extend_the_target_evidence_index_space():
    from dataclasses import replace

    target = replace(
        make_sentence("target", "So war das nicht gemeint."),
        dialogue_context=(
            "Ich habe mich sehr darueber geaergert.",
            "Dann lass uns neu anfangen.",
        ),
    )
    result = validate_enrichment_response(
        {
            "sentences": [
                {
                    "sentence_id": "target",
                    "items": [
                        {
                            "expression": "So war das nicht gemeint",
                            "category": "conversational_chunk",
                            "evidence_ranges": [{"start": 0, "end": 4}],
                            "meaning": "Repairs a misunderstanding.",
                        },
                        {
                            "expression": "neu anfangen",
                            "category": "collocation",
                            "evidence_ranges": [{"start": 8, "end": 9}],
                            "meaning": "To make a fresh start.",
                        },
                    ],
                }
            ],
        },
        [target],
    ).sentences[0]
    assert [item.expression for item in result.items] == ["So war das nicht gemeint"]
    assert result.items[0].evidence[0].surface_text == target.text
    assert any(flag.code == "invalid_item" for flag in result.flags)


@pytest.mark.parametrize("suffix", ["}", "}}", "]}"])
def test_complete_envelope_with_redundant_closers_still_validates_grounded_records(suffix: str) -> None:
    inputs = [make_sentence("ad", "gute Preise"), make_sentence("retail", "breite Auswahl")]
    response = _response(
        {"sentence_id": "ad", "items": [_item(expression="gute Preise", meaning="low prices")]},
        {"sentence_id": "retail", "items": [_item(expression="breite Auswahl", meaning="wide range")]},
    )
    result = validate_enrichment_response(f"\t{response}{suffix}\n", inputs, source_language="de")

    assert result.flags == ()
    assert [entry.state for entry in result.sentences] == ["success", "success"]
    assert [entry.items[0].evidence[0].surface_text for entry in result.sentences] == [
        "gute Preise",
        "breite Auswahl",
    ]


@pytest.mark.parametrize(
    ("response", "suffix"),
    [
        (_response({"sentence_id": "ad", "items": []}), "]}"),
        (_response({"sentence_id": "ad", "items": []}, {"sentence_id": "unknown", "items": []}), "}"),
        (_response({"sentence_id": "ad", "items": []}, {"sentence_id": "ad", "items": []}), "}"),
        ('{"sentences":[],"sentences":[{"sentence_id":"ad","items":[]},{"sentence_id":"retail","items":[]}]}', "}"),
        ('{"sentences":[{"sentence_id":"ad","items":[]},{"sentence_id":"retail","items":[]}],"notes":"ignored"}', "}"),
        ('{"sentences":[{"sentence_id":"ad","items":[],"items":[]},{"sentence_id":"retail","items":[]}]}', "}"),
        (
            json.dumps(
                {
                    "sentences": [
                        {"sentence_id": "ad", "items": [], "number": float("nan")},
                        {"sentence_id": "retail", "items": []},
                    ]
                }
            ),
            "}",
        ),
        (_response({"sentence_id": "ad", "items": []}, {"sentence_id": "retail", "items": []}), "prose}"),
        (_response({"sentence_id": "ad", "items": []}, {"sentence_id": "retail", "items": []}), '{"sentences":[]}'),
        (_response({"sentence_id": "ad", "items": []}, {"sentence_id": "retail", "items": []}), "]}]]}}"),
        (_response({"sentence_id": "ad", "items": []}, {"sentence_id": "retail", "items": []}), ",}"),
    ],
)
def test_trailing_content_cannot_rescue_ambiguous_malformed_or_incomplete_envelopes(response: str, suffix: str) -> None:
    inputs = [make_sentence("ad", "gute Preise"), make_sentence("retail", "breite Auswahl")]
    result = validate_enrichment_response(response + suffix, inputs, source_language="de")

    assert [flag.code for flag in result.flags] == ["invalid_json"]
    assert all(entry.state == "missing" for entry in result.sentences)


def test_redundant_closer_does_not_bypass_item_evidence_checks() -> None:
    inputs = [make_sentence("ad", "gute Preise"), make_sentence("retail", "breite Auswahl")]
    response = _response(
        {"sentence_id": "ad", "items": [_item(start=0, end=9, expression="gute Preise")]},
        {"sentence_id": "retail", "items": []},
    )
    result = validate_enrichment_response(response + "]}", inputs, source_language="de")

    assert result.flags == ()
    assert result.sentences[0].state == "partial"
    assert result.sentences[0].items == ()
    assert result.sentences[0].flags[0].code == "invalid_item"
    assert result.sentences[1].state == "success"


@pytest.mark.parametrize(
    ("text", "expression", "citation", "expected"),
    [
        (
            "Ob Sand oder Staub, von mir bleibt nichts verschont Garantie auf alle Teile, wenn Sie",
            "von mir bleibt nichts verschont",
            (8, 13),
            (4, 8),
        ),
        ("Finden Sie noch heute passende Angebote!", "noch heute", (1, 2), (2, 3)),
        ("Finden Sie noch heute passende Angebote!", "noch heute", (3, 5), (2, 3)),
        ("Noch heute? Buchen Sie noch heute!", "noch heute", (4, 5), (4, 5)),
        ("Noch heute? Buchen Sie noch heute!", "noch heute", (3, 4), (4, 5)),
        ("Noch heute? Buchen Sie noch heute!", "noch heute", (1, 4), None),
        ("Finden Sie noch heute passende Angebote!", "noch heute", (0, 1), None),
        ("Hier gilt das heute noch.", "noch heute", (3, 4), (3, 4)),
        ("Sie kann damit rechnen.", "mit etwas rechnen", (2, 3), (2, 3)),
        ("Lieferung innerhalb von 48 Stunden 100% garantiert.", "innerhalb von 48 Stunden", (1, 5), (1, 4)),
        ("Innerhalb von 48 Stunden? Garantiert innerhalb von 48 Stunden.", "innerhalb von 48 Stunden", (3, 6), None),
        ("Ab 2,5 Stunden gilt die Regel.", "ab 2,5 Stunden", (0, 3), (0, 2)),
    ],
)
def test_german_literal_phrase_repairs_only_unambiguous_overlapping_citation(
    text,
    expression,
    citation,
    expected,
) -> None:
    sentence = make_sentence("s1", text)
    (record,) = validate_enrichment_response(
        _response(
            {
                "sentence_id": "s1",
                "items": [
                    _item(*citation, expression=expression, meaning="meaning"),
                ],
            }
        ),
        [sentence],
        source_language="de",
    ).sentences

    if expected is None:
        assert not record.items
        assert [flag.code for flag in record.flags] == ["ungrounded_expression"]
        return
    (item,) = record.items
    (span,) = item.evidence
    assert (span.start, span.end) == expected
    assert span.surface_text == text[span.char_start : span.char_end + 1]


@pytest.mark.parametrize(
    ("text", "expression", "ranges", "expected"),
    [
        ("Bitte noch heute bestellen.", "noch heute", [(1, 1), (2, 2)], [(1, 1), (2, 2)]),
        ("Bitte noch heute bestellen und bezahlen.", "noch heute", [(0, 1), (2, 3)], [(1, 2)]),
        ("Bitte noch heute bestellen und bezahlen.", "noch heute", [(0, 1), (4, 5)], None),
        ("Noch heute? Bestellen Sie noch heute.", "noch heute", [(0, 0), (4, 4)], None),
        (
            "Wir haben eine Entscheidung sehr schnell getroffen.",
            "eine Entscheidung treffen",
            [(2, 3), (6, 6)],
            [(2, 3), (6, 6)],
        ),
        (
            "Eine Entscheidung treffen? Wir haben eine Entscheidung gestern getroffen.",
            "eine Entscheidung treffen",
            [(5, 6), (8, 8)],
            [(5, 6), (8, 8)],
        ),
    ],
)
def test_german_multi_range_citation_preserves_discontinuous_evidence_but_checks_literal_anchor(
    text,
    expression,
    ranges,
    expected,
) -> None:
    sentence = make_sentence("s1", text)
    (record,) = validate_enrichment_response(
        _response(
            {
                "sentence_id": "s1",
                "items": [
                    _item(
                        expression=expression,
                        meaning="meaning",
                        evidence_ranges=[{"start": start, "end": end} for start, end in ranges],
                    ),
                ],
            }
        ),
        [sentence],
        source_language="de",
    ).sentences

    if expected is None:
        assert not record.items
        assert [flag.code for flag in record.flags] == ["ungrounded_expression"]
        return
    (item,) = record.items
    assert [(span.start, span.end) for span in item.evidence] == expected
    assert all(span.surface_text == text[span.char_start : span.char_end + 1] for span in item.evidence)


@pytest.mark.parametrize("category", ["grammar_pattern", "sentence_structure"])
def test_german_literal_construction_drops_unrelated_price_field_from_citation(category) -> None:
    text = "Erstattung, wenn Sie mit uns unzufrieden sind Mein Preis: 99 Euro."
    sentence = make_sentence("s1", text)
    (record,) = validate_enrichment_response(
        _response(
            {
                "sentence_id": "s1",
                "items": [
                    _item(
                        3,
                        8,
                        expression="wenn Sie mit uns unzufrieden sind",
                        category=category,
                        meaning="refund condition",
                    ),
                ],
            }
        ),
        [sentence],
        source_language="de",
    ).sentences

    (item,) = record.items
    (span,) = item.evidence
    assert span.surface_text == "wenn Sie mit uns unzufrieden sind"
    assert (span.start, span.end) == (1, 6)


@pytest.mark.parametrize(
    ("text", "citation", "expected"),
    [
        ("Erstattung, wenn Sie mit mir unzufrieden sind Mein Preis: 99 Euro.", (4, 8), "mit mir unzufrieden sind"),
        ("Erstattung, wenn Sie mit uns unzufrieden sind Unser Preis: 99 Euro.", (3, 8), "mit uns unzufrieden sind"),
        ("Erstattung, wenn Sie mit mir unzufrieden sind Mein Preis: 99 Euro.", (3, 6), "mit mir unzufrieden sind"),
        (
            "Erstattung, wenn Sie mit mir unzufrieden sind Mein Preis: schwankt.",
            (4, 8),
            "mir unzufrieden sind Mein Preis:",
        ),
        (
            "Erstattung, wenn Sie mit mir nicht unzufrieden sind Mein Preis: 99 Euro.",
            (4, 9),
            "mir nicht unzufrieden sind Mein Preis:",
        ),
        ("Erstattung, wenn Sie mit mir unzufrieden sind, sagte sie.", (4, 8), "mir unzufrieden sind, sagte sie."),
        ("Erstattung, wenn Sie mit mir zufrieden sind Mein Preis: 99 Euro.", (4, 8), "mir zufrieden sind Mein Preis:"),
    ],
)
def test_german_inflected_construction_repairs_only_attested_price_boundary(text, citation, expected) -> None:
    sentence = make_sentence("s1", text)
    (record,) = validate_enrichment_response(
        _response(
            {
                "sentence_id": "s1",
                "items": [
                    _item(
                        *citation,
                        expression="mit jemandem unzufrieden sein",
                        category="grammar_pattern",
                        meaning="to be dissatisfied with someone",
                    ),
                ],
            }
        ),
        [sentence],
        source_language="de",
    ).sentences

    (item,) = record.items
    (span,) = item.evidence
    assert span.surface_text == expected
    assert span.surface_text == text[span.char_start : span.char_end + 1]


def test_strict_provider_rejects_duplicate_json_fields_and_oversized_raw_body():
    from anki_miner.services.enrichment.schemas import MAX_PROVIDER_REPLY_CHARS

    sentence = make_sentence("s1", "two words")
    ordinary = _response({"sentence_id": "s1", "items": [_item()]})
    for raw in (
        ordinary.replace('"expression":', '"expression": "shadow", "expression":'),
        " " * MAX_PROVIDER_REPLY_CHARS + ordinary,
        ordinary.replace('"category":', '"unknown": NaN, "category":'),
    ):
        result = validate_enrichment_response(raw, [sentence], provider_item_reply_units=LEGACY_ITEM_REPLY_UNITS)
        assert [flag.code for flag in result.flags] == ["invalid_json"]
        assert result.sentences[0].state == "missing"


def test_provider_shape_salvage_does_not_make_unsupported_fields_or_excess_items_valid():
    sentence = make_sentence("s1", "two words")
    ordinary = _item(expression="two words")
    unknown = _item(expression="two words", evidence=[{"start": 0, "end": 1}])
    response = {
        "sentences": [
            {"sentence_id": "s1", "items": [ordinary, unknown, ordinary, ordinary, ordinary], "notes": "extra"}
        ],
        "notes": "extra",
    }
    result = validate_enrichment_response(
        json.dumps(response),
        [sentence],
        max_items=2,
        provider_item_reply_units=LEGACY_ITEM_REPLY_UNITS,
    )
    assert [flag.code for flag in result.flags] == ["unexpected_response_fields"]
    assert [flag.code for flag in result.sentences[0].flags] == [
        "unexpected_response_fields",
        "invalid_item",
        "excess_items",
    ]
    assert len(result.sentences[0].items) == 2


def test_previously_accepted_cached_item_is_not_rewritten_by_provider_limits():
    sentence = make_sentence("s1", "two words")
    item = _item(expression="two words", meaning="long cache " * 120)
    item["evidence_ranges"] = [{"start": 0, "end": 1}] * 20
    record = {"sentences": [{"sentence_id": "s1", "items": [item]}]}
    original = validate_enrichment_response(record, [sentence])
    assert len(original.sentences[0].items) == 1
    assert original.sentences[0].items[0].meaning == item["meaning"].strip()
    fresh = validate_enrichment_response(
        json.dumps(record),
        [sentence],
        provider_item_reply_units=LEGACY_ITEM_REPLY_UNITS,
    )
    assert fresh.sentences[0].state == "partial"
    assert fresh.sentences[0].items == ()


@pytest.mark.parametrize("suffix", ["", "]", ',{"sentence_id":"s2","items":['])
def test_incomplete_provider_envelope_preserves_only_complete_rows(suffix):
    sentences = [make_sentence("s1", "two words"), make_sentence("s2", "more words")]
    first = json.dumps({"sentence_id": "s1", "items": [_item(expression="two words")]})
    result = validate_enrichment_response(
        '{"sentences":[' + first + suffix,
        sentences,
        provider_item_reply_units=LEGACY_ITEM_REPLY_UNITS,
    )
    assert [flag.code for flag in result.flags] == ["invalid_json"]
    assert [row.state for row in result.sentences] == ["success", "missing"]
    assert result.sentences[0].items[0].expression == "two words"


@pytest.mark.parametrize(
    "invalid",
    [
        '{"sentence_id":"unknown","items":[]}',
        '{"sentence_id":"s1","sentence_id":"s2","items":[]}',
        '{"sentence_id":"s1","items":[]}',
        "not_json",
    ],
)
def test_incomplete_provider_envelope_cannot_salvage_misdirected_or_malformed_rows(invalid):
    sentences = [make_sentence("s1", "two words"), make_sentence("s2", "more words")]
    first = json.dumps({"sentence_id": "s1", "items": [_item(expression="two words")]})
    result = validate_enrichment_response(
        '{"sentences":[' + first + "," + invalid + ',{"unfinished":"',
        sentences,
        provider_item_reply_units=LEGACY_ITEM_REPLY_UNITS,
    )
    assert [row.state for row in result.sentences] == ["missing", "missing"]
