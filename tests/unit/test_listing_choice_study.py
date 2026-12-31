"""Ground a study-only request in its own German listing field."""

from anki_miner.services.enrichment.candidates import (
    learning_candidates,
    repair_missing_phrase_examples,
    source_example_context,
)
from anki_miner.services.enrichment.schemas import make_sentence
from anki_miner.services.enrichment.service import _cached_result

_PREFIX = "klein und leicht mit verschiedenen Programmen geeignet für harte Böden "
_CHOICE = "ob Mehl oder Sand, am Boden bleibt nichts übrig"
_TERMS = " Erstattung des Kaufpreises, falls Sie nicht zufrieden sind Unser Preis: 90 Euro"
_CITATION = "bleibt nichts übrig"
_SUGGESTION = _CHOICE[0].upper() + _CHOICE[1:] + "."


def _case(source, citation=_CITATION):
    sentence = make_sentence("listing:1", source)
    first = next(i for i, t in enumerate(sentence.tokens) if t.start == source.index(citation))
    last = first + len(citation.split()) - 1
    result = _cached_result(
        sentence,
        {
            "item": {
                "expression": "nichts bleibt übrig",
                "category": "fixed_expression",
                "meaning": "Nothing is left over.",
                "evidence": [{"start": first, "end": last}],
            }
        },
        source_language="de",
    )
    candidates = learning_candidates(
        [sentence],
        [result],
        source="book",
        episode="listing",
        timings={},
        source_language="de",
        prefer_ai_study_examples=True,
    )
    assert len(candidates) == 1
    return sentence, candidates[0]


def test_listing_choice_repair_keeps_original_and_ignores_separate_refund_condition():
    source = _PREFIX + _CHOICE + _TERMS
    sentence, candidate = _case(source)
    evidence = candidate.source_spans
    assert candidate.study_sentence is None

    def request(rows):
        [row] = rows
        assert row.text == _CHOICE
        assert row.study_sentence_forms == (_CITATION,)
        return {row.sentence_id: _SUGGESTION}

    repair_missing_phrase_examples([candidate], [sentence], "de", request)
    assert candidate.study_sentence == _SUGGESTION
    assert candidate.study_sentence_source == "ai"
    assert candidate.source_sentence == source
    assert candidate.source_spans == evidence
    assert candidate.occurrences[0].source_sentence == source
    assert "study_example_needs_review" not in candidate.review_flags


def test_listing_choice_repair_still_requires_its_own_condition():
    choice = _CHOICE + ", wenn Sie den Turbomodus einschalten"
    sentence, candidate = _case(_PREFIX + choice + _TERMS)

    def request(rows):
        [row] = rows
        assert row.text == choice
        return {row.sentence_id: _SUGGESTION}

    repair_missing_phrase_examples([candidate], [sentence], "de", request)
    assert candidate.study_sentence is None
    assert "study_example_needs_review" in candidate.review_flags


def test_listing_choice_scope_requires_separate_fields_and_keeps_crossing_evidence():
    source = _PREFIX + _CHOICE + _TERMS
    left = source.index(_CITATION)
    end = source.index("Kaufpreises") + len("Kaufpreises")
    scoped_start, scoped_end = source_example_context(source, left, end, "de")
    assert scoped_start == 0
    assert "Erstattung des Kaufpreises" in source[scoped_start:scoped_end]
    plain = "Das Team prüft, " + _CHOICE + _TERMS
    left = plain.index(_CITATION)
    assert source_example_context(plain, left, left + len(_CITATION), "de")[0] == 0
    unrelated = _PREFIX + _CHOICE + _TERMS.replace("Unser Preis", ". Dann prüfen wir die Bestellung. Unser Preis")
    left = unrelated.index(_CITATION)
    assert source_example_context(unrelated, left, left + len(_CITATION), "de")[0] == 0
    no_price = _PREFIX + _CHOICE + " Erstattung des Kaufpreises, falls Sie nicht zufrieden sind"
    left = no_price.index(_CITATION)
    assert source_example_context(no_price, left, left + len(_CITATION), "de") == (0, len(no_price))
