from anki_miner.services.enrichment.candidates import learning_candidates, repair_missing_phrase_examples
from anki_miner.services.enrichment.schemas import make_sentence, validate_enrichment_response


def test_ai_items_bind_discontinuous_evidence_and_occurrence_metadata() -> None:
    sentence = make_sentence("episode:4", "Streu das Gewürz bitte ein.")
    validated = validate_enrichment_response(
        {
            "sentences": [
                {
                    "sentence_id": sentence.sentence_id,
                    "items": [
                        {
                            "expression": "etwas einstreuen",
                            "category": "verb_preposition",
                            "evidence_ranges": [{"start": 0, "end": 0}, {"start": 4, "end": 4}],
                            "meaning": "to sprinkle something in",
                        }
                    ],
                }
            ]
        },
        [sentence],
    )

    candidates = learning_candidates(
        [sentence],
        validated.sentences,
        source="episode.srt",
        episode="episode",
        timings={sentence.sentence_id: (12.5, 14.0)},
    )

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.kind == "phrase"
    assert candidate.surface == "Streu … ein."
    assert candidate.source_sentence == sentence.text
    assert candidate.source_spans == ((0, 0), (4, 4))
    assert candidate.occurrences[0].cue_start == 12.5


def test_grammar_categories_create_grammar_candidates() -> None:
    sentence = make_sentence("episode:1", "Er versucht zu gehen.")
    validated = validate_enrichment_response(
        {
            "sentences": [
                {
                    "sentence_id": sentence.sentence_id,
                    "items": [
                        {
                            "expression": "versuchen + zu-Infinitiv",
                            "category": "grammar_pattern",
                            "evidence_ranges": [{"start": 1, "end": 3}],
                        }
                    ],
                }
            ]
        },
        [sentence],
    )

    [candidate] = learning_candidates([sentence], validated.sentences, source="srt", episode="episode", timings={})
    assert candidate.kind == "grammar"
    assert candidate.review_flags == {
        "missing_meaning",
        "missing_grammar_pattern",
        "missing_example_sentence",
        "missing_cefr",
        "missing_learning_reason",
    }


def test_price_spill_in_inflected_grammar_can_recover_a_study_example() -> None:
    text = (
        "Leises Saugen auf allen B\u00f6den Erstattung des Kaufpreises, wenn Sie mit mir unzufrieden sind "
        "Mein Preis: 99 Euro Bestellen Sie noch heute."
    )
    sentence = make_sentence("ad", text)
    start = next(index for index, token in enumerate(sentence.tokens) if token.text == "mir")
    result = validate_enrichment_response(
        {
            "sentences": [
                {
                    "sentence_id": "ad",
                    "items": [
                        {
                            "expression": "mit jemandem unzufrieden sein",
                            "category": "grammar_pattern",
                            "meaning": "to be dissatisfied with someone",
                            "evidence_ranges": [{"start": start, "end": start + 4}],
                        }
                    ],
                }
            ],
        },
        [sentence],
        source_language="de",
    )
    [candidate] = learning_candidates(
        [sentence],
        result.sentences,
        source="reading",
        episode="ad",
        timings={},
        source_language="de",
        prefer_ai_study_examples=True,
    )
    good = "Es gibt eine Erstattung des Kaufpreises, wenn Sie mit mir unzufrieden sind."

    def propose(proposal: str):
        def request(inputs):
            [target] = inputs
            assert target.study_sentence_forms == ("mit mir unzufrieden sind",)
            assert target.text == text[: text.index("Mein Preis:")].rstrip()
            return {target.sentence_id: proposal}

        return request

    repair_missing_phrase_examples(
        [candidate], [sentence], "de", propose(good.replace("des Kaufpreises", "von 100 Euro"))
    )
    assert candidate.study_sentence is None
    repair_missing_phrase_examples([candidate], [sentence], "de", propose(good))
    assert candidate.study_sentence == good
    assert candidate.source_sentence == text
    assert candidate.source_spans == ((start - 1, start + 2),)
    assert "study_example_needs_review" not in candidate.review_flags
