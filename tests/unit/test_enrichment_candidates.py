from anki_miner.services.enrichment.candidates import learning_candidates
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
