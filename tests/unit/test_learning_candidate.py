from dataclasses import replace
from pathlib import Path

import pytest

from anki_miner.models.learning_candidate import (
    CandidateKind,
    CandidateOccurrence,
    LearningCandidate,
    candidate_identity,
    from_tokenized_word,
    normalize_expression,
)
from anki_miner.models.word import TokenizedWord
from anki_miner.services.candidate_matching import (
    DuplicateCheckStatus,
    match_existing_expression,
    merge_occurrences,
)


def candidate(kind: CandidateKind = "phrase", expression: str = "take care") -> LearningCandidate:
    return LearningCandidate(kind=kind, canonical_expression=expression, surface=expression, category=kind)


def test_tokenized_word_conversion_preserves_native_evidence_and_frequency() -> None:
    word = TokenizedWord(
        surface="ging",
        lemma="gehen",
        reading="",
        sentence="Er ging nach Hause.",
        start_time=1.5,
        end_time=2.25,
        duration=0.75,
        video_file=Path("lesson.mp4"),
        frequency_rank=42,
        pos="動詞",
    )

    result = from_tokenized_word(word)

    assert (result.kind, result.canonical_expression, result.surface) == ("word", "gehen", "ging")
    assert result.source_sentence == word.sentence
    assert result.frequency_rank == 42
    assert result.source == str(word.video_file)
    assert (result.cue_start, result.cue_end) == (1.5, 2.25)
    assert result.source_spans == ()
    assert result.occurrences == [
        CandidateOccurrence(
            source=str(word.video_file),
            episode="lesson",
            source_sentence=word.sentence,
            cue_start=1.5,
            cue_end=2.25,
        )
    ]


@pytest.mark.parametrize(
    ("origin", "study_text", "expected_origin", "ai_study"),
    [
        ("source_excerpt", "Er ging nach Hause.", "source_excerpt", False),
        ("original", None, "original", False),
        (None, "Er ging nach Hause.", "ai", True),
        (None, None, None, False),
    ],
)
def test_tokenized_word_conversion_keeps_study_origin_separate_from_evidence(
    origin,
    study_text,
    expected_origin,
    ai_study,
) -> None:
    word = TokenizedWord(
        surface="ging",
        lemma="gehen",
        reading="",
        sentence="Werbung Er ging nach Hause.",
        start_time=1.5,
        end_time=2.25,
        duration=0.75,
        study_sentence=study_text,
        study_sentence_source=origin,
    )
    result = from_tokenized_word(word)
    assert result.study_sentence == study_text
    assert result.study_sentence_source == expected_origin
    assert ("ai_study_sentence" in result.review_flags) == ai_study
    assert result.source_sentence == word.sentence
    assert (result.cue_start, result.cue_end) == (1.5, 2.25)


def test_identity_keeps_word_and_phrase_separate() -> None:
    assert candidate_identity("word", "take care") != candidate_identity("phrase", "take care")


def test_german_identity_keeps_sharp_s_distinct_from_ss() -> None:
    assert candidate_identity("word", "Straße") != candidate_identity("word", "Strasse")
    assert match_existing_expression(candidate("word", "Straße"), ["Strasse"]).status is DuplicateCheckStatus.NO_MATCH


def test_expression_normalization_handles_unicode_whitespace_and_edge_punctuation() -> None:
    assert normalize_expression("  (Cafe\u0301\t noir)! ") == "café noir"
    assert normalize_expression("(auf, passen.)") == "auf, passen"
    assert normalize_expression("Wie bitte?") == normalize_expression("wie bitte")
    assert normalize_expression("Straße") != normalize_expression("STRASSE")


def test_matching_requires_exact_complete_expression() -> None:
    result = match_existing_expression(candidate(), ["take", "take care of", "take care"])

    assert result.status is DuplicateCheckStatus.MATCH
    assert result.matches == ("take care",)
    assert match_existing_expression(candidate(), ["take", "take care of"]).status is DuplicateCheckStatus.NO_MATCH


def test_repeated_expression_merge_is_idempotent_and_keeps_provenance() -> None:
    first = candidate()
    first.occurrences.append(
        CandidateOccurrence(source="one.srt", sentence_id="s1", source_spans=((0, 1),), source_sentence="take care")
    )
    second = candidate()
    second.extraction_method = "ai"
    second.occurrences.append(
        CandidateOccurrence(source="two.srt", sentence_id="s2", source_spans=((2, 3),), source_sentence="take care")
    )

    merged = merge_occurrences(first, second)

    assert merged.extraction_method == "both"
    assert {item.source for item in merged.occurrences} == {"one.srt", "two.srt"}
    assert merge_occurrences(merged, second).occurrences == merged.occurrences


def test_unavailable_anki_read_is_explicitly_incomplete() -> None:
    result = match_existing_expression(candidate(), None)

    assert result.status is DuplicateCheckStatus.INCOMPLETE
    assert "anki_unavailable" in result.review_flags


def test_multiple_normalized_anki_rows_are_ambiguous_and_kept_for_review() -> None:
    result = match_existing_expression(candidate(), ["take care", "(take care)"])

    assert result.status is DuplicateCheckStatus.AMBIGUOUS
    assert result.matches == ("take care", "(take care)")
    assert "multiple_anki_matches" in result.review_flags


def test_merge_rejects_different_candidate_identity() -> None:
    with pytest.raises(ValueError):
        merge_occurrences(candidate(), candidate(expression="take off"))


def test_selected_ai_occurrence_carries_its_own_learning_fields() -> None:
    from anki_miner.models.curation import CandidateEdit, resolve_candidate
    from anki_miner.services.enrichment.candidates import learning_candidates
    from anki_miner.services.enrichment.pipeline import _merge_candidate_evidence
    from anki_miner.services.enrichment.schemas import (
        EnrichmentItem,
        EvidenceRange,
        SentenceResult,
        make_sentence,
    )

    first = make_sentence("s1", "Das wird uns abschrecken.")
    second = make_sentence("s2", "Die Eier kalt abschrecken.")
    first_item = EnrichmentItem(
        "abschrecken",
        "collocation",
        (EvidenceRange(2, 3, 9, 24, "uns abschrecken."),),
        "deter someone",
        "jemanden abschrecken",
        "Das schreckt mich ab.",
        "B1",
        "figurative use",
        (),
    )
    second_item = replace(
        first_item,
        evidence=(EvidenceRange(1, 3, 4, 25, "Eier kalt abschrecken."),),
        meaning="cool rapidly in cold water",
        grammar_pattern=None,
        example_sentence=None,
        cefr=None,
        learning_reason="cooking instruction",
    )
    candidates = learning_candidates(
        [first, second],
        [
            SentenceResult("s1", "success", (first_item,), ()),
            SentenceResult("s2", "success", (second_item,), ()),
        ],
        source="lesson.srt",
        episode="lesson",
        timings={"s1": (0.0, 1.0), "s2": (5.0, 6.0)},
    )
    first_candidate, second_candidate = candidates
    merged = _merge_candidate_evidence(candidates, {id(item): None for item in candidates})
    assert merged.candidate_id == first_candidate.candidate_id == second_candidate.candidate_id
    assert merged.definition == "deter someone"
    assert len(merged.occurrences) == 2

    chosen = resolve_candidate(merged, occurrence_index=1)
    assert (chosen.surface, chosen.definition) == ("Eier kalt abschrecken.", "cool rapidly in cold water")
    assert chosen.source_sentence == second.text
    assert chosen.source_spans == ((1, 3),)
    assert (chosen.grammar_pattern, chosen.example, chosen.cefr) == (None, None, None)
    assert chosen.reason == "cooking instruction"

    edited = resolve_candidate(merged, occurrence_index=1, edit=CandidateEdit(definition="manual gloss"))
    assert edited.definition == "manual gloss"
    assert merged.occurrences[1].learning is not None
    assert merged.occurrences[1].learning.definition == chosen.definition


def test_indexed_occurrence_merge_preserves_first_selection_not_time_order() -> None:
    from anki_miner.services.enrichment.pipeline import _merge_candidate_evidence

    def occurrence_item(sentence_id: str, interval: tuple[float, float]) -> LearningCandidate:
        start, end = interval
        occ = CandidateOccurrence(
            source="lesson.srt",
            sentence_id=sentence_id,
            source_sentence="take care",
            source_spans=((0, 1),),
            cue_start=start,
            cue_end=end,
        )
        return replace(
            candidate(),
            source=occ.source,
            sentence_id=sentence_id,
            source_sentence=occ.source_sentence,
            source_spans=occ.source_spans,
            cue_start=occ.cue_start,
            cue_end=occ.cue_end,
            occurrences=[occ],
        )

    late = occurrence_item("late", (12.0, 15.0))
    early = occurrence_item("early", (1.0, 3.0))
    same_cue = occurrence_item("same", (10.0, 13.0))
    separate_cue = occurrence_item("other", (13.5, 16.0))
    choices = [late, early, same_cue, separate_cue]
    result = _merge_candidate_evidence(
        choices,
        {
            id(late): ((7, 0, 8),),
            id(early): ((1, 0, 8),),
            id(same_cue): ((7, 1, 7),),
            id(separate_cue): ((8, 0, 8),),
        },
    )

    assert [occ.sentence_id for occ in result.occurrences] == ["late", "early", "other"]
    assert result.sentence_id == "late"
    assert result.cue_start == 12.0


def test_indexed_merge_skips_pairwise_overlap_checks_for_disjoint_windows() -> None:
    from unittest.mock import patch

    from anki_miner.services.enrichment.pipeline import _merge_candidate_evidence

    items = [
        replace(
            candidate(),
            occurrences=[
                CandidateOccurrence(
                    sentence_id=str(i),
                    source_sentence="take care",
                    source_spans=((0, 1),),
                    cue_start=float(i * 2),
                    cue_end=float(i * 2 + 1),
                )
            ],
        )
        for i in range(500)
    ]
    with patch("anki_miner.services.enrichment.pipeline._occurrences_overlap_same_evidence") as comparison:
        merged = _merge_candidate_evidence(items, {id(item): None for item in items})
    comparison.assert_not_called()
    assert len(merged.occurrences) == 500


def test_overlapping_evidence_keeps_interpretations_on_one_original_source() -> None:
    from anki_miner.models.curation import resolve_candidate
    from anki_miner.models.learning_candidate import OccurrenceLearning, occurrence_identity
    from anki_miner.services.enrichment.pipeline import _merge_candidate_evidence

    original = CandidateOccurrence(
        source="lesson.srt",
        sentence_id="long",
        source_sentence="Well, take care of it.",
        source_spans=((1, 2),),
        cue_start=8.0,
        cue_end=12.0,
        sentence_translation="original translation",
        audio_ref="original.wav",
        learning=OccurrenceLearning("take care", "collocation", "handle a task"),
    )
    exact = replace(original, learning=OccurrenceLearning("take care", "collocation", "see it through"))
    overlap = replace(
        original,
        sentence_id="short",
        source_sentence="Take care of it.",
        source_spans=((0, 1),),
        cue_start=9.0,
        cue_end=12.0,
        sentence_translation="shorter translation",
        audio_ref="different.wav",
        learning=OccurrenceLearning("Take care", "collocation", "look after something"),
    )
    base = replace(
        candidate(),
        source=original.source,
        sentence_id=original.sentence_id,
        source_sentence=original.source_sentence,
        source_spans=original.source_spans,
        cue_start=original.cue_start,
        cue_end=original.cue_end,
        occurrences=[original],
    )

    assert occurrence_identity(original) != occurrence_identity(overlap)
    candidates = [base, replace(base, occurrences=[exact]), replace(base, occurrences=[overlap])]
    result = _merge_candidate_evidence(candidates, {id(item): ((7, 0, 9),) for item in candidates})
    (occurrence,) = result.occurrences
    assert occurrence_identity(occurrence) == occurrence_identity(original)
    assert [use.definition for use in occurrence.learning_options()] == [
        "handle a task",
        "see it through",
        "look after something",
    ]
    chosen = resolve_candidate(result, occurrence_index=(0, 2))
    assert chosen.definition == "look after something"
    assert chosen.surface == "take care"
    assert chosen.source_sentence == original.source_sentence
    assert chosen.source_spans == original.source_spans
    assert chosen.sentence_translation == original.sentence_translation
    assert chosen.audio_ref == original.audio_ref
