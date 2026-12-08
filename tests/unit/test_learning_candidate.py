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
