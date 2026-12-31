"""Conservative matching and occurrence merging for learning candidates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Iterable, Sequence

from anki_miner.models.curation import study_suggestion_details
from anki_miner.models.learning_candidate import (
    STUDY_INFERRED_SPELLING_FLAG,
    STUDY_NEEDS_REVIEW_FLAG,
    CandidateOccurrence,
    ExtractionMethod,
    LearningCandidate,
    OccurrenceLearning,
    TranslationSource,
    normalize_expression,
    occurrence_identity,
    representative_occurrence,
)
from anki_miner.services.anki_note_builder import _strip_for_dedup


class DuplicateCheckStatus(StrEnum):
    MATCH = "match"
    NO_MATCH = "no_match"
    INCOMPLETE = "incomplete"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class DuplicateCheck:
    status: DuplicateCheckStatus
    matches: tuple[str, ...] = ()
    review_flags: frozenset[str] = frozenset()


def match_existing_expression(candidate: LearningCandidate, anki_expressions: Iterable[str] | None) -> DuplicateCheck:
    """Match only complete normalized expressions; None means Anki was unreadable."""
    if anki_expressions is None:
        return DuplicateCheck(DuplicateCheckStatus.INCOMPLETE, review_flags=frozenset({"anki_unavailable"}))
    expression = normalize_expression(candidate.canonical_expression)
    if not expression:
        return DuplicateCheck(DuplicateCheckStatus.AMBIGUOUS, review_flags=frozenset({"empty_expression"}))
    matches = tuple(raw for raw in anki_expressions if normalize_expression(raw) == expression)
    return _match_result(matches)


def _match_result(matches: tuple[str, ...]) -> DuplicateCheck:
    if len(matches) > 1:
        return DuplicateCheck(
            DuplicateCheckStatus.AMBIGUOUS,
            matches,
            frozenset({"multiple_anki_matches"}),
        )
    if matches:
        return DuplicateCheck(DuplicateCheckStatus.MATCH, matches)
    return DuplicateCheck(DuplicateCheckStatus.NO_MATCH)


class CandidateExpressionIndex:
    """One read's matches, retaining only requested expressions and note order.

    This is deliberately not a cross-run cache: the collection can change between
    reads. Multiple equal note fields still count as distinct (ambiguous) matches.
    """

    def __init__(self) -> None:
        self._matches: dict[str, list[str]] = {}

    def request(self, candidate: LearningCandidate) -> None:
        if expression := normalize_expression(candidate.canonical_expression):
            self._matches.setdefault(expression, [])

    def add(self, raw: str) -> None:
        if (matches := self._matches.get(normalize_expression(raw))) is not None:
            matches.append(raw)

    def add_note_field(self, raw: str) -> None:
        """Strip Anki markup, retaining the exact candidate normalization (not casefold)."""
        self.add(_strip_for_dedup(raw))

    def match(self, candidate: LearningCandidate) -> DuplicateCheck:
        expression = normalize_expression(candidate.canonical_expression)
        if not expression:
            return DuplicateCheck(DuplicateCheckStatus.AMBIGUOUS, review_flags=frozenset({"empty_expression"}))
        return _match_result(tuple(self._matches[expression]))


def _merge_occurrence_pair(
    existing: CandidateOccurrence,
    incoming: CandidateOccurrence,
) -> CandidateOccurrence:
    """Combine two records of the same occurrence while preserving subtitle precedence."""
    existing_trans = existing.sentence_translation
    incoming_trans = incoming.sentence_translation
    existing_src = existing.sentence_translation_source
    incoming_src = incoming.sentence_translation_source

    if incoming_trans and incoming_src == "subtitle" and existing_src != "subtitle":
        translation: str | None = incoming_trans
        source: TranslationSource | None = "subtitle"
    elif existing_trans:
        translation = existing_trans
        source = (
            existing_src if existing_src is not None else (incoming_src if incoming_trans == existing_trans else None)
        )
    elif incoming_trans:
        translation = incoming_trans
        source = incoming_src
    else:
        translation = None
        source = None

    interpretations: dict[tuple[str, str, str], OccurrenceLearning] = {}
    for item in (*existing.learning_options(), *incoming.learning_options()):
        gloss = " ".join((item.definition or "").split()).lower()
        pattern = " ".join((item.grammar_pattern or "").split()).lower()
        key = (item.category, gloss, pattern)
        retained = interpretations.setdefault(key, item)
        # Fill a missing suggestion only from this exact source/interpretation.
        # A later discovery cannot change an explicit curator choice.
        if retained.study_example is None and item.study_example is not None:
            interpretations[key] = replace(
                retained,
                study_example=item.study_example,
                study_example_source=item.study_example_source,
                study_example_needs_review=item.study_example_needs_review,
                study_example_inferred_spelling=item.study_example_inferred_spelling,
            )
    options = tuple(interpretations.values())
    return replace(
        existing,
        learning=options[0] if options else None,
        learning_alternatives=options[1:],
        audio_ref=existing.audio_ref or incoming.audio_ref,
        screenshot_ref=existing.screenshot_ref or incoming.screenshot_ref,
        sentence_translation=translation,
        sentence_translation_source=source,
        video_file=existing.video_file if existing.video_file is not None else incoming.video_file,
    )


def deduplicate_occurrences(occurrences: Iterable[CandidateOccurrence]) -> list[CandidateOccurrence]:
    """Deduplicate occurrences by stable identity, preserving order and richest metadata."""
    by_id: dict[str, CandidateOccurrence] = {}
    for occ in occurrences:
        occ_id = occurrence_identity(occ)
        prev = by_id.get(occ_id)
        by_id[occ_id] = occ if prev is None else _merge_occurrence_pair(prev, occ)
    return list(by_id.values())


def merge_occurrences(
    existing: LearningCandidate,
    incoming: LearningCandidate,
) -> LearningCandidate:
    """Merge evidence idempotently for the same kind-scoped expression."""
    return merge_occurrence_group((existing, incoming))


def merge_occurrence_group(
    candidates: Sequence[LearningCandidate],
    *,
    occurrences: Iterable[CandidateOccurrence] | None = None,
) -> LearningCandidate:
    """Merge a nonempty kind-scoped group once, preserving its first card's order and defaults."""
    first = candidates[0]
    expression = normalize_expression(first.canonical_expression)
    if any(
        item.kind != first.kind or normalize_expression(item.canonical_expression) != expression
        for item in candidates[1:]
    ):
        raise ValueError("candidates must have the same kind and normalized expression")
    methods = {item.extraction_method for item in candidates}
    method: ExtractionMethod = "both" if len(methods) > 1 else first.extraction_method
    if occurrences is None:
        occurrences = (occ for item in candidates for occ in item.occurrences)
    merged = replace(
        first,
        extraction_method=method,
        study_translations={
            text: translation for item in reversed(candidates) for text, translation in item.study_translations.items()
        },
        occurrences=deduplicate_occurrences(occurrences),
        # Spelling uncertainty concerns the selected source/interpretation,
        # not every card row formed by merging matching expressions.
        review_flags={
            flag
            for item in candidates
            for flag in item.review_flags
            if flag not in {STUDY_INFERRED_SPELLING_FLAG, STUDY_NEEDS_REVIEW_FLAG} or item is first
        },
    )
    rep_occ = representative_occurrence(merged)
    if rep_occ is not None:
        suggestion = study_suggestion_details(merged)
        merged.review_flags.difference_update((STUDY_INFERRED_SPELLING_FLAG, STUDY_NEEDS_REVIEW_FLAG))
        if first.study_sentence_source != "manual":
            if suggestion.needs_review:
                merged.review_flags.add(STUDY_NEEDS_REVIEW_FLAG)
            if suggestion.inferred_spelling:
                merged.review_flags.add(STUDY_INFERRED_SPELLING_FLAG)
        if (
            first.manual_study_sentence is None
            and first.study_sentence_source not in {"manual", "original"}
            and (first.study_sentence is None or first.study_sentence_source in {"ai", "source_excerpt"})
        ):
            merged = replace(merged, study_sentence=suggestion.text, study_sentence_source=suggestion.source)
        return replace(
            merged,
            sentence_translation=rep_occ.sentence_translation,
            sentence_translation_source=rep_occ.sentence_translation_source,
        )
    return merged
