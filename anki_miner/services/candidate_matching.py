"""Conservative matching and occurrence merging for learning candidates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Iterable

from anki_miner.models.learning_candidate import (
    ExtractionMethod,
    LearningCandidate,
    normalize_expression,
)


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
    if len(matches) > 1:
        return DuplicateCheck(
            DuplicateCheckStatus.AMBIGUOUS,
            matches,
            frozenset({"multiple_anki_matches"}),
        )
    if matches:
        return DuplicateCheck(DuplicateCheckStatus.MATCH, matches)
    return DuplicateCheck(DuplicateCheckStatus.NO_MATCH)


def merge_occurrences(
    existing: LearningCandidate,
    incoming: LearningCandidate,
) -> LearningCandidate:
    """Merge evidence idempotently for the same kind-scoped expression."""
    if existing.kind != incoming.kind or normalize_expression(existing.canonical_expression) != normalize_expression(
        incoming.canonical_expression
    ):
        raise ValueError("candidates must have the same kind and normalized expression")
    methods = {existing.extraction_method, incoming.extraction_method}
    method: ExtractionMethod = "both" if len(methods) > 1 else existing.extraction_method
    occurrences = list(dict.fromkeys((*existing.occurrences, *incoming.occurrences)))
    return replace(
        existing,
        extraction_method=method,
        occurrences=occurrences,
        review_flags=existing.review_flags | incoming.review_flags,
    )
