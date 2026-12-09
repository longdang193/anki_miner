"""Shared curation state, immutable-evidence edits, and decision records.

Pure Python (no Qt imports) so both the Word Curator dialog and headless
tests/coordinators can resolve ``LearningCandidate`` edits, representative
occurrences, and accept/reject decisions uniformly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from anki_miner.models.learning_candidate import (
    CandidateOccurrence,
    CurationStatus,
    LearningCandidate,
    from_tokenized_word,
)
from anki_miner.models.word import TokenizedWord

CurationItem = TokenizedWord | LearningCandidate


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _clean_required_text(value: str | None, fallback: str) -> str:
    if value is None:
        return fallback
    stripped = value.strip()
    return stripped or fallback


@dataclass(frozen=True)
class CandidateEdit:
    """User-staged edits to a ``LearningCandidate``'s learning fields.

    Source evidence (``source_sentence``, ``source_spans``, ``surface``,
    ``source``, ``episode``, ``sentence_id``, ``cue_start``, ``cue_end``, and
    ``occurrences``) is intentionally absent so editing learning fields can
    never alter provenance or evidence spans.
    """

    canonical_expression: str | None = None
    definition: str | None = None
    grammar_pattern: str | None = None
    example: str | None = None
    cefr: str | None = None
    reason: str | None = None
    category: str | None = None

    def is_empty_for(self, candidate: LearningCandidate) -> bool:
        """Return True when every staged field matches ``candidate`` as-is."""
        resolved_expr = _clean_required_text(self.canonical_expression, candidate.canonical_expression)
        if resolved_expr != candidate.canonical_expression:
            return False
        for field_name in ("definition", "grammar_pattern", "example", "cefr", "reason"):
            staged = getattr(self, field_name)
            if staged is not None and _clean_optional_text(staged) != _clean_optional_text(
                getattr(candidate, field_name)
            ):
                return False
        if self.category is not None:
            return _clean_required_text(self.category, candidate.category) == candidate.category
        return True


@dataclass(frozen=True)
class CurationDecisions:
    """Shared curator outcome returned from ``WordCurationDialog``.

    ``accepted`` contains the checked items in display order (preserving native
    ``TokenizedWord`` objects and resolved accepted ``LearningCandidate``s).
    ``rejected`` contains the unchecked items (which are never marked known).
    ``candidates`` contains every ``LearningCandidate`` with its final
    ``curation_state`` (``"accepted"`` or ``"rejected"``), edits, and chosen
    representative occurrence applied.
    """

    accepted: list[CurationItem]
    rejected: list[CurationItem]
    candidates: list[LearningCandidate]
    pending_known_forms: frozenset[str] = frozenset()


def candidate_supports_known(item: CurationItem) -> bool:
    """Return True only when an item may be staged into the word-only known DB.

    Phrase and grammar candidates use whole-expression Anki field matching and
    must never be pushed into the word-only known-words database. AI-extracted
    items are likewise excluded unless they represent native words.
    """
    if isinstance(item, TokenizedWord):
        return True
    return item.kind == "word" and item.extraction_method == "native"


def format_cue_timestamp(seconds: float | None) -> str:
    """Format cue seconds as ``HH:MM:SS`` for the curator's Position column."""
    if seconds is None or seconds < 0:
        return ""
    whole = int(seconds)
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def resolve_candidate_occurrence(
    candidate: LearningCandidate,
    occurrence_index: int | None = None,
) -> CandidateOccurrence | None:
    """Return the selected representative occurrence, or ``None`` if unavailable."""
    if not candidate.occurrences:
        return None
    if occurrence_index is None:
        return candidate.occurrences[0]
    if 0 <= occurrence_index < len(candidate.occurrences):
        return candidate.occurrences[occurrence_index]
    return None


def resolve_candidate(
    candidate: LearningCandidate,
    *,
    edit: CandidateEdit | None = None,
    occurrence_index: int | None = None,
    curation_state: CurationStatus | None = None,
) -> LearningCandidate:
    """Return a copy of ``candidate`` with staged edits/occurrence/state applied.

    Original ``occurrences``, ``candidate_id``, and the selected occurrence's
    ``source_sentence`` / ``source_spans`` / timing provenance remain immutable
    when learning fields (expression, definition, pattern, example, cefr, reason)
    are edited.
    """
    occ = resolve_candidate_occurrence(candidate, occurrence_index) if occurrence_index is not None else None

    source = occ.source if occ is not None else candidate.source
    episode = occ.episode if occ is not None else candidate.episode
    sentence_id = occ.sentence_id if occ is not None else candidate.sentence_id
    source_sentence = occ.source_sentence if occ is not None else candidate.source_sentence
    source_spans = occ.source_spans if occ is not None else candidate.source_spans
    cue_start = occ.cue_start if occ is not None else candidate.cue_start
    cue_end = occ.cue_end if occ is not None else candidate.cue_end
    audio_ref = occ.audio_ref if occ is not None else candidate.audio_ref
    screenshot_ref = occ.screenshot_ref if occ is not None else candidate.screenshot_ref
    video_file = occ.video_file if occ is not None and occ.video_file is not None else candidate.video_file

    canonical_expression = (
        _clean_required_text(edit.canonical_expression, candidate.canonical_expression)
        if edit is not None and edit.canonical_expression is not None
        else candidate.canonical_expression
    )
    category = (
        _clean_required_text(edit.category, candidate.category)
        if edit is not None and edit.category is not None
        else candidate.category
    )
    definition = (
        _clean_optional_text(edit.definition)
        if edit is not None and edit.definition is not None
        else candidate.definition
    )
    grammar_pattern = (
        _clean_optional_text(edit.grammar_pattern)
        if edit is not None and edit.grammar_pattern is not None
        else candidate.grammar_pattern
    )
    example = _clean_optional_text(edit.example) if edit is not None and edit.example is not None else candidate.example
    cefr = _clean_optional_text(edit.cefr) if edit is not None and edit.cefr is not None else candidate.cefr
    reason = _clean_optional_text(edit.reason) if edit is not None and edit.reason is not None else candidate.reason

    return replace(
        candidate,
        canonical_expression=canonical_expression,
        category=category,
        definition=definition,
        grammar_pattern=grammar_pattern,
        example=example,
        cefr=cefr,
        reason=reason,
        source=source,
        episode=episode,
        sentence_id=sentence_id,
        source_sentence=source_sentence,
        source_spans=source_spans,
        cue_start=cue_start,
        cue_end=cue_end,
        audio_ref=audio_ref,
        screenshot_ref=screenshot_ref,
        video_file=video_file,
        review_flags=set(candidate.review_flags),
        occurrences=list(candidate.occurrences),
        curation_state=curation_state if curation_state is not None else candidate.curation_state,
    )


def build_curation_decisions(
    items: Sequence[tuple[int, CurationItem, bool]],
    *,
    candidate_edits: dict[int, CandidateEdit] | None = None,
    chosen_occurrences: dict[int, int] | None = None,
    pending_known_forms: set[str] | frozenset[str] = frozenset(),
    include_native_words_in_candidates: bool = False,
) -> CurationDecisions:
    """Resolve ordered ``(original_index, item, is_accepted)`` tuples into shared decisions.

    Keying edits and occurrence choices by ``original_index`` ensures table
    sorting never misroutes edits onto another row.
    """
    edits = candidate_edits or {}
    occurrences = chosen_occurrences or {}
    accepted: list[CurationItem] = []
    rejected: list[CurationItem] = []
    candidates: list[LearningCandidate] = []

    for index, item, is_accepted in items:
        state: CurationStatus = "accepted" if is_accepted else "rejected"
        if isinstance(item, LearningCandidate):
            resolved = resolve_candidate(
                item,
                edit=edits.get(index),
                occurrence_index=occurrences.get(index),
                curation_state=state,
            )
            candidates.append(resolved)
            if is_accepted:
                accepted.append(resolved)
            else:
                rejected.append(resolved)
        else:
            if is_accepted:
                accepted.append(item)
            else:
                rejected.append(item)
            if include_native_words_in_candidates:
                converted = from_tokenized_word(item)
                converted.curation_state = state
                candidates.append(converted)

    return CurationDecisions(
        accepted=accepted,
        rejected=rejected,
        candidates=candidates,
        pending_known_forms=frozenset(pending_known_forms),
    )
