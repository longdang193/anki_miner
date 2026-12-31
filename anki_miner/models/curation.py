"""Shared curation state, immutable-evidence edits, and decision records.

Pure Python (no Qt imports) so both the Word Curator dialog and headless
tests/coordinators can resolve ``LearningCandidate`` edits, representative
occurrences, and accept/reject decisions uniformly.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, NamedTuple, cast

from anki_miner.models.export import RichExportPolicy
from anki_miner.models.learning_candidate import (
    STUDY_INFERRED_SPELLING_FLAG,
    STUDY_NEEDS_REVIEW_FLAG,
    CandidateKind,
    CandidateOccurrence,
    CurationStatus,
    ExtractionMethod,
    LearningCandidate,
    OccurrenceLearning,
    StudySentenceSource,
    TranslationSource,
    from_tokenized_word,
    normalize_expression,
    occurrence_identity,
    representative_occurrence,
    representative_occurrence_id,
)
from anki_miner.models.word import TokenizedWord

CurationItem = TokenizedWord | LearningCandidate
OccurrenceChoice = int | tuple[int, int]  # source index, or (source index, interpretation index)
StudySentenceChoice = Literal["original", "suggested", "manual"]


def _source_matches(candidate: LearningCandidate, occurrence: CandidateOccurrence) -> bool:
    # representative_occurrence() has a first-row fallback for legacy records;
    # that heuristic must not confer provenance on a flat study value.
    return (
        candidate.source == occurrence.source
        and candidate.episode == occurrence.episode
        and candidate.sentence_id == occurrence.sentence_id
        and bool((candidate.source_sentence or "").strip())
        and candidate.source_sentence == occurrence.source_sentence
        and candidate.source_spans == occurrence.source_spans
        and candidate.cue_start == occurrence.cue_start
        and candidate.cue_end == occurrence.cue_end
    )


def _learning_matches(candidate: LearningCandidate, learning: OccurrenceLearning) -> bool:
    return (
        candidate.surface == learning.surface
        and candidate.category == learning.category
        and candidate.definition == learning.definition
        and candidate.grammar_pattern == learning.grammar_pattern
        and candidate.example == learning.example
        and candidate.cefr == learning.cefr
        and candidate.reason == learning.reason
    )


class StudySuggestionDetails(NamedTuple):
    text: str | None
    source: StudySentenceSource | None
    needs_review: bool
    inferred_spelling: bool


def study_suggestion(
    candidate: LearningCandidate,
    occurrence_index: OccurrenceChoice | None = None,
) -> tuple[str | None, StudySentenceSource | None, bool]:
    """Get the selected suggestion, without changing the existing picker API."""
    proposal = study_suggestion_details(candidate, occurrence_index)
    return proposal.text, proposal.source, proposal.needs_review


def study_suggestion_details(
    candidate: LearningCandidate,
    occurrence_index: OccurrenceChoice | None = None,
) -> StudySuggestionDetails:
    """Get only the suggestion belonging to this occurrence and interpretation."""
    source_index, variant = occurrence_index if isinstance(occurrence_index, tuple) else (occurrence_index, 0)
    occurrence = (
        representative_occurrence(candidate)
        if source_index is None
        else resolve_candidate_occurrence(candidate, source_index)
    )
    options = occurrence.learning_options() if occurrence is not None else ()
    exact_source = occurrence is not None and _source_matches(candidate, occurrence)
    if occurrence is not None and occurrence_index is None and not exact_source:
        # The candidate still displays its projected source when there is no
        # explicit selection. Do not borrow the fallback occurrence's text.
        return StudySuggestionDetails(None, None, False, False)
    matches = (
        [index for index, option in enumerate(options) if _learning_matches(candidate, option)] if exact_source else []
    )
    # A resolved candidate may already represent an explicitly selected
    # alternate interpretation. A new review must not reset it to option 0.
    if occurrence_index is None and len(matches) == 1:
        variant = matches[0]
    active_index = variant if 0 <= variant < len(options) else 0
    learning = options[active_index] if options else None
    if learning is not None and learning.study_example is not None:
        return StudySuggestionDetails(
            learning.study_example,
            learning.study_example_source,
            learning.study_example_needs_review,
            learning.study_example_inferred_spelling,
        )

    # Legacy data can carry only the projected study sentence. Reuse it for
    # the exact source and its uniquely matching interpretation, never when
    # selecting a different use. With no occurrences the projection is all
    # the available evidence, and there is no alternate to cross into.
    same_flat_origin = not candidate.occurrences or (
        exact_source and ((not options and variant == 0) or matches == [active_index])
    )
    source_needs_review = STUDY_NEEDS_REVIEW_FLAG in candidate.review_flags if same_flat_origin else False
    if learning is not None:
        source_needs_review = learning.study_example_needs_review or source_needs_review
    if same_flat_origin and candidate.study_sentence_source in {"ai", "source_excerpt"}:
        return StudySuggestionDetails(
            candidate.study_sentence,
            candidate.study_sentence_source,
            source_needs_review,
            bool(candidate.study_sentence and STUDY_INFERRED_SPELLING_FLAG in candidate.review_flags),
        )
    return StudySuggestionDetails(None, None, source_needs_review, False)


def _resolve_study_sentence(
    candidate: LearningCandidate,
    edit: CandidateEdit | None,
    suggestion: StudySuggestionDetails,
    choice: StudySentenceChoice | None,
) -> tuple[str | None, StudySentenceSource | None, str | None]:
    proposed, proposed_source = suggestion.text, suggestion.source
    manual = candidate.manual_study_sentence
    if manual is None and candidate.study_sentence_source in {None, "manual"}:
        manual = candidate.study_sentence  # Older explicitly curated records.
    edited = edit is not None and edit.study_sentence is not None
    if edited and edit is not None:
        manual = _clean_optional_text(edit.study_sentence)
    if choice == "original":
        return None, "original", manual
    if choice == "suggested":
        return (proposed, proposed_source, manual) if proposed else (None, "original", manual)
    if choice == "manual" or edited:
        return (manual, "manual", manual) if manual else (None, "original", None)
    if candidate.study_sentence_source == "original":
        return None, "original", manual
    if manual and candidate.study_sentence_source not in {"ai", "source_excerpt"}:
        return manual, "manual", manual
    return proposed, proposed_source, manual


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
    study_sentence: str | None = None

    def is_empty_for(self, candidate: LearningCandidate) -> bool:
        """Return True when every staged field matches ``candidate`` as-is."""
        resolved_expr = _clean_required_text(self.canonical_expression, candidate.canonical_expression)
        if resolved_expr != candidate.canonical_expression:
            return False
        for field_name in ("definition", "grammar_pattern", "example", "cefr", "reason", "study_sentence"):
            staged = getattr(self, field_name)
            if staged is not None and _clean_optional_text(staged) != _clean_optional_text(
                getattr(candidate, field_name)
            ):
                return False
        if self.category is not None:
            return _clean_required_text(self.category, candidate.category) == candidate.category
        return True


HandoffAISentenceScope = Literal["with_unknown", "all"]
HANDOFF_AI_SENTENCE_SCOPES: tuple[HandoffAISentenceScope, ...] = ("with_unknown", "all")
HandoffStage = Literal["post_native", "ai_interrupted", "output"]
# Novels use document indexes; media uses opaque exact cue identities.
NativeStudyUnit = int | str


def resolve_handoff_ai_sentence_scope(
    scope: str | None,
    *,
    has_selected_native_words: bool,
) -> HandoffAISentenceScope:
    """Resolve the post-curation handoff AI scope, defaulting to selected words when present."""
    if scope is None:
        return "with_unknown" if has_selected_native_words else "all"
    if scope == "with_unknown":
        return "with_unknown"
    if scope == "all":
        return "all"
    raise ValueError(f"Unsupported handoff AI sentence scope: {scope}")


@dataclass(frozen=True)
class NativeStudyExample:
    """One selected source unit whose validated study text is ready to use."""

    unit: NativeStudyUnit
    original: str
    study: str
    source_media_available: bool = False


@dataclass(frozen=True)
class ReadingEnrichmentActivity:
    """Reading extraction roll-up with an optional, separately counted study retry."""

    extracted_total: int
    extracted_success: int
    retry_eligible: int | None = None
    retry_proposed: int = 0


@dataclass(frozen=True)
class PostCurationHandoffContext:
    """Confirmed curation state handed to the post-curation or post-AI handoff UI."""

    native_selected_count: int
    native_total_count: int
    episode_name: str
    subtitle_file: Path | None
    video_file: Path | None = None
    anki_available: bool | None = None
    ai_eligible_sentences: int = 0
    ai_selected_word_sentences: int | None = None
    stage: HandoffStage = "post_native"
    ai_selected_count: int = 0
    ai_unit_limit: int | None = None
    export_only_required: bool = False
    native_study_examples: tuple[NativeStudyExample, ...] = ()
    unresolved_native_study_units: int = 0
    retryable_native_study_units: int = 0
    prior_output_decision: PostCurationHandoffDecision | None = None
    audio_only: bool = False
    remaining_ai_units: int = 0
    checkpointed_ai_units: int = 0
    # Offline phrase rows are confirmed for output, but are not selected
    # native TokenizedWord examples in the AI planning workflow.
    offline_phrase_selected_count: int = 0

    @property
    def native_word_selected_count(self) -> int:
        return max(0, self.native_selected_count - self.offline_phrase_selected_count)


@dataclass(frozen=True)
class PostCurationHandoffDecision:
    """User choice at the post-native handoff or post-review output step."""

    output_mode: str = "anki_only"
    rich_export_format: str = "markdown"
    rich_export_path: Path | None = None
    run_ai_enrichment: bool = False
    ai_sentence_scope: HandoffAISentenceScope | None = None
    output_selected: bool = True
    rich_export_fields: tuple[str, ...] | None = None
    rich_export_policy: RichExportPolicy = RichExportPolicy()
    native_use_original_units: tuple[NativeStudyUnit, ...] = ()
    retry_native_study_sentences: bool = False
    continue_reading_ai: bool = False
    resume_ai_enrichment: bool = False


HandoffCallback = Callable[[PostCurationHandoffContext], PostCurationHandoffDecision | None]


def curation_callback_owner(callback: object) -> object | None:
    """Keep the GUI owner discoverable through the queue's curation memo."""
    return getattr(callback, "__self__", None) or getattr(callback, "curation_owner", None)


def resolve_curation_handoff(callback: object) -> HandoffCallback | None:
    """Find a genuine interactive handoff without changing headless and fixed-subset calls."""
    if callback is None or getattr(callback, "fixed_subset", None) is not None:
        return None
    owner = curation_callback_owner(callback)
    handoff = getattr(owner, "post_curation_handoff_callback", None)
    if not callable(handoff):
        return None
    guarded = getattr(callback, "curation_handoff", None)
    return cast(HandoffCallback, guarded if callable(guarded) else handoff)


@dataclass(frozen=True)
class CollisionResolution:
    """Explicit user resolution for a cross-kind Anki target collision."""

    mode: Literal["unresolved", "choose", "merge"] = "unresolved"
    chosen_index: int | None = None


@dataclass(frozen=True)
class CollisionGroup:
    """Group of accepted/curated items sharing the same normalized Anki target."""

    target_key: str
    indices: tuple[int, ...]
    kinds: tuple[CandidateKind, ...]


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
    collision_resolutions: Mapping[str, CollisionResolution] = field(default_factory=dict)
    anki_accepted: list[CurationItem] | None = None
    anki_conflict_targets: frozenset[str] = frozenset()

    @property
    def items_for_anki(self) -> list[CurationItem]:
        """Items eligible for Anki note creation after collision resolution."""
        return self.accepted if self.anki_accepted is None else self.anki_accepted


def anki_target_key(item: CurationItem, *, edit: CandidateEdit | None = None) -> str:
    """Return the normalized Anki target expression used for collision grouping."""
    if isinstance(item, TokenizedWord):
        return normalize_expression(item.mined_form)
    raw = (
        _clean_required_text(edit.canonical_expression, item.canonical_expression)
        if edit is not None and edit.canonical_expression is not None
        else item.canonical_expression
    )
    return normalize_expression(raw)


def item_kind(item: CurationItem) -> CandidateKind:
    """Return the learning candidate kind for any ``CurationItem``."""
    return "word" if isinstance(item, TokenizedWord) else item.kind


def find_anki_target_collisions(
    items: Sequence[tuple[int, CurationItem]] | Sequence[CurationItem],
    *,
    candidate_edits: Mapping[int, CandidateEdit] | None = None,
) -> list[CollisionGroup]:
    """Find cross-kind normalized Anki target collisions among *items*."""
    edits = candidate_edits or {}
    grouped: dict[str, list[tuple[int, CandidateKind]]] = {}
    for pos, raw in enumerate(items):
        if isinstance(raw, tuple):
            idx, item = raw
        else:
            idx, item = pos, raw
        key = anki_target_key(item, edit=edits.get(idx))
        if not key:
            continue
        grouped.setdefault(key, []).append((idx, item_kind(item)))

    collisions: list[CollisionGroup] = []
    for target_key, entries in grouped.items():
        if len(entries) < 2:
            continue
        distinct_kinds = tuple(dict.fromkeys(kind for _idx, kind in entries))
        if len(distinct_kinds) < 2:
            continue
        collisions.append(
            CollisionGroup(
                target_key=target_key,
                indices=tuple(idx for idx, _kind in entries),
                kinds=distinct_kinds,
            )
        )
    return collisions


def merge_colliding_candidates_for_anki(
    items: Sequence[CurationItem],
    *,
    primary_index: int = 0,
) -> LearningCandidate:
    """Merge colliding candidates into one Anki note target while retaining occurrences."""
    if not items:
        raise ValueError("items must not be empty")
    converted = [from_tokenized_word(item) if isinstance(item, TokenizedWord) else item for item in items]
    safe_primary = primary_index if 0 <= primary_index < len(converted) else 0
    primary = converted[safe_primary]

    definitions: list[str] = []
    patterns: list[str] = []
    examples: list[str] = []
    reasons: list[str] = []
    cefr: str | None = primary.cefr
    sentence_translation: str | None = primary.sentence_translation
    sentence_translation_source: TranslationSource | None = primary.sentence_translation_source
    primary_rep_id = representative_occurrence_id(primary)
    occurrences_by_id: dict[str, CandidateOccurrence] = {}
    methods: set[ExtractionMethod] = set()
    flags: set[str] = set()

    ordered = [primary, *(cand for idx, cand in enumerate(converted) if idx != safe_primary)]
    for cand in ordered:
        methods.add(cand.extraction_method)
        flags.update(cand.review_flags)
        if cand.definition and cand.definition not in definitions:
            definitions.append(cand.definition)
        if cand.grammar_pattern and cand.grammar_pattern not in patterns:
            patterns.append(cand.grammar_pattern)
        if cand.example and cand.example not in examples:
            examples.append(cand.example)
        if cand.reason and cand.reason not in reasons:
            reasons.append(cand.reason)
        if cefr is None and cand.cefr:
            cefr = cand.cefr
        same_occurrence = False
        if primary_rep_id is not None:
            same_occurrence = representative_occurrence_id(cand) == primary_rep_id or any(
                occurrence_identity(occ) == primary_rep_id for occ in cand.occurrences
            )
        elif (
            cand.source_sentence == primary.source_sentence
            and cand.cue_start == primary.cue_start
            and cand.cue_end == primary.cue_end
        ):
            same_occurrence = True
        if same_occurrence and cand.sentence_translation:
            matching_occ = next(
                (occ for occ in cand.occurrences if primary_rep_id and occurrence_identity(occ) == primary_rep_id),
                None,
            )
            cand_trans = matching_occ.sentence_translation if matching_occ is not None else cand.sentence_translation
            cand_src = (
                matching_occ.sentence_translation_source
                if matching_occ is not None
                else cand.sentence_translation_source
            )
            if cand_trans and (
                sentence_translation is None or (cand_src == "subtitle" and sentence_translation_source != "subtitle")
            ):
                sentence_translation = cand_trans
                sentence_translation_source = cand_src
        for occ in cand.occurrences:
            occ_id = occurrence_identity(occ)
            prev = occurrences_by_id.get(occ_id)
            if prev is None or (
                occ.sentence_translation
                and (
                    prev.sentence_translation is None
                    or (
                        occ.sentence_translation_source == "subtitle" and prev.sentence_translation_source != "subtitle"
                    )
                )
            ):
                occurrences_by_id[occ_id] = occ

    occurrences = list(occurrences_by_id.values())
    method: ExtractionMethod = "both" if len(methods) > 1 or "both" in methods else primary.extraction_method
    return replace(
        primary,
        definition="\n".join(definitions) if definitions else None,
        grammar_pattern="; ".join(patterns) if patterns else None,
        example="\n".join(examples) if examples else None,
        reason="; ".join(reasons) if reasons else None,
        cefr=cefr,
        sentence_translation=sentence_translation,
        sentence_translation_source=sentence_translation_source,
        extraction_method=method,
        study_translations={
            text: translation for item in reversed(ordered) for text, translation in item.study_translations.items()
        },
        review_flags=flags,
        occurrences=occurrences,
        curation_state="accepted",
    )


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
    occurrence_index: OccurrenceChoice | None = None,
    curation_state: CurationStatus | None = None,
    study_choice: StudySentenceChoice | None = None,
) -> LearningCandidate:
    """Return a copy of ``candidate`` with staged edits/occurrence/state applied.

    Original ``occurrences``, ``candidate_id``, and the selected occurrence's
    ``source_sentence`` / ``source_spans`` / timing provenance remain immutable
    when learning fields (expression, definition, pattern, example, cefr, reason)
    are edited.
    """
    source_index, interpretation_index = (
        occurrence_index if isinstance(occurrence_index, tuple) else (occurrence_index, 0)
    )
    occ = resolve_candidate_occurrence(candidate, source_index) if source_index is not None else None

    source = occ.source if occ is not None else candidate.source
    episode = occ.episode if occ is not None else candidate.episode
    sentence_id = occ.sentence_id if occ is not None else candidate.sentence_id
    source_sentence = occ.source_sentence if occ is not None else candidate.source_sentence
    source_spans = occ.source_spans if occ is not None else candidate.source_spans
    cue_start = occ.cue_start if occ is not None else candidate.cue_start
    cue_end = occ.cue_end if occ is not None else candidate.cue_end
    audio_ref = occ.audio_ref if occ is not None else candidate.audio_ref
    screenshot_ref = occ.screenshot_ref if occ is not None else candidate.screenshot_ref
    sentence_translation = occ.sentence_translation if occ is not None else candidate.sentence_translation
    sentence_translation_source = (
        occ.sentence_translation_source if occ is not None else candidate.sentence_translation_source
    )
    video_file = occ.video_file if occ is not None and occ.video_file is not None else candidate.video_file

    options = occ.learning_options() if occ is not None else ()
    learning = (
        options[interpretation_index]
        if 0 <= interpretation_index < len(options)
        else options[0] if options else candidate
    )
    canonical_expression = (
        _clean_required_text(edit.canonical_expression, candidate.canonical_expression)
        if edit is not None and edit.canonical_expression is not None
        else candidate.canonical_expression
    )
    category = (
        _clean_required_text(edit.category, learning.category)
        if edit is not None and edit.category is not None
        else learning.category
    )
    definition = (
        _clean_optional_text(edit.definition)
        if edit is not None and edit.definition is not None
        else learning.definition
    )
    grammar_pattern = (
        _clean_optional_text(edit.grammar_pattern)
        if edit is not None and edit.grammar_pattern is not None
        else learning.grammar_pattern
    )
    example = _clean_optional_text(edit.example) if edit is not None and edit.example is not None else learning.example
    cefr = _clean_optional_text(edit.cefr) if edit is not None and edit.cefr is not None else learning.cefr
    reason = _clean_optional_text(edit.reason) if edit is not None and edit.reason is not None else learning.reason
    suggestion = study_suggestion_details(candidate, occurrence_index)
    study_sentence, study_source, manual_study_sentence = _resolve_study_sentence(
        candidate,
        edit,
        suggestion,
        study_choice,
    )
    flags = set(candidate.review_flags)
    flags.difference_update((STUDY_NEEDS_REVIEW_FLAG, STUDY_INFERRED_SPELLING_FLAG))
    if study_source != "manual":
        if suggestion.needs_review:
            flags.add(STUDY_NEEDS_REVIEW_FLAG)
        if suggestion.inferred_spelling:
            flags.add(STUDY_INFERRED_SPELLING_FLAG)
    if example or study_sentence:
        flags.discard("missing_example_sentence")

    return replace(
        candidate,
        canonical_expression=canonical_expression,
        surface=learning.surface,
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
        sentence_translation=sentence_translation,
        sentence_translation_source=sentence_translation_source,
        video_file=video_file,
        study_sentence=study_sentence,
        study_sentence_source=study_source,
        manual_study_sentence=manual_study_sentence,
        review_flags=flags,
        occurrences=list(candidate.occurrences),
        curation_state=curation_state if curation_state is not None else candidate.curation_state,
    )


def build_curation_decisions(
    items: Sequence[tuple[int, CurationItem, bool]],
    *,
    candidate_edits: Mapping[int, CandidateEdit] | None = None,
    chosen_occurrences: Mapping[int, OccurrenceChoice] | None = None,
    study_choices: Mapping[int, StudySentenceChoice] | None = None,
    pending_known_forms: set[str] | frozenset[str] = frozenset(),
    include_native_words_in_candidates: bool = False,
    collision_resolutions: Mapping[str, CollisionResolution] | None = None,
) -> CurationDecisions:
    """Resolve ordered ``(original_index, item, is_accepted)`` tuples into shared decisions.

    Keying edits and occurrence choices by ``original_index`` ensures table
    sorting never misroutes edits onto another row.
    """
    edits = candidate_edits or {}
    occurrences = chosen_occurrences or {}
    selected_study_choices = study_choices or {}
    resolutions = dict(collision_resolutions or {})
    accepted: list[CurationItem] = []
    rejected: list[CurationItem] = []
    candidates: list[LearningCandidate] = []
    accepted_indexed: list[tuple[int, CurationItem]] = []

    for index, item, is_accepted in items:
        state: CurationStatus = "accepted" if is_accepted else "rejected"
        if isinstance(item, LearningCandidate):
            resolved = resolve_candidate(
                item,
                edit=edits.get(index),
                occurrence_index=occurrences.get(index),
                curation_state=state,
                study_choice=selected_study_choices.get(index),
            )
            candidates.append(resolved)
            if is_accepted:
                accepted.append(resolved)
                accepted_indexed.append((index, resolved))
            else:
                rejected.append(resolved)
        else:
            if is_accepted:
                accepted.append(item)
                accepted_indexed.append((index, item))
            else:
                rejected.append(item)
            if include_native_words_in_candidates:
                converted = from_tokenized_word(item)
                converted.curation_state = state
                candidates.append(converted)

    collisions = find_anki_target_collisions(accepted_indexed)
    anki_accepted: list[CurationItem] | None = None
    conflict_targets: set[str] = set()
    if collisions:
        by_index = dict(accepted_indexed)
        group_by_index: dict[int, CollisionGroup] = {}
        for group in collisions:
            for member_idx in group.indices:
                group_by_index[member_idx] = group

        emitted_groups: set[str] = set()
        anki_accepted = []
        for index, resolved_item in accepted_indexed:
            matched_group = group_by_index.get(index)
            if matched_group is None:
                anki_accepted.append(resolved_item)
                continue
            if matched_group.target_key in emitted_groups:
                continue
            emitted_groups.add(matched_group.target_key)
            resolution = resolutions.get(matched_group.target_key, CollisionResolution("unresolved"))
            if resolution.mode == "choose" and resolution.chosen_index in matched_group.indices:
                anki_accepted.append(by_index[resolution.chosen_index])
            elif resolution.mode == "merge":
                group_items = [by_index[member_idx] for member_idx in matched_group.indices]
                primary_pos = (
                    matched_group.indices.index(resolution.chosen_index)
                    if resolution.chosen_index in matched_group.indices
                    else 0
                )
                anki_accepted.append(merge_colliding_candidates_for_anki(group_items, primary_index=primary_pos))
            else:
                conflict_targets.add(matched_group.target_key)

    return CurationDecisions(
        accepted=accepted,
        rejected=rejected,
        candidates=candidates,
        pending_known_forms=frozenset(pending_known_forms),
        collision_resolutions=resolutions,
        anki_accepted=anki_accepted,
        anki_conflict_targets=frozenset(conflict_targets),
    )
