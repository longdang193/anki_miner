"""A reusable learning target together with the evidence it came from."""

from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from anki_miner.models.word import TokenizedWord

CandidateKind = Literal["word", "phrase", "grammar"]
ExtractionMethod = Literal["native", "ai", "both"]
CurationStatus = Literal["pending", "accepted", "rejected"]
TranslationSource = Literal["subtitle", "ai"]
AudioSourceStamp = tuple[Path, int, int, int]


def normalize_expression(expression: str) -> str:
    """Normalize Unicode, case, whitespace, and punctuation without folding ß to ss."""
    value = " ".join(unicodedata.normalize("NFC", expression).split())
    start, end = 0, len(value)
    while start < end and unicodedata.category(value[start]).startswith("P"):
        start += 1
    while end > start and unicodedata.category(value[end - 1]).startswith("P"):
        end -= 1
    return value[start:end].lower()


def candidate_identity(kind: CandidateKind, expression: str) -> str:
    """Return a stable, kind-scoped identifier for an expression."""
    key = f"{kind}\0{normalize_expression(expression)}".encode()
    return hashlib.sha256(key).hexdigest()


def occurrence_identity(occurrence: CandidateOccurrence) -> str:
    """Return a deterministic identifier for one candidate source occurrence."""
    payload = "\0".join(
        (
            occurrence.source or "",
            occurrence.episode or "",
            occurrence.sentence_id or "",
            occurrence.source_sentence or "",
            ",".join(f"{start}:{end}" for start, end in occurrence.source_spans),
            "" if occurrence.cue_start is None else repr(occurrence.cue_start),
            "" if occurrence.cue_end is None else repr(occurrence.cue_end),
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def representative_occurrence_id(candidate: LearningCandidate) -> str | None:
    """Return the identifier of *candidate*'s chosen representative occurrence."""
    if candidate.occurrences:
        for occurrence in candidate.occurrences:
            if (
                occurrence.source == candidate.source
                and occurrence.episode == candidate.episode
                and occurrence.sentence_id == candidate.sentence_id
                and occurrence.source_sentence == candidate.source_sentence
                and occurrence.source_spans == candidate.source_spans
                and occurrence.cue_start == candidate.cue_start
                and occurrence.cue_end == candidate.cue_end
            ):
                return occurrence_identity(occurrence)
        return occurrence_identity(candidate.occurrences[0])
    if any(
        value is not None and value != "" and value != ()
        for value in (
            candidate.source,
            candidate.episode,
            candidate.sentence_id,
            candidate.source_sentence,
            candidate.source_spans,
            candidate.cue_start,
            candidate.cue_end,
        )
    ):
        return occurrence_identity(
            CandidateOccurrence(
                source=candidate.source,
                episode=candidate.episode,
                sentence_id=candidate.sentence_id,
                source_sentence=candidate.source_sentence,
                source_spans=candidate.source_spans,
                cue_start=candidate.cue_start,
                cue_end=candidate.cue_end,
                audio_ref=candidate.audio_ref,
                screenshot_ref=candidate.screenshot_ref,
            )
        )
    return None


def representative_occurrence(candidate: LearningCandidate) -> CandidateOccurrence | None:
    """Return *candidate*'s chosen representative occurrence, or ``None`` if absent."""
    if not candidate.occurrences:
        return None
    rep_id = representative_occurrence_id(candidate)
    if rep_id is not None:
        for occurrence in candidate.occurrences:
            if occurrence_identity(occurrence) == rep_id:
                return occurrence
    return candidate.occurrences[0]


StudyExampleSource = Literal["ai", "source_excerpt"]
StudySentenceSource = Literal["ai", "source_excerpt", "manual", "original"]
STUDY_INFERRED_SPELLING_FLAG = "study_example_inferred_spelling"
STUDY_NEEDS_REVIEW_FLAG = "study_example_needs_review"


@dataclass(frozen=True)
class OccurrenceLearning:
    """Learning fields explained for this particular use."""

    surface: str
    category: str
    definition: str | None = None
    grammar_pattern: str | None = None
    example: str | None = None
    cefr: str | None = None
    reason: str | None = None
    study_example: str | None = None
    study_example_source: StudyExampleSource | None = None
    study_example_needs_review: bool = False
    study_example_inferred_spelling: bool = False


@dataclass(frozen=True)
class CandidateOccurrence:
    source: str | None = None
    episode: str | None = None
    sentence_id: str | None = None
    source_sentence: str | None = None
    source_spans: tuple[tuple[int, int], ...] = ()
    cue_start: float | None = None
    cue_end: float | None = None
    audio_ref: str | None = None
    screenshot_ref: str | None = None
    sentence_translation: str | None = None
    sentence_translation_source: TranslationSource | None = None
    video_file: Path | None = field(default=None, repr=False, compare=False)
    sentence_audio_window: tuple[float, float] | None = None
    sentence_audio_sources: tuple[AudioSourceStamp, ...] = field(default=(), repr=False, compare=False)
    sentence_audio_original: tuple[str, tuple[tuple[int, int], ...]] | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    learning: OccurrenceLearning | None = field(default=None, compare=False)
    learning_alternatives: tuple[OccurrenceLearning, ...] = field(default=(), compare=False)

    def learning_options(self) -> tuple[OccurrenceLearning, ...]:
        """Interpretations of this one source occurrence, in first-seen order."""
        if self.learning is None:
            return self.learning_alternatives
        return (self.learning, *self.learning_alternatives)


@dataclass
class LearningCandidate:
    kind: CandidateKind
    canonical_expression: str
    surface: str
    category: str
    definition: str | None = None
    source_sentence: str | None = None
    sentence_translation: str | None = None
    sentence_translation_source: TranslationSource | None = None
    pos: str | None = None
    frequency_rank: int | None = None
    grammar_pattern: str | None = None
    example: str | None = None
    cefr: str | None = None
    reason: str | None = None
    source: str | None = None
    episode: str | None = None
    sentence_id: str | None = None
    source_spans: tuple[tuple[int, int], ...] = ()
    cue_start: float | None = None
    cue_end: float | None = None
    audio_ref: str | None = None
    screenshot_ref: str | None = None
    extraction_method: ExtractionMethod = "native"
    review_flags: set[str] = field(default_factory=set)
    curation_state: CurationStatus = "pending"
    occurrences: list[CandidateOccurrence] = field(default_factory=list)
    candidate_id: str = ""
    video_file: Path | None = field(default=None, repr=False, compare=False)
    # The card sentence choice, separate from the provider's raw Example and source.
    study_sentence: str | None = None
    study_sentence_source: StudySentenceSource | None = None
    manual_study_sentence: str | None = None
    # The translated text itself is the key, never the source occurrence ID.
    study_translations: dict[str, str] = field(default_factory=dict)

    @property
    def study_translation(self) -> str | None:
        if self.study_sentence_source in {"ai", "source_excerpt"} and self.study_sentence:
            return self.study_translations.get(self.study_sentence)
        return None

    def __post_init__(self) -> None:
        if not self.candidate_id:
            self.candidate_id = candidate_identity(self.kind, self.canonical_expression)
        if (
            len(self.occurrences) == 1
            and self.occurrences[0].sentence_translation is None
            and self.sentence_translation is not None
            and (self.source_sentence is None or self.occurrences[0].source_sentence == self.source_sentence)
        ):
            self.occurrences[0] = replace(
                self.occurrences[0],
                sentence_translation=self.sentence_translation,
                sentence_translation_source=self.sentence_translation_source,
            )
        elif self.occurrences:
            rep_occ = representative_occurrence(self)
            if rep_occ is not None:
                if self.sentence_translation is None and rep_occ.sentence_translation is not None:
                    self.sentence_translation = rep_occ.sentence_translation
                    self.sentence_translation_source = rep_occ.sentence_translation_source
                elif (
                    self.sentence_translation_source is None
                    and self.sentence_translation is not None
                    and self.sentence_translation == rep_occ.sentence_translation
                ):
                    self.sentence_translation_source = rep_occ.sentence_translation_source


def from_tokenized_word(word: TokenizedWord) -> LearningCandidate:
    """Convert a TokenizedWord without changing its callers."""
    source = str(word.video_file) if word.video_file is not None else None
    episode = Path(source).stem if source else None
    translation = word.sentence_translation or None
    translation_source: TranslationSource | None = word.sentence_translation_source if translation else None
    flags = {"ai_generated_example"} if word.example_is_generated else set()
    study_source: StudySentenceSource | None = word.study_sentence_source
    if study_source is None and word.study_sentence:
        study_source = "ai"  # Legacy native records with only a study sentence.
    if word.study_sentence and study_source == "ai":
        flags.add("ai_study_sentence")
        if word.study_sentence_needs_review:
            flags.add(STUDY_NEEDS_REVIEW_FLAG)
    occurrence = CandidateOccurrence(
        source=source,
        episode=episode,
        source_sentence=word.sentence,
        cue_start=word.start_time,
        cue_end=word.end_time,
        sentence_audio_window=None if word.example_is_generated else (word.clip_override or word.sentence_audio_window),
        video_file=word.video_file,
        sentence_translation=translation,
        sentence_translation_source=translation_source,
    )
    return LearningCandidate(
        kind="word",
        canonical_expression=word.mined_form,
        surface=word.surface,
        category="word",
        definition=word.definition_html or None,
        source_sentence=word.sentence,
        sentence_translation=translation,
        sentence_translation_source=translation_source,
        pos=word.pos,
        frequency_rank=word.frequency_rank,
        source=source,
        episode=episode,
        cue_start=word.start_time,
        cue_end=word.end_time,
        extraction_method="native",
        review_flags=flags,
        study_sentence=word.study_sentence,
        study_sentence_source=study_source,
        study_translations=(
            {word.study_sentence: rendered}
            if word.study_sentence and (rendered := word.study_translation_for(word.study_sentence))
            else {}
        ),
        occurrences=[occurrence],
    )
