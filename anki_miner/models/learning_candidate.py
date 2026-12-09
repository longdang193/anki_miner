"""A reusable learning target together with the evidence it came from."""

from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from anki_miner.models.word import TokenizedWord

CandidateKind = Literal["word", "phrase", "grammar"]
ExtractionMethod = Literal["native", "ai", "both"]
CurationStatus = Literal["pending", "accepted", "rejected"]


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
    video_file: Path | None = field(default=None, repr=False, compare=False)


@dataclass
class LearningCandidate:
    kind: CandidateKind
    canonical_expression: str
    surface: str
    category: str
    definition: str | None = None
    source_sentence: str | None = None
    sentence_translation: str | None = None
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

    def __post_init__(self) -> None:
        if not self.candidate_id:
            self.candidate_id = candidate_identity(self.kind, self.canonical_expression)


def from_tokenized_word(word: TokenizedWord) -> LearningCandidate:
    """Convert a TokenizedWord without changing its callers."""
    source = str(word.video_file) if word.video_file is not None else None
    episode = Path(source).stem if source else None
    occurrence = CandidateOccurrence(
        source=source,
        episode=episode,
        source_sentence=word.sentence,
        cue_start=word.start_time,
        cue_end=word.end_time,
    )
    return LearningCandidate(
        kind="word",
        canonical_expression=word.mined_form,
        surface=word.surface,
        category="word",
        definition=word.definition_html or None,
        source_sentence=word.sentence,
        sentence_translation=word.sentence_translation or None,
        pos=word.pos,
        frequency_rank=word.frequency_rank,
        source=source,
        episode=episode,
        cue_start=word.start_time,
        cue_end=word.end_time,
        extraction_method="native",
        occurrences=[occurrence],
    )
