"""Bind validated AI extraction results to their original subtitle occurrences."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from anki_miner.models.learning_candidate import CandidateOccurrence, LearningCandidate
from anki_miner.services.enrichment.schemas import SentenceInput, SentenceResult

_GRAMMAR_CATEGORIES = {"grammar_pattern", "sentence_structure", "modal_particle_usage"}


def learning_candidates(
    sentences: Sequence[SentenceInput],
    results: Sequence[SentenceResult],
    *,
    source: str,
    episode: str,
    timings: Mapping[str, tuple[float | None, float | None]],
) -> list[LearningCandidate]:
    """Convert validated items, deriving evidence and source metadata locally."""
    sources = {sentence.sentence_id: sentence for sentence in sentences}
    candidates: list[LearningCandidate] = []
    for result in results:
        sentence = sources.get(result.sentence_id)
        if sentence is None:
            continue
        start, end = timings.get(result.sentence_id, (None, None))
        for item in result.items:
            spans = tuple((evidence.start, evidence.end) for evidence in item.evidence)
            occurrence = CandidateOccurrence(
                source=source,
                episode=episode,
                sentence_id=result.sentence_id,
                source_sentence=sentence.text,
                source_spans=spans,
                cue_start=start,
                cue_end=end,
            )
            candidates.append(
                LearningCandidate(
                    kind="grammar" if item.category in _GRAMMAR_CATEGORIES else "phrase",
                    canonical_expression=item.expression,
                    surface=" … ".join(evidence.surface_text for evidence in item.evidence),
                    category=item.category,
                    definition=item.meaning,
                    source_sentence=sentence.text,
                    grammar_pattern=item.grammar_pattern,
                    example=item.example_sentence,
                    cefr=item.cefr,
                    reason=item.learning_reason,
                    source=source,
                    episode=episode,
                    sentence_id=result.sentence_id,
                    source_spans=spans,
                    cue_start=start,
                    cue_end=end,
                    extraction_method="ai",
                    review_flags={flag.code for flag in (*result.flags, *item.flags)},
                    occurrences=[occurrence],
                )
            )
    return candidates
