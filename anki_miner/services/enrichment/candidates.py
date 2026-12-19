"""Bind validated AI extraction results to their original subtitle occurrences."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from anki_miner.models.learning_candidate import (
    CandidateOccurrence,
    LearningCandidate,
    OccurrenceLearning,
    StudyExampleSource,
)
from anki_miner.services.enrichment.schemas import EnrichmentItem, SentenceInput, SentenceResult
from anki_miner.services.enrichment.study_sentence import validated_study_sentence
from anki_miner.services.reading.example_sentence import is_usable_single_sentence, usable_source_sentence_span

_GRAMMAR_CATEGORIES = {"grammar_pattern", "sentence_structure", "modal_particle_usage"}
_NEEDS_REVIEW = "study_example_needs_review"


def _study_example(
    item: EnrichmentItem, text: str, language: str,
) -> tuple[str | None, StudyExampleSource | None, bool]:
    """Accept only a bounded example anchored on the attested use; never replace source evidence."""
    first, last = item.evidence[0], item.evidence[-1]
    span = usable_source_sentence_span(text, first.char_start, last.char_end + 1, language)
    source_context = text[span[0]:span[1]] if span is not None else text
    # The shared validator checks whole target forms. Discontinuous, placeholder
    # or grammar examples cannot borrow an unrelated substring as their proof.
    forms = [first.surface_text] if len(item.evidence) == 1 else []
    if not any(marker in item.expression for marker in ("...", "…", "+", "[", "]", "/", "<", ">")):
        forms.append(item.expression)
    # A separable frame that matches neither literal evidence nor a
    # placeholder-free canonical form stays with the original for review.
    for form in dict.fromkeys(forms):
        clean = validated_study_sentence(item.example_sentence, language, (form,), source_text=source_context)
        if clean and is_usable_single_sentence(clean, language):
            return clean, "ai", span is None

    if span is None:
        return None, None, True
    start, end = span
    if text[start:end].strip() != text.strip():
        return text[start:end], "source_excerpt", False
    return None, None, False


def learning_candidates(
    sentences: Sequence[SentenceInput],
    results: Sequence[SentenceResult],
    *,
    source: str,
    episode: str,
    timings: Mapping[str, tuple[float | None, float | None]],
    source_language: str | None = None,
    prefer_ai_study_examples: bool = False,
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
            example, example_source, needs_review = (
                _study_example(item, sentence.text, source_language)
                if prefer_ai_study_examples and source_language and item.evidence
                else (None, None, False)
            )
            flags = {flag.code for flag in (*result.flags, *item.flags)}
            if needs_review:
                flags.add(_NEEDS_REVIEW)
            learning = OccurrenceLearning(
                surface=" \u2026 ".join(evidence.surface_text for evidence in item.evidence),
                category=item.category,
                definition=item.meaning,
                grammar_pattern=item.grammar_pattern,
                example=item.example_sentence,
                cefr=item.cefr,
                reason=item.learning_reason,
                study_example=example,
                study_example_source=example_source,
                study_example_needs_review=needs_review,
            )
            occurrence = CandidateOccurrence(
                source=source,
                episode=episode,
                sentence_id=result.sentence_id,
                source_sentence=sentence.text,
                source_spans=spans,
                cue_start=start,
                cue_end=end,
                learning=learning,
            )
            candidates.append(
                LearningCandidate(
                    kind="grammar" if item.category in _GRAMMAR_CATEGORIES else "phrase",
                    canonical_expression=item.expression,
                    surface=learning.surface,
                    category=learning.category,
                    definition=learning.definition,
                    source_sentence=sentence.text,
                    grammar_pattern=learning.grammar_pattern,
                    example=learning.example,
                    cefr=learning.cefr,
                    reason=learning.reason,
                    source=source,
                    episode=episode,
                    sentence_id=result.sentence_id,
                    source_spans=spans,
                    cue_start=start,
                    cue_end=end,
                    extraction_method="ai",
                    review_flags=flags,
                    occurrences=[occurrence],
                    study_sentence=example,
                    study_sentence_source=example_source,
                )
            )
    return candidates
