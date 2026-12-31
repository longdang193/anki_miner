"""Bind validated AI extraction results to their original subtitle occurrences."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from anki_miner.models.learning_candidate import (
    STUDY_INFERRED_SPELLING_FLAG,
    STUDY_NEEDS_REVIEW_FLAG,
    CandidateOccurrence,
    LearningCandidate,
    OccurrenceLearning,
    StudyExampleSource,
)
from anki_miner.services.enrichment.schemas import (
    GERMAN_LABELED_PRICE_FIELD,
    EnrichmentItem,
    SentenceInput,
    SentenceResult,
)
from anki_miner.services.enrichment.study_sentence import (
    project_phrase_study_target,
    study_request_forms,
    validated_phrase_study_sentence,
    validated_study_sentence,
)
from anki_miner.services.reading.example_sentence import (
    german_feature_field_span,
    is_detached_heading_target,
    is_usable_single_sentence,
    usable_source_sentence_span,
)

_GRAMMAR_CATEGORIES = {"grammar_pattern", "sentence_structure", "modal_particle_usage"}

# A flattened listing can put the refund offer and a labeled price directly
# after an independent choice clause. Neither field qualifies that clause.
# Require both fields and a complete-looking "ob X oder Y, ..." structure;
# a bare "ob" or a condition in ordinary prose is not a boundary.
_LISTING_REFUND_FIELD = re.compile(
    r"(?<!\S)(?:Rückerstattung|Erstattung) des Kaufpreises,\s+(?:wenn|falls|sofern)\s+Sie\b"
)
_LISTING_CHOICE_START = re.compile(r"(?<!\S)[Oo]b\s+[^,;.!?]{1,80}\s+oder\s+[^,;.!?]{1,80},\s+")
_LISTING_CONNECTED_PREFIX = re.compile(r"[,;:.!?]\s*$")
_LISTING_DEPENDENT_START = re.compile(r"^(?:und|oder|aber|wenn|falls|weil|dass|ob)\b", re.IGNORECASE)


def _german_listing_field(
    text: str,
    target_start: int,
    target_end: int,
    price_start: int,
) -> tuple[int, int] | None:
    if len(text) > 4000:
        return None
    refunds = tuple(_LISTING_REFUND_FIELD.finditer(text, 0, price_start))
    if len(refunds) != 1:
        return None
    refund = refunds[0]
    refund_tail = text[refund.end() : price_start].strip()
    if not 1 <= len(refund_tail.split()) <= 16 or re.search(r"[;.!?]", refund_tail.rstrip(".!?")):
        return None
    refund_end = len(text[:price_start].rstrip())
    right = len(text[: refund.start()].rstrip())
    choices = tuple(_LISTING_CHOICE_START.finditer(text, 0, right))
    if len(choices) != 1:
        return None
    choice = choices[0]
    clause = text[choice.end() : right]
    if (
        _LISTING_CONNECTED_PREFIX.search(text[: choice.start()]) is not None
        or not 3 <= len(clause.split()) <= 24
        or re.search(r"[;.!?]", clause.rstrip(".!?"))
        or _LISTING_DEPENDENT_START.match(clause)
    ):
        return None
    if refund.start() <= target_start < target_end <= refund_end:
        # Keep the entire condition attached to the refund, but the
        # adjacent labeled price and product claims are separate fields.
        return refund.start(), refund_end
    return (choice.start(), right) if choice.start() <= target_start < target_end <= right else None


def source_example_context(text: str, start: int, end: int, language: str) -> tuple[int, int]:
    """Bound a citation's context only at an explicitly attested listing boundary."""
    if language == "de":
        if field := german_feature_field_span(text, start, end):
            return field
        label = next((match for match in GERMAN_LABELED_PRICE_FIELD.finditer(text) if match.start() >= end), None)
        if label is not None:
            if choice := _german_listing_field(text, start, end, label.start()):
                return choice
            return 0, len(text[: label.start()].rstrip())
    return 0, len(text)


def _study_example(
    item: EnrichmentItem,
    text: str,
    language: str,
    study_body_start: int = 0,
) -> tuple[str | None, StudyExampleSource | None, bool, bool]:
    """Accept only a bounded example anchored on the attested use; never replace source evidence."""
    first, last = item.evidence[0], item.evidence[-1]
    # A short flattened listing can otherwise look complete only because
    # a detached price or ordering field ends in punctuation. Scope before
    # testing completeness, using the same boundary as the repair request.
    left, right = source_example_context(text, first.char_start, last.char_end + 1, language)
    left = max(left, study_body_start)
    scoped_text = text[left:right]
    span = usable_source_sentence_span(scoped_text, first.char_start - left, last.char_end + 1 - left, language)
    context_left, context_right = (left + span[0], left + span[1]) if span is not None else (left, right)
    source_context = text[context_left:context_right]
    projected = (
        project_phrase_study_target(
            source_context,
            first.char_start - context_left,
            last.char_end + 1 - context_left,
            item.expression,
            language,
        )
        if len(item.evidence) == 1
        else None
    )
    if projected is not None and projected[0] != source_context:
        corrected, corrected_forms = projected
        # A complete one-token correction can be selected locally. Its
        # spelling is inferred from the validated canonical rather than
        # attested in the source, so retain the review warning.
        clean = validated_phrase_study_sentence(
            item.example_sentence,
            language,
            corrected_forms,
            source_text=source_context,
        ) or validated_phrase_study_sentence(corrected, language, corrected_forms, source_text=source_context)
        return (clean, "ai", True, True) if clean else (None, None, True, False)
    # The shared validator checks whole target forms. Discontinuous, placeholder
    # or grammar examples cannot borrow an unrelated substring as their proof.
    forms = [first.surface_text] if len(item.evidence) == 1 else []
    if not any(marker in item.expression for marker in ("...", "…", "+", "[", "]", "/", "<", ">")):
        forms.append(item.expression)
    # A separable frame that matches neither literal evidence nor a
    # placeholder-free canonical form stays with the original for review.
    for form in dict.fromkeys(forms):
        if span is None:
            clean = validated_phrase_study_sentence(
                item.example_sentence, language, (form,), source_text=source_context
            )
        else:
            clean = validated_study_sentence(item.example_sentence, language, (form,), source_text=source_context)
            if clean and not is_usable_single_sentence(clean, language):
                clean = None
        if clean:
            return clean, "ai", span is None, False

    if projected is not None:
        study_context, study_forms = projected
        if clean := validated_phrase_study_sentence(
            item.example_sentence,
            language,
            study_forms,
            source_text=study_context,
        ):
            return clean, "ai", span is None, False
    if span is None:
        return None, None, True, False
    start, end = span
    excerpt = scoped_text[start:end]
    if excerpt.strip() != text.strip():
        return excerpt, "source_excerpt", False, False
    return None, None, False, False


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
            heading_only = bool(
                prefer_ai_study_examples
                and source_language
                and item.evidence
                and (
                    item.evidence[0].char_start < sentence.study_body_start
                    or is_detached_heading_target(
                        sentence.text,
                        item.evidence[0].char_start,
                        item.evidence[-1].char_end + 1,
                        source_language,
                    )
                )
            )
            example, example_source, needs_review, inferred_spelling = None, None, heading_only, False
            if not heading_only and prefer_ai_study_examples and source_language and item.evidence:
                example, example_source, needs_review, inferred_spelling = _study_example(
                    item,
                    sentence.text,
                    source_language,
                    sentence.study_body_start,
                )
            flags = {flag.code for flag in (*result.flags, *item.flags)}
            if needs_review:
                flags.add(STUDY_NEEDS_REVIEW_FLAG)
            if inferred_spelling:
                flags.add(STUDY_INFERRED_SPELLING_FLAG)
            learning = OccurrenceLearning(
                surface=" \u2026 ".join(evidence.surface_text for evidence in item.evidence),
                category=item.category,
                definition=item.meaning,
                grammar_pattern=item.grammar_pattern,
                # The supplemental field can also become a card example.
                example=None if heading_only else item.example_sentence,
                cefr=item.cefr,
                reason=item.learning_reason,
                study_example=example,
                study_example_source=example_source,
                study_example_needs_review=needs_review,
                study_example_inferred_spelling=inferred_spelling,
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


def repair_missing_phrase_examples(
    candidates: Sequence[LearningCandidate],
    sentences: Sequence[SentenceInput],
    language: str,
    request: Callable[[Sequence[SentenceInput]], Mapping[str, str]],
) -> None:
    """Attach a proposed study example without altering its validated phrase or source evidence."""
    if language not in {"de", "en"}:  # These are the languages with rewrite/polarity checks.
        return
    by_id = {sentence.sentence_id: sentence for sentence in sentences}
    pending: dict[str, tuple[LearningCandidate, SentenceInput, bool]] = {}
    for index, candidate in enumerate(candidates):
        # A provider may classify the same attested phrase as a grammar
        # construction. Its exact contiguous citation (checked below), not
        # that label, determines whether a source-grounded example is possible.
        eligible = candidate.kind == "phrase" or (
            candidate.kind == "grammar" and candidate.category in {"grammar_pattern", "sentence_structure"}
        )
        if (
            not eligible
            or not candidate.definition
            or candidate.study_sentence
            or STUDY_NEEDS_REVIEW_FLAG not in candidate.review_flags
            or len(candidate.source_spans) != 1
            or candidate.sentence_id is None
            or len(candidate.occurrences) != 1
            or candidate.occurrences[0].learning is None
        ):
            continue
        sentence = by_id.get(candidate.sentence_id)
        start, end = candidate.source_spans[0]
        if (
            sentence is None
            or not 0 <= start <= end < len(sentence.tokens)
            or sentence.text != candidate.source_sentence
        ):
            continue
        left, right = sentence.tokens[start].start, sentence.tokens[end].end + 1
        if sentence.text[left:right] != candidate.surface:
            continue
        if left < sentence.study_body_start or is_detached_heading_target(sentence.text, left, right, language):
            continue
        # The study-only record identifies a literal form, not its occurrence
        # index. Don't ask the provider to choose between repeated uses.
        if sentence.text.casefold().count(candidate.surface.casefold()) != 1:
            continue
        context_start, context_end = source_example_context(sentence.text, left, right, language)
        context_start = max(context_start, sentence.study_body_start)
        text = sentence.text[context_start:context_end]
        projected = project_phrase_study_target(
            text,
            left - context_start,
            right - context_start,
            candidate.canonical_expression,
            language,
        )
        inferred_spelling = projected is not None and projected[0] != text
        if projected is None:
            forms = study_request_forms(text, (candidate.surface,), language)
        else:
            text, forms = projected
        if forms:
            sid = f"phrase-study:{index}"
            pending[sid] = (
                candidate,
                SentenceInput(sid, text, (), study_sentence_forms=forms, cache_scope=sentence.cache_scope),
                inferred_spelling,
            )
    if not pending:
        return
    proposals = request([sentence for _, sentence, _ in pending.values()])
    for sid, (candidate, sentence, inferred_spelling) in pending.items():
        suggestion = validated_phrase_study_sentence(
            proposals.get(sid),
            language,
            sentence.study_sentence_forms,
            source_text=sentence.text,
        )
        if not suggestion:
            continue
        occurrence = candidate.occurrences[0]
        learning = occurrence.learning
        assert learning is not None
        candidate.occurrences = [
            replace(
                occurrence,
                learning=replace(
                    learning,
                    study_example=suggestion,
                    study_example_source="ai",
                    study_example_needs_review=inferred_spelling,
                    study_example_inferred_spelling=inferred_spelling,
                ),
            )
        ]
        candidate.study_sentence = suggestion
        candidate.study_sentence_source = "ai"
        if inferred_spelling:
            candidate.review_flags.update((STUDY_NEEDS_REVIEW_FLAG, STUDY_INFERRED_SPELLING_FLAG))
        else:
            candidate.review_flags.difference_update((STUDY_NEEDS_REVIEW_FLAG, STUDY_INFERRED_SPELLING_FLAG))
