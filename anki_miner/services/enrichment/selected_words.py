"""Plan selected-word examples once, before any provider call.

Pattern work can quote only attested source ranges. A repair is a study
suggestion, never input to pattern work. Rows retain selection order.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from anki_miner.models.word import TokenizedWord
from anki_miner.services.enrichment.candidates import source_example_context
from anki_miner.services.enrichment.schemas import SentenceInput, tokenize_whitespace
from anki_miner.services.enrichment.study_sentence import (
    study_request_forms,
    validated_selected_study_sentence,
    validated_study_sentence,
)
from anki_miner.services.reading.example_sentence import usable_source_sentence_span

if TYPE_CHECKING:
    from anki_miner.models.learning_candidate import CandidateOccurrence

# Whitespace tokens may include punctuation around the selected form.
# Do not strip hyphens or internal punctuation that changes the word.
_CITATION_WRAPPERS = ".,;:!?…()«»‹›„“”\""

SourceEntry = tuple[float, float, str]
SourceBindings = Mapping[SourceEntry, tuple[SourceEntry, int]]
RowState = Literal["source", "repair", "unresolved", "preserved"]


def _word_source(word: TokenizedWord) -> SourceEntry:
    return word.start_time, word.end_time, word.sentence


def _rewritten(word: TokenizedWord) -> bool:
    return (
        word.example_is_generated
        or word.sentence_edit is not None
        or bool(word.line_skip)
    )


def _choice_exists(word: TokenizedWord) -> bool:
    return bool(word.study_sentence) or word.study_sentence_source == "original"


@dataclass(frozen=True)
class PatternExample:
    """An exact complete example and its selected-word links in one source occurrence."""

    source: SourceEntry
    start: int
    end: int
    targets: tuple[str, ...]
    word_indices: tuple[int, ...]
    target_spans: tuple[tuple[int, int], ...]  # Half-open, aligned with word_indices.

    @property
    def text(self) -> str:
        return self.source[2][self.start:self.end]

    @property
    def entry(self) -> SourceEntry:
        return self.source[0], self.source[1], self.text


    def exact_target_rows(self, citation: CandidateOccurrence) -> tuple[int, ...]:
        """Only link citations covering a whole selected occurrence in this example."""
        if citation.source_sentence != self.source[2] or len(citation.source_spans) != 1:
            return ()
        if (citation.cue_start, citation.cue_end) != self.source[:2] and not (
            citation.cue_start is None and citation.cue_end is None and self.source[0] == self.source[1]
        ):
            return ()
        start, end = citation.source_spans[0]
        tokens = tokenize_whitespace(self.source[2])
        if not 0 <= start <= end < len(tokens):
            return ()
        left, right = tokens[start].start, tokens[end].end + 1
        if not self.start <= left < right <= self.end:
            return ()
        text = self.source[2]
        return tuple(
            index
            for index, (span_left, span_right) in zip(self.word_indices, self.target_spans, strict=True)
            if left <= (target_left := self.start + span_left) < (target_right := self.start + span_right) <= right
            and not text[left:target_left].strip(_CITATION_WRAPPERS)
            and not text[target_right:right].strip(_CITATION_WRAPPERS)
        )


@dataclass(frozen=True)
class SelectedExampleRow:
    index: int
    original: SourceEntry
    target: str
    target_start: int
    target_end: int
    state: RowState
    source_example: str | None = None
    repair_id: str | None = None

    def matches(self, word: TokenizedWord) -> bool:
        """Confirm the native source and selected token were not changed after planning."""
        return (
            _word_source(word) == self.original
            and (word.surface, word.surface_start, word.surface_end)
            == (self.target, self.target_start, self.target_end)
            and not _rewritten(word)
        )


@dataclass(frozen=True)
class SelectedWordPlan:
    language: str
    rows: tuple[SelectedExampleRow, ...]
    pattern_examples: tuple[PatternExample, ...]
    repair_inputs: tuple[SentenceInput, ...]

    def apply(
        self,
        words: Sequence[TokenizedWord],
        returned: Mapping[str, str],
        *,
        originals: Collection[int] = (),
    ) -> list[TokenizedWord]:
        """Apply verified suggestions, leaving source, selection, and pattern work intact."""
        repairs = {
            request.sentence_id: study
            for request in self.repair_inputs
            if (study := validated_selected_study_sentence(
                returned.get(request.sentence_id), self.language,
                request.study_sentence_forms, source_text=request.text,
            ))
        }
        result = list(words)
        for row in self.rows:
            if row.index >= len(result):
                continue
            word = result[row.index]
            if not row.matches(word):
                continue
            if row.index in originals:
                result[row.index] = replace(word, study_sentence=None, study_sentence_source="original")
                continue
            if _choice_exists(word):
                continue
            if row.source_example and row.source_example != word.sentence:
                result[row.index] = replace(
                    word, study_sentence=row.source_example, study_sentence_source="source_excerpt",
                )
            elif row.repair_id is not None and (repair := repairs.get(row.repair_id)):
                result[row.index] = replace(word, study_sentence=repair, study_sentence_source="ai")
        return result


def build_selected_word_plan(
    words: Sequence[TokenizedWord],
    entries: Collection[SourceEntry],
    language: str,
    *,
    bindings: SourceBindings | None = None,
    body_starts: Mapping[SourceEntry, int] | None = None,
) -> SelectedWordPlan:
    """Use exact source/time and target offsets; never guess an occurrence by string search.

    When supplied, bindings identify a verified merged cue and the original's
    offset into it. Layout offsets are attested separately by the source
    loader. Only source-attested slices can become pattern examples.
    """
    eligible = set(entries)
    rows: list[SelectedExampleRow] = []
    pattern_groups: dict[tuple[SourceEntry, int, int], list[tuple[int, str, int, int]]] = {}
    repair_inputs: dict[tuple[str, tuple[str, ...]], SentenceInput] = {}
    for index, word in enumerate(words):
        original = _word_source(word)
        left, right = word.surface_start, word.surface_end
        row = SelectedExampleRow(
            index, original, word.surface, left, right, "preserved" if _rewritten(word) else "unresolved",
        )
        rows.append(row)
        if (
            _rewritten(word)
            or original not in eligible
            or not word.surface.strip()
            or not 0 <= left < right <= len(word.sentence)
            or word.sentence[left:right] != word.surface
        ):
            continue
        provider, offset = bindings.get(original, (original, 0)) if bindings is not None else (original, 0)
        text = provider[2]
        if offset < 0 or text[offset:offset + len(word.sentence)] != word.sentence:
            continue
        left += offset
        right += offset
        body_start = body_starts.get(provider, 0) if body_starts is not None else 0
        if not 0 <= body_start < len(text):
            continue
        # A heading occurrence must not borrow a matching token from the body.
        # An independently attested body occurrence can exclude the heading.
        heading_target = right <= body_start
        if not heading_target and left < body_start:
            continue  # No trustworthy title/body boundary for crossing evidence.
        layout_start, layout_end = (0, body_start) if heading_target else (body_start, len(text))
        # Price and ordering text can end in punctuation even when the
        # actual selected field is a fragment. Scope before classifying it.
        context_start, context_end = source_example_context(
            text[layout_start:layout_end], left - layout_start, right - layout_start, language,
        )
        scope_start, scope_end = layout_start + context_start, layout_start + context_end
        scope = text[scope_start:scope_end]
        span = None if heading_target else usable_source_sentence_span(
            scope, left - scope_start, right - scope_start, language,
        )
        if span is not None:
            start, end = span[0] + scope_start, span[1] + scope_start
            excerpt = text[start:end]
            if validated_study_sentence(excerpt, language, (word.surface,)):
                pattern_groups.setdefault((provider, start, end), []).append(
                    (index, word.surface, left - start, right - start),
                )
                # Keep the verified example separate from the original cue.
                # Downstream study projection labels the original clip as source
                # audio, never as audio of this possibly wider example.
                rows[index] = replace(row, state="source", source_example=excerpt)
                continue
        if _choice_exists(word):
            rows[index] = replace(row, state="preserved")
            continue
        # Only send bounded, exact forms from this source. Inlining new study
        # text or guessing from a canonical lemma could change its meaning.
        if language not in {"de", "en"}:
            continue
        scope = scope.strip()
        forms = study_request_forms(scope, (word.surface,), language)
        if not forms:
            continue
        repair_key = scope, forms
        if repair_key not in repair_inputs:
            repair_id = "selected-word-repair:" + hashlib.sha256(repr(repair_key).encode()).hexdigest()
            repair_inputs[repair_key] = SentenceInput(
                repair_id, scope, (), study_sentence_forms=forms, cache_scope="selected-word-repair/v1",
            )
        rows[index] = replace(row, state="repair", repair_id=repair_inputs[repair_key].sentence_id)

    return SelectedWordPlan(
        language, tuple(rows), tuple(
            PatternExample(source, start, end, tuple(dict.fromkeys(form for _, form, _, _ in matches)),
                           tuple(index for index, _, _, _ in matches),
                           tuple((left, right) for _, _, left, right in matches))
            for (source, start, end), matches in pattern_groups.items()
        ), tuple(repair_inputs.values()),
    )
