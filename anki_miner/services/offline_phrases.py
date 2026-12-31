"""Attest dependency-derived proposals using the existing offline dictionary chain."""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Sequence
from pathlib import Path

from anki_miner.models.learning_candidate import (
    CandidateOccurrence,
    LearningCandidate,
    OccurrenceLearning,
    normalize_expression,
)
from anki_miner.models.word import LineLemmas
from anki_miner.services.candidate_matching import deduplicate_occurrences
from anki_miner.services.enrichment.schemas import tokenize_whitespace

OFFLINE_PHRASE_FLAG = "offline_dictionary_phrase"
_MAX_LOOKUP_BATCH = 512
_MAX_OCCURRENCES = 30
_TAG = re.compile(r"<[^>]*>")


def _definition(rows: list[tuple[str, str]]) -> str | None:
    # LearningCandidate meanings are plain text; never carry dictionary markup
    # or scripting into the card. Deduplicate entries without inventing a gloss.
    values = list(dict.fromkeys(" ".join(html.unescape(_TAG.sub(" ", value)).split()) for value, _ in rows))
    return "\n".join(value for value in values[:5] if value) or None


def collect_offline_phrases(
    lines: Sequence[LineLemmas],
    *,
    terms_exist: Callable[[list[str]], set[str]],
    term_rows: Callable[[list[str]], dict[str, list[tuple[str, str]]]],
    source_label: str,
    episode: str,
    video_file: Path | None = None,
    subtitle_file: Path | None = None,
    unit_labels: dict[int, str] | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> list[LearningCandidate]:
    """One bounded batch lookup per unique key chunk, no online definition calls.

    Proposals may include inflected or discontinuous spans. A second exact-term
    probe protects against a dictionary provider that also searches readings.
    For equal source evidence, prefer the fuller attested expression.
    """
    keys = list(dict.fromkeys(expr for line in lines for expr, _ in line.phrase_proposals))
    if not keys:
        return []
    definitions: dict[str, str] = {}
    for offset in range(0, len(keys), _MAX_LOOKUP_BATCH):
        if cancelled():
            return []
        batch = keys[offset : offset + _MAX_LOOKUP_BATCH]
        attested = terms_exist(batch)
        found = [expr for expr in batch if expr in attested]
        if not found:
            continue
        rows = term_rows(found)
        for expr in found:
            if gloss := _definition(rows.get(expr, [])):
                definitions[expr] = gloss
    candidates: dict[str, LearningCandidate] = {}
    for position, line in enumerate(lines):
        if cancelled():
            return []
        valid: list[tuple[str, tuple[tuple[int, int], ...]]] = []
        for expression, spans in line.phrase_proposals:
            if expression not in definitions or len(spans) < 2:
                continue
            if any(not (0 <= start < end <= len(line.line_text)) for start, end in spans):
                continue
            if any(a[1] > b[0] for a, b in zip(spans, spans[1:], strict=False)):
                continue
            valid.append((expression, spans))
        # Prefer the same occurrence's fuller attested form, including an
        # article or an actual prepositional complement; retain other phrases.
        # Ties are stable in generation order, so abbreviation variants don't
        # flood the review.
        selected: list[tuple[str, frozenset[tuple[int, int]]]] = []
        source_tokens = tokenize_whitespace(line.line_text) if valid else ()
        for expression, spans in sorted(valid, key=lambda x: -len(x[1])):
            span_set = frozenset(spans)
            if any(span_set <= prior for _, prior in selected):
                continue
            selected.append((expression, span_set))
            key = normalize_expression(expression)
            # Reading inputs carry a unit index instead of media cue times.
            source = str(subtitle_file) if subtitle_file is not None else source_label
            if video_file is None and unit_labels:
                label = unit_labels.get(int(line.start_time))
                if label:
                    source = f"{source} @ {label}"
            token_indexes = []
            for start, end in spans:
                indexes = [i for i, token in enumerate(source_tokens) if token.start < end and start <= token.end]
                if not indexes:
                    break
                token_indexes.append((indexes[0], indexes[-1]))
            if len(token_indexes) != len(spans):
                continue
            token_spans = tuple(dict.fromkeys(token_indexes))
            # The existing candidate contract is inclusive whitespace-token
            # spans. Retain the exact source characters in the surface as well.
            chunks = [line.line_text[spans[0][0] : spans[0][1]]]
            for (_, previous_end), (start, end) in zip(spans, spans[1:], strict=False):
                gap = line.line_text[previous_end:start]
                chunks.extend((gap if not gap.strip() else " … ", line.line_text[start:end]))
            surface = "".join(chunks)
            occurrence = CandidateOccurrence(
                source=source,
                episode=episode,
                sentence_id=f"offline:{position}:{line.start_time:g}",
                source_sentence=line.line_text,
                source_spans=token_spans,
                cue_start=line.start_time if video_file is not None else None,
                cue_end=line.end_time if video_file is not None else None,
                video_file=video_file,
                learning=OccurrenceLearning(surface, "collocation", definitions[expression]),
            )
            previous = candidates.get(key)
            if previous is not None:
                if len(previous.occurrences) < _MAX_OCCURRENCES:
                    previous.occurrences.append(occurrence)
                continue
            candidates[key] = LearningCandidate(
                kind="phrase",
                canonical_expression=expression,
                surface=surface,
                category="collocation",
                definition=definitions[expression],
                source_sentence=line.line_text,
                source=source,
                episode=episode,
                sentence_id=occurrence.sentence_id,
                source_spans=token_spans,
                cue_start=occurrence.cue_start,
                cue_end=occurrence.cue_end,
                video_file=video_file,
                occurrences=[occurrence],
                review_flags={OFFLINE_PHRASE_FLAG},
            )
    for candidate in candidates.values():
        candidate.occurrences = deduplicate_occurrences(candidate.occurrences)
    return list(candidates.values())
