"""Configure and run one episode's independent subtitle-enrichment branch."""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import re
import uuid
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from functools import lru_cache, partial
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from anki_miner.languages.registry import get_profile
from anki_miner.models.learning_candidate import (
    CandidateOccurrence,
    LearningCandidate,
    TranslationSource,
    occurrence_identity,
)
from anki_miner.services.ai.client import AIError, ConnectionData, Provider
from anki_miner.services.ai.integration import OSKeyringCredentialBackend
from anki_miner.services.candidate_matching import merge_occurrence_group
from anki_miner.services.cue_merge import auto_line_expansion, merge_budget_seconds
from anki_miner.services.enrichment.cache import EnrichmentCache, EnrichmentCacheError
from anki_miner.services.enrichment.candidates import learning_candidates, repair_missing_phrase_examples
from anki_miner.services.enrichment.schemas import SentenceDiagnostic, make_sentence, tokenize_whitespace
from anki_miner.services.enrichment.service import (
    EnrichmentProgress,
    EnrichmentRunOptions,
    SentenceEnrichment,
    _summarize_run_state,
    enrich_sentences,
    repair_phrase_study_sentences,
    translate_study_examples,
)
from anki_miner.services.reading.sentence_splitter import split_sentences
from anki_miner.services.secondary_subtitles import SecondaryCues
from anki_miner.services.word_filter import CUE_JOINER, merge_cue_window

if TYPE_CHECKING:
    from anki_miner.config.config import AnkiMinerConfig
    from anki_miner.services.enrichment.selected_words import PatternExample, SelectedWordPlan

logger = logging.getLogger(__name__)
SubtitleEntry = tuple[float, float, str]
SourceSubtitleEntry = tuple[float, float, str, str]
StudyCueBindings = Mapping[SubtitleEntry, tuple[SubtitleEntry, int]]
_CueCharRange = tuple[int, int, int]  # (cue_index, char_start, char_end_exclusive)
_CueEvidenceSpan = tuple[int, int, int]  # (cue_index, cue_char_start, cue_char_end_inclusive)
_UNRESTRICTED_CEFR_TARGET = "any level"
_DIALOGUE_CONTEXT_MAX_GAP_SECONDS = 5.0
_DIALOGUE_CONTEXT_MAX_CHARS = 240


def _adjacent_dialogue_context(
    units: Sequence[tuple[SubtitleEntry | SourceSubtitleEntry, tuple[_CueCharRange, ...] | None]],
    index: int,
) -> tuple[str, str]:
    """Take up to one turn on each side from already selected, cleaned units."""
    start, end = units[index][0][:2]
    previous = following = ""
    if index > 0:
        _, previous_end, text = units[index - 1][0][:3]
        if 0 <= start - previous_end <= _DIALOGUE_CONTEXT_MAX_GAP_SECONDS:
            previous = " ".join(text.split())[-_DIALOGUE_CONTEXT_MAX_CHARS:]
    if index + 1 < len(units):
        next_start, _, text = units[index + 1][0][:3]
        if 0 <= next_start - end <= _DIALOGUE_CONTEXT_MAX_GAP_SECONDS:
            following = " ".join(text.split())[:_DIALOGUE_CONTEXT_MAX_CHARS]
    return previous, following


def _resolve_target_cefr(configured_target: str | None) -> str:
    """Map an empty configured CEFR selection to an explicit unrestricted target."""
    return (configured_target or "").strip() or _UNRESTRICTED_CEFR_TARGET


_CHECKPOINT_INTERRUPTION_CODES = frozenset(
    {
        "ai_not_configured",
        "ai_credential_unavailable",
        "ai_enrichment_failed",
        "connection_error",
        "provider_error",
    }
)
_REPAIR_INTERRUPTION_COUNTS = ("provider_failed", "transient_failed", "cancelled_after_dispatch")


@dataclass
class EpisodeEnrichment:
    candidates: list[LearningCandidate] = field(default_factory=list)
    warning_codes: list[str] = field(default_factory=list)
    sentence_counts: dict[str, int] = field(default_factory=dict)
    sentences: tuple[SentenceEnrichment, ...] = ()
    state: Literal["queued", "in_progress", "completed", "partial", "failed", "cancelled"] = "completed"
    error_detail: str = ""
    run_id: str = ""
    diagnostics: tuple[SentenceDiagnostic, ...] = ()
    sentence_translations: dict[str, tuple[float | None, float | None, str, str]] = field(default_factory=dict)
    study_sentences: dict[tuple[float, float, str], str] = field(default_factory=dict)
    phrase_repair_counts: dict[str, int] = field(default_factory=dict)
    study_retryable_entries: set[tuple[float, float, str]] = field(default_factory=set)
    selected_word_plan: SelectedWordPlan | None = None
    selected_word_repairs: dict[str, str] = field(default_factory=dict)
    selected_word_drafts: dict[str, str] = field(default_factory=dict)
    selected_study_translations: dict[str, str] = field(default_factory=dict)
    selected_pattern_examples: dict[str, PatternExample] = field(default_factory=dict)
    media_source_translations: dict[SubtitleEntry, tuple[str, TranslationSource]] = field(default_factory=dict)

    @property
    def study_repair_interrupted(self) -> bool:
        return "study_repair_unavailable" in self.warning_codes or any(
            self.phrase_repair_counts.get(reason, 0) for reason in _REPAIR_INTERRUPTION_COUNTS
        )

    @property
    def should_offer_checkpoint_resume(self) -> bool:
        """Reserve the interrupt dialog for pauses and interrupted provider work."""
        if self.state == "cancelled":
            return True
        if self.state not in {"partial", "failed"}:
            return False
        return (
            self.study_repair_interrupted
            or not _CHECKPOINT_INTERRUPTION_CODES.isdisjoint(self.warning_codes)
            or any(row.error_code in _CHECKPOINT_INTERRUPTION_CODES for row in self.sentences)
        )


def _sentence_rules(source_language: str):
    try:
        return get_profile(source_language).sentence_rules
    except ValueError:
        return get_profile("ja").sentence_rules


def _media_translation_parts(text: str, language: str) -> tuple[str, ...]:
    if len(text) > 1500 or not text.strip():
        return ()
    parts = tuple(split_sentences(text, rules=_sentence_rules(language)))
    # Only use segments if the splitter preserved the entire cue, including
    # any stray leading/trailing subtitle fragment.
    return parts if parts and " ".join(" ".join(parts).split()) == " ".join(text.split()) else (text,)


_DETERMINER = re.compile(r"\b(k?ein)(?:e|en|em|er|es)?\s+([^\W\d_]+)\b")


def _media_finding_review_flags(
    candidate: LearningCandidate,
    example: PatternExample,
    language: str,
) -> set[str]:
    flags: set[str] = set()
    expression = candidate.canonical_expression.casefold()
    # Grammar frames can be valid but less useful for learning the selected
    # word when it has been abstracted away into an ellipsis. Keep for review.
    if candidate.kind == "grammar" and ("..." in expression or "…" in expression):
        expression_words = set(re.findall(r"[^\W\d_]+", expression))
        citation_ranges = _media_citation_ranges(candidate, example.text)
        cited_targets = {
            example.text[left:right].casefold()
            for left, right in example.target_spans
            if any(start <= left and right <= end for start, end in citation_ranges)
        }
        if cited_targets and cited_targets.isdisjoint(expression_words):
            flags.add("target_only_in_example")
    if language == "de":
        source_determiners = {
            (match[1], match[2]): match[0].split()[0]
            for match in _DETERMINER.finditer((candidate.surface or "").casefold())
        }
        if any(
            key in source_determiners and source_determiners[key] != match[0].split()[0]
            for match in _DETERMINER.finditer(expression)
            for key in [(match[1], match[2])]
        ):
            flags.add("source_determiner_differs")
    return flags


def _media_citation_ranges(candidate: LearningCandidate, text: str) -> tuple[tuple[int, int], ...]:
    tokens = tokenize_whitespace(text)
    return tuple(
        (tokens[start].start, tokens[end].end + 1)
        for start, end in candidate.source_spans
        if 0 <= start <= end < len(tokens)
    )


def _maximal_windows(windows: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Remove strictly contained windows without comparing every cue pair.

    Sorting by left edge then descending right edge lets the furthest end
    identify containment. Return the original order, including overlapping
    but non-contained windows, because AI sentence IDs depend on it.
    """
    maximal: set[tuple[int, int]] = set()
    furthest_end: int | None = None
    for lo, hi in sorted(set(windows), key=lambda window: (window[0], -window[1])):
        if furthest_end is None or hi > furthest_end:
            maximal.add((lo, hi))
            furthest_end = hi
    return [window for window in windows if window in maximal]


def _build_dialogue_units(
    entries: Sequence[SubtitleEntry | SourceSubtitleEntry],
    *,
    merge_incomplete_cues: bool,
    source_language: str,
    audio_padding: float = 0.0,
) -> list[tuple[SubtitleEntry | SourceSubtitleEntry, tuple[_CueCharRange, ...] | None]]:
    """Build deterministic dialogue units, merging incomplete cues when enabled."""
    if not entries:
        return []
    if not merge_incomplete_cues:
        return [(entry, None) for entry in entries]

    raw_entries: list[SubtitleEntry] = [(entry[0], entry[1], entry[2]) for entry in entries]
    has_source = any(len(entry) == 4 for entry in entries)
    source_entries: list[SubtitleEntry] = [
        (entry[0], entry[1], entry[3] if len(entry) == 4 else entry[2]) for entry in entries
    ]
    rules = _sentence_rules(source_language)
    budget = merge_budget_seconds(audio_padding)

    windows: list[tuple[int, int]] = []
    seen_windows: set[tuple[int, int]] = set()
    for index in range(len(raw_entries)):
        prev_count, next_count = auto_line_expansion(raw_entries, index, rules, max_seconds=budget)
        window = (max(0, index - prev_count), min(len(raw_entries) - 1, index + next_count))
        if window not in seen_windows:
            seen_windows.add(window)
            windows.append(window)

    maximal_windows = _maximal_windows(windows)

    units: list[tuple[SubtitleEntry | SourceSubtitleEntry, tuple[_CueCharRange, ...] | None]] = []
    for lo, hi in maximal_windows:
        cleaned_window = merge_cue_window(raw_entries, lo, 0, hi - lo)
        offset = 0
        cue_ranges: list[_CueCharRange] = []
        for cue_idx in range(lo, hi + 1):
            cue_text = raw_entries[cue_idx][2]
            cue_ranges.append((cue_idx, offset, offset + len(cue_text)))
            offset += len(cue_text) + len(CUE_JOINER)
        merged_entry: SubtitleEntry | SourceSubtitleEntry
        if has_source:
            source_window = merge_cue_window(source_entries, lo, 0, hi - lo)
            merged_entry = (cleaned_window.start, cleaned_window.end, cleaned_window.text, source_window.text)
        else:
            merged_entry = (cleaned_window.start, cleaned_window.end, cleaned_window.text)
        units.append((merged_entry, tuple(cue_ranges)))
    return units


def _exact_study_cue_bindings(
    entries: Sequence[SubtitleEntry | SourceSubtitleEntry],
    units: Sequence[tuple[SubtitleEntry | SourceSubtitleEntry, tuple[_CueCharRange, ...] | None]],
) -> StudyCueBindings:
    """Map unique original cues to the exact unit and clean-text offset sent to AI."""
    bindings: dict[SubtitleEntry, tuple[SubtitleEntry, int]] = {}
    ambiguous: set[SubtitleEntry] = set()
    for entry, ranges in units:
        unit = (entry[0], entry[1], entry[2])
        for index, start, end in ranges or ():
            cue = entries[index][:3]
            if unit[2][start:end] != cue[2]:
                continue
            if cue in bindings:
                ambiguous.add(cue)
            else:
                bindings[cue] = (unit, start)
    return {cue: binding for cue, binding in bindings.items() if cue not in ambiguous}


def selected_media_cue_bindings(
    entries: Sequence[SubtitleEntry | SourceSubtitleEntry],
    *,
    source_language: str,
    audio_padding: float,
) -> StudyCueBindings:
    """Bind exact original cues to verified merged continuations for selected-word planning."""
    units = _build_dialogue_units(
        entries,
        merge_incomplete_cues=True,
        source_language=source_language,
        audio_padding=audio_padding,
    )
    return _exact_study_cue_bindings(entries, units)


def merge_dialogue_entries(
    entries: Sequence[SubtitleEntry | SourceSubtitleEntry],
    *,
    source_language: str,
    audio_padding: float = 0.0,
) -> list[SubtitleEntry | SourceSubtitleEntry]:
    """Merge incomplete adjacent subtitle cues into complete dialogue units."""
    return [
        unit_entry
        for unit_entry, _ranges in _build_dialogue_units(
            entries,
            merge_incomplete_cues=True,
            source_language=source_language,
            audio_padding=audio_padding,
        )
    ]


def _cue_evidence_spans(
    analysis_text: str,
    analysis_char_spans: Sequence[tuple[int, int]],
    cue_ranges: Sequence[_CueCharRange] | None,
) -> tuple[_CueEvidenceSpan, ...] | None:
    if cue_ranges is None:
        return None
    evidence: list[_CueEvidenceSpan] = []
    for span_start, span_end in analysis_char_spans:
        for cue_idx, cue_start, cue_end_excl in cue_ranges:
            if span_start >= cue_end_excl or span_end < cue_start:
                continue
            overlap_start = max(span_start, cue_start)
            overlap_end_incl = min(span_end, cue_end_excl - 1)
            if any(not analysis_text[pos].isspace() for pos in range(overlap_start, overlap_end_incl + 1)):
                evidence.append((cue_idx, overlap_start - cue_start, overlap_end_incl - cue_start))
    return tuple(evidence)


def _token_overlap_matches(
    occ1: CandidateOccurrence,
    occ2: CandidateOccurrence,
) -> bool:
    if occ1 == occ2:
        return True
    if occ1.sentence_id == occ2.sentence_id:
        return any(s1 <= e2 and s2 <= e1 for s1, e1 in occ1.source_spans for s2, e2 in occ2.source_spans)
    tokens1 = [token.text for token in tokenize_whitespace(occ1.source_sentence or "")]
    tokens2 = [token.text for token in tokenize_whitespace(occ2.source_sentence or "")]
    if not tokens1 or not tokens2:
        return False

    def _spans_overlap_in_suffix_prefix(
        left_tokens: list[str],
        left_spans: tuple[tuple[int, int], ...],
        right_tokens: list[str],
        right_spans: tuple[tuple[int, int], ...],
    ) -> bool:
        max_k = min(len(left_tokens), len(right_tokens))
        overlap_k = 0
        for k in range(max_k, 0, -1):
            if left_tokens[-k:] == right_tokens[:k]:
                overlap_k = k
                break
        if overlap_k == 0:
            return False
        left_offset = len(left_tokens) - overlap_k
        projected_left = [
            (max(0, start - left_offset), min(overlap_k - 1, end - left_offset))
            for start, end in left_spans
            if end >= left_offset and start < len(left_tokens)
        ]
        projected_right = [(max(0, start), min(overlap_k - 1, end)) for start, end in right_spans if start < overlap_k]
        return any(s1 <= e2 and s2 <= e1 for s1, e1 in projected_left for s2, e2 in projected_right)

    return _spans_overlap_in_suffix_prefix(tokens1, occ1.source_spans, tokens2, occ2.source_spans) or (
        _spans_overlap_in_suffix_prefix(tokens2, occ2.source_spans, tokens1, occ1.source_spans)
    )


def _occurrences_overlap_same_evidence(
    existing_occ: CandidateOccurrence,
    incoming_occ: CandidateOccurrence,
    existing_cue_evidence: tuple[_CueEvidenceSpan, ...] | None,
    incoming_cue_evidence: tuple[_CueEvidenceSpan, ...] | None,
) -> bool:
    if (
        existing_occ.cue_start is None
        or existing_occ.cue_end is None
        or incoming_occ.cue_start is None
        or incoming_occ.cue_end is None
    ):
        return existing_occ == incoming_occ
    if existing_occ.cue_start > incoming_occ.cue_end or incoming_occ.cue_start > existing_occ.cue_end:
        return False
    if existing_cue_evidence is not None and incoming_cue_evidence is not None:
        return any(
            cue1 == cue2 and s1 <= e2 and s2 <= e1
            for cue1, s1, e1 in existing_cue_evidence
            for cue2, s2, e2 in incoming_cue_evidence
        )
    return _token_overlap_matches(existing_occ, incoming_occ)


def _merge_candidate_evidence(
    candidates: list[LearningCandidate],
    cue_evidence: Mapping[int, tuple[_CueEvidenceSpan, ...] | None],
) -> LearningCandidate:
    """Compare only overlapping time windows; keep original order for duplicate resolution."""
    if len(candidates) == 1:
        return candidates[0]

    records = [(occ, cue_evidence[id(item)], item.surface) for item in candidates for occ in item.occurrences]
    timed = sorted(
        (occ.cue_start, occ.cue_end, index)
        for index, (occ, _, _) in enumerate(records)
        if occ.cue_start is not None and occ.cue_end is not None
    )
    starts = [start for start, _, _ in timed]
    max_ends = list(accumulate((end for _, end, _ in timed), max))
    kept: set[int] = set()
    retained: list[CandidateOccurrence] = []
    untimed: set[CandidateOccurrence] = set()
    retained_ids: set[str] = set()
    for index, (occ, evidence, _) in enumerate(records):
        identity = occurrence_identity(occ)
        if identity in retained_ids:
            # Merge interpretations without adding another source location.
            retained.append(occ)
            continue
        if occ.cue_start is None or occ.cue_end is None:
            if occ in untimed:
                continue
            untimed.add(occ)
        else:
            lo = bisect_left(max_ends, occ.cue_start)
            hi = bisect_right(starts, occ.cue_end)
            overlapping = min(
                (
                    previous
                    for slot in range(lo, hi)
                    if (previous := timed[slot][2]) in kept
                    and _occurrences_overlap_same_evidence(
                        records[previous][0],
                        occ,
                        records[previous][1],
                        evidence,
                    )
                ),
                default=None,
            )
            if overlapping is not None:
                original, _, surface = records[overlapping]
                if original.learning is not None:
                    surface = original.learning.surface
                options = tuple(replace(use, surface=surface) for use in occ.learning_options())
                if options:
                    # Only carry the interpretation across. The retained anchor
                    # still owns the sentence, spans, translation, and media.
                    retained.append(replace(original, learning=options[0], learning_alternatives=options[1:]))
                continue
        kept.add(index)
        retained.append(occ)
        retained_ids.add(identity)
    return merge_occurrence_group(candidates, occurrences=retained)


def example_enrichment_connection(config: AnkiMinerConfig) -> ConnectionData:
    """Resolve the same provider settings and keyring as subtitle enrichment."""
    if not config.can_recommend_examples:
        raise AIError("Enable AI enrichment and Recommend example in Settings to request an example.")
    provider_name = config.ai_provider
    model = config.ai_batch_model or config.ai_default_model or config.ai_provider_models.get(provider_name, "")
    base_url = config.ai_provider_base_urls.get(provider_name, "").strip()
    if not model.strip() or not base_url:
        raise AIError("Select an AI enrichment provider, URL, and model in Settings.")
    provider = Provider(provider_name)
    credential = OSKeyringCredentialBackend().get_api_key(provider_name) or ""
    if not credential and (provider is not Provider.CUSTOM or not _is_local_gateway(base_url)):
        raise AIError("Save the AI enrichment provider key in Settings.")
    return ConnectionData(provider, base_url, model, credential)


def enrich_subtitle_entries(
    config: AnkiMinerConfig,
    *,
    subtitle_file: Path | None = None,
    source_key: str | None = None,
    episode: str,
    source_language: str,
    entries: Sequence[SubtitleEntry | SourceSubtitleEntry],
    cancelled: Callable[[], bool] = lambda: False,
    credential_backend: OSKeyringCredentialBackend | None = None,
    merge_cues: bool = True,
    progress_callback: Callable[[EnrichmentProgress], None] | None = None,
    prior_sentences: Sequence[SentenceEnrichment] | None = None,
    run_id: str | None = None,
    secondary_entries: Sequence[SubtitleEntry] | None = None,
    translation_offset: float = 0.0,
    study_sentence_forms: Mapping[SubtitleEntry, tuple[str, ...]] | None = None,
    plan_merged_study_forms: Callable[[StudyCueBindings], Mapping[SubtitleEntry, tuple[str, ...]]] | None = None,
    retry_study_sentences: bool = False,
    media_verbatim: bool = False,
    unit_translations: Mapping[float, str] | None = None,
    prefer_ai_study_examples: bool = False,
    reading_units: bool = False,
    reading_study_body_starts: Mapping[SubtitleEntry, int] | None = None,
    selected_word_plan: SelectedWordPlan | None = None,
    selected_checkpoint: EpisodeEnrichment | None = None,
) -> EpisodeEnrichment:
    """Enrich source text with caller-supplied windows (times or document positions)."""
    if source_key is None:
        if subtitle_file is None:
            raise ValueError("Enrichment requires a source identity")
        source_key = str(subtitle_file.resolve()).casefold()
    if media_verbatim:
        prefer_ai_study_examples = False
        study_sentence_forms = None
        plan_merged_study_forms = None
    secondary_cues = SecondaryCues(secondary_entries or ())
    active_run_id = run_id or str(uuid.uuid4())
    result = EpisodeEnrichment(run_id=active_run_id, selected_word_plan=selected_word_plan)
    provider_name = config.ai_provider
    model = config.ai_batch_model or config.ai_default_model or config.ai_provider_models.get(provider_name, "")
    base_url = config.ai_provider_base_urls.get(provider_name, "").strip()

    def build_units() -> list[tuple[SubtitleEntry | SourceSubtitleEntry, tuple[_CueCharRange, ...] | None]]:
        return _build_dialogue_units(
            entries,
            merge_incomplete_cues=merge_cues and config.merge_incomplete_cues,
            source_language=source_language,
            audio_padding=config.audio_padding,
        )

    try:
        # Exact local excerpts can still be useful even if the configured
        # provider is unavailable. Reuse these same planned units for AI.
        planned_units = None
        if plan_merged_study_forms is not None:
            planned_units = build_units()
            study_sentence_forms = plan_merged_study_forms(_exact_study_cue_bindings(entries, planned_units))
        if not model or not base_url:
            result.warning_codes.append("ai_not_configured")
            result.state = "failed"
            return result
        provider = Provider(provider_name)
        backend = credential_backend or OSKeyringCredentialBackend()
        api_key = backend.get_api_key(provider_name) or ""
        if not api_key and (provider is not Provider.CUSTOM or not _is_local_gateway(base_url)):
            result.warning_codes.append("ai_credential_unavailable")
            result.state = "failed"
            return result
        if selected_word_plan is None:
            units = planned_units if planned_units is not None else build_units()
            examples: Sequence[PatternExample] = ()
        else:
            examples = selected_word_plan.pattern_examples
            units = [((ex.source[0], ex.source[1], ex.text, ex.source[2]), None) for ex in examples]
        # Document offsets are not timestamps; only the selected subtitle units
        # may supply neighboring German dialogue (never reread the source).
        use_dialogue_context = subtitle_file is not None and source_language == "de" and selected_word_plan is None
        source_hash = hashlib.sha256(source_key.encode("utf-8")).hexdigest()[:16]
        sentences = []
        timings: dict[str, tuple[float | None, float | None]] = {}
        source_texts: dict[str, str] = {}
        analysis_texts: dict[str, str] = {}
        selected_source_offsets: dict[str, int] = {}
        cue_ranges_by_id: dict[str, tuple[_CueCharRange, ...] | None] = {}
        subtitle_translations: dict[str, str] = {}
        requested_studies: dict[str, tuple[float, float, str]] = {}
        for index, (entry, cue_ranges) in enumerate(units):
            start, end, text = entry[:3]
            if not any(char.isalnum() for char in text):
                continue
            if selected_word_plan is not None:
                ex = examples[index]
                # Stable across selection order and batches, but different for
                # distinct excerpts or targets from the same source position.
                identity = repr((ex.source, ex.start, ex.end, tuple(sorted(set(ex.target_spans)))))
                digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
                sentence_id = f"{episode}:{source_hash}:selected:{digest}"
                sentence = make_sentence(sentence_id, text)
                ranges = {
                    (first, last)
                    for left, right in ex.target_spans
                    for indices in [
                        tuple(i for i, t in enumerate(sentence.tokens) if t.start < right and left <= t.end)
                    ]
                    if indices
                    for first, last in [(indices[0], indices[-1])]
                }
                if not ranges:
                    continue
                sentence = replace(
                    sentence,
                    pattern_target_ranges=tuple(sorted(ranges)),
                    cache_scope=f"{source_key}:selected:{digest}",
                )
                selected_source_offsets[sentence_id] = ex.start
                result.selected_pattern_examples[sentence_id] = ex
            elif reading_units:
                # Reading positions are document-global integers, not local
                # indices in the selected window or actual audio timestamps.
                unit = f"{source_hash}:unit:{int(start)}"
                sentence_id = f"{episode}:{unit}"
                sentence = replace(make_sentence(sentence_id, text), cache_scope=f"{source_key}:{int(start)}")
            else:
                sentence_id = f"{episode}:{source_hash}:{index}"
                sentence = make_sentence(sentence_id, text)
            entry_key = (start, end, text)
            if reading_units and reading_study_body_starts and (offset := reading_study_body_starts.get(entry_key)):
                sentence = replace(sentence, study_body_start=offset)
            if selected_word_plan is None and (
                forms := (study_sentence_forms.get(entry_key) if study_sentence_forms is not None else None)
            ):
                # The caller binds corrections to one already eligible, selected
                # native source unit. The same existing request carries the work.
                sentence = replace(sentence, study_sentence_forms=forms)
                requested_studies[sentence_id] = entry_key
            subtitle_windows = (
                [(entries[cue_index][0], entries[cue_index][1]) for cue_index, _, _ in cue_ranges]
                if cue_ranges is not None
                else [(start, end)]
            )
            matched_translations: list[str] = []
            for window_start, window_end in subtitle_windows:
                known_translation = unit_translations.get(window_start) if unit_translations is not None else None
                if known_translation:
                    if known_translation not in matched_translations:
                        matched_translations.append(known_translation)
                elif secondary_entries:
                    matched = secondary_cues.match(window_start, window_end, offset=translation_offset)
                    if matched and matched not in matched_translations:
                        matched_translations.append(matched)
            subtitle_translation = " ".join(matched_translations)
            if subtitle_translation:
                subtitle_translations[sentence_id] = subtitle_translation
            sentence = replace(
                sentence,
                translation_requested=(
                    bool(getattr(config, "ai_sentence_translation_enabled", False))
                    and not subtitle_translation
                    and (selected_word_plan is None or text == examples[index].source[2])
                ),
                translation_context="",
                dialogue_context=_adjacent_dialogue_context(units, index) if use_dialogue_context else ("", ""),
            )
            sentences.append(sentence)
            timings[sentence_id] = (start, end)
            source_texts[sentence_id] = entry[3] if len(entry) == 4 else text
            analysis_texts[sentence_id] = text
            cue_ranges_by_id[sentence_id] = cue_ranges
        media_originals = (
            tuple(
                dict.fromkeys(
                    row.original
                    for row in selected_word_plan.rows
                    if row.reason not in {"edited_example", "source_not_found"}
                )
            )
            if media_verbatim and selected_word_plan is not None
            else ()
        )
        if (
            not sentences
            and not media_originals
            and (selected_word_plan is None or not selected_word_plan.repair_inputs)
        ):
            return result
        cache: EnrichmentCache | None = None
        if config.ai_cache_enabled:
            try:
                cache = EnrichmentCache(config.known_words_db_path.with_name("enrichment_cache.sqlite3"))
            except EnrichmentCacheError:
                result.warning_codes.append("cache_unavailable")
        options = EnrichmentRunOptions(
            connection=ConnectionData(provider, base_url, model, api_key),
            source_language=source_language,
            target_cefr=_resolve_target_cefr(config.ai_target_cefr),
            explanation_language=config.ai_explanation_language or "en",
            categories=tuple(config.ai_categories),
            max_items=config.ai_max_items_per_sentence,
            batch_size=config.ai_batch_size,
            concurrency=config.ai_concurrency,
            timeout_seconds=config.ai_timeout_seconds,
            max_retries=config.ai_max_retries,
            cache_enabled=config.ai_cache_enabled,
            run_id=active_run_id,
        )
        run_kwargs: dict[str, Any] = {"cancelled": cancelled}
        repair_inputs = (
            selected_word_plan.repair_inputs if selected_word_plan is not None and not media_verbatim else ()
        )
        prior_study_translations: Mapping[str, str] = {}
        if selected_checkpoint is not None and selected_word_plan is selected_checkpoint.selected_word_plan:
            prior_sentences = selected_checkpoint.sentences
            prior_study_translations = selected_checkpoint.selected_study_translations
            result.selected_word_repairs.update(selected_checkpoint.selected_word_repairs)
            result.selected_word_drafts.update(selected_checkpoint.selected_word_drafts)
            repair_inputs = tuple(
                item for item in repair_inputs if item.sentence_id not in result.selected_word_repairs
            )

        def report_extraction_progress(progress: EnrichmentProgress) -> None:
            # The GUI publishes the overall outcome after handoff. Do not mark
            # extraction as the whole run's completion while selected repairs remain.
            if progress_callback is not None and (
                progress.state in {"queued", "in_progress"} or not repair_inputs or cancelled()
            ):
                progress_callback(progress)

        if progress_callback is not None:
            run_kwargs["progress_callback"] = report_extraction_progress
        if prior_sentences:
            run_kwargs["prior_results"] = {item.sentence_id: item for item in prior_sentences}
        if retry_study_sentences:
            run_kwargs["retry_study_sentences"] = True
        # Independent study repairs must not delay discovery calls on verified source.
        # Keep the existing transport limits and avoid adding competing requests.
        run = enrich_sentences(sentences, options, cache, **run_kwargs) if sentences else None
        if repair_inputs and not cancelled():
            try:
                result.selected_word_repairs.update(
                    repair_phrase_study_sentences(
                        repair_inputs,
                        options=options,
                        cache=cache,
                        cancelled=cancelled,
                        repair_counts=result.phrase_repair_counts,
                        selected_words=True,
                        review_drafts=result.selected_word_drafts,
                        **({"progress_callback": progress_callback} if progress_callback is not None else {}),
                    )
                )
            except AIError:
                result.warning_codes.append("study_repair_unavailable")
        repairs_failed = result.study_repair_interrupted

        def translate_media_originals() -> None:
            # Pattern extraction may use a precise text excerpt. It cannot
            # supply a translation for a different, longer audio-backed cue.
            if not media_originals or cancelled():
                return
            prior = selected_checkpoint.media_source_translations if selected_checkpoint is not None else {}
            for entry in media_originals:
                if entry in result.media_source_translations:
                    continue
                start, end, _ = entry
                subtitle_translation = (
                    secondary_cues.match(start, end, offset=translation_offset) if secondary_entries else None
                )
                if subtitle_translation:
                    result.media_source_translations[entry] = (subtitle_translation, "subtitle")
                elif entry in prior:
                    result.media_source_translations[entry] = prior[entry]
            if not getattr(config, "ai_sentence_translation_enabled", False) or result.should_offer_checkpoint_resume:
                return
            pending = [entry for entry in media_originals if entry not in result.media_source_translations]
            if not pending:
                return
            parts_by_entry = {entry: _media_translation_parts(entry[2], source_language) for entry in pending}
            translated = translate_study_examples(
                [part for parts in parts_by_entry.values() for part in parts],
                options=options,
                cache=cache,
                cancelled=cancelled,
                max_source_chars=1500,
                media_cue_parts=True,
                progress_callback=progress_callback,
            )
            for entry, parts in parts_by_entry.items():
                if parts and all(translated.get(part) for part in parts):
                    result.media_source_translations[entry] = (" ".join(translated[part] for part in parts), "ai")
            if not cancelled() and any(entry not in result.media_source_translations for entry in pending):
                result.warning_codes.append("translation_unavailable")

        def translate_study_proposals() -> None:
            if not getattr(config, "ai_sentence_translation_enabled", False) or retry_study_sentences or cancelled():
                return
            proposed_by_candidate: list[tuple[LearningCandidate, list[str]]] = []
            for candidate in result.candidates:
                proposals: list[str] = []
                if (
                    candidate.study_sentence_source in {"ai", "source_excerpt"}
                    and candidate.study_sentence
                    and candidate.study_sentence != candidate.source_sentence
                ):
                    proposals.append(candidate.study_sentence)
                proposals.extend(
                    learning.study_example
                    for occ in candidate.occurrences
                    for learning in occ.learning_options()
                    if learning.study_example_source in {"ai", "source_excerpt"}
                    and learning.study_example
                    and learning.study_example != occ.source_sentence
                )
                if proposals:
                    proposed_by_candidate.append((candidate, proposals))
            # A verified repair takes precedence over a stale draft for the
            # same target; only the selected replacement can reach the UI.
            selected_texts = {
                text
                for repair_id, text in result.selected_word_drafts.items()
                if repair_id not in result.selected_word_repairs
            } | set(result.selected_word_repairs.values())
            texts = list(
                dict.fromkeys(
                    [*sorted(selected_texts), *(text for _, proposals in proposed_by_candidate for text in proposals)]
                )
            )
            if not texts:
                return
            translations = {text: prior_study_translations[text] for text in texts if text in prior_study_translations}
            pending_study_translations = [text for text in texts if text not in translations]
            if pending_study_translations:
                translations.update(
                    translate_study_examples(
                        pending_study_translations,
                        options=options,
                        cache=cache,
                        cancelled=cancelled,
                        progress_callback=progress_callback,
                    )
                )
            result.selected_study_translations.update(
                {text: translations[text] for text in selected_texts if text in translations}
            )
            for candidate, proposals in proposed_by_candidate:
                candidate.study_translations = {text: translations[text] for text in proposals if text in translations}
            if not cancelled() and any(text not in translations for text in texts):
                result.warning_codes.append("study_translation_unavailable")

        if run is None:
            translate_media_originals()
            translate_study_proposals()
            if cancelled():
                result.state = "cancelled"
            elif repairs_failed:
                result.state = "partial" if result.selected_word_repairs else "failed"
            return result
        result.sentences = tuple(run.sentences)
        run_state = getattr(run, "state", None)
        if run_state is None:
            run_state = _summarize_run_state(
                result.sentences,
                cancelled_requested=cancelled(),
            )
        result.state = "cancelled" if selected_word_plan is not None and cancelled() else run_state
        if repairs_failed and result.state == "completed":
            result.state = "partial"
        result.error_detail = getattr(run, "error_detail", "")
        run_diags = getattr(run, "diagnostics", None)
        if run_diags is None:
            collected_diags: list[SentenceDiagnostic] = []
            for item in result.sentences:
                item_diags = getattr(item, "diagnostics", ())
                if item_diags:
                    collected_diags.extend(item_diags)
                else:
                    item_res = getattr(item, "result", None)
                    for flag in getattr(item_res, "flags", ()) or ():
                        collected_diags.append(
                            SentenceDiagnostic(item.sentence_id, flag.code, flag.message, flag.item_index)
                        )
            result.diagnostics = tuple(collected_diags)
        else:
            result.diagnostics = tuple(run_diags)
        additions = learning_candidates(
            sentences,
            [item.result for item in run.sentences],
            source=str(subtitle_file) if subtitle_file is not None else episode,
            episode=episode,
            timings=timings,
            source_language=source_language,
            prefer_ai_study_examples=prefer_ai_study_examples and selected_word_plan is None,
        )
        if prefer_ai_study_examples and selected_word_plan is None and not retry_study_sentences and not cancelled():
            repair_missing_phrase_examples(
                additions,
                sentences,
                source_language,
                partial(
                    repair_phrase_study_sentences,
                    options=options,
                    cache=cache,
                    cancelled=cancelled,
                    repair_counts=result.phrase_repair_counts,
                ),
            )
        for item in run.sentences:
            unit_start, unit_end = timings.get(item.sentence_id, (None, None))
            study_key = requested_studies.get(item.sentence_id)
            if study_key is not None and getattr(item, "study_retry_available", False):
                result.study_retryable_entries.add(study_key)
            study = getattr(item.result, "study_sentence", None)
            if study_key is not None and study and study != study_key[2]:
                result.study_sentences[study_key] = study
            translation = subtitle_translations.get(item.sentence_id) or item.result.sentence_translation
            if translation:
                if media_verbatim and analysis_texts[item.sentence_id] != source_texts[item.sentence_id]:
                    continue
                provenance: TranslationSource = "subtitle" if item.sentence_id in subtitle_translations else "ai"
                result.sentence_translations[item.sentence_id] = (unit_start, unit_end, translation, provenance)
                if media_verbatim and unit_start is not None and unit_end is not None:
                    result.media_source_translations[(unit_start, unit_end, analysis_texts[item.sentence_id])] = (
                        translation,
                        provenance,
                    )
        for candidate in additions:
            if candidate.sentence_id in result.sentence_translations:
                _s, _e, translation, raw_provenance = result.sentence_translations[candidate.sentence_id]
                resolved_provenance: TranslationSource | None = (
                    "subtitle" if raw_provenance == "subtitle" else "ai" if raw_provenance == "ai" else None
                )
                candidate.sentence_translation = translation
                candidate.sentence_translation_source = resolved_provenance
                candidate.occurrences = [
                    replace(
                        occ,
                        sentence_translation=translation,
                        sentence_translation_source=resolved_provenance,
                    )
                    for occ in candidate.occurrences
                ]
        # Inputs already hold exact whitespace tokens. Candidates arrive in
        # sentence order; retain only the last alignment and source tokenization.
        analysis_tokens_by_id = {sentence.sentence_id: sentence.tokens for sentence in sentences}
        source_alignment = lru_cache(maxsize=1)(_source_character_mapping)
        source_tokenization = lru_cache(maxsize=1)(tokenize_whitespace)
        candidate_cue_evidence: dict[int, tuple[_CueEvidenceSpan, ...] | None] = {}
        for candidate in additions:
            candidate_sentence_id = candidate.sentence_id
            if candidate_sentence_id is None:
                continue
            analysis_text = analysis_texts[candidate_sentence_id]
            if media_verbatim and (example := result.selected_pattern_examples.get(candidate_sentence_id)) is not None:
                candidate.review_flags.update(_media_finding_review_flags(candidate, example, source_language))
            analysis_tokens = analysis_tokens_by_id[candidate_sentence_id]
            analysis_char_spans = tuple(
                (analysis_tokens[start].start, analysis_tokens[end].end)
                for start, end in candidate.source_spans
                if 0 <= start <= end < len(analysis_tokens)
            )
            if len(analysis_char_spans) != len(candidate.source_spans):
                result.warning_codes.append("source_mapping_unavailable")
                continue
            cue_evidence = _cue_evidence_spans(
                analysis_text, analysis_char_spans, cue_ranges_by_id.get(candidate_sentence_id)
            )
            source_text = source_texts[candidate_sentence_id]
            if source_text == candidate.source_sentence:
                candidate_cue_evidence[id(candidate)] = cue_evidence
                continue
            if candidate_sentence_id in selected_source_offsets:
                offset = selected_source_offsets[candidate_sentence_id]
                mapped_char_spans = (
                    tuple((start + offset, end + offset) for start, end in analysis_char_spans)
                    if source_text[offset : offset + len(analysis_text)] == analysis_text
                    else None
                )
                if (
                    mapped_char_spans is not None
                    and not media_verbatim
                    and selected_word_plan is not None
                    and selected_word_plan.show_source_excerpts
                ):
                    candidate.study_sentence = analysis_text
                    candidate.study_sentence_source = "source_excerpt"
                    candidate.occurrences = [
                        (
                            replace(
                                occ,
                                learning=replace(
                                    occ.learning,
                                    study_example=analysis_text,
                                    study_example_source="source_excerpt",
                                ),
                            )
                            if occ.learning is not None
                            else occ
                        )
                        for occ in candidate.occurrences
                    ]
            else:
                mapped_char_spans = _map_source_character_spans(
                    analysis_text,
                    source_alignment(analysis_text, source_text),
                    analysis_char_spans,
                )
            if mapped_char_spans is None:
                result.warning_codes.append("source_mapping_unavailable")
                continue
            source_tokens = source_tokenization(source_text)
            mapped_spans = []
            for start, end in mapped_char_spans:
                token_indexes = [
                    index for index, token in enumerate(source_tokens) if token.start <= end and token.end >= start
                ]
                if not token_indexes:
                    break
                mapped_spans.append((token_indexes[0], token_indexes[-1]))
            if len(mapped_spans) != len(mapped_char_spans):
                result.warning_codes.append("source_mapping_unavailable")
                continue
            mapped_token_spans = tuple(mapped_spans)
            candidate.source_sentence = source_text
            candidate.source_spans = mapped_token_spans
            candidate.surface = " … ".join(source_text[start : end + 1] for start, end in mapped_char_spans)
            candidate.occurrences = [
                replace(
                    occurrence,
                    source_sentence=source_text,
                    source_spans=mapped_token_spans,
                    learning=replace(occurrence.learning, surface=candidate.surface) if occurrence.learning else None,
                )
                for occurrence in candidate.occurrences
            ]
            candidate_cue_evidence[id(candidate)] = cue_evidence
        by_id: dict[str, list[LearningCandidate]] = {}
        for candidate in additions:
            if candidate.sentence_id is None or candidate.source_sentence != source_texts[candidate.sentence_id]:
                continue
            if id(candidate) in candidate_cue_evidence:
                by_id.setdefault(candidate.candidate_id, []).append(candidate)
        result.candidates = [_merge_candidate_evidence(group, candidate_cue_evidence) for group in by_id.values()]
        translate_media_originals()
        translate_study_proposals()
        if selected_word_plan is not None and cancelled():
            result.state = "cancelled"

        for item in run.sentences:
            result.sentence_counts[item.cache_state] = result.sentence_counts.get(item.cache_state, 0) + 1
            if item.error_code:
                result.warning_codes.append(item.error_code)
            result.warning_codes.extend(item.warning_codes)
        result.warning_codes.extend(run.warning_codes)
    except Exception as exc:
        # Exception messages may contain request details; only retain a safe code.
        logger.warning("AI sentence enrichment failed: error_type=%s", type(exc).__name__)
        result.warning_codes.append("ai_enrichment_failed")
        result.state = "failed"
    result.warning_codes = sorted(set(result.warning_codes))
    return result


def _is_local_gateway(base_url: str) -> bool:
    hostname = (urlsplit(base_url).hostname or "").casefold()
    if hostname == "localhost" or hostname.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def select_sentence_entries(
    entries: Sequence[SubtitleEntry | SourceSubtitleEntry],
    unknown_windows: Sequence[tuple[float, float]],
    scope: str,
) -> list[SubtitleEntry | SourceSubtitleEntry]:
    """Apply the configured subtitle scope using cue windows of unknown words."""
    if scope == "all":
        return list(entries)
    if scope not in {"with_unknown", "without_unknown"}:
        raise ValueError(f"Unsupported AI sentence scope: {scope}")
    selected = []
    for entry in entries:
        start, end = entry[:2]
        has_unknown = any(word_start <= end and word_end >= start for word_start, word_end in unknown_windows)
        if has_unknown == (scope == "with_unknown"):
            selected.append(entry)
    return selected


def _source_character_mapping(cleaned: str, source: str) -> dict[int, int]:
    """Find equal character runs once for all candidates from this source."""
    mapping: dict[int, int] = {}
    for block in SequenceMatcher(None, cleaned, source, autojunk=False).get_matching_blocks():
        mapping.update((block.a + offset, block.b + offset) for offset in range(block.size))
    return mapping


def _map_source_character_spans(
    cleaned: str,
    mapping: Mapping[int, int],
    spans: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...] | None:
    """Project validated inclusive character spans through equal text runs."""
    projected = []
    for start, end in spans:
        positions = [mapping.get(index) for index in range(start, end + 1) if not cleaned[index].isspace()]
        if not positions or any(position is None for position in positions):
            return None
        mapped = [position for position in positions if position is not None]
        if mapped != sorted(mapped) or len(set(mapped)) != len(mapped):
            return None
        projected.append((mapped[0], mapped[-1]))
    return tuple(projected)
