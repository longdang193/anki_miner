"""Apply verified sentence windows to selected native subtitle examples."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from anki_miner.models.learning_candidate import AudioSourceStamp, LearningCandidate, representative_occurrence
from anki_miner.models.word import TokenizedWord
from anki_miner.services.enrichment.schemas import tokenize_whitespace
from anki_miner.services.word_timing import Cue, SentenceTiming


def audio_source_stamp(path: Path) -> AudioSourceStamp | None:
    """Track local media and subtitle changes between preparing and exporting."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def apply_sentence_audio(
    words: list[TokenizedWord],
    timings: Mapping[Cue, tuple[SentenceTiming, ...]],
    *,
    media: Path,
    parse_sentence: Callable[[str], Sequence[TokenizedWord]],
    preserve_source_cues: Collection[Cue] = frozenset(),
) -> list[TokenizedWord]:
    """Preserve the selected word, source cue, and explicit curator choices."""
    if not timings:
        return words
    parsed: dict[str, dict[tuple[int, int, str], TokenizedWord]] = {}
    source_paths: dict[Path, bool] = {}
    resolved_media = media.resolve()

    def prepare(word: TokenizedWord) -> TokenizedWord:
        if word.example_is_generated or word.clip_override is not None or word.sentence_edit is not None:
            return word
        if word.video_file is not None and word.video_file != media:
            if word.video_file not in source_paths:
                source_paths[word.video_file] = word.video_file.resolve() == resolved_media
            if not source_paths[word.video_file]:
                return word
        cue = (word.start_time, word.end_time, word.sentence)
        if cue in preserve_source_cues:
            # The review showed this cue's boundaries. Keep them even if a
            # later sentence alignment could shift them a little.
            return word
        choices = timings.get(cue, ())
        if len(choices) == 1 and choices[0].text == word.sentence:
            return replace(word, sentence_audio_window=choices[0].audio_window)
        candidate = next((choice for choice in choices if choice.covers(word.surface_start, word.bold_end)), None)
        if candidate is None or word.sentence_translation:
            # An already-provided translation applies to the cue, not a shorter/longer sentence.
            return word
        start = word.surface_start - candidate.cue_offset + candidate.sentence_offset
        end = start + len(word.surface)
        if candidate.text[start:end] != word.surface:
            return word
        if candidate.text not in parsed:
            parsed[candidate.text] = {
                (token.surface_start, token.surface_end, token.mined_form): token
                for token in parse_sentence(candidate.text)
            }
        token = parsed[candidate.text].get((start, end, word.mined_form))
        if token is None or token.sentence != candidate.text or token.lemma != word.lemma:
            return word
        return replace(
            word,
            sentence=token.sentence,
            surface_start=token.surface_start,
            surface_end=token.surface_end,
            highlight_end=token.highlight_end,
            sentence_furigana=token.sentence_furigana,
            sentence_reading=token.sentence_reading,
            sentence_bolded=token.sentence_bolded,
            sentence_furigana_bolded=token.sentence_furigana_bolded,
            sentence_audio_window=candidate.audio_window,
        )

    return [prepare(word) for word in words]


def apply_candidate_sentence_audio(
    candidates: list[LearningCandidate],
    timings: Mapping[Cue, tuple[SentenceTiming, ...]],
    *,
    subtitle: Path,
    media: Path,
    preserve_source_cues: Collection[Cue] = frozenset(),
) -> list[LearningCandidate]:
    """Align the selected authentic occurrence, never the generated example."""
    if not timings:
        return candidates
    resolved_subtitle = subtitle.resolve()
    resolved_media = media.resolve()
    subtitle_stamp, media_stamp = audio_source_stamp(resolved_subtitle), audio_source_stamp(resolved_media)
    if subtitle_stamp is None or media_stamp is None:
        return candidates
    resolved_paths: dict[str | Path, Path | None] = {}

    def resolved(path: str | Path) -> Path | None:
        if path not in resolved_paths:
            try:
                resolved_paths[path] = Path(path).resolve()
            except (OSError, ValueError):
                resolved_paths[path] = None
        return resolved_paths[path]

    def prepare(candidate: LearningCandidate) -> LearningCandidate:
        occurrence = representative_occurrence(candidate)
        if (
            candidate.extraction_method not in {"ai", "both"}
            or "ai_generated_example" in candidate.review_flags
            or occurrence is None
            or occurrence.sentence_audio_window is not None
            or not occurrence.source
            or not occurrence.source_sentence
            or occurrence.cue_start is None
            or occurrence.cue_end is None
            or occurrence.audio_ref
            or candidate.audio_ref
        ):
            return candidate
        actual_media = occurrence.video_file or candidate.video_file
        if resolved(occurrence.source) != resolved_subtitle or (
            actual_media is not None and resolved(actual_media) != resolved_media
        ):
            return candidate
        # A manual edit or a fallback occurrence with stale provenance is
        # not proof that the displayed text belongs to this cue.
        if (
            candidate.source_sentence != occurrence.source_sentence
            or candidate.source_spans != occurrence.source_spans
            or candidate.cue_start != occurrence.cue_start
            or candidate.cue_end != occurrence.cue_end
        ):
            return candidate
        original_text = occurrence.source_sentence
        text = original_text
        cue = (occurrence.cue_start, occurrence.cue_end, text)
        choices = timings.get(cue, ())
        if not choices:
            text = " ".join(text.split())
            choices = timings.get((occurrence.cue_start, occurrence.cue_end, text), ())
        if not choices:
            return candidate
        if len(choices) == 1 and choices[0].text == text:
            match = choices[0]
            spans = occurrence.source_spans
            display_text = original_text
        else:
            if (
                candidate.study_sentence_source == "original"
                or cue in preserve_source_cues
                or occurrence.sentence_translation
                or candidate.sentence_translation
            ):
                # A reviewed original or an existing translation can cover the full cue.
                return candidate
            tokens = tokenize_whitespace(text)
            spans = occurrence.source_spans
            if not spans or not all(0 <= start <= end < len(tokens) for start, end in spans):
                return candidate
            narrowed_match = next(
                (
                    choice
                    for choice in choices
                    if choice.sentence_offset == 0
                    and choice.length == len(choice.text)
                    and all(choice.covers(tokens[start].start, tokens[end].end + 1) for start, end in spans)
                ),
                None,
            )
            if narrowed_match is None:
                return candidate
            match = narrowed_match
            display_text = match.text
            projected = {(token.start, token.end): index for index, token in enumerate(tokenize_whitespace(match.text))}
            mapped_spans = []
            for start, end in spans:
                first, last = tokens[start], tokens[end]
                projected_first = projected.get((first.start - match.cue_offset, first.end - match.cue_offset))
                projected_last = projected.get((last.start - match.cue_offset, last.end - match.cue_offset))
                if projected_first is None or projected_last is None:
                    return candidate
                mapped_spans.append((projected_first, projected_last))
            spans = tuple(mapped_spans)
        aligned = replace(
            occurrence,
            source_sentence=display_text,
            source_spans=spans,
            video_file=resolved_media,
            sentence_audio_window=match.audio_window,
            sentence_audio_sources=(subtitle_stamp, media_stamp),
            sentence_audio_original=(original_text, occurrence.source_spans),
        )
        return replace(
            candidate,
            source_sentence=aligned.source_sentence,
            source_spans=aligned.source_spans,
            occurrences=[aligned if item is occurrence else item for item in candidate.occurrences],
        )

    return [prepare(candidate) for candidate in candidates]


def candidate_with_current_audio(
    candidate: LearningCandidate,
    current_stamp: Callable[[Path], AudioSourceStamp | None],
    *,
    allow_precise: bool,
) -> LearningCandidate:
    """Keep the original cue and text if the verified sentence window is stale."""
    occurrence = representative_occurrence(candidate)
    if occurrence is None or occurrence.sentence_audio_window is None:
        return candidate
    if (
        allow_precise
        and len(occurrence.sentence_audio_sources) == 2
        and occurrence.video_file == occurrence.sentence_audio_sources[1][0]
        and all(current_stamp(stamp[0]) == stamp for stamp in occurrence.sentence_audio_sources)
    ):
        return candidate

    text, spans = occurrence.sentence_audio_original or (occurrence.source_sentence, occurrence.source_spans)
    restored = replace(
        occurrence,
        source_sentence=text,
        source_spans=spans,
        sentence_audio_window=None,
        sentence_audio_sources=(),
        sentence_audio_original=None,
    )
    return replace(
        candidate,
        source_sentence=text,
        source_spans=spans,
        occurrences=[restored if item is occurrence else item for item in candidate.occurrences],
    )
