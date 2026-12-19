"""Apply verified sentence windows to selected native subtitle examples."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from anki_miner.models.word import TokenizedWord
from anki_miner.services.word_timing import Cue, SentenceTiming


def apply_sentence_audio(
    words: list[TokenizedWord],
    timings: Mapping[Cue, tuple[SentenceTiming, ...]],
    *,
    media: Path,
    parse_sentence: Callable[[str], Sequence[TokenizedWord]],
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
