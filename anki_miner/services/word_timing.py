"""Optional word timings for card audio; the SRT remains the source of text."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import unicodedata
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from anki_miner.languages.profile import SentenceRules
from anki_miner.services.reading.sentence_splitter import looks_like_german_clause_restart, split_sentences
from anki_miner.utils.atomic_io import atomic_write_path

WordTiming = tuple[str, float, float]
Cue = tuple[float, float, str]
logger = logging.getLogger(__name__)
_MAX_SIDECAR_BYTES = 64 * 1024**2
_SAMPLE = 128 * 1024
_MAX_PADDING = 0.08
_MAX_PARTIAL_SPOKEN_CHARS = 16_000
_MAX_PARTIAL_SENTENCES = 128

_SPEAKER_LABEL = re.compile(r"^[^\W\d_][\w'-]{0,20}(?:[ \t]+(?:[^\W\d_][\w'-]{0,20}|#?\d{1,4})){0,2}[ \t]*[:\uff1a]")
_GERMAN_RESTART_ADVERBS = frozenset(
    {
        "anschlie\u00dfend",
        "danach",
        "dann",
        "daraufhin",
        "deshalb",
        "gestern",
        "heute",
        "jetzt",
        "morgen",
        "pl\u00f6tzlich",
    }
)
_GERMAN_SUBJECT_PRONOUNS = frozenset({"du", "er", "es", "ich", "ihr", "man", "sie", "wir"})
# High-confidence finite forms, only used after a known restart adverb and
# before a capitalized subject. This is not a general German verb inventory.
_GERMAN_FINITE_MODALS = frozenset(
    {
        "darf",
        "dürfen",
        "durfte",
        "durften",
        "dürfte",
        "dürften",
        "kann",
        "können",
        "konnte",
        "konnten",
        "könnte",
        "könnten",
        "mag",
        "mögen",
        "mochte",
        "mochten",
        "möchte",
        "möchten",
        "muss",
        "müssen",
        "musste",
        "mussten",
        "müsste",
        "müssten",
        "soll",
        "sollen",
        "sollte",
        "sollten",
        "will",
        "wollen",
        "wollte",
        "wollten",
    }
)

_CAPITALIZED_NON_NOUNS = frozenset(
    {
        "Aber",
        "Da",
        "Das",
        "Dem",
        "Den",
        "Denn",
        "Der",
        "Des",
        "Die",
        "Doch",
        "Du",
        "Euch",
        "Es",
        "Ihr",
        "Man",
        "Oder",
        "Und",
        "Uns",
        "Wenn",
    }
)


def word_timing_path(subtitle: Path) -> Path:
    return subtitle.with_suffix(".words.json")


def _signature(subtitle: Path, media: Path) -> dict[str, str | int]:
    with subtitle.open("rb") as source:
        subtitle_hash = hashlib.file_digest(source, "sha256").hexdigest()
    # Read bounded samples instead of hashing gigabytes for every mining run.
    # Moving the media and subtitle together doesn't invalidate the sidecar.
    size = media.stat().st_size
    with media.open("rb") as source:
        digest = hashlib.sha256()
        for position in sorted({0, max(0, (size - _SAMPLE) // 2), max(0, size - _SAMPLE)}):
            source.seek(position)
            digest.update(source.read(_SAMPLE))
    return {"subtitle_sha256": subtitle_hash, "media_size": size, "media_sample_sha256": digest.hexdigest()}


def as_word_timing(row: object) -> WordTiming | None:
    if not isinstance(row, (tuple, list)) or len(row) != 3:
        return None
    text, start, end = row
    if not isinstance(text, str) or not text.strip():
        return None
    if type(start) not in (int, float) or type(end) not in (int, float):
        return None
    try:
        if math.isfinite(start) and math.isfinite(end) and 0 <= start < end:
            return text, float(start), float(end)
    except OverflowError:
        pass
    return None


def write_word_timings(subtitle: Path, media: Path, words: Iterable[WordTiming], *, track_language: str) -> None:
    """Save timing data atomically, after the corresponding SRT is written."""
    ordered = sorted((word for row in words if (word := as_word_timing(row))), key=lambda word: (word[1], word[2]))
    if not ordered:
        return
    try:
        payload = {
            "version": 1,
            "source": _signature(subtitle, media),
            "track_language": track_language,
            "words": ordered,
        }
        with atomic_write_path(word_timing_path(subtitle)) as staging:
            staging.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    except OSError:
        logger.warning("Subtitle saved, but optional word timings could not be saved", exc_info=True)


def read_word_timings(subtitle: Path, media: Path, *, track_language: str) -> tuple[WordTiming, ...]:
    """Fail closed on stale, unrelated, oversized or malformed timing data."""
    if subtitle.suffix.lower() != ".srt":
        return ()
    try:
        path = word_timing_path(subtitle)
        if path.stat().st_size > _MAX_SIDECAR_BYTES:
            return ()
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or type(data.get("version")) is not int
            or data["version"] != 1
            or data.get("track_language") != track_language
            or not isinstance(data.get("words"), list)
            or data["source"] != _signature(subtitle, media)
        ):
            return ()
        words: list[WordTiming] = []
        last_start = -1.0
        for row in data["words"]:
            word = as_word_timing(row)
            if word is None or word[1] < last_start:
                return ()
            words.append(word)
            last_start = word[1]
        return tuple(words)
    except (OSError, ValueError, KeyError, RecursionError):
        return ()


def _spoken(text: str) -> str:
    """Allow differences in punctuation/spacing/case but not spoken letters or digits."""
    return "".join(char for char in unicodedata.normalize("NFC", text).lower() if char.isalnum())


def _german_cue_restart(text: str) -> bool:
    if looks_like_german_clause_restart(text, require_third_word=False):
        return True
    # A restart adverb + verb + subject is evidence of inversion. A
    # pronoun is useful even with an unlisted verb; a capitalized noun can
    # also be a continuation, so require a recognizable finite modal there.
    parts = text.split(maxsplit=3)
    if len(parts) < 3 or parts[0].casefold() not in _GERMAN_RESTART_ADVERBS or not parts[1].isalpha():
        return False
    subject = parts[2].rstrip(".,!?:;")
    return subject.casefold() in _GERMAN_SUBJECT_PRONOUNS or (
        subject.isalpha() and subject[0].isupper() and parts[1].casefold() in _GERMAN_FINITE_MODALS
    )


def _joins(previous: Cue, following: Cue, rules: SentenceRules) -> bool:
    """Allow only strong continuations across closely spaced, non-overlapping cues."""
    left, right = previous[2].rstrip(), following[2].lstrip()
    if (
        not left
        or not right
        or not 0 <= following[0] - previous[1] <= 0.6
        or left[-1] in '.?!。！？…:;”’»"'
        or left[-1] in rules.terminators
        or _SPEAKER_LABEL.match(right)
    ):
        return False
    german_continuations = rules.capitalized_cue_continuation_after
    if german_continuations and not left.endswith(",") and _german_cue_restart(right):
        return False
    if right[0].islower():
        return True
    if not right[0].isupper() or not german_continuations:
        return False
    # German capitalizes nouns mid-sentence. A preceding preposition gives a
    # narrow positive cue; a starter or a visible speaker change does not.
    # Require context before the preposition (not a standalone cue label).
    previous_tail = left.rsplit(maxsplit=1)
    first = right.split(maxsplit=1)[0].rstrip(".,!?:;")
    return (
        len(previous_tail) == 2
        and previous_tail[-1] in german_continuations
        and first not in rules.sentence_restart_words
        and first not in _CAPITALIZED_NON_NOUNS
    )


@dataclass(frozen=True)
class SentenceTiming:
    text: str
    audio_window: tuple[float, float]
    # Offsets in the original cue and in the full sentence.
    cue_offset: int
    sentence_offset: int
    length: int

    def covers(self, start: int, end: int) -> bool:
        return self.cue_offset <= start < end <= self.cue_offset + self.length


def _unique_occurrence(haystack: str, needle: str) -> int | None:
    if not needle:
        return None
    start = haystack.find(needle)
    return start if start >= 0 and haystack.find(needle, start + 1) == -1 else None


def _partial_word_ranges(
    sentence_keys: list[str], subtitle_spoken: str, timed_spoken: str, boundaries: dict[int, int]
) -> dict[int, tuple[int, int]]:
    """Only recover unambiguous exact sentences, not a best-effort alignment."""
    if (
        not 2 <= len(sentence_keys) <= _MAX_PARTIAL_SENTENCES
        or max(len(subtitle_spoken), len(timed_spoken)) > _MAX_PARTIAL_SPOKEN_CHARS
    ):
        return {}
    candidates: list[tuple[int, int, int]] = []
    for index, key in enumerate(sentence_keys):
        if _unique_occurrence(subtitle_spoken, key) is None:
            continue
        start = _unique_occurrence(timed_spoken, key)
        if start is None:
            continue
        first, after = boundaries.get(start), boundaries.get(start + len(key))
        if first is not None and after is not None and first < after:
            candidates.append((index, first, after))

    # A match cannot cross or overlap any other exact alternative in subtitle
    # order. Drop both sides of an inversion, not an arbitrary winner.
    right_starts = [len(boundaries)] * (len(candidates) + 1)
    for position in range(len(candidates) - 1, -1, -1):
        right_starts[position] = min(right_starts[position + 1], candidates[position][1])
    ranges = {}
    left_end = 0
    for position, (index, first, after) in enumerate(candidates):
        if left_end <= first < after <= right_starts[position + 1]:
            ranges[index] = (first, after)
        left_end = max(left_end, after)
    return ranges


def build_sentence_timings(
    cues: Sequence[Cue],
    words: Sequence[WordTiming],
    rules: SentenceRules,
) -> dict[Cue, tuple[SentenceTiming, ...]]:
    """Map original cue spans to verified whole-sentence windows."""
    if not cues or not words:
        return {}
    # Midpoint ties are retained and checked against neighboring speech per
    # sentence. Positions are sorted even if a provider overlaps word times.
    ordered = sorted(words, key=lambda word: (word[1] + word[2]) / 2)
    midpoints = [(start + end) / 2 for _, start, end in ordered]
    result: dict[Cue, tuple[SentenceTiming, ...]] = {}
    mismatch_batches = recovered_sentences = 0
    here = 0
    while here < len(cues):
        stop = here + 1
        while stop < len(cues) and _joins(cues[stop - 1], cues[stop], rules):
            stop += 1
        batch = cues[here:stop]
        here = stop
        start, end = batch[0][0], batch[-1][1]
        if end <= start or end - start > 30 or len(batch) > 8:
            continue
        first, after = bisect_left(midpoints, start), bisect_left(midpoints, end)
        timed = [(key, ws, we) for text, ws, we in ordered[first:after] if (key := _spoken(text))]
        batch_text = " ".join(cue[2] for cue in batch)
        if not timed:
            continue
        subtitle_spoken = _spoken(batch_text)
        timed_spoken = "".join(item[0] for item in timed)
        complete = subtitle_spoken == timed_spoken
        if not complete:
            mismatch_batches += 1
            if max(len(batch_text), len(timed_spoken)) > _MAX_PARTIAL_SPOKEN_CHARS:
                continue
        boundaries = {0: 0}
        total = 0
        for index, (key, _, _) in enumerate(timed, 1):
            total += len(key)
            boundaries[total] = index
        sentences = split_sentences(batch_text, rules=rules)
        sentence_keys = [_spoken(sentence) for sentence in sentences]
        partial_ranges: dict[int, tuple[int, int]] = {}
        if not complete:
            partial_ranges = _partial_word_ranges(sentence_keys, subtitle_spoken, timed_spoken, boundaries)
            if not partial_ranges:
                continue
        mapped: list[tuple[int, int, str, tuple[float, float]]] = []
        char_position = spoken_position = 0
        for index, (sentence, key) in enumerate(zip(sentences, sentence_keys, strict=True)):
            pos = batch_text.find(sentence, char_position)
            if pos < 0:
                break
            sentence_end = pos + len(sentence)
            char_position = sentence_end
            if complete:
                first_word = boundaries.get(spoken_position)
                spoken_position += len(key)
                last_word = boundaries.get(spoken_position)
                if first_word is None or last_word is None or first_word >= last_word:
                    continue
            else:
                word_range = partial_ranges.get(index)
                if word_range is None:
                    continue
                first_word, last_word = word_range
            left, right = timed[first_word][1], timed[last_word - 1][2]
            before = timed[first_word - 1][2] if first_word else (ordered[first - 1][2] if first else 0.0)
            following = (
                timed[last_word][1]
                if last_word < len(timed)
                else (ordered[after][1] if after < len(ordered) else max(end, right))
            )
            if not complete:
                # Midpoint sorting can hide long overlaps beyond the closest
                # neighbor. A partial recovery must not include unrelated
                # words or clip one of its own words at either endpoint.
                before = max((word[2] for word in timed[:first_word]), default=before)
                following = min((word[1] for word in timed[last_word:]), default=following)
                if any(ws < left or we > right for _, ws, we in timed[first_word:last_word]):
                    continue
            if left < before or right > following or right <= left:
                continue
            window = (max(0.0, left - _MAX_PADDING, before), min(right + _MAX_PADDING, following))
            mapped.append((pos, sentence_end, sentence, window))
            if not complete:
                recovered_sentences += 1
        cue_pos = mapped_pos = 0
        for cue in batch:
            cue_end = cue_pos + len(cue[2])
            while mapped_pos < len(mapped) and mapped[mapped_pos][1] <= cue_pos:
                mapped_pos += 1
            parts: list[SentenceTiming] = []
            for index in range(mapped_pos, len(mapped)):
                pos, sentence_end, sentence, window = mapped[index]
                if pos >= cue_end:
                    break
                intersection = max(cue_pos, pos)
                parts.append(
                    SentenceTiming(
                        sentence,
                        window,
                        intersection - cue_pos,
                        intersection - pos,
                        min(cue_end, sentence_end) - intersection,
                    )
                )
            if parts:
                result[cue] = tuple(parts)
            cue_pos = cue_end + 1
    if mismatch_batches:
        logger.info(
            "Sentence timing: %d cue batches had mismatched speech; verified %d individual sentences in those batches",
            mismatch_batches,
            recovered_sentences,
        )
    return result
