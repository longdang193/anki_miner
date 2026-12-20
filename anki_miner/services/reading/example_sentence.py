"""Conservative source-sentence boundaries for learner example recommendations."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import TYPE_CHECKING

from anki_miner.languages.registry import get_profile
from anki_miner.services.reading.sentence_splitter import split_sentences

if TYPE_CHECKING:
    from anki_miner.languages.profile import SentenceRules

_MAX_SOURCE_CHARS = 4000
_SENTENCE_END = re.compile(r"[.!?\u3002\uff01\uff1f\u061f][\x22'\u2019\u201c\u201d\u00bb\u300d\u300f)]*\Z")
_MARKUP = re.compile(r"(?m)^\s*(?:#{1,6}\s|[>*]\s|[-+]\s|\d+[.)]\s|[\u2022\u25aa]\s)")
_INLINE_BULLET = re.compile(r"(?:\s|^)[\u2022\u25aa](?:\s|$)")
_GERMAN_QUESTION_START = re.compile(
    r"(?<!\S)(?:Wie|Was|Wer|Wen|Wem|Wo(?:her|hin|mit|bei|f\u00fcr|nach)?|Wann|Warum|Wieso|Weshalb)"
    r"\s+(?:darf|d\u00fcrfen|hat|haben|ist|sind|kann|k\u00f6nnen|mag|muss|m\u00fcssen|"
    r"soll|sollen|sollte|sollten|war|waren|wird|werden|wurde|wurden|will|wollen|geht|geht's|"
    r"bedeutet|hei\u00dft|funktioniert|steht|liegt|kommt|gibt)\b"
)
_GERMAN_HEADLINE_CLAUSE = re.compile(
    r"\b(?:war|waren|ist|sind|hat|haben|wird|werden|wurde|wurden|"
    r"fragt|fragen|fragte|fragten|sagt|sagen|sagte|sagten|meinte|meinten)\b",
    re.IGNORECASE,
)
_CATALOG_TAIL = r"(?:u\.\s*v\.\s*m\.|u\.\s*a\.|usw\.|usf\.|etc\.)"
_CATALOG_RESTART = re.compile(_CATALOG_TAIL + r"\s+(?=[A-Z\u00c4\u00d6\u00dc])")
_CATALOG_ITEM = r"[^\W\d_]+(?:e|en|er|es)\s+[A-Z\u00c4\u00d6\u00dc][^\W\d_]*"
_GERMAN_CATALOG = re.compile(
    rf"{_CATALOG_ITEM}(?:(?:\s*,\s*|\s+(?:und\s+)?){_CATALOG_ITEM}){{1,}}"
    rf"(?:\s*,?\s*{_CATALOG_TAIL}|\s*[.!?])?",
)

# A flattened rental ad can join the rate field directly to a separate
# optional-services clause. Require both the listing context and a finite
# modal-passive restart, not just a price anywhere inside ordinary prose.
_GERMAN_RENTAL_RATE = re.compile(
    r"\bab\s+[0-9][0-9.,]*\s*€\s+(?:im|pro)\s+Monat\s+"
)
_GERMAN_RENTAL_SERVICE_CLAUSE = re.compile(
    r"[A-ZÄÖÜ][^\W\d_]*\s+können\s+[^\W\d_]+\s+werden(?=[,.!?\s])"
)


def _language_rules(language: str) -> SentenceRules | None:
    try:
        return get_profile(language).sentence_rules
    except ValueError:
        return None


def _is_catalog(text: str) -> bool:
    return _GERMAN_CATALOG.fullmatch(text) is not None


def _heading_prefix(prefix: str) -> bool:
    prefix = prefix.strip()
    if not prefix or len(prefix) > 100 or not 1 <= len(prefix.split()) <= 8:
        return False
    if prefix.endswith(":"):
        return True
    # Without a delimiter, only detach a short noun-phrase-style heading,
    # not a preceding normal clause or a comma-joined subordinate question.
    return not any(char in prefix for char in ".,;!?") and _GERMAN_HEADLINE_CLAUSE.search(prefix) is None


def _german_heading_question_seam(text: str) -> int | None:
    if _SENTENCE_END.search(text) and "?" in text:
        for match in _GERMAN_QUESTION_START.finditer(text):
            if match.start() and _heading_prefix(text[: match.start()]):
                return match.start()
    return None


def _german_flattened_ranges(text: str) -> Iterator[tuple[int, int]]:
    """Recognize only strongly signaled seams in flattened German reading units."""
    for match in _CATALOG_RESTART.finditer(text):
        marker_end = match.end()
        if _is_catalog(text[:marker_end].rstrip()):
            # A catalog ending in u.v.m. is not a sentence. The independent
            # following sale line can still be an authentic example.
            yield marker_end, len(text)
            return
    if "Mietdauer " in text:
        for rate in _GERMAN_RENTAL_RATE.finditer(text):
            if "Mietdauer " in text[:rate.start()] and _GERMAN_RENTAL_SERVICE_CLAUSE.match(text, rate.end()):
                yield rate.end(), len(text)
                return
    seam = _german_heading_question_seam(text)
    if seam is not None:
        yield seam, len(text)
        return
    yield 0, len(text)


def _trim(text: str, left: int, right: int) -> tuple[int, int]:
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    return left, right


def _sentence_ranges(text: str, rules: SentenceRules | None) -> Iterator[tuple[int, int]]:
    cursor = 0
    for part in split_sentences(text, rules=rules):
        left = text.find(part, cursor)
        if left < 0:
            # A future splitter transformation must not invent authentic text.
            return
        right = left + len(part)
        cursor = right
        yield _trim(text, left, right)


def _eligible(text: str, language: str, rules: SentenceRules | None) -> bool:
    if (
        not text
        or _MARKUP.search(text) is not None
        or _INLINE_BULLET.search(text) is not None
        or not any(char.isalpha() for char in text)
    ):
        return False
    closes_sentence = _SENTENCE_END.search(text) is not None
    if not closes_sentence and rules is not None:
        closes_sentence = text.rstrip("".join(rules.closers))[-1:] in rules.terminators
    return closes_sentence and (language != "de" or not _is_catalog(text))


def usable_source_sentence_span(
    text: str, target_start: int, target_end: int, language: str, *, max_chars: int = 300
) -> tuple[int, int] | None:
    """Find one complete, unmodified source sentence covering the exact target span.

    No fuzzy search or model edits: offsets always refer into the original
    source string. Reject a list or heading when no independent sentence
    contains that occurrence, even if another segment repeats the same word.
    """
    if not 0 <= target_start < target_end <= len(text) <= _MAX_SOURCE_CHARS or max_chars <= 0:
        return None
    rules = _language_rules(language)
    for begin, end in _sentence_ranges(text, rules):
        if not begin <= target_start < target_end <= end:
            continue
        chunk = text[begin:end]
        pieces = _german_flattened_ranges(chunk) if language == "de" else ((0, len(chunk)),)
        for left, right in pieces:
            left, right = _trim(text, begin + left, begin + right)
            if (
                left <= target_start < target_end <= right
                and right - left <= max_chars
                and _eligible(text[left:right], language, rules)
            ):
                return left, right
    return None


def is_detached_heading_target(text: str, target_start: int, target_end: int, language: str) -> bool:
    """True only for exact evidence wholly before a recognized German question seam."""
    if language != "de" or "?" not in text or not 0 <= target_start < target_end <= len(text) <= _MAX_SOURCE_CHARS:
        return False
    rules = _language_rules(language)
    for begin, end in _sentence_ranges(text, rules):
        if begin <= target_start < target_end <= end:
            seam = _german_heading_question_seam(text[begin:end])
            return (
                seam is not None
                and target_end <= begin + seam
                and _eligible(text[begin + seam:end], language, rules)
            )
    return False


def is_usable_single_sentence(text: str, language: str, *, max_chars: int = 300) -> bool:
    """Do not accept a flattened block as generated text or silently trim it."""
    left, right = _trim(text, 0, len(text))
    first_word = re.search(r"[^\W_]", text[left:right])
    if first_word is None:
        return False
    anchor = left + first_word.start()
    return usable_source_sentence_span(text, anchor, anchor + 1, language, max_chars=max_chars) == (left, right)
