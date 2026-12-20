"""Conservative structural checks for AI-proposed study sentences."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from difflib import SequenceMatcher

from anki_miner.languages.registry import get_profile
from anki_miner.services.reading.example_sentence import is_usable_single_sentence
from anki_miner.services.reading.sentence_splitter import split_sentences

MAX_STUDY_SENTENCE_CHARS = 300
_MAX_SOURCE_CHARS = 4000
_MAX_FORMS = 24
_MAX_FORM_CHARS = 120
_END = re.compile(r"[.!?\u3002\uff01\uff1f\u061f][\x22'\u2019\u201c\u201d\u00bb\u300d\u300f)]*\Z")
_WORDS = re.compile(r"[^\W_]+")
_NUMBERS = re.compile(r"\d+(?:[.,:/-]\d+)*")
_NEGATION = {
    "de": frozenset({"nicht", "nie", "niemals", "kein", "keine", "keinen", "keinem", "keiner", "keines", "ohne"}),
    "en": frozenset({"no", "not", "never", "without"}),
}
_CONNECTORS = frozenset("-'\u2019\u2010\u2011")


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def contains_study_form(text: str, form: str, source_language: str | None) -> bool:
    """Check a literal form, allowing case changes but not substring matches."""
    text, form = _normalize(text).casefold(), _normalize(form).casefold()
    if not form:
        return False

    def clear_edge(position: int, step: int, target_edge: str) -> bool:
        if not 0 <= position < len(text):
            return True
        neighbor = text[position]
        if neighbor in _CONNECTORS and 0 <= position + step < len(text):
            neighbor = text[position + step]
        if not (neighbor.isalnum() or neighbor == "_" or unicodedata.category(neighbor).startswith("M")):
            return True
        if source_language == "ja":
            return unicodedata.name(neighbor, "").startswith("HIRAGANA ") and unicodedata.name(
                target_edge, ""
            ).startswith(("CJK ", "KATAKANA "))
        return False

    return any(
        clear_edge(match.start() - 1, -1, form[0]) and clear_edge(match.end(), 1, form[-1])
        for match in re.finditer(re.escape(form), text)
    )


def study_request_forms(
    source: str, forms: Sequence[str], source_language: str | None,
) -> tuple[str, ...]:
    """Bound and bind requested forms to the actual source before sending."""
    if not 0 < len(forms) <= _MAX_FORMS or len(source) > _MAX_SOURCE_CHARS:
        return ()
    if any(not isinstance(form, str) or not 0 < len(form) <= _MAX_FORM_CHARS for form in forms):
        return ()
    normalized = tuple(dict.fromkeys(_normalize(form) for form in forms))
    if not all(form and contains_study_form(source, form, source_language) for form in normalized):
        return ()
    return normalized


def validated_study_sentence(
    value: object,
    source_language: str | None,
    required_forms: Sequence[str] = (),
    *,
    source_text: str | None = None,
    allow_verbatim_substring: bool = True,
) -> str | None:
    """Reject malformed, out-of-scope, or implausibly divergent study text.

    The similarity gate is conservative, not proof of semantic equivalence.
    The accepted result is a suggestion, never a replacement for source evidence.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if (
        not text
        or len(text) > MAX_STUDY_SENTENCE_CHARS
        or any(unicodedata.category(char).startswith("C") for char in text)
        or any(marker in text for marker in ("<", ">", "[", "]", "\x60", "**", "__", "://"))
        or _END.search(text) is None
        or not all(contains_study_form(text, form, source_language) for form in required_forms)
    ):
        return None

    try:
        rules = get_profile(source_language).sentence_rules if source_language else None
    except ValueError:
        rules = None
    if len(split_sentences(text, rules=rules)) != 1:
        return None

    if source_text is not None:
        if len(source_text) > _MAX_SOURCE_CHARS or _normalize(text) == _normalize(source_text):
            return None
        # A trimmed complete segment and small edits are allowed. Reject
        # newly invented numbers and sentences with mostly new vocabulary.
        numbers = _NUMBERS.findall(text)
        source_numbers = _NUMBERS.findall(source_text)
        if set(numbers) - set(source_numbers):
            return None
        normalized_text = _normalize(text).casefold()
        normalized_source = _normalize(source_text).casefold()
        # A verbatim trimmed segment may omit numbers present elsewhere in
        # the source unit. A rewrite must preserve the quantities and basic
        # negative polarity it was given instead of silently changing them.
        verbatim = allow_verbatim_substring and contains_study_form(
            normalized_source, normalized_text.rstrip(".!?\u3002\uff01\uff1f"), source_language,
        )
        words = _WORDS.findall(normalized_text)
        original = _WORDS.findall(normalized_source)
        negation = _NEGATION.get((source_language or "").lower().partition("-")[0])
        if negation is None:
            # An apparent substring can remove a qualifying clause or change
            # question punctuation. Without a local polarity guard, trust only
            # a complete, unchanged sentence as cut by the source splitter.
            verbatim = any(_normalize(part) == _normalize(text) for part in split_sentences(source_text, rules=rules))
            if not verbatim:
                return None
        elif not verbatim and (
            numbers != source_numbers or negation.intersection(words) != negation.intersection(original)
        ):
            return None
        if not words:
            return None
        aligned = sum(match.size for match in SequenceMatcher(None, original, words, autojunk=False).get_matching_blocks())
        if aligned * 5 < len(words) * 3:
            return None
    return text


def validated_phrase_study_sentence(
    value: object, language: str, forms: Sequence[str], *, source_text: str,
) -> str | None:
    """A fragment made into a sentence may not drop the context's quantities or polarity."""
    clean = validated_study_sentence(
        value, language, forms, source_text=source_text, allow_verbatim_substring=False,
    )
    return clean if clean and is_usable_single_sentence(clean, language) else None
