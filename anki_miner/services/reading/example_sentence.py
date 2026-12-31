"""Conservative source-sentence boundaries for learner example recommendations."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING

from anki_miner.languages.registry import get_profile
from anki_miner.services.reading.sentence_splitter import looks_like_german_clause_restart, split_sentences

if TYPE_CHECKING:
    from anki_miner.languages.profile import SentenceRules
    from anki_miner.languages.token import LanguageToken

_MAX_SOURCE_CHARS = 4000
_MAX_SENTENCE_SCAN_CHARS = 16_384
_PARAGRAPH_BREAK = re.compile(r"\r?\n[ \t]*\r?\n")
_LIST_MARKER = re.compile(r"[ \t]*(?:[-+*\u2022\u25aa])[ \t]+")
# Extra positive openings for cases where structure, not punctuation alone,
# must justify selection. Keep the vocabulary high precision; an arbitrary
# noun or adverb ending in "-en" is not proof of a finite predicate.
_GERMAN_PRONOUN_CLAUSE = re.compile(
    r"^(?:Ich|Du|Er|Sie|Es|Wir|Ihr)\s+(?:"
    r"bin|bist|seid|habe|hast|habt|hat|haben|hatte|hatten|kann|kannst|k\u00f6nnen|"
    r"muss|musst|m\u00fcssen|will|willst|wollen|soll|sollen|darf|d\u00fcrfen|"
    r"kaufen|verkaufen|gehen|kommen|bleiben|sehen|machen|finden|brauchen"
    r")\s+\S"
)
_ENGLISH_FINITE_START = re.compile(
    r"^(?:I|You|He|She|It|We|They)\s+(?:am|is|are|has|have|was|were|had|can|could|will|would|"
    r"shall|should|must|do|does|did)\s+\S"
)
# A name-like subject can also start a complete clause. Capitalization is
# only a hint: require an explicit finite form and a predicate after it.
_ENGLISH_SUBJECT_PART = r"[^\W\d_][^\W\d_]*(?:['\u2019-][^\W\d_]+)*"
_ENGLISH_NAMED_FINITE_START = re.compile(
    rf"^(?P<subject>{_ENGLISH_SUBJECT_PART}(?:[ \t]+{_ENGLISH_SUBJECT_PART}){{0,2}})"
    r"[ \t]+(?:is|are|was|were|has|have|had)[ \t]+[^\W_]"
)
_ENGLISH_DEPENDENT_OPENINGS = frozenset(
    {
        "after",
        "although",
        "as",
        "because",
        "before",
        "even",
        "if",
        "since",
        "though",
        "unless",
        "until",
        "when",
        "where",
        "whether",
        "while",
    }
)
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
    rf"{_CATALOG_ITEM}(?:(?:\s*,\s*|\s+(?:und\s+)?){_CATALOG_ITEM}){{1,}}" rf"(?:\s*,?\s*{_CATALOG_TAIL}|\s*[.!?])?",
)
# Narrow nominal comma-list form: e.g. noun + postposed adjective, followed
# by adjective/noun fields. Never reject a clause solely because it has commas.
_GERMAN_NOMINAL_FIELD = (
    rf"(?:{_CATALOG_ITEM}|[A-Z\u00c4\u00d6\u00dc][^\W\d_]*\s+"
    r"[a-z\u00e4\u00f6\u00fc][^\W\d_]*(?:bar|lich|ig|isch|los|sam|frei|voll))"
)
_GERMAN_NOMINAL_LIST = re.compile(rf"{_GERMAN_NOMINAL_FIELD}(?:\s*,\s*{_GERMAN_NOMINAL_FIELD}){{1,}}[.!?]?")


# A period in a street abbreviation can leave the house number and postcode
# attached to the following exercise prompt. Require the complete address
# suffix at the start of the chunk and a formal finite clause restart.
_GERMAN_ADDRESS_RESTART = re.compile(
    r"^[0-9]{1,5}[a-z]?\s*\u00b7\s*[0-9]{5}\s+"
    r"[A-ZÄÖÜ][^\W\d_]*(?:-[A-ZÄÖÜ][^\W\d_]*)*"
    r"(?:\s+(?:am|im|an der|an den)\s+[A-ZÄÖÜ][^\W\d_]*)?\s+"
    r"(?=Sie\s+(?:haben|hatten|sind|waren|werden|wurden|können|müssen|sollen|möchten|wollen)\b)"
)

# A flattened rental ad can join the rate field directly to a separate
# optional-services clause. Require both the listing context and a finite
# modal-passive restart, not just a price anywhere inside ordinary prose.
_GERMAN_RENTAL_RATE = re.compile(r"\bab\s+[0-9][0-9.,]*\s*€\s+(?:im|pro)\s+Monat\s+")
_GERMAN_RENTAL_SERVICE_CLAUSE = re.compile(r"[A-ZÄÖÜ][^\W\d_]*\s+können\s+[^\W\d_]+\s+werden(?=[,.!?\s])")

# Corroborated feature strips: material and design headers, followed by a
# delivery duration, a separate guarantee field and a formal call to action.
# Never infer a field boundary from title casing or a digit on its own.
_FEATURE_MATERIAL = re.compile(r"(?<!\S)[A-ZÄÖÜ][^\W\d_]*\s+(?:Papier|Einbände|Materialien)\b")
_FEATURE_DESIGN = re.compile(r"(?<!\S)[A-ZÄÖÜ][^\W\d_]*\s+(?:Gestaltung|Bearbeitung|Bestellung)\b")
_FEATURE_DELIVERY = re.compile(
    r"(?<!\S)(?:[A-ZÄÖÜ][^\W\d_]*\s+)?(?:Lieferung|Versand)\s+"
    r"(?:nicht\s+)?innerhalb\s+von\s+[0-9]+\s+(?:Stunden|Tagen|Wochen)\s+"
    r"(?=[0-9]{1,3}\s*%\s+Zufriedenheitsgarantie\b)"
)
_FEATURE_CTA = re.compile(r"(?<!\S)(?:Gestalten|Erstellen|Bestellen|Entdecken)\s+Sie\b")
_FEATURE_PROSE = re.compile(r"\b(?:ist|sind|war|waren|hat|haben|wird|werden|und\s+(?:wir|Sie))\b")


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


def _feature_strip_ranges(text: str) -> tuple[tuple[int, int], ...]:
    if "Zufriedenheitsgarantie" not in text:
        return ()
    materials = tuple(_FEATURE_MATERIAL.finditer(text))
    designs = tuple(_FEATURE_DESIGN.finditer(text))
    deliveries = tuple(_FEATURE_DELIVERY.finditer(text))
    calls = tuple(_FEATURE_CTA.finditer(text))
    if not len(materials) == len(designs) == len(deliveries) == len(calls) == 1:
        return ()
    material, design, delivery, call = materials[0], designs[0], deliveries[0], calls[0]
    if not 0 < material.start() < design.start() < delivery.start() < delivery.end() < call.start():
        return ()
    # The rendered feature block has no preceding prose sentence or clause
    # punctuation. In particular do not cut inside a normal qualified claim.
    prefix = text[: call.start()]
    if re.search(r"[.,;!?]", prefix) or _FEATURE_PROSE.search(prefix):
        return ()
    guarantee = text[delivery.end() : call.start()]
    if not re.fullmatch(
        r"[0-9]{1,3}\s*%\s+Zufriedenheitsgarantie(?:\s+und\s+(?:[0-9]{1,2}/[0-9]{1,2}\s+)?Kundenservice)?\s+", guarantee
    ):
        return ()
    if not _SENTENCE_END.search(text):
        return ()
    boundaries = (0, material.start(), design.start(), delivery.start(), delivery.end(), call.start(), len(text))
    return tuple(zip(boundaries[:-1], boundaries[1:], strict=True))


def german_feature_field_span(text: str, target_start: int, target_end: int) -> tuple[int, int] | None:
    """Return exact scope for a citation in a recognized flattened feature field."""
    if not 0 <= target_start < target_end <= len(text) <= _MAX_SOURCE_CHARS:
        return None
    for start, end in _feature_strip_ranges(text):
        start, end = _trim(text, start, end)
        if start <= target_start < target_end <= end:
            return start, end
    return None


def _german_flattened_ranges(text: str) -> Iterator[tuple[int, int]]:
    """Recognize only strongly signaled seams in flattened German reading units."""
    if address := _GERMAN_ADDRESS_RESTART.match(text):
        yield address.end(), len(text)
        return
    if fields := _feature_strip_ranges(text):
        yield from fields
        return
    for match in _CATALOG_RESTART.finditer(text):
        marker_end = match.end()
        if _is_catalog(text[:marker_end].rstrip()):
            # A catalog ending in u.v.m. is not a sentence. The independent
            # following sale line can still be an authentic example.
            yield marker_end, len(text)
            return
    if "Mietdauer " in text:
        for rate in _GERMAN_RENTAL_RATE.finditer(text):
            if "Mietdauer " in text[: rate.start()] and _GERMAN_RENTAL_SERVICE_CLAUSE.match(text, rate.end()):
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


def bounded_study_source_range(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Return a bounded scan scope; never treat an arbitrary cutoff as a boundary."""
    if not 0 <= start < end <= len(text):
        return None
    if len(text) <= _MAX_SENTENCE_SCAN_CHARS:
        return 0, len(text)
    # A shorter paragraph inside a long unit is safe only when its edges
    # really exist. Do not recover text by chopping off unseen conditions.
    half = _MAX_SENTENCE_SCAN_CHARS // 2
    left = 0 if start <= half else -1
    for boundary in _PARAGRAPH_BREAK.finditer(text, max(0, start - half), start):
        left = boundary.end()
    right_limit = min(len(text), end + half)
    next_break = _PARAGRAPH_BREAK.search(text, end, right_limit)
    right = next_break.start() if next_break else len(text) if right_limit == len(text) else -1
    if left < 0 or right < 0:
        return None
    return (left, right) if right - left <= _MAX_SENTENCE_SCAN_CHARS else None


def has_english_lexical_clause(tokens: Iterable[LanguageToken]) -> bool:
    """Require an explicit subject followed by a tagged finite lexical verb.

    Suffixes are not evidence: "meets" may be a plural noun in an agenda.
    Use the installed English tagger's context-sensitive finite tags instead.
    """
    subject_head = frozenset({"NOUN", "PROPN", "PRON"})
    subject_pos = subject_head | {"DET", "ADJ", "NUM"}
    previous = ""
    for token in tokens:
        pos = token.feature.pos1
        if pos == "VERB":
            return (
                previous in subject_head
                and token.feature.pos2 in {"VBD", "VBP", "VBZ"}
                and token.feature.lemma.casefold() not in {"be", "do", "have"}
            )
        if pos not in subject_pos:
            return False
        previous = pos
    return False


def _positive_clause_start(
    text: str,
    language: str,
    english_lexical_evidence: Callable[[str], bool] | None = None,
) -> bool:
    if language == "de":
        return looks_like_german_clause_restart(text, require_third_word=False) or bool(
            _GERMAN_PRONOUN_CLAUSE.match(text)
        )
    if language != "en":
        return False
    if _ENGLISH_FINITE_START.match(text):
        return True
    match = _ENGLISH_NAMED_FINITE_START.match(text)
    if text.split(maxsplit=1)[0].casefold() in _ENGLISH_DEPENDENT_OPENINGS or _ends_in_unfinished_word(text, language):
        return False
    if match is not None and all(part[0].isupper() for part in match["subject"].split()):
        return True
    return english_lexical_evidence is not None and english_lexical_evidence(text)


def source_list_item_span(text: str, target_start: int, target_end: int) -> tuple[int, int] | None:
    """Find the exact body of a single unordered list line, whether usable or not."""
    if not 0 <= target_start < target_end <= len(text) <= _MAX_SENTENCE_SCAN_CHARS:
        return None
    line_left = text.rfind("\n", 0, target_start) + 1
    line_right = text.find("\n", target_end)
    line_right = len(text) if line_right == -1 else line_right
    prefix = _LIST_MARKER.match(text, line_left, line_right)
    if not prefix or prefix.end() > target_start:
        return None
    left, right = _trim(text, prefix.end(), line_right)
    return (left, right) if left <= target_start < target_end <= right else None


def independent_list_item_span(
    text: str,
    target_start: int,
    target_end: int,
    language: str,
    *,
    max_chars: int = 300,
    english_lexical_evidence: Callable[[str], bool] | None = None,
) -> tuple[int, int] | None:
    """Detach a single attested list line only when its body is a complete clause."""
    span = source_list_item_span(text, target_start, target_end)
    if span is None:
        return None
    left, right = span
    item = text[left:right]
    if (
        len(item) <= max_chars
        and _positive_clause_start(item, language, english_lexical_evidence)
        and is_usable_single_sentence(item, language, max_chars=max_chars)
    ):
        return left, right
    return None


# Common connectors that cannot close an independent unpunctuated turn.
# This is a conservative veto, not a completeness or grammar proof.
_UNFINISHED_TURN_ENDS = {
    "de": frozenset({"aber", "auf", "dass", "für", "im", "in", "mit", "oder", "und", "von", "weil", "wenn", "zu"}),
    "en": frozenset(
        {"a", "an", "and", "because", "but", "for", "from", "if", "in", "of", "or", "that", "the", "to", "with"}
    ),
}


def _ends_in_unfinished_word(text: str, language: str) -> bool:
    words = text.rstrip(".!?\u3002\uff01\uff1f\u061f\x22'\u2019\u201c\u201d\u00bb)]").rsplit(maxsplit=1)
    return bool(words and words[-1].casefold() in _UNFINISHED_TURN_ENDS.get(language, ()))


def is_usable_timed_turn(
    text: str,
    language: str,
    *,
    max_chars: int = 300,
    english_lexical_evidence: Callable[[str], bool] | None = None,
) -> bool:
    """A timing-attested turn still needs independent clause evidence."""
    clean = text.strip()
    rules = _language_rules(language)
    if (
        not clean
        or len(clean) >= max_chars
        or _SENTENCE_END.search(clean)
        or clean.endswith((",", ";", ":", "-", "\u2013", "\u2014", "\u2026"))
        or _ends_in_unfinished_word(clean, language)
        or not _positive_clause_start(clean, language, english_lexical_evidence)
        or len(split_sentences(clean, rules=rules)) != 1
    ):
        return False
    # Punctuation is supplied only to the syntax check, never the source quote.
    return is_usable_single_sentence(clean + ".", language, max_chars=max_chars)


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
    return closes_sentence and (language != "de" or not (_is_catalog(text) or _GERMAN_NOMINAL_LIST.fullmatch(text)))


def usable_source_sentence_span(
    text: str, target_start: int, target_end: int, language: str, *, max_chars: int = 300
) -> tuple[int, int] | None:
    """Find one complete, unmodified source sentence covering the exact target span.

    No fuzzy search or model edits: offsets always refer into the original
    source string. Reject a list or heading when no independent sentence
    contains that occurrence, even if another segment repeats the same word.
    """
    bounded = bounded_study_source_range(text, target_start, target_end)
    if bounded is None or max_chars <= 0:
        return None
    scan_start, scan_end = bounded
    text = text[scan_start:scan_end]
    target_start, target_end = target_start - scan_start, target_end - scan_start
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
                return scan_start + left, scan_start + right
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
                seam is not None and target_end <= begin + seam and _eligible(text[begin + seam : end], language, rules)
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
