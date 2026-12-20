"""Conservative structural checks for AI-proposed study sentences."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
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
_GERMAN_QUANTITY_OPERATORS = r"bis zu|mehr als|weniger als"
_GERMAN_QUALIFIED_NUMBER = re.compile(
    rf"\b(?P<qualifier>{_GERMAN_QUANTITY_OPERATORS})\s+(?P<number>{_NUMBERS.pattern})"
)
# Common quantity units have explicit aliases. Do not treat every noun
# following a number as a unit: an ordinary rephrasing may change that word.
_GERMAN_UNIT_TOKEN = re.compile(r"\s*([%€$£]|[^\W\d_]+(?:[-/][^\W\d_]+)?)")
_GERMAN_UNIT_ALIASES = {
    alias: unit
    for unit, names in (
        ("eur", "€ eur euro"),
        ("dollar", "$ dollar"),
        ("usd", "usd us-dollar"),
        ("gbp", "£ gbp"),
        ("chf", "chf franken"),
        ("%", "% prozent"),
        ("percentage-point", "prozentpunkt prozentpunkte prozentpunkten"),
        ("second", "s sekunde sekunden"),
        ("minute", "min minute minuten"),
        ("hour", "h stunde stunden"),
        ("day", "tag tage tagen"),
        ("week", "woche wochen"),
        ("month", "monat monate monaten"),
        ("year", "jahr jahre jahren"),
        ("mm", "mm millimeter millimetern"),
        ("cm", "cm zentimeter zentimetern"),
        ("m", "m meter metern"),
        ("km", "km kilometer kilometern"),
        ("g", "g gramm"),
        ("kg", "kg kilogramm kilogrammen"),
        ("t", "t tonne tonnen"),
        ("ml", "ml milliliter millilitern"),
        ("l", "l liter litern"),
        ("km/h", "km/h stundenkilometer stundenkilometern"),
    )
    for alias in names.split()
}
_NEGATION = {
    "de": frozenset({"nicht", "nie", "niemals", "kein", "keine", "keinen", "keinem", "keiner", "keines", "ohne"}),
    "en": frozenset({"no", "not", "never", "without"}),
}
# These words change the circumstances, exception, or scope of a claim.
# Check order as well as presence: "only if" is not "if only".
_OPERATORS = {
    "de": re.compile(
        r"\b(?:es sei denn|unter der voraussetzung|im falle|wenn|falls|sofern|soweit|solange|ob|oder|entweder|"
        rf"ausser|ausgenommen|nur|ausschliesslich|lediglich|erst|mindestens|höchstens|{_GERMAN_QUANTITY_OPERATORS})\b"
    ),
    "en": re.compile(
        r"\b(?:provided that|on condition that|as long as|if|unless|except|until|only|whether|or|"
        r"solely|at least|at most)\b"
    ),
}
_FOCUS_OPERATORS = frozenset({"nur", "erst", "ausschliesslich", "lediglich", "only", "solely"})
_CONNECTORS = frozenset("-'\u2019\u2010\u2011")


def _operator_signature(text: str, pattern: re.Pattern[str]) -> tuple[tuple[str, str], ...]:
    signature: list[tuple[str, str]] = []
    for match in pattern.finditer(text):
        operator = match.group()
        focused = _WORDS.search(text, match.end()) if operator in _FOCUS_OPERATORS else None
        signature.append((operator, focused.group() if focused is not None else ""))
    return tuple(signature)


def _german_quantity_signature(text: str) -> tuple[tuple[int, str, str, str], ...]:
    """Bind the qualifier to the nearby numeral's position, value and known unit."""
    qualifiers = {
        match.start("number"): match.group("qualifier")
        for match in _GERMAN_QUALIFIED_NUMBER.finditer(text)
    }
    if not qualifiers:
        return ()
    result: list[tuple[int, str, str, str]] = []
    for index, number in enumerate(_NUMBERS.finditer(text)):
        if (qualifier := qualifiers.get(number.start())) is None:
            continue
        result.append((index, qualifier, number.group(), _german_quantity_unit(text, number.end())))
    return tuple(result)


def _german_quantity_unit(text: str, offset: int) -> str:
    token = _GERMAN_UNIT_TOKEN.match(text, offset)
    return _GERMAN_UNIT_ALIASES.get(token.group(1), "") if token else ""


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


def _likely_ocr_vowel_pair(actual: str, expected: str) -> bool:
    """A deliberately narrow correction, not fuzzy acceptance of evidence."""
    if len(actual) != len(expected) or len(expected) < 7 or not actual.isalpha() or not expected.isalpha():
        return False
    edits = [i for i, (left, right) in enumerate(zip(actual, expected, strict=True)) if left != right]
    if len(edits) != 2 or edits[0] < 1 or edits[1] >= len(actual) - 2 or edits[1] != edits[0] + 1:
        return False
    start, stop = edits[0], edits[1] + 1
    # Only an isolated doubled-vowel confusion inside a vowel sequence.
    # An ordinary doubled vowel before a consonant (e.g. Moor/Meer) is not
    # evidence of OCR. Never infer arbitrary inflection or lexical edits.
    return (
        actual[start:stop] in {"aa", "oo"} and expected[start:stop] == "ee"
        and actual[stop] in "aeiouäöü"
    )


def project_phrase_study_target(
    source: str, start: int, end: int, canonical: str, language: str,
) -> tuple[str, tuple[str, ...]] | None:
    """Derive reply requirements from exact evidence, separate from the immutable citation."""
    if language != "de" or not 0 <= start < end <= len(source) <= _MAX_SOURCE_CHARS:
        return None
    target = _normalize(canonical).casefold()
    words = target.split()
    if (
        not 2 <= len(words) <= _MAX_FORMS or not any(word.isalpha() for word in words)
        or any(not (word.isalpha() or re.fullmatch(r"[0-9]+", word)) for word in words)
    ):
        return None
    citation = source[start:end]
    if contains_study_form(citation, target, language):
        return source, (_normalize(canonical),)

    original = citation.casefold()
    missing = [word for word in words if not contains_study_form(original, word, language)]
    corrected = source
    if missing:
        # A predicative dictionary form can finish with "sein". The surface
        # can instead have a finite verb, or omit it in a damaged fragment.
        without_infinitive = [word for word in missing if word != "sein"] if words[-1] == "sein" else missing
        if len(without_infinitive) != 1 or len(words) - len(missing) < 3:
            return None
        expected = without_infinitive[0]
        if (
            expected in _NEGATION["de"] or _OPERATORS["de"].fullmatch(expected)
            or contains_study_form(source, expected, language)
        ):
            return None
        matches = [
            token for token in _WORDS.finditer(citation)
            if _likely_ocr_vowel_pair(token.group().casefold(), expected)
        ]
        if len(matches) != 1:
            return None
        token = matches[0]
        actual = token.group()
        if sum(1 for match in _WORDS.finditer(source) if match.group().casefold() == actual.casefold()) != 1:
            return None
        replacement = expected.capitalize() if actual[0].isupper() else expected
        if len(replacement) != len(actual):
            return None
        left, right = start + token.start(), start + token.end()
        corrected = source[:left] + replacement + source[right:]
        citation = corrected[start:end]
        if "sein" in missing and words[-1] == "sein":
            words = words[:-1]

    # Maximal attested canonical runs (e.g. "ins Blaue" and "fahren") can
    # bind a normalized example even if the verb moves out of the citation's
    # original position. Require at least one multiword anchor.
    forms: list[str] = []
    position = 0
    while position < len(words):
        limit = len(words)
        while limit > position:
            form = " ".join(words[position:limit])
            if contains_study_form(citation, form, language):
                occurrence = re.search(re.escape(form), _normalize(citation), flags=re.IGNORECASE)
                forms.append(occurrence.group() if occurrence is not None else form)
                position = limit
                break
            limit -= 1
        else:
            return None
    requested = study_request_forms(corrected, tuple(forms), language)
    return (corrected, requested) if any(" " in form for form in requested) else None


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
        language = (source_language or "").lower().partition("-")[0]
        negation = _NEGATION.get(language)
        operators = _OPERATORS.get(language)
        operators_changed = (
            operators is not None
            and _operator_signature(normalized_text, operators) != _operator_signature(normalized_source, operators)
        )
        quantity_scope_changed = (
            language == "de"
            and _german_quantity_signature(normalized_text) != _german_quantity_signature(normalized_source)
        )
        # A substring is not enough: a limit, condition, or focus operator
        # may govern it from just outside the trimmed text. Only a splitter-
        # attested whole sentence may omit operators from other sentences.
        if (
            (operators_changed or quantity_scope_changed)
            and (not verbatim or not any(
                _normalize(part) == _normalize(text) for part in split_sentences(source_text, rules=rules)
            ))
        ):
            return None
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


# Common function words may move when a fragment becomes a complete sentence.
# This is intentionally a small list, not a part-of-speech dictionary.
_REPAIR_FUNCTION_WORDS = frozenset({
    "aber", "also", "auch", "eine", "einen", "einem", "einer", "eines",
    "dieser", "diese", "diesem", "diesen", "dieses",
    "sind", "sein", "wird", "werden", "wurde", "wurden", "haben", "hatte", "hatten", "hätte", "hätten",
    "kann", "können", "konnte", "konnten", "muss", "müssen", "musste", "mussten",
    "soll", "sollen", "sollte", "sollten", "möchte", "möchten", "will", "wollen", "würde", "würden",
    "with", "from", "this", "that", "these", "those", "have", "been", "were", "would",
    "shall", "should", "could", "might", "your", "their",
})


# Deliberately contrast only clear origin/destination markers. Compare them on
# the same retained dependent, not by global token count: a clause can mention
# both the origin and destination, and "to" can be added as an infinitive marker.
_REPAIR_ORIGINS = {"en": frozenset({"from"}), "de": frozenset({"von", "vom"})}
_REPAIR_DESTINATIONS = {
    "en": frozenset({"to", "toward", "towards"}),
    "de": frozenset({"an", "ans", "zu", "zum", "zur"}),
}
# Bare "to"/"zu" can introduce an infinitive, not a destination.
_POSSIBLE_INFINITIVE_MARKERS = frozenset({"to", "zu"})
_REPAIR_ARTICLES = {
    "en": frozenset({"a", "an", "the", "my", "your", "his", "her", "its", "our", "their"}),
    "de": frozenset({"der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einer", "einem", "eines"}),
}


def _repair_direction_roles(
    text: str, tokens: Sequence[re.Match[str]], language: str, retained: set[str],
) -> dict[str, tuple[str, bool]]:
    """Record a role and whether its marker identifies a nominal phrase."""
    origins = _REPAIR_ORIGINS.get(language, frozenset())
    destinations = _REPAIR_DESTINATIONS.get(language, frozenset())
    articles = _REPAIR_ARTICLES.get(language, frozenset())
    roles: dict[str, tuple[str, bool]] = {}
    for idx, token in enumerate(tokens[:-1]):
        marker = token.group()
        if marker not in origins and marker not in destinations:
            continue
        after = idx + 1
        if not text[token.end():tokens[after].start()].isspace():
            continue
        has_determiner = tokens[after].group() in articles
        if has_determiner:
            after += 1
            if after == len(tokens) or not text[tokens[after - 1].end():tokens[after].start()].isspace():
                continue
        if (dependent := tokens[after].group()) in retained:
            roles[dependent] = (
                "origin" if marker in origins else "destination",
                has_determiner or marker not in _POSSIBLE_INFINITIVE_MARKERS,
            )
    return roles


def validated_selected_study_sentence(
    value: object, language: str, forms: Sequence[str], *, source_text: str,
) -> str | None:
    """Reject clear lexical rearrangements before defaulting to a selected-word repair.

    Preserving shared anchors is necessary for our conservative auto-apply path,
    not proof of semantic equivalence. Added grammar does not affect that order.
    """
    clean = validated_phrase_study_sentence(value, language, forms, source_text=source_text)
    if clean is None:
        return None
    original_text = _normalize(source_text).casefold()
    revised_text = _normalize(clean).casefold()
    base_language = language.lower().partition("-")[0]
    if base_language == "de":
        original_units = tuple(_german_quantity_unit(original_text, n.end()) for n in _NUMBERS.finditer(original_text))
        revised_units = tuple(_german_quantity_unit(revised_text, n.end()) for n in _NUMBERS.finditer(revised_text))
        if original_units != revised_units:
            return None
    original_tokens = tuple(_WORDS.finditer(original_text))
    revised_tokens = tuple(_WORDS.finditer(revised_text))
    original = [token.group() for token in original_tokens]
    revised = [token.group() for token in revised_tokens]
    if original == revised:
        # A repair request starts from an unusable example. Punctuation or
        # capitalization alone cannot establish that its fragment is complete.
        return None
    negation = _NEGATION.get(base_language, frozenset())
    if [token for token in original if token in negation] != [token for token in revised if token in negation]:
        return None
    revised_counts = Counter(revised)
    retained = {token for token, count in Counter(original).items() if count == revised_counts[token] == 1}
    original_roles = _repair_direction_roles(original_text, original_tokens, base_language, retained)
    revised_roles = _repair_direction_roles(revised_text, revised_tokens, base_language, retained)
    for dependent, (role, explicit) in original_roles.items():
        revised_role = revised_roles.get(dependent)
        # Do not silently drop a stated origin or a recognized nominal
        # destination. Bare "to"/"zu" is not sufficient proof on its own.
        if explicit and revised_role != (role, True):
            return None
        if revised_role is not None and revised_role[0] != role:
            return None
    anchors = {token for token in retained if len(token) >= 4 and token not in _REPAIR_FUNCTION_WORDS}
    if [token for token in original if token in anchors] != [token for token in revised if token in anchors]:
        return None
    return clean
