"""Depth-gated sentence splitter for the reading-tab loaders.

Net-new and self-contained: this module owns the Japanese character policy
(there is no shared scanner to reuse — the old Yomitan-derived one was deleted
in 3e10353). A single left-to-right pass tracks bracket/quote depth; a
terminator run at depth 0 ends a sentence, a run inside brackets does not. A run
of two-or-more ``．`` (or the ellipsis marks ``…‥``) is an ellipsis, not a
terminator, so ``……。`` still splits on the ``。``. Only *matched* bracket pairs
gate depth: a pre-scan (``_matched_openers``) pairs openers to closers, so an
unmatched opener and an unmatched closer are both treated as ordinary characters
and cannot suppress splitting. The unterminated tail is flushed.

The module constants below are the Japanese policy and stay the behaviour of a
``rules=None`` call, byte for byte. Another language passes its profile's
``SentenceRules`` instead; ``space_aware`` is what lets a terminator set that
contains ``.`` (Korean's) leave ``3.14`` and ``Dr.`` alone, by requiring the run
to be followed by whitespace or end-of-text. ``abbreviations`` adds the period
model for a language whose ``.`` is also an abbreviation dot (``Dr.``, ``z.B.``)
and whose ``...`` is normally an ellipsis; an empty set keeps that model off.
A configured sentence restart word can end an ASCII ellipsis. Under
``space_aware``, a run followed by whitespace, an optional dialogue dash and a
lowercase letter does not end the sentence either (``A 3. emeleten``,
``¿Vienes? —preguntó``): a cased sentence never starts lowercase, and an
uncased script has no lowercase letter to trip it.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TYPE_CHECKING

from anki_miner.exceptions import raise_if_cancelled
from anki_miner.services.reading._util import READING_CANCELLED

if TYPE_CHECKING:
    from anki_miner.languages.profile import SentenceRules

# Terminators that always end a sentence at depth 0.
_HARD_TERMINATORS = frozenset("。｡！？!?‼⁉⁇⁈")
# Full-width period: a lone one terminates, a run of 2+ is an ellipsis.
_DOT = "．"
# Pure ellipsis marks — never terminate on their own.
_ELLIPSIS = frozenset("…‥")
_SENTENCE_PUNCT = _HARD_TERMINATORS | _ELLIPSIS | {_DOT}
# The ASCII period of a language's period model (SentenceRules.abbreviations).
_ASCII_DOT = "."
_CANCEL_CHECK_INTERVAL = 16_384
# What follows a space_aware terminator run: whitespace, an optional dialogue
# dash (hyphen, en dash, em dash, or the "--" plain-text books write for the em
# dash) and its optional space, then the next character.
_NEXT_WORD_RE = re.compile(r"\s+(?:(?:--?|[–—])\s*)?(\S)")
# The number of an ordinal (``am 3. Oktober``) that SentenceRules.ordinal_leads gates.
_ORDINAL_RE = re.compile(r"[0-9]{1,3}")
_RESTART_WORD_RE = re.compile(r"\s*([^\W\d_]+)(?=\s|$)")
_QUOTE_CLOSERS = frozenset("”“’‘«‹»›")
_TAIL_ABBREVIATIONS = frozenset({"usw", "usf", "etc"})
_GERMAN_QUOTE_CONTINUATION_RE = re.compile(r"und\s+zwar\b", re.IGNORECASE)

# A finite verb in second position is additional evidence of a separate
# clause after an ellipsis (e.g. German temporal adverb + verb + subject).
# A capitalized noun alone is not: it can be a wrapped object.
_VERB_SECOND_RESTART = re.compile(
    r"^[^\W\d_]+[ \t]+(?:begann|beginnt|blieb|bleibt|endete|endet|fuhr|f\u00e4hrt|"
    r"gab|gibt|ging|geht|ist|kam|kommt|las|liest|lief|l\u00e4uft|machte|macht|"
    r"sagte|sagt|sind|stand|steht|traf|trifft|war|waren|wird|wurde)(?=[ \t]|[.!?]?$)"
)

_AFTER_SECOND_WORD = re.compile(r"[ \t]+\S")


def looks_like_german_clause_restart(text: str, *, require_third_word: bool = True) -> bool:
    """A conservative cue that the text opens with a German main clause."""
    match = _VERB_SECOND_RESTART.match(text)
    if match is None:
        return False
    # Keep Markdown's stricter check; timing also rejects short independent
    # clauses like "Mara kommt." as continuations.
    return not require_third_word or _AFTER_SECOND_WORD.match(text, match.end()) is not None


def _looks_like_restart(text: str, offset: int, words: frozenset[str]) -> bool:
    match = _RESTART_WORD_RE.match(text, offset)
    return match is not None and match[1] in words


def _starts_url(text: str, start: int, stop: int, openers: frozenset[str]) -> bool:
    # Wrapping punctuation can be unmatched in copied text. Skip it before
    # looking for a URL scheme so it cannot hide a glued URL from the guard.
    while start < stop and (text[start] in openers or text[start] in _QUOTE_CLOSERS or text[start] == '"'):
        start += 1
    return text[start : min(stop, start + 8)].lower().startswith(("http://", "https://", "www."))


def _after_quote(text: str, offset: int, openers: frozenset[str]) -> bool:
    # Preserve speech tags (lowercase, comma, or a dialogue dash), and never
    # consume the following opening quote or sentence as part of this one.
    if offset == len(text):
        return True
    if not text[offset].isspace():
        return False
    while offset < len(text) and text[offset].isspace():
        offset += 1
    if offset == len(text):
        return True
    # "Und zwar" elaborates the quoted text; do not treat its capital U
    # as a new sentence. Other uppercase starts still use the usual rule.
    if _GERMAN_QUOTE_CONTINUATION_RE.match(text, offset):
        return False
    next_char = text[offset]
    return next_char.isupper() or next_char in openers or next_char == '"'


# Bracket/quote pairs; depth rises on an opener, falls on a matching closer.
_OPENERS = frozenset("「｢『（〔［｛〈《【([{｟〝")
_CLOSERS = frozenset("」｣』）〕］｝〉》】)]}｠〟")


def _policy(
    rules: SentenceRules | None,
) -> tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str], bool, frozenset[str]]:
    """(terminators, openers, closers, punct, space_aware, abbreviations) for this call.

    ``rules is None`` is the Japanese module constants, verbatim.
    """
    if rules is None:
        return _HARD_TERMINATORS, _OPENERS, _CLOSERS, _SENTENCE_PUNCT, False, frozenset()
    punct = rules.terminators | rules.ellipses | {_DOT}
    return rules.terminators, rules.openers, rules.closers, punct, rules.space_aware, rules.abbreviations


def _period_continues(
    run: str,
    text: str,
    period_index: int,
    token_start: int,
    segment_start: int,
    abbreviations: frozenset[str],
    openers: frozenset[str],
    ordinal_leads: frozenset[str],
    *,
    likely_restart: bool = False,
) -> bool:
    """Whether a terminating ASCII-dot run is an abbreviation dot, an ordinal dot or an ellipsis.

    Only consulted when a language declares abbreviations (the period model).
    A run of two or more ASCII dots and nothing else is an ellipsis — the Latin
    mirror of the full-width ``．．`` rule. A lone dot continues the sentence
    when the text back to the previous whitespace, minus leading openers and
    the dot itself, casefolds to a declared key, or is a 1-3 digit number whose
    preceding word casefolds to one of ``ordinal_leads`` (``am 3.``, not ``ist 30.``).
    """
    if len(run) >= 2 and set(run) == {_ASCII_DOT}:
        return True
    if run != _ASCII_DOT:
        return False
    # The scanner already knows where the current token starts. Clamp it
    # to this segment: a recovered glued boundary can fall inside a token.
    start = max(token_start, segment_start)
    strip = "".join(openers)
    word = text[start:period_index].lstrip(strip).casefold()
    if not word:
        return False
    if word in abbreviations:
        return not (likely_restart and word in _TAIL_ABBREVIATIONS)
    if likely_restart or not ordinal_leads or not _ORDINAL_RE.fullmatch(word):
        return False
    # An ordinal only needs the immediately preceding whitespace-delimited
    # word, not a split of everything scanned since the last sentence.
    previous_end = start
    while previous_end > segment_start and text[previous_end - 1].isspace():
        previous_end -= 1
    previous_start = previous_end
    while previous_start > segment_start and not text[previous_start - 1].isspace():
        previous_start -= 1
    return text[previous_start:previous_end].lstrip(strip).casefold() in ordinal_leads


def _lowercase_follows(text: str, j: int) -> bool:
    """Whether the word after the whitespace at ``j`` (past a dialogue dash) starts lowercase.

    A cased sentence never starts lowercase, so such a word continues the
    sentence: the rest of a date or ordinal (hu ``2003. szeptember``, hr
    ``12. svibnja``, nb ``17. mai``) or a speech tag after ``?``/``!`` (es
    ``¿Vienes? —preguntó``, pl ``— zapytała``, tr ``Nereye? diye sordu``).
    """
    match = _NEXT_WORD_RE.match(text, j)
    return match is not None and match.group(1).islower()


def _run_is_terminating(run: str, terminators: frozenset[str]) -> bool:
    """Whether a maximal run of sentence punctuation ends a sentence.

    Hard terminators always do; a lone ``．`` does; a 2+ run of ``．`` and the
    ellipsis marks do not. The ``．`` rule is language-neutral.
    """
    if any(ch in terminators for ch in run):
        return True
    i = 0
    n = len(run)
    while i < n:
        if run[i] == _DOT:
            j = i
            while j < n and run[j] == _DOT:
                j += 1
            if j - i == 1:  # a lone full-width period terminates
                return True
            i = j
        else:
            i += 1
    return False


def _matched_openers(
    text: str,
    openers: frozenset[str],
    closers: frozenset[str],
    cancel_check: Callable[[], bool] | None = None,
) -> set[int]:
    """Indices paired by the nearest-opener rule, without stacking unmatched openers."""
    matched: set[int] = set()
    # Scan backwards: a pending closer pairs with the next opener encountered
    # to its left. This is equivalent to popping the nearest opener forwards,
    # including cross-family pairs and the opener precedence for overlapping sets.
    pending_closers = 0
    last_index = len(text) - 1
    next_check = _CANCEL_CHECK_INTERVAL if cancel_check is not None else len(text)
    for offset, ch in enumerate(reversed(text)):
        if offset >= next_check:
            raise_if_cancelled(cancel_check, READING_CANCELLED)
            next_check = offset + _CANCEL_CHECK_INTERVAL
        if ch in openers:
            if pending_closers:
                matched.add(last_index - offset)
                pending_closers -= 1
        elif ch in closers:
            pending_closers += 1
    return matched


def split_sentences(
    text: str,
    *,
    split_adjacent_quotes: bool = False,
    rules: SentenceRules | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> list[str]:
    """Split ``text`` into sentences; empty/whitespace-only results dropped.

    ``split_adjacent_quotes`` inserts a break between an adjacent ``」「`` pair
    at depth 0 (used only by the mokuro overflow fallback). ``rules`` is the
    mining language's character policy; ``None`` is the Japanese module
    constants and the pre-multilanguage behaviour, verbatim. Readers may
    supply a cooperative cancellation callback for long paragraphs.
    """
    if cancel_check is not None:
        raise_if_cancelled(cancel_check, READING_CANCELLED)
    terminators, openers, closers, punct, space_aware, abbreviations = _policy(rules)
    # S9, read from `rules` rather than through _policy: services/cue_merge.py:71
    # unpacks the same six values, so the tuple's shape is shared API.
    split_on_whitespace = rules is not None and rules.split_on_whitespace
    ordinal_leads = rules.ordinal_leads if rules is not None else frozenset()
    joiners = rules.whitespace_joiners if rules is not None else frozenset()
    matched_openers = _matched_openers(text, openers, closers, cancel_check)
    restart_words = rules.sentence_restart_words if rules is not None else frozenset()
    segments: list[str] = []
    # Emit slices of the original text rather than buffering each character.
    segment_start = 0
    depth = 0
    token_start = 0
    i = 0
    n = len(text)
    next_check = _CANCEL_CHECK_INTERVAL if cancel_check is not None else n
    while i < n:
        if i >= next_check:
            raise_if_cancelled(cancel_check, READING_CANCELLED)
            next_check = i + _CANCEL_CHECK_INTERVAL
        c = text[i]
        if i and text[i - 1].isspace():
            token_start = i
        if c in openers:
            if i in matched_openers:  # unmatched openers stay depth-neutral
                depth += 1
            i += 1
        elif c in closers:
            quote_end = False
            if restart_words and depth == 1 and c in _QUOTE_CLOSERS and _after_quote(text, i + 1, openers):
                mark = text[i - 1]
                if mark == _ASCII_DOT and (i < 2 or text[i - 2] != _ASCII_DOT):
                    quote_end = not _period_continues(
                        mark,
                        text,
                        i - 1,
                        token_start,
                        segment_start,
                        abbreviations,
                        openers,
                        ordinal_leads,
                        likely_restart=_looks_like_restart(text, i + 1, restart_words),
                    )
                elif mark == _ASCII_DOT and i >= 3 and text[i - 3 : i] == "...":
                    quote_end = _looks_like_restart(text, i + 1, restart_words)
                elif mark != _DOT:
                    quote_end = mark in terminators and mark != _ASCII_DOT
            if depth > 0:  # unmatched closer: never goes negative
                depth -= 1
            i += 1
            adjacent_quote = split_adjacent_quotes and c == "」" and depth == 0 and i < n and text[i] == "「"
            if quote_end or adjacent_quote:
                segments.append(text[segment_start:i])
                segment_start = i
        elif depth == 0 and c in punct:
            j = i
            while j < n and text[j] in punct:  # absorb the run
                if j >= next_check:
                    raise_if_cancelled(cancel_check, READING_CANCELLED)
                    next_check = j + _CANCEL_CHECK_INTERVAL
                j += 1
            run = text[i:j]
            # A lone ． between digits (３．５) is a decimal point, not a full stop.
            decimal = run == _DOT and i > 0 and text[i - 1].isdigit() and j < n and text[j].isdigit()
            straight_quote_end = bool(restart_words) and j < n and text[j] == '"' and _after_quote(text, j + 1, openers)
            ascii_ellipsis = len(run) >= 3 and run == _ASCII_DOT * len(run)
            likely_restart = (
                bool(restart_words)
                and (run == _ASCII_DOT or ascii_ellipsis)
                and _looks_like_restart(text, j + int(straight_quote_end), restart_words)
            )
            glued_uppercase = (
                bool(restart_words) and j < n and text[j].isupper() and not _starts_url(text, token_start, i, openers)
            )
            # A configured restart can end an ASCII ellipsis, even without
            # whitespace. Do not recover glued boundaries inside URLs.
            ellipsis_restart = (
                ascii_ellipsis and likely_restart and (straight_quote_end or text[j].isspace() or glued_uppercase)
            )
            # Do not recover inside a URL, initialism, decimal, or an arbitrary
            # dotted word. A glued full stop needs a strong next word.
            has_unspaced_boundary = glued_uppercase and (
                ("!" in run or "?" in run)
                or (run == _ASCII_DOT and likely_restart and i - token_start >= 4 and text[token_start:i].isalpha())
            )
            period_index = i
            i = j
            # space_aware: a terminator set containing "." only splits when the
            # run is followed by whitespace or end-of-text, so "3.14" survives,
            # and not when the next word (past a dialogue dash) is lowercase.
            # The period model (abbreviations) keeps "Dr." and "..." in the sentence.
            terminates = (
                not decimal
                and _run_is_terminating(run, terminators)
                and (
                    not space_aware
                    or j >= n
                    or (text[j].isspace() and not _lowercase_follows(text, j))
                    or straight_quote_end
                    or has_unspaced_boundary
                )
            )
            if ellipsis_restart or (
                terminates
                and not (
                    abbreviations
                    and _period_continues(
                        run,
                        text,
                        period_index,
                        token_start,
                        segment_start,
                        abbreviations,
                        openers,
                        ordinal_leads,
                        likely_restart=likely_restart,
                    )
                )
            ):
                if straight_quote_end:
                    i += 1
                segments.append(text[segment_start:i])
                segment_start = i
        elif split_on_whitespace and depth == 0 and c.isspace():
            # A whitespace RUN is one boundary, and it belongs to neither side:
            # the trailing .strip() would drop it anyway, and absorbing it here
            # keeps a multi-space gap from yielding an empty middle segment.
            # A joiner on either side (th ๆ, a numeral) keeps the run in the sentence.
            start = i
            while i < n and text[i].isspace():
                if i >= next_check:
                    raise_if_cancelled(cancel_check, READING_CANCELLED)
                    next_check = i + _CANCEL_CHECK_INTERVAL
                i += 1
            if not (joiners and ((start > 0 and text[start - 1] in joiners) or (i < n and text[i] in joiners))):
                if segment_start < start:
                    segments.append(text[segment_start:start])
                segment_start = i
        else:
            i += 1
    if segment_start < n:  # flush the unterminated tail
        segments.append(text[segment_start:])
    return [s for s in (seg.strip() for seg in segments) if s]
