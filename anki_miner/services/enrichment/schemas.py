"""Deterministic source-token schema and validation for sentence enrichment."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from anki_miner.services.enrichment.study_sentence import (
    MAX_STUDY_SENTENCE_CHARS,
    study_request_forms,
    validated_study_draft,
    validated_study_sentence,
)

ALLOWED_CATEGORIES = (
    "collocation",
    "idiom",
    "fixed_expression",
    "conversational_chunk",
    "verb_preposition",
    "grammar_pattern",
    "sentence_structure",
    "modal_particle_usage",
)
_UNSPACED_LANGUAGES = frozenset({"ja", "zh", "yue", "th"})
SentenceState = Literal["success", "partial", "missing"]
MAX_SENTENCE_TRANSLATION_CHARS = 2000
MAX_DIAGNOSTICS_PER_SENTENCE = 12
MAX_DIAGNOSTIC_MESSAGE_LENGTH = 160
_REDUNDANT_CLOSER_RECOVERY_LIMIT = 65_536
MAX_PROVIDER_REPLY_CHARS = 65_536
DEFAULT_ITEM_REPLY_UNITS = 150
LEGACY_ITEM_REPLY_UNITS = 108
MAX_PROVIDER_EVIDENCE_RANGES = 8
_PROVIDER_ITEM_SALVAGE_ALLOWANCE = 2
_ITEM_OPTIONAL_FIELDS = ("meaning", "grammar_pattern", "example_sentence", "cefr", "learning_reason")
_ITEM_FIELDS = frozenset(("expression", "category", "evidence_ranges", *_ITEM_OPTIONAL_FIELDS))
_RECORD_FIELDS = frozenset(("sentence_id", "items", "sentence_translation", "study_sentence"))


def compact_reply_units(value: object) -> int:
    """Conservative heuristic for compact JSON: ~3 ASCII chars or 1 non-ASCII char per unit."""
    serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    non_ascii = sum(not char.isascii() for char in serialized)
    return (len(serialized) - non_ascii + 2) // 3 + non_ascii


def _unique_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in JSON envelope")
    return result


def _reject_json_constant(_value: str) -> object:
    raise ValueError("Non-JSON constant in envelope")


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int  # Zero-based inclusive character index.


@dataclass(frozen=True)
class SentenceInput:
    sentence_id: str
    text: str
    tokens: tuple[Token, ...]
    translation_requested: bool = False
    translation_context: str = ""
    dialogue_context: tuple[str, str] = ("", "")  # Previous and next turns, never evidence.
    study_sentence_forms: tuple[str, ...] = ()  # Opt-in and exact selected source forms.
    cache_scope: str = ""  # Internal occurrence identity; never sent to providers.
    study_body_start: int = 0  # Local layout only; not part of extraction identity or provider payload.
    pattern_target_ranges: tuple[tuple[int, int], ...] = ()  # Inclusive token ranges within an attested example.


@dataclass(frozen=True)
class ValidationFlag:
    code: str
    message: str
    item_index: int | None = None


@dataclass(frozen=True)
class SentenceDiagnostic:
    sentence_id: str
    code: str
    message: str
    item_index: int | None = None


def bound_validation_flags(flags: Sequence[ValidationFlag]) -> tuple[ValidationFlag, ...]:
    """Deduplicate and bound validation flags by count and message length."""
    bounded: list[ValidationFlag] = []
    seen: set[tuple[str, int | None, str]] = set()
    for flag in flags:
        message = str(flag.message).strip()[:MAX_DIAGNOSTIC_MESSAGE_LENGTH]
        key = (flag.code, flag.item_index, message)
        if key in seen:
            continue
        seen.add(key)
        bounded.append(ValidationFlag(flag.code, message, flag.item_index))
        if len(bounded) >= MAX_DIAGNOSTICS_PER_SENTENCE:
            break
    return tuple(bounded)


def bound_sentence_diagnostics(diagnostics: Sequence[SentenceDiagnostic]) -> tuple[SentenceDiagnostic, ...]:
    """Deduplicate and bound structured diagnostics per sentence."""
    bounded: list[SentenceDiagnostic] = []
    seen: set[tuple[str, str, int | None, str]] = set()
    for diag in diagnostics:
        message = str(diag.message).strip()[:MAX_DIAGNOSTIC_MESSAGE_LENGTH]
        key = (diag.sentence_id, diag.code, diag.item_index, message)
        if key in seen:
            continue
        seen.add(key)
        bounded.append(SentenceDiagnostic(diag.sentence_id, diag.code, message, diag.item_index))
        if len(bounded) >= MAX_DIAGNOSTICS_PER_SENTENCE:
            break
    return tuple(bounded)


@dataclass(frozen=True)
class EvidenceRange:
    start: int
    end: int  # Zero-based inclusive token indices.
    char_start: int
    char_end: int  # Zero-based inclusive character index.
    surface_text: str


@dataclass(frozen=True)
class EnrichmentItem:
    expression: str
    category: str
    evidence: tuple[EvidenceRange, ...]
    meaning: str | None
    grammar_pattern: str | None
    example_sentence: str | None
    cefr: str | None
    learning_reason: str | None
    flags: tuple[ValidationFlag, ...]


@dataclass(frozen=True)
class SentenceResult:
    sentence_id: str
    state: SentenceState
    items: tuple[EnrichmentItem, ...]
    flags: tuple[ValidationFlag, ...]
    sentence_translation: str | None = None
    translation_warning: str | None = None
    # In-memory correlation for a same-run repair only. Never copy rejected
    # provider fields to diagnostics, cache payloads, or UI state.
    grounding_rejections: tuple[tuple[ValidationFlag, tuple[str, str]], ...] = field(
        default=(),
        compare=False,
        repr=False,
    )
    study_sentence: str | None = None  # Suggested reading text; not source evidence.


@dataclass(frozen=True)
class EnrichmentResult:
    sentences: tuple[SentenceResult, ...]
    flags: tuple[ValidationFlag, ...]


def tokenize_whitespace(text: str) -> tuple[Token, ...]:
    """Split on whitespace and return exact text with zero-based inclusive character spans."""
    return tuple(Token(match.group(), match.start(), match.end() - 1) for match in re.finditer(r"\S+", text))


def make_sentence(sentence_id: str, text: str) -> SentenceInput:
    """Build the deterministic input record from a stable id and exact source text."""
    return SentenceInput(sentence_id, text, tokenize_whitespace(text))


def grounding_repair_identity(item: EnrichmentItem) -> tuple[str, str]:
    """The same canonical expression and category, independent of its citation."""
    expression = " ".join(unicodedata.normalize("NFC", item.expression).casefold().split())
    return expression, item.category


def _recover_redundant_closing_delimiters(
    response: str,
    suffix_start: int,
    expected_ids: set[str],
) -> dict[str, object] | None:
    """Recover one otherwise complete envelope, not arbitrary malformed JSON."""
    if not expected_ids or len(response) > _REDUNDANT_CLOSER_RECOVERY_LIMIT:
        return None
    if response[suffix_start:].strip(" \t\n\r") not in {"}", "}}", "]}"}:
        return None

    try:
        # Extra data's position is after the first complete top-level value.
        # Re-read it strictly: ignored trailing closers cannot hide duplicate
        # fields, a second JSON value, or a partial/misdirected batch.
        payload = json.loads(
            response[:suffix_start], object_pairs_hook=_unique_json_keys, parse_constant=_reject_json_constant
        )
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict) or set(payload) != {"sentences"}:
        return None
    records = payload["sentences"]
    if not isinstance(records, list) or len(records) != len(expected_ids):
        return None
    seen: set[str] = set()
    for record in records:
        sentence_id = record.get("sentence_id") if isinstance(record, dict) else None
        if not isinstance(sentence_id, str) or sentence_id not in expected_ids or sentence_id in seen:
            return None
        seen.add(sentence_id)
    return payload


def _recover_incomplete_batch(
    response: str,
    error: json.JSONDecodeError,
    expected_ids: set[str],
) -> dict[str, object] | None:
    """Keep strictly decoded leading rows when the envelope ends prematurely."""
    if len(response) > MAX_PROVIDER_REPLY_CHARS or not (
        error.pos >= len(response.rstrip(" \t\r\n")) or error.msg == "Unterminated string starting at"
    ):
        return None
    envelope = re.match(r'\s*\{\s*"sentences"\s*:\s*\[', response, flags=re.ASCII)
    if envelope is None:
        return None
    decoder = json.JSONDecoder(object_pairs_hook=_unique_json_keys, parse_constant=_reject_json_constant)

    def skip_whitespace(position: int) -> int:
        while position < len(response) and response[position] in " \t\r\n":
            position += 1
        return position

    position = envelope.end()
    records: list[dict[str, object]] = []
    seen: set[str] = set()
    while len(records) < len(expected_ids):
        position = skip_whitespace(position)
        try:
            record, end = decoder.raw_decode(response, position)
        except json.JSONDecodeError:
            break
        except (ValueError, RecursionError):
            return None
        if not isinstance(record, dict):
            return None
        sid = record.get("sentence_id")
        if not isinstance(sid, str) or sid not in expected_ids or sid in seen:
            return None
        records.append(record)
        seen.add(sid)
        position = skip_whitespace(end)
        if response[position : position + 1] != ",":
            break
        position += 1
        if len(records) == len(expected_ids):
            # More records cannot be attributed to an unseen requested ID.
            return None
    return {"sentences": records} if records else None


def covered_pattern_targets(
    item: EnrichmentItem,
    target_ranges: Sequence[tuple[int, int]],
) -> frozenset[int]:
    """Index the targets intersected by the item's actual evidence, excluding its gaps."""
    return frozenset(
        i
        for i, (start, end) in enumerate(target_ranges)
        if any(span.start <= end and start <= span.end for span in item.evidence)
    )


def select_pattern_items(
    items: Sequence[EnrichmentItem],
    max_items: int,
    target_ranges: Sequence[tuple[int, int]],
) -> tuple[EnrichmentItem, ...]:
    """Prefer wider target coverage under the same cap; keep rank on ties."""
    first = tuple(items[:max_items])
    if max_items <= 0 or len(items) <= max_items or len(target_ranges) < 2:
        return first
    coverage = [covered_pattern_targets(item, target_ranges) for item in items]
    original_coverage = {target for found in coverage[:max_items] for target in found}
    if len(original_coverage) == len(target_ranges):
        return first
    covered: set[int] = set()
    remaining = list(range(len(items)))
    kept: list[int] = []
    for _ in range(max_items):
        best = max(remaining, key=lambda index: len(coverage[index] - covered))
        covered.update(coverage[best])
        kept.append(best)
        remaining.remove(best)
    if len(covered) <= len(original_coverage):
        return first
    return tuple(items[index] for index in sorted(kept))


def validate_enrichment_response(
    response: str | object,
    sentences: Sequence[SentenceInput],
    *,
    max_items: int = 3,
    source_language: str | None = None,
    categories: Sequence[str] = ALLOWED_CATEGORIES,
    provider_item_reply_units: int | None = None,
    allow_study_drafts: bool = False,
) -> EnrichmentResult:
    """Parse and validate model candidates, binding token ranges to supplied source text."""
    if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 0:
        raise ValueError("max_items must be a non-negative integer")
    allowed = frozenset(categories)
    german = source_language is not None and source_language.strip().lower().replace("_", "-").split("-")[0] == "de"
    by_id = {sentence.sentence_id: sentence for sentence in sentences}
    if len(by_id) != len(sentences):
        raise ValueError("sentence input IDs must be unique")

    global_flags: list[ValidationFlag] = []
    bounded_wire = provider_item_reply_units is not None
    try:
        if isinstance(response, str) and bounded_wire:
            if len(response) > MAX_PROVIDER_REPLY_CHARS:
                raise ValueError("Provider reply is too long")
            payload = json.loads(response, object_pairs_hook=_unique_json_keys, parse_constant=_reject_json_constant)
        else:
            payload = json.loads(response) if isinstance(response, str) else response
    except (ValueError, TypeError, RecursionError) as exc:
        payload = (
            _recover_redundant_closing_delimiters(response, exc.pos, set(by_id))
            if isinstance(response, str) and isinstance(exc, json.JSONDecodeError) and exc.msg == "Extra data"
            else None
        )
        if payload is None:
            global_flags.append(ValidationFlag("invalid_json", "Response is not valid JSON"))
            if bounded_wire and isinstance(response, str) and isinstance(exc, json.JSONDecodeError):
                payload = _recover_incomplete_batch(response, exc, set(by_id))
    records = payload.get("sentences") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        if not global_flags:
            global_flags.append(ValidationFlag("invalid_response", "Expected an object with a sentences array"))
        return EnrichmentResult(
            tuple(SentenceResult(sentence.sentence_id, "missing", (), ()) for sentence in sentences),
            bound_validation_flags(global_flags),
        )

    collected: dict[str, list[object]] = {}
    if bounded_wire and isinstance(payload, dict) and payload.keys() != {"sentences"}:
        global_flags.append(ValidationFlag("unexpected_response_fields", "Response has unsupported top-level fields"))
    # Inspect a small surplus so one unknown or duplicate row cannot displace
    # every useful row, but excessive malformed row fan-out cannot dominate.
    record_limit = len(sentences) * 2 + 2 if bounded_wire else len(records)
    if len(records) > record_limit:
        global_flags.append(ValidationFlag("excess_sentence_records", "Response has too many sentence records"))
    for record in records[:record_limit]:
        if not isinstance(record, dict) or not isinstance(record.get("sentence_id"), str):
            global_flags.append(ValidationFlag("invalid_sentence_record", "Sentence record has no string sentence_id"))
            continue
        sentence_id = record["sentence_id"]
        if sentence_id not in by_id:
            global_flags.append(ValidationFlag("unknown_sentence_id", "Response referenced an unknown sentence_id"))
            continue
        collected.setdefault(sentence_id, []).append(record)

    output: list[SentenceResult] = []
    for sentence in sentences:
        found = collected.get(sentence.sentence_id, [])
        if not found:
            output.append(SentenceResult(sentence.sentence_id, "missing", (), ()))
            continue
        flags: list[ValidationFlag] = []
        if len(found) > 1:
            flags.append(ValidationFlag("duplicate_sentence_id", "Response contains this sentence_id more than once"))
        record = found[0]
        raw_items = record.get("items") if isinstance(record, dict) else None
        if bounded_wire and isinstance(record, dict) and record.keys() - _RECORD_FIELDS:
            flags.append(ValidationFlag("unexpected_response_fields", "Sentence record has unsupported fields"))
        study_sentence = None
        if len(found) == 1 and isinstance(record, dict) and sentence.study_sentence_forms:
            forms = study_request_forms(sentence.text, sentence.study_sentence_forms, source_language)
            if forms:
                proposal = record.get("study_sentence")
                if not bounded_wire or (isinstance(proposal, str) and len(proposal) <= MAX_STUDY_SENTENCE_CHARS):
                    if allow_study_drafts and source_language:
                        study_sentence = validated_study_draft(
                            proposal, source_language, forms, source_text=sentence.text
                        )
                    else:
                        study_sentence = validated_study_sentence(
                            proposal, source_language, forms, source_text=sentence.text
                        )
        if not isinstance(raw_items, list):
            flags.append(ValidationFlag("invalid_items", "Sentence items must be an array"))
            translation, translation_warning = _parse_translation(record, sentence, bounded_wire=bounded_wire)
            output.append(
                SentenceResult(
                    sentence.sentence_id,
                    "partial",
                    (),
                    bound_validation_flags(flags),
                    translation,
                    translation_warning,
                    study_sentence=study_sentence,
                )
            )
            continue

        valid: list[EnrichmentItem] = []
        off_target = False
        grounding_rejections: list[tuple[ValidationFlag, tuple[str, str]]] = []
        # A small malformed surplus can contain a valid item behind a rejected one.
        # This is recovery, not part of the promised reply or its output budget.
        item_limit = max_items + _PROVIDER_ITEM_SALVAGE_ALLOWANCE if bounded_wire and max_items else max_items
        scan = raw_items[:item_limit] if bounded_wire else raw_items
        for item_index, raw_item in enumerate(scan):
            item = _parse_item(raw_item, sentence, item_index, provider_item_reply_units=provider_item_reply_units)
            if isinstance(item, ValidationFlag):
                flags.append(item)
            elif item.category not in allowed:
                flags.append(
                    ValidationFlag(
                        "disallowed_category", "Response used a category outside this run's selection", item_index
                    )
                )
            elif not _is_low_value_standalone_item(item, sentence, source_language=source_language):
                lexical = item.category in _GERMAN_LEXICAL_CATEGORIES
                if german and (lexical or item.category in {"grammar_pattern", "sentence_structure"}):
                    grounded = _bind_german_literal_citation(item, sentence)
                    if grounded is None or (lexical and not _has_german_lexical_anchor(grounded)):
                        flag = ValidationFlag(
                            "ungrounded_expression", "Cited German words do not support this expression", item_index
                        )
                        if (
                            len(flags) < MAX_DIAGNOSTICS_PER_SENTENCE
                            and len(item.expression) <= MAX_DIAGNOSTIC_MESSAGE_LENGTH
                        ):
                            grounding_rejections.append((flag, grounding_repair_identity(item)))
                        flags.append(flag)
                        continue
                    item = grounded
                    if lexical and not item.meaning:
                        flags.append(
                            ValidationFlag(
                                "missing_meaning", "German expression needs a meaning in this use", item_index
                            )
                        )
                        continue
                # A word elsewhere in the example is not enough: at least
                # one cited range must cover a selected target occurrence.
                if sentence.pattern_target_ranges and not covered_pattern_targets(item, sentence.pattern_target_ranges):
                    off_target = True
                    continue
                valid.append(item)
        if off_target and not valid and max_items:
            flags.insert(
                0,
                ValidationFlag(
                    "off_target_patterns",
                    "No returned discovery cited a selected target",
                ),
            )
        if len(valid) > max_items or (bounded_wire and len(raw_items) > item_limit):
            flags.append(ValidationFlag("excess_items", f"Only the first {max_items} valid items are retained"))
        retained = select_pattern_items(valid, max_items, sentence.pattern_target_ranges)
        state: SentenceState = "partial" if flags else "success"
        translation, translation_warning = _parse_translation(record, sentence, bounded_wire=bounded_wire)
        output.append(
            SentenceResult(
                sentence.sentence_id,
                state,
                retained,
                bound_validation_flags(flags),
                translation,
                translation_warning,
                tuple(grounding_rejections),
                study_sentence,
            )
        )
    return EnrichmentResult(tuple(output), bound_validation_flags(global_flags))


def _parse_translation(
    record: object,
    sentence: SentenceInput,
    *,
    bounded_wire: bool,
) -> tuple[str | None, str | None]:
    if not sentence.translation_requested:
        return None, None
    raw = record.get("sentence_translation") if isinstance(record, dict) else None
    if isinstance(raw, str):
        clean = raw.strip()
        if clean and len(raw if bounded_wire else clean) <= MAX_SENTENCE_TRANSLATION_CHARS:
            return clean, None
    return None, "translation_unavailable"


def _parse_item(
    raw: object,
    sentence: SentenceInput,
    item_index: int,
    *,
    provider_item_reply_units: int | None = None,
) -> EnrichmentItem | ValidationFlag:
    def reject(message: str) -> ValidationFlag:
        return ValidationFlag("invalid_item", message, item_index)

    if not isinstance(raw, dict):
        return reject("Item must be an object")
    if provider_item_reply_units is not None and raw.keys() - _ITEM_FIELDS:
        return reject("Item has unsupported fields")
    expression = raw.get("expression")
    category = raw.get("category")
    ranges = raw.get("evidence_ranges")
    if not isinstance(expression, str) or not expression.strip():
        return reject("Expression must be a non-empty string")
    if not isinstance(category, str) or category not in ALLOWED_CATEGORIES:
        return reject("Category is not allowed")
    if not isinstance(ranges, list) or not ranges:
        return reject("At least one evidence range is required")

    if provider_item_reply_units is not None and len(ranges) > MAX_PROVIDER_EVIDENCE_RANGES:
        return reject(f"Item has more than {MAX_PROVIDER_EVIDENCE_RANGES} evidence ranges")
    bounds: list[tuple[int, int]] = []
    for span in ranges:
        if not isinstance(span, dict):
            return reject("Evidence ranges must be objects")
        if provider_item_reply_units is not None and span.keys() != {"start", "end"}:
            return reject("Evidence ranges must only contain start and end")
        start, end = span.get("start"), span.get("end")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end < start
            or end >= len(sentence.tokens)
        ):
            return reject("Evidence ranges must be valid in-bound inclusive token indices")
        bounds.append((start, end))

    # The model can list valid ranges in expression order rather than source
    # order, or repeat overlapping evidence. Take their exact inclusive token
    # union, leaving adjacent and genuinely discontinuous ranges separate.
    merged: list[tuple[int, int]] = []
    for start, end in sorted(bounds):
        if merged and start <= merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))

    evidence: list[EvidenceRange] = []
    for start, end in merged:
        first, last = sentence.tokens[start], sentence.tokens[end]
        evidence.append(EvidenceRange(start, end, first.start, last.end, sentence.text[first.start : last.end + 1]))

    optional: dict[str, str | None] = {}
    flags: list[ValidationFlag] = []
    for name in _ITEM_OPTIONAL_FIELDS:
        value = raw.get(name)
        if value is not None and not isinstance(value, str):
            return reject(f"{name} must be a string when provided")
        optional[name] = value.strip() if isinstance(value, str) else None
        if not optional[name]:
            flags.append(ValidationFlag(f"missing_{name}", f"{name} needs review", item_index))
    if provider_item_reply_units is not None and compact_reply_units(raw) > provider_item_reply_units:
        return reject("Item exceeds the compact reply size limit; shorten prose or omit optional fields")
    return EnrichmentItem(
        expression.strip(),
        category,
        tuple(evidence),
        optional["meaning"],
        optional["grammar_pattern"],
        optional["example_sentence"],
        optional["cefr"],
        optional["learning_reason"],
        tuple(flags),
    )


_GERMAN_LEXICAL_CATEGORIES = frozenset(
    {
        "collocation",
        "idiom",
        "fixed_expression",
        "conversational_chunk",
        "verb_preposition",
    }
)
_GERMAN_FUNCTION_WORDS = frozenset(
    {
        "aber",
        "alle",
        "alles",
        "auch",
        "dann",
        "dass",
        "dein",
        "deine",
        "denn",
        "deren",
        "dich",
        "doch",
        "einem",
        "einen",
        "einer",
        "eine",
        "eines",
        "etwas",
        "haben",
        "ihnen",
        "ihren",
        "ihrem",
        "ihre",
        "ihres",
        "immer",
        "jedem",
        "jeden",
        "jeder",
        "jenes",
        "kann",
        "kein",
        "keine",
        "keinen",
        "mich",
        "mein",
        "meine",
        "meinen",
        "nicht",
        "noch",
        "oder",
        "ohne",
        "sehr",
        "sein",
        "seine",
        "sich",
        "sind",
        "soll",
        "schon",
        "unser",
        "viel",
        "wann",
        "weil",
        "weit",
        "wenn",
        "wird",
        "wurde",
        "euer",
        "eure",
        "eurem",
        "euren",
        "etwa",
        "hier",
        "dort",
        "diese",
        "dieser",
        "dieses",
    }
)
_GERMAN_LETTERS = re.compile(r"[^\W\d_]+")
_GERMAN_UMLAUTS = str.maketrans("äöü", "aou")


# Permit surrounding typography, not punctuation inside the phrase. Preserve
# the whole source tokens and their original character offsets in the result.
_CITATION_EDGES = '.,;:!?…()«»‹›„“”"'

_CITATION_DECIMAL = re.compile(r"[0-9]+(?:[.,][0-9]+)?")


GERMAN_LABELED_PRICE_FIELD = re.compile(r"(?<!\S)(?:Mein|Unser)\s+Preis:\s*[0-9]")
_GERMAN_DATIVE_PRONOUNS = frozenset({"mir", "dir", "ihm", "ihr", "uns", "euch", "ihnen"})
_GERMAN_PRESENT_SEIN = frozenset({"bin", "bist", "ist", "sind", "seid", "sein"})


def _trim_inflected_citation_at_price(
    item: EnrichmentItem,
    sentence: SentenceInput,
    words: list[str],
) -> EnrichmentItem:
    """Recover a local 'mit jemandem … sein' frame cited into a labeled price."""
    if len(words) != 4 or words[:2] != ["mit", "jemandem"] or words[-1] != "sein" or len(item.evidence) != 1:
        return item
    span = item.evidence[0]
    # The citation must already include the dative pronoun, exact predicate,
    # and copula, and end on the price label (not arbitrary trailing words).
    start, end = span.end - 5, span.end - 2
    if start < 0 or span.start not in (start, start + 1):
        return item
    tokens = sentence.tokens
    label = tokens[end + 1]
    if tokens[end + 2].text != "Preis:" or not GERMAN_LABELED_PRICE_FIELD.match(sentence.text, label.start):
        return item
    preposition, pronoun, predicate, verb = (
        unicodedata.normalize("NFC", token.text).lower() for token in tokens[start : end + 1]
    )
    if preposition != "mit" or pronoun not in _GERMAN_DATIVE_PRONOUNS or predicate != words[2]:
        return item
    if verb not in _GERMAN_PRESENT_SEIN:
        return item
    left, right = tokens[start].start, tokens[end].end
    return replace(item, evidence=(EvidenceRange(start, end, left, right, sentence.text[left : right + 1]),))


def _bind_german_literal_citation(item: EnrichmentItem, sentence: SentenceInput) -> EnrichmentItem | None:
    expression = unicodedata.normalize("NFC", item.expression).lower().strip(_CITATION_EDGES)
    words = expression.split()
    if (
        not 2 <= len(words) <= len(sentence.tokens)
        or not any(word[0].isalpha() and word[-1].isalpha() for word in words)
        or any(
            not (word[0].isalpha() and word[-1].isalpha()) and not _CITATION_DECIMAL.fullmatch(word) for word in words
        )
    ):
        return item

    evidence = item.evidence
    width = len(words)
    contiguous = sum(span.end - span.start + 1 for span in evidence) == evidence[-1].end - evidence[0].start + 1
    if contiguous and evidence[-1].end - evidence[0].start + 1 == width:
        cited = sentence.text[evidence[0].char_start : evidence[-1].char_end + 1]
        if unicodedata.normalize("NFC", cited).lower().strip(_CITATION_EDGES).split() == words:
            return item  # An exact citation also disambiguates repeated occurrences.

    def overlaps(span: EvidenceRange, start: int, end: int) -> bool:
        return span.start <= end and span.end >= start

    found_literal = False
    matched: tuple[int, int] | None = None
    for start in range(len(sentence.tokens) - width + 1):
        token = sentence.tokens[start]
        if unicodedata.normalize("NFC", token.text).lower().lstrip(_CITATION_EDGES) != words[0]:
            continue
        end = start + width - 1
        text = sentence.text[token.start : sentence.tokens[end].end + 1]
        if unicodedata.normalize("NFC", text).lower().strip(_CITATION_EDGES).split() != words:
            continue
        found_literal = True
        if not any(overlaps(span, start, end) for span in evidence):
            continue  # Occurrences outside all cited ranges cannot make a citation ambiguous.
        if matched is not None:
            return None  # The citation touches multiple literal occurrences.
        matched = start, end

    if matched is None:
        # Multi-range evidence elsewhere can be a valid discontinuous or
        # inflected use, even when the literal form also occurs in the source.
        if not found_literal:
            return _trim_inflected_citation_at_price(item, sentence, words)
        return item if len(evidence) > 1 else None
    start, end = matched
    if not all(overlaps(span, start, end) for span in evidence):
        return None  # Do not silently drop a stray range or borrow from another occurrence.
    left, right = sentence.tokens[start].start, sentence.tokens[end].end
    return replace(item, evidence=(EvidenceRange(start, end, left, right, sentence.text[left : right + 1]),))


def _german_anchors(text: str) -> set[str]:
    words = _GERMAN_LETTERS.findall(unicodedata.normalize("NFC", text).casefold())
    return {word.translate(_GERMAN_UMLAUTS) for word in words if len(word) >= 4 and word not in _GERMAN_FUNCTION_WORDS}


def _has_german_lexical_anchor(item: EnrichmentItem) -> bool:
    # Negative check only. Short/fixed formulas and a single lexical anchor
    # are not enough to rule out irregular inflection or separable verbs.
    expected = _german_anchors(item.expression)
    if len(expected) < 2:
        return True
    quoted = _german_anchors(" ".join(span.surface_text for span in item.evidence))
    if expected & quoted:
        return True

    # Tolerate inflection and a leading participle ge-. This intentionally
    # does not certify meaning or word order; the user still reviews the use.
    def prefixes(words: set[str]) -> set[str]:
        return {form[:4] for word in words for form in (word, word.removeprefix("ge")) if len(form) >= 4}

    return bool(prefixes(expected) & prefixes(quoted))


def _uses_unspaced_script(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if (
            0x3040 <= code <= 0x30FF
            or 0x31F0 <= code <= 0x31FF
            or 0x3400 <= code <= 0x4DBF
            or 0x4E00 <= code <= 0x9FFF
            or 0x0E00 <= code <= 0x0EFF
            or 0x1000 <= code <= 0x109F
            or 0x1780 <= code <= 0x17FF
        ):
            return True
    return False


def _expression_lexical_token_count(expression: str) -> int:
    return sum(1 for part in expression.split() if any(ch.isalnum() for ch in part))


def _evidence_lexical_token_count(item: EnrichmentItem, sentence: SentenceInput) -> int:
    return sum(
        1
        for span in item.evidence
        for idx in range(span.start, span.end + 1)
        if any(ch.isalnum() for ch in sentence.tokens[idx].text)
    )


def _is_low_value_standalone_item(
    item: EnrichmentItem,
    sentence: SentenceInput,
    *,
    source_language: str | None = None,
) -> bool:
    """Suppress standalone single-word items and unsupported modal-particle entries."""
    if item.category == "modal_particle_usage":
        # A modal particle is only useful when the model explains both its meaning and pragmatic pattern.
        return not (item.meaning and item.grammar_pattern)
    is_unspaced = (
        (source_language is not None and source_language.casefold() in _UNSPACED_LANGUAGES)
        or _uses_unspaced_script(item.expression)
        or _uses_unspaced_script(sentence.text)
    )
    if is_unspaced:
        return False
    return _expression_lexical_token_count(item.expression) < 2 or _evidence_lexical_token_count(item, sentence) < 2
