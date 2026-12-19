"""Read the optional German word-family index and arrange curator rows.

The version 1 file supplies direct, POS-specific links, not connected
components. Showing a word next to a base never changes the selected word,
and a form-related link does not assert that two contextual senses match.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from anki_miner.models.word import TokenizedWord

FamilyKey = tuple[str, str]
LinkKind = Literal["relative", "compound", "form_related"]
RowKind = Literal["base", "relative", "compound", "form_related", "ungrouped"]

_MAX_INDEX_BYTES = 32 * 1024 * 1024
_MAX_ENTRIES = 150_000
_MAX_LINKS_PER_WORD = 32
_MAX_TEXT_LENGTH = 128
_MAX_PARTS = 12
_POS = frozenset({"ADJ", "ADV", "NOUN", "PROPN", "VERB"})
_LINK_KINDS = frozenset({"relative", "compound", "form_related"})
_SOURCES = frozenset({"german_dictionary", "derivbase_v2", "derivcelex_v1"})
_CORROBORATING_SOURCES = frozenset({"derivbase_v2", "derivcelex_v1"})
_ENTRY_FIELDS = frozenset({"lemma", "pos", "base", "base_pos", "kind", "sources"})
_KIND_ORDER: dict[RowKind, int] = {"base": 0, "relative": 1, "compound": 2, "form_related": 3, "ungrouped": 4}


@dataclass(frozen=True, slots=True)
class _Link:
    base: FamilyKey
    label: str
    kind: LinkKind
    sources: tuple[str, ...]
    parts: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class WordFamilyIndex:
    """Immutable version 1 index, shared safely between curator views."""

    _by_lemma: Mapping[FamilyKey, tuple[_Link, ...]]


@dataclass(frozen=True, slots=True)
class WordFamilyRow:
    """Display-only classification of one original row."""

    row_index: int
    family_label: str | None
    kind: RowKind
    explanation: str | None = None
    sources: tuple[str, ...] = ()
    family_key: FamilyKey | None = None


def _normalized(lemma: str) -> str:
    # Do not casefold: "Maße" and "Masse" are different German lemmas.
    return unicodedata.normalize("NFC", lemma).lower()


def _spelling(value: object, *, linker_allowed: bool = False) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= _MAX_TEXT_LENGTH:
        raise ValueError("invalid lemma or compound part")
    value = unicodedata.normalize("NFC", value)
    letters = value[1:-1] if linker_allowed and value.startswith("-") and value.endswith("-") else value
    if not all(piece.isalpha() for piece in letters.split("-")):
        raise ValueError("invalid characters in lemma or compound part")
    return value


def _key(lemma: str, pos: object) -> FamilyKey:
    if not isinstance(pos, str) or pos not in _POS:
        raise ValueError("expected a supported UPOS tag")
    return _normalized(lemma), pos


def _parts(value: object, kind: LinkKind, lemma: str) -> tuple[str, ...]:
    if kind != "compound" or not isinstance(value, list) or not 2 <= len(value) <= _MAX_PARTS:
        raise ValueError("invalid compound decomposition")
    parts = tuple(_spelling(part, linker_allowed=True) for part in value)
    if sum(not part.startswith("-") for part in parts) < 2:
        raise ValueError("compound decomposition requires two constituents")
    if _normalized("".join(parts)).replace("-", "") != _normalized(lemma).replace("-", ""):
        raise ValueError("compound decomposition does not spell the lemma")
    return parts


def _entry(raw: object) -> tuple[FamilyKey, _Link]:
    if not isinstance(raw, dict) or raw.keys() - {"parts"} != _ENTRY_FIELDS:
        raise ValueError("invalid entry fields")
    lemma = _spelling(raw["lemma"])
    key = _key(lemma, raw["pos"])
    label = _spelling(raw["base"])
    base = _key(label, raw["base_pos"])
    if key == base:
        raise ValueError("a direct link cannot point to itself")
    raw_kind = raw["kind"]
    if not isinstance(raw_kind, str) or raw_kind not in _LINK_KINDS:
        raise ValueError("unsupported relation kind")
    kind = cast("LinkKind", raw_kind)
    sources = raw["sources"]
    if (
        not isinstance(sources, list)
        or not 1 <= len(sources) <= len(_SOURCES)
        or any(not isinstance(source, str) or source not in _SOURCES for source in sources)
        or len(set(sources)) != len(sources)
    ):
        raise ValueError("unsupported or duplicate source")
    parts = _parts(raw["parts"], kind, lemma) if "parts" in raw else ()
    return key, _Link(base, label, kind, tuple(sorted(sources)), parts)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def load_word_family_index(path: Path) -> WordFamilyIndex:
    """Load bounded UTF-8 data; never accept a partially valid or newer pack."""

    with path.open("rb") as stream:
        raw = stream.read(_MAX_INDEX_BYTES + 1)
    if len(raw) > _MAX_INDEX_BYTES:
        raise ValueError("Word family index exceeds the allowed size")
    try:
        payload = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid word family index JSON") from exc
    if (
        not isinstance(payload, dict)
        or payload.keys() != {"version", "entries"}
        or type(payload["version"]) is not int
        or payload["version"] != 1
        or not isinstance(payload["entries"], list)
        or len(payload["entries"]) > _MAX_ENTRIES
    ):
        raise ValueError("Unsupported word family index schema or entry count")
    claims: dict[FamilyKey, dict[tuple[FamilyKey, LinkKind, tuple[str, ...]], _Link]] = {}
    for number, item in enumerate(payload["entries"], 1):
        try:
            key, link = _entry(item)
        except ValueError as exc:
            raise ValueError(f"Invalid word family index entry {number}: {exc}") from exc
        direct = claims.setdefault(key, {})
        signature = link.base, link.kind, link.parts
        if prior := direct.get(signature):
            direct[signature] = _Link(
                link.base, prior.label, link.kind, tuple(sorted(set(link.sources) | set(prior.sources))), link.parts
            )
        elif len(direct) == _MAX_LINKS_PER_WORD:
            raise ValueError(f"Too many direct claims for word family index entry {number}")
        else:
            direct[signature] = link
    return WordFamilyIndex(MappingProxyType({key: tuple(links.values()) for key, links in claims.items()}))


def _word_key(word: TokenizedWord) -> FamilyKey | None:
    if not word.lemma or not word.pos:
        return None
    pos = word.pos.upper()
    if pos not in _POS:
        return None
    return _normalized(word.lemma), pos


def _row_for_links(row_index: int, key: FamilyKey, links: tuple[_Link, ...]) -> WordFamilyRow:
    # A unique, explicit dictionary link can settle competing dataset
    # links. Do not ignore a competing compound or explicit uncertainty.
    if all(link.kind == "relative" for link in links):
        dictionary_links = tuple(link for link in links if "german_dictionary" in link.sources)
        if len({link.base for link in dictionary_links}) == 1:
            links = dictionary_links
    # Different POS labels of the same spelling are different candidates.
    bases = {link.base: link.label for link in links}
    label, base = (links[0].label, links[0].base) if len(bases) == 1 else (None, None)
    sources = tuple(sorted({source for link in links for source in link.sources}))
    kinds = {link.kind for link in links}
    if kinds == {"compound"}:
        decompositions = {link.parts for link in links if link.parts}
        if len(decompositions) == 1:
            explanation = " + ".join(next(iter(decompositions)))
        else:
            explanation = "Compound; no single confirmed decomposition."
        return WordFamilyRow(row_index, label, "compound", explanation, sources, base)
    if len(bases) > 1:
        labels = ", ".join(sorted(set(bases.values())))
        return WordFamilyRow(
            row_index, None, "form_related", f"Possible bases: {labels}. No single family confirmed.", sources
        )
    if (
        base is not None
        and kinds == {"relative"}
        and not (key[1] == base[1] == "VERB")
        and ("german_dictionary" in sources or _CORROBORATING_SOURCES.issubset(sources))
    ):
        return WordFamilyRow(row_index, label, "relative", f"Direct word-family link to {label}.", sources, base)
    return WordFamilyRow(
        row_index, label, "form_related", f"Form related to {label}; meaning not confirmed.", sources, base
    )


def group_word_families(rows: Sequence[tuple[int, TokenizedWord]], index: WordFamilyIndex) -> tuple[WordFamilyRow, ...]:
    """Group only directly linked words, retaining every original row exactly once.

    Families follow the first appearance of any member in the input ordering.
    Within each, base rows precede direct relatives, then compounds and
    uncertain form relations; ties preserve curator order. Unanchored rows
    follow in curator order. No indirect links or spelling guesses are made.
    """

    keys: list[FamilyKey | None] = []
    results: list[WordFamilyRow] = []
    anchors: dict[FamilyKey, str] = {}
    seen_rows: set[int] = set()
    for row_index, word in rows:
        if row_index in seen_rows:
            raise ValueError("duplicate curator row index")
        seen_rows.add(row_index)
        key = _word_key(word)
        keys.append(key)
        links = index._by_lemma.get(key) if key is not None else None
        result = (
            _row_for_links(row_index, key, links)
            if key is not None and links
            else WordFamilyRow(row_index, None, "ungrouped")
        )
        if (
            result.kind in {"relative", "compound"}
            and result.family_key is not None
            and result.family_label is not None
        ):
            anchors.setdefault(result.family_key, result.family_label)
        results.append(result)

    families: dict[FamilyKey, list[WordFamilyRow]] = {}
    unanchored: list[WordFamilyRow] = []
    for key, result in zip(keys, results, strict=True):
        if result.kind == "ungrouped" and key is not None and key in anchors:
            result = WordFamilyRow(result.row_index, anchors[key], "base", family_key=key)
        if result.family_key is None:
            unanchored.append(result)
        else:
            families.setdefault(result.family_key, []).append(result)
    return tuple(
        [row for family in families.values() for row in sorted(family, key=lambda row: _KIND_ORDER[row.kind])]
        + unanchored
    )
