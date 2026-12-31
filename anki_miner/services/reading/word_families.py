"""Read the optional German word-family index and arrange curator rows.

The version 1 file supplies direct, POS-specific links. The view can lay out
short anchored paths without claiming transitive semantic evidence.
Showing a word next to a base never changes the selected word or asserts that
the two contextual senses match.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NamedTuple, cast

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
_MAX_HIDDEN_STEPS = 2
_MAX_EXAMPLE_CONTEXT = 48
_MAX_EXAMPLE_LENGTH = 120
_POS = frozenset({"ADJ", "ADV", "NOUN", "PROPN", "VERB"})
_LINK_KINDS = frozenset({"relative", "compound", "form_related"})
_SOURCES = frozenset({"german_dictionary", "derivbase_v2", "derivcelex_v1"})
_CORROBORATING_SOURCES = frozenset({"derivbase_v2", "derivcelex_v1"})
_ENTRY_FIELDS = frozenset({"lemma", "pos", "base", "base_pos", "kind", "sources"})
_TEACHING_POS = {"VERB": 0, "NOUN": 1, "ADJ": 2, "ADV": 3, "PROPN": 4}
_FAMILY_ROLES = {"base": 0, "relative": 1, "compound": 2}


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
    source_example: str | None = None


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


def _source_example(word: TokenizedWord) -> str | None:
    """Return one bounded exact excerpt around an attested surface span."""
    if word.example_is_generated or word.sentence_edit is not None:
        return None
    sentence, start, end = word.sentence, word.surface_start, word.surface_end
    if (
        not 0 <= start < end <= len(sentence)
        or end - start > _MAX_EXAMPLE_CONTEXT
        or sentence[start:end] != word.surface
    ):
        return None

    # Short source lines are already useful; crop long ones at whitespace
    # rather than inventing a collocation or consulting another resource.
    left, right = max(0, start - _MAX_EXAMPLE_CONTEXT), min(len(sentence), end + _MAX_EXAMPLE_CONTEXT)
    if left and not sentence[left - 1].isspace():
        match = re.search(r"\s", sentence[left:start])
        left = left + match.end() if match else start
    if right < len(sentence) and not sentence[right].isspace():
        matches = list(re.finditer(r"\s", sentence[end:right]))
        right = end + matches[-1].start() if matches else end
    example = sentence[left:right].strip()
    if not len(word.surface) < len(example) <= _MAX_EXAMPLE_LENGTH or len(example.split()) < 2:
        return None
    return example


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
            parts = next(iter(decompositions))
            explanation = " + ".join(parts)
            if base is not None and not any(_normalized(part) == base[0] for part in parts):
                base = None
        else:
            explanation = "Compound; no single confirmed decomposition."
            base = None
        return WordFamilyRow(row_index, label if base is not None else None, "compound", explanation, sources, base)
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
    return WordFamilyRow(row_index, label, "form_related", f"Form related to {label}; meaning not confirmed.", sources)


class _HiddenBridge(NamedTuple):
    endpoint: FamilyKey
    names: tuple[str, ...]
    sources: tuple[str, ...]


def _family_paths(
    parents: dict[FamilyKey, FamilyKey], bridges: dict[FamilyKey, _HiddenBridge]
) -> dict[FamilyKey, tuple[FamilyKey, int] | None]:
    """Resolve unique parent paths, counting verified hidden steps in their depth.

    Each key is visited at most once as an unseen path step. Cycles, possible
    in local packs, are unresolved rather than ordered by an arbitrary cut.
    """

    paths: dict[FamilyKey, tuple[FamilyKey, int] | None] = {}
    for start in parents:
        if start in paths:
            continue
        pending: list[FamilyKey] = []
        seen: set[FamilyKey] = set()
        node = start
        while node not in paths and node in parents and node not in seen:
            pending.append(node)
            seen.add(node)
            node = parents[node]
        resolved = None if node in seen else paths.get(node, (node, 0))
        for child in reversed(pending):
            if resolved is not None:
                bridge = bridges.get(child)
                resolved = (resolved[0], resolved[1] + 1 + (len(bridge.names) if bridge else 0))
            paths[child] = resolved
    return paths


def _bridge_hidden_parent(
    child: FamilyKey,
    parent: FamilyKey,
    visible: set[FamilyKey],
    labels: dict[FamilyKey, str],
    index: WordFamilyIndex,
) -> _HiddenBridge | None:
    """Walk only short, verified relative links to another visible lesson row."""
    via: list[str] = []
    sources: set[str] = set()
    seen = {child}
    for _ in range(_MAX_HIDDEN_STEPS):
        if parent in seen or parent in visible:
            return None
        seen.add(parent)
        via.append(labels[parent])
        links = index._by_lemma.get(parent)
        if not links:
            return None
        step = _row_for_links(-1, parent, links)
        if step.kind != "relative" or step.family_key is None or step.family_label is None:
            return None
        sources.update(step.sources)
        parent = step.family_key
        labels.setdefault(parent, step.family_label)
        if parent in seen:
            # Keep the cycle visible to _family_paths even if the cyclic node
            # is absent from the curator; descendants must remain hints.
            return _HiddenBridge(child, (), ())
        if parent in visible:
            return _HiddenBridge(parent, tuple(reversed(via)), tuple(sorted(sources)))
    return None


class _LearningStep(NamedTuple):
    position: int
    lemma: str
    occurrences: int
    key: FamilyKey
    depth: int
    row: WordFamilyRow


def group_word_families(rows: Sequence[tuple[int, TokenizedWord]], index: WordFamilyIndex) -> tuple[WordFamilyRow, ...]:
    """Lay out direct learning steps; uncertain links are display hints only.

    Confirmed relatives are ordered by depth, then a simple verb/noun/adjective
    teaching order within each step. Compounds follow in a separate block and
    never connect families; more frequent source forms come first there.
    Original order breaks ties and is preserved for
    words outside groups of at least two distinct entries.
    """

    classified: list[tuple[FamilyKey | None, WordFamilyRow]] = []
    seen_rows: set[int] = set()
    parents: dict[FamilyKey, FamilyKey] = {}
    labels: dict[FamilyKey, str] = {}
    for row_index, word in rows:
        if row_index in seen_rows:
            raise ValueError("duplicate curator row index")
        seen_rows.add(row_index)
        key = _word_key(word)
        links = index._by_lemma.get(key) if key is not None else None
        result = (
            _row_for_links(row_index, key, links)
            if key is not None and links
            else WordFamilyRow(row_index, None, "ungrouped")
        )
        if key is not None and result.family_key is not None and result.family_label is not None:
            labels.setdefault(result.family_key, result.family_label)
            if result.kind == "relative":
                parents[key] = result.family_key
        classified.append((key, result))

    visible = {key for key, _ in classified if key is not None}
    bridges: dict[FamilyKey, _HiddenBridge] = {}
    for child, parent in parents.items():
        bridge = _bridge_hidden_parent(child, parent, visible, labels, index)
        if bridge is not None:
            parents[child] = bridge.endpoint
            bridges[child] = bridge

    paths = _family_paths(parents, bridges)
    destinations: dict[int, tuple[FamilyKey, int]] = {}
    roots: set[FamilyKey] = set()
    for key, result in classified:
        if key is None or result.family_key is None:
            continue
        if result.kind == "relative":
            path = paths[key]
        elif result.kind == "compound":
            # Stay with the constituent's established family without using
            # the compound itself as a semantic edge or linking its other base.
            path = paths.get(result.family_key, (result.family_key, 0))
        else:
            continue
        if path is not None:
            destinations[result.row_index] = path
            roots.add(path[0])

    families: dict[FamilyKey, list[_LearningStep]] = {}
    resolved_rows: list[WordFamilyRow] = []
    for position, (key, result) in enumerate(classified):
        if key is not None:
            destination = destinations.get(result.row_index)
            if destination is None and key in roots:
                destination = (key, 0)
                result = WordFamilyRow(result.row_index, labels[key], "base", family_key=key)
            if destination is not None:
                family, depth = destination
                word = rows[position][1]
                result = replace(
                    result, family_label=labels[family], family_key=family, source_example=_source_example(word)
                )
                bridge = bridges.get(key)
                if bridge is not None and result.kind == "relative":
                    intermediates = " → ".join(bridge.names)
                    result = replace(
                        result,
                        explanation=f"Verified word-family path to {labels[bridge.endpoint]} via {intermediates}.",
                        sources=tuple(sorted(set(result.sources).union(bridge.sources))),
                    )
                families.setdefault(family, []).append(
                    _LearningStep(position, word.lemma, max(0, word.occurrence_count), key, depth, result)
                )
            elif result.kind == "relative" and paths[key] is None:
                result = replace(
                    result,
                    kind="form_related",
                    family_key=None,
                    explanation="Direct links form a cycle; no reliable order.",
                )
        resolved_rows.append(result)

    def preference(item: _LearningStep) -> tuple[int, int, int]:
        role = _FAMILY_ROLES[item.row.kind]
        if item.row.kind == "compound":
            return role, -item.occurrences, len(item.lemma)
        return role, item.depth, _TEACHING_POS[item.key[1]]

    def first_core(items: list[_LearningStep]) -> int:
        return next((item.position for item in items if item.row.kind != "compound"), items[0].position)

    groups = [items for items in families.values() if len({item.key for item in items}) > 1]
    ordered = [item.row for items in sorted(groups, key=first_core) for item in sorted(items, key=preference)]
    grouped = {row.row_index for row in ordered}
    ordered.extend(
        replace(row, family_key=None, source_example=None) if row.family_key is not None else row
        for row in resolved_rows
        if row.row_index not in grouped
    )
    return tuple(ordered)
