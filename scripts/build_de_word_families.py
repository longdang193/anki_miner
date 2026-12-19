#!/usr/bin/env python3
"""Build a versioned offline German word-family index from two local archives."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import TypedDict
from zipfile import ZipFile

_POS = {"N": "NOUN", "V": "VERB", "A": "ADJ"}
_RULE = re.compile(r"d[NVA]{2}\d+(?:\.\d+)?(\*)?>")
_PARTICLES = (
    "ab",
    "an",
    "auf",
    "aus",
    "bei",
    "dar",
    "durch",
    "ein",
    "empor",
    "entgegen",
    "fest",
    "fort",
    "her",
    "hin",
    "los",
    "mit",
    "nach",
    "nieder",
    "statt",
    "um",
    "unter",
    "vor",
    "vorbei",
    "weg",
    "weiter",
    "wieder",
    "zu",
    "zurück",
    "zusammen",
    "über",
)
_FAMILIES = "derivbase/DErivBase-v2.0-families.txt"
_PATHS = "derivbase/DErivBase-v2.0-rulePaths.txt"
_SUPPLEMENT = Path(__file__).with_name("de_word_family_dictionary_notes.json")
_SOURCES = ["derivbase_v2", "derivcelex_v1"]
Key = tuple[str, str]
Link = tuple[Key, Key, str]


class Entry(TypedDict, total=False):
    lemma: str
    pos: str
    base: str
    base_pos: str
    kind: str
    sources: list[str]
    parts: list[str]


def _key(value: str) -> Key:
    word, tag = value.rsplit("_", 1)
    return unicodedata.normalize("NFC", word), _POS[tag[0]]


def _celex_families(path: Path) -> dict[Key, set[str]]:
    index: dict[Key, set[str]] = defaultdict(set)
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            fields = line.split()
            if fields and fields[0].isdigit():
                for word in fields[1:]:
                    if word.rsplit("_", 1)[-1] in _POS:
                        index[_key(word)].add(fields[0])
    if not index:
        raise ValueError("No DErivCELEX families found.")
    return index


def _same_celex_group(a: Key, b: Key, groups: dict[Key, set[str]]) -> bool:
    left, right = groups.get(a), groups.get(b)
    return left is not None and len(left) == 1 and left == right


def _direct_link(fields: list[str]) -> tuple[Key, Key] | None:
    if len(fields) != 6 or fields[2] != "1":
        return None
    match = _RULE.fullmatch(fields[4])
    if match is None:
        return None
    a, b = _key(fields[0]), _key(fields[1])
    if (_key(fields[3]), _key(fields[5])) != (a, b) or a == b:
        return None
    return (b, a) if match[1] else (a, b)


def _looks_like_particle_verb(key: Key, verbs: set[str]) -> bool:
    word, pos = key
    return pos == "VERB" and any(word.startswith(p) and word[len(p) :] in verbs for p in _PARTICLES)


def _corroborated_entries(derivbase_zip: Path, derivcelex_file: Path) -> list[Entry]:
    celex = _celex_families(derivcelex_file)
    with ZipFile(derivbase_zip) as archive:
        clusters: dict[Key, int] = {}
        with archive.open(_FAMILIES) as file:
            for number, line in enumerate(file):
                for token in line.decode("utf-8-sig").split():
                    key = _key(token)
                    clusters[key] = number if key not in clusters else -1
        if not clusters:
            raise ValueError("No DErivBase clusters found.")
        verbs = {word for word, pos in clusters if pos == "VERB"}
        links: set[Link] = set()
        with archive.open(_PATHS) as file:
            for line in file:
                directed = _direct_link(line.decode("utf-8-sig").split())
                if directed is None:
                    continue
                base, child = directed
                cluster = clusters.get(base, -1)
                if cluster < 0 or cluster != clusters.get(child) or not _same_celex_group(base, child, celex):
                    continue
                if not all(word.isalpha() for word, _ in directed):
                    continue
                risky = (
                    base[1] == child[1] == "VERB"
                    or _looks_like_particle_verb(base, verbs)
                    or _looks_like_particle_verb(child, verbs)
                )
                links.add((base, child, "form_related" if risky else "relative"))
    if not links:
        raise ValueError("No corroborated German family links found; check the input versions.")
    return [
        Entry(lemma=child[0], pos=child[1], base=base[0], base_pos=base[1], kind=kind, sources=_SOURCES)
        for base, child, kind in sorted(links)
    ]


def build_index(derivbase_zip: Path, derivcelex_file: Path) -> list[Entry]:
    direct = _corroborated_entries(derivbase_zip, derivcelex_file)
    supplement: list[Entry] = json.loads(_SUPPLEMENT.read_text(encoding="utf-8"))
    by_link = {(e["lemma"], e["pos"], e["base"], e["base_pos"]): e for e in direct}
    for entry in supplement:
        key = (entry["lemma"], entry["pos"], entry["base"], entry["base_pos"])
        old = by_link.get(key)
        if old is not None and old["kind"] == "form_related" and entry["kind"] == "relative":
            continue
        reverse = (entry["base"], entry["base_pos"], entry["lemma"], entry["pos"])
        by_link.pop(reverse, None)  # Keep one display orientation for a curated pair.
        by_link[key] = entry
    return [by_link[key] for key in sorted(by_link)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derivbase", type=Path, required=True, help="Original DErivBase 2.0 ZIP")
    parser.add_argument("--derivcelex", type=Path, required=True, help="Original DErivCELEX v1 text file")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    entries = build_index(args.derivbase, args.derivcelex)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    rows = ",\n".join("    " + json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in entries)
    out = '{\n  "version": 1,\n  "entries": [\n' + rows + "\n  ]\n}\n"
    args.output.write_text(out, encoding="utf-8", newline="\n")
    print(f"Wrote {len(entries):,} entries to {args.output}")


if __name__ == "__main__":
    main()
