"""S18 governance: requirements resolve, and no import name is pinned twice."""

from __future__ import annotations

import importlib
from importlib.util import find_spec
from itertools import combinations
from urllib.parse import unquote, urlsplit

from anki_miner.languages import AVAILABLE_LANGUAGES, SHARED_PACK_CODES
from anki_miner.languages.pack_spec import ArtifactSpec, LanguagePack, PackComponent


def _packs():
    out = {}
    for code in (*AVAILABLE_LANGUAGES, *SHARED_PACK_CODES):
        if find_spec(f"anki_miner.languages.{code}") is None:
            continue
        if find_spec(f"anki_miner.languages.{code}.pack") is not None:
            out[code] = importlib.import_module(f"anki_miner.languages.{code}.pack").PACK
    return out


def test_every_requirement_is_a_shared_pack_with_a_manifest():
    packs = _packs()
    for pack in packs.values():
        for requirement in pack.requires:
            assert requirement in SHARED_PACK_CODES
            assert requirement in packs


def _conflicting_pins(packs):
    """The same import may vary by target, but never offer two versions on an overlapping target."""
    pins = {}
    for pack in packs.values():
        for comp in pack.components:
            specs = [(None, comp.universal)] if comp.universal else list((comp.per_platform or {}).items())
            for platform, spec in specs:
                filename = unquote(urlsplit(spec.url).path.rsplit("/", 1)[-1])
                version = filename.split("-")[1]
                pins.setdefault(comp.import_name, []).append((pack.code, comp.abi, platform, version))
    conflicts = []
    for name, records in pins.items():
        for left, right in combinations(records, 2):
            _left_pack, left_abi, left_platform, left_version = left
            _right_pack, right_abi, right_platform, right_version = right
            abi_overlap = left_abi is None or right_abi is None or left_abi == right_abi
            platform_overlap = left_platform is None or right_platform is None or left_platform == right_platform
            if abi_overlap and platform_overlap and left_version != right_version:
                conflicts.append((name, left, right))
    return conflicts


def test_no_import_name_is_pinned_at_two_urls():
    assert not _conflicting_pins(_packs())


def _artifact(version: str) -> ArtifactSpec:
    return ArtifactSpec(
        f"https://files.pythonhosted.org/example-{version}-py3-none-any.whl", "0" * 64, "wheel", "example/"
    )


def test_platform_and_abi_specific_pins_do_not_conflict():
    linux = ("linux", "x86_64")
    mac = ("darwin", "x86_64")
    first = PackComponent(
        "example",
        True,
        ("__init__.py",),
        per_platform={linux: _artifact("2.4.1%2Bcpu"), mac: _artifact("2.2.2")},
        abi=(3, 12),
    )
    second = PackComponent("example", True, ("__init__.py",), per_platform={linux: _artifact("2.6.0")}, abi=(3, 13))
    third = PackComponent("example", True, ("__init__.py",), per_platform={mac: _artifact("2.2.2")}, abi=(3, 12))
    packs = {"a": LanguagePack("a", 1, (first, second)), "b": LanguagePack("b", 1, (third,))}
    assert not _conflicting_pins(packs)


def test_overlapping_platform_or_universal_pins_still_conflict():
    linux = ("linux", "x86_64")
    first = PackComponent(
        "example", True, ("__init__.py",), per_platform={linux: _artifact("2.4.1%2Bcpu")}, abi=(3, 12)
    )
    same_target = PackComponent(
        "example", True, ("__init__.py",), per_platform={linux: _artifact("2.4.2%2Bcpu")}, abi=(3, 12)
    )
    universal = PackComponent("example", True, ("__init__.py",), universal=_artifact("2.4.2"))
    packs = {"a": LanguagePack("a", 1, (first,)), "b": LanguagePack("b", 1, (same_target, universal))}
    assert len(_conflicting_pins(packs)) == 3
