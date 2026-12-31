"""Cheap readiness check for the German spaCy transformer model."""

from __future__ import annotations

import sys
from importlib.machinery import ExtensionFileLoader, PathFinder
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path

from anki_miner.languages._spaced.availability import module_importable, spaced_missing_reason
from anki_miner.languages.de.morphology import DE_MODEL_PACKAGE

_spacy_missing_reason = spaced_missing_reason("de", "German", DE_MODEL_PACKAGE)
_TRANSFORMER_MODULES = ("spacy_curated_transformers", "curated_transformers", "curated_tokenizers", "torch")


def _has_transformer_factory() -> bool:
    # spaCy discovers this factory through distribution metadata, not just the
    # package directory. The managed pack ships the plugin's dist-info for this.
    try:
        plugin = distribution("spacy-curated-transformers")
    except PackageNotFoundError:
        return False
    return bool(plugin.entry_points.select(group="spacy_factories", name="curated_transformer"))


def _native_modules_available(
    package: str,
    children: tuple[str, ...],
    *,
    managed_pack: str,
    managed_abi_mismatch: bool,
) -> bool:
    """Resolve extension loaders for this interpreter without importing their parents."""
    try:
        root = find_spec(package)
        if root is None or root.submodule_search_locations is None:
            return False
        if managed_abi_mismatch:
            for location in root.submodule_search_locations:
                parent = Path(location).parent
                if parent.name == managed_pack and parent.parent.name == "language_packs":
                    # These app-managed artifacts are pinned to 3.12. Trust that
                    # contract even if an old extension has a generic suffix.
                    return False
        for child in children:
            spec = root
            fullname = package
            for part in child.split("."):
                if spec.submodule_search_locations is None:
                    return False
                fullname += "." + part
                # importlib.util.find_spec("torch._C") would import Torch.
                child_spec = PathFinder.find_spec(fullname, spec.submodule_search_locations)
                if child_spec is None:
                    return False
                spec = child_spec
            if not isinstance(spec.loader, ExtensionFileLoader):
                return False
        return True
    except (ImportError, OSError, RuntimeError, ValueError):
        return False


def _transformer_runtime_available(managed_abi_mismatch: bool) -> bool:
    return (
        all(module_importable(name) for name in _TRANSFORMER_MODULES)
        and _native_modules_available(
            "spacy",
            ("tokens.doc",),
            managed_pack="_spacy",
            managed_abi_mismatch=managed_abi_mismatch,
        )
        and _native_modules_available(
            "torch",
            ("_C",),
            managed_pack="_spacy_transformer",
            managed_abi_mismatch=managed_abi_mismatch,
        )
        and _native_modules_available(
            "curated_tokenizers",
            ("_bbpe", "_spp", "_wordpiece"),
            managed_pack="_spacy_transformer",
            managed_abi_mismatch=managed_abi_mismatch,
        )
        and _has_transformer_factory()
    )


def german_missing_reason() -> str | None:
    base_reason = _spacy_missing_reason()
    managed_abi_mismatch = sys.version_info[:2] != (3, 12)
    incompatible_source = managed_abi_mismatch and not getattr(sys, "frozen", False)
    if base_reason is not None and not incompatible_source:
        return base_reason

    # A missing model must not hide an interpreter/runtime mismatch. Give
    # specific model guidance only when this source runtime passes the probe.
    if _transformer_runtime_available(managed_abi_mismatch):
        return base_reason
    if incompatible_source:
        return (
            "German mining needs the spaCy transformer runtime. "
            "Use the installed Anki Miner app or launch this checkout with Python 3.12."
        )
    return (
        "German mining needs the spaCy transformer runtime. "
        "Check the German language pack in Settings -> Mining Language."
    )
