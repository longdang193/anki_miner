"""Cheap readiness check for the German spaCy transformer model."""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, distribution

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


def german_missing_reason() -> str | None:
    base_reason = _spacy_missing_reason()
    if base_reason is not None:
        return base_reason

    # Check what's on sys.path, not just what's on disk. A managed CPython 3.12
    # pack is deliberately not mounted in a 3.13 dev process. A compatible pip
    # install can still provide the runtime, regardless of managed pack support.
    if all(module_importable(name) for name in _TRANSFORMER_MODULES) and _has_transformer_factory():
        return None

    if not getattr(sys, "frozen", False) and sys.version_info[:2] != (3, 12):
        return (
            "German mining needs the spaCy transformer runtime. "
            "Use the installed Anki Miner app or launch this checkout with Python 3.12."
        )
    return (
        "German mining needs the spaCy transformer runtime. "
        "Check the German language pack in Settings -> Mining Language."
    )
