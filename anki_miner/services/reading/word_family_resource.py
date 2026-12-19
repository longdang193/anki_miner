"""Locate the local German word-family index without downloading or opening it."""

from pathlib import Path

from anki_miner.config.paths import ANKI_MINER_HOME

_INDEX = "de-v1.json"


def german_word_family_index_path() -> Path:
    """Use a local replacement, if present, or the index shipped with the app.

    A present but invalid replacement is not silently ignored: the reader will
    report it and the curator can keep the ordinary order.
    """
    override = ANKI_MINER_HOME / "word_families" / _INDEX
    if override.exists():
        return override
    package = Path(__file__).resolve().parents[2]
    return package / "resources" / "word_families" / _INDEX
