"""Locate and cache local German word-family indexes without network I/O."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from anki_miner.config.paths import ANKI_MINER_HOME
from anki_miner.services.reading.word_families import WordFamilyIndex, load_word_family_index

_INDEX = "de-v1.json"


def german_word_family_index_path() -> Path:
    """Use a local replacement, if present, or the index shipped with the app.

    A present but invalid replacement is not silently ignored: the reader will
    report it and the curator can keep the ordinary order.
    """
    override = ANKI_MINER_HOME / "word_families" / _INDEX
    if override.exists():
        return override
    return bundled_german_word_family_index_path()


def bundled_german_word_family_index_path() -> Path:
    """Return the shipped pack even when a user replacement exists."""
    package = Path(__file__).resolve().parents[2]
    return package / "resources" / "word_families" / _INDEX


def _file_stamp(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@dataclass(frozen=True)
class CachedWordFamilyIndex:
    """One validated, user-local snapshot for the lifetime of a review."""

    path: Path
    stamp: tuple[int, int, int, int, int]
    index: WordFamilyIndex


def load_local_word_family_index(
    path: Path, cached: CachedWordFamilyIndex | None = None
) -> CachedWordFamilyIndex:
    """Reuse an unchanged file, but never cache a pack altered while parsing."""
    for _ in range(2):
        stamp = _file_stamp(path)
        if cached is not None and cached.path == path and cached.stamp == stamp:
            return cached
        try:
            index = load_word_family_index(path)
        except ValueError:
            if stamp == _file_stamp(path):
                raise
            continue
        if stamp == _file_stamp(path):
            return CachedWordFamilyIndex(path, stamp, index)
    raise OSError("German word-family index changed while it was being read")
