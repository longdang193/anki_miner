"""Local checkpoints for mining work, separate from delivery and AI caches."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from typing import Any

from anki_miner.models.word import LineLemmas, SentenceEdit, TokenizedWord

_KEY_VERSION = 1
_FILE_CHUNK = 1024 * 1024
_WORD_FIELDS = tuple(field.name for field in fields(TokenizedWord) if field.name != "sentence_candidates")
_LINE_FIELDS = tuple(field.name for field in fields(LineLemmas))


class MiningSessionError(RuntimeError):
    """The application could not safely read or persist a local checkpoint."""


def session_key(kind: str, inputs: Mapping[str, object], policy: Mapping[str, object]) -> str:
    """Identify reusable work by its actual inputs and an explicit, non-secret policy.

    Callers select only result-affecting inputs for the stage being cached.
    Include the stage implementation/parser version in the supplied policy.
    Do not include an entire config, provider authorization, or export options.
    """
    if not kind:
        raise ValueError("A mining session kind is required")
    canonical = json.dumps(
        {"version": _KEY_VERSION, "kind": kind, "inputs": dict(inputs), "policy": dict(policy)},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _stat_identity(stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def file_identity(path: Path) -> dict[str, object]:
    """Hash a local input without loading it in memory or trusting mtime alone.

    This is potentially expensive on media. Compute on a worker; reuse one
    fingerprint within the same unit of work. Source paths and extensions
    that affect result provenance or parsing are separate inputs for callers.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        for chunk in iter(lambda: stream.read(_FILE_CHUNK), b""):
            digest.update(chunk)
        after = os.fstat(stream.fileno())
    # Windows path.stat and fstat may report different creation times for
    # the same open file after an overwrite (NTFS metadata tunneling). Compare
    # ctime only on the same handle; the path still must identify that file.
    if _stat_identity(before) != _stat_identity(after) or _stat_identity(after)[:4] != _stat_identity(path.stat())[:4]:
        raise OSError("Mining input changed while it was being fingerprinted")
    return {"size": after.st_size, "sha256": digest.hexdigest()}


def native_curation_stage(words: list[Any], source: str) -> str | None:
    """Bind a draft to all state offered to the curator, in the same row order.

    The shared word codec includes all token fields and alternate occurrences.
    Feed one row at a time into the digest to avoid copying a large review
    wholesale. Unserializable input may still be reviewed, just not restored.
    """
    digest = hashlib.sha256(b"native-review-v2\n")
    encoder = json.JSONEncoder(ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    try:
        digest.update(encoder.encode(source).encode("ascii") + b"\n")
        for word in words:
            if not isinstance(word, TokenizedWord):
                return None
            digest.update(encoder.encode(encode_session_word(word)).encode("ascii") + b"\n")
    except (TypeError, ValueError, RecursionError):
        return None
    return "curation-" + digest.hexdigest()


def encode_session_word(word: TokenizedWord, *, include_examples: bool = True) -> dict[str, Any]:
    """Serialize a token to JSON primitives, with optional alternate occurrences."""
    raw = {name: getattr(word, name) for name in _WORD_FIELDS}
    if include_examples:
        raw["sentence_candidates"] = [encode_session_word(example) for example in word.sentence_candidates]
    raw["video_file"] = str(word.video_file) if word.video_file is not None else None
    if edit := word.sentence_edit:
        raw["sentence_edit"] = {"text": edit.text, "target_start": edit.target_start, "target_end": edit.target_end}
    return raw


def decode_session_word(payload: object) -> TokenizedWord:
    """Rebuild a typed token or reject a malformed checkpoint."""
    if not isinstance(payload, dict):
        raise ValueError("Invalid mining-session word")
    raw = dict(payload)
    if not all(isinstance(raw.get(key), str) for key in ("surface", "lemma", "reading", "sentence")):
        raise ValueError("Invalid mining-session word text")
    if not all(type(raw.get(key)) in (int, float) for key in ("start_time", "end_time", "duration")):
        raise ValueError("Invalid mining-session word timing")
    raw["video_file"] = Path(raw["video_file"]) if raw.get("video_file") is not None else None
    for key in ("clip_override", "sentence_audio_window", "line_expansion", "line_skip"):
        if raw.get(key) is not None:
            raw[key] = tuple(raw[key])
    if "frequency_sources" in raw:
        raw["frequency_sources"] = [tuple(item) for item in raw["frequency_sources"]]
    if raw.get("sentence_edit") is not None:
        raw["sentence_edit"] = SentenceEdit(**raw["sentence_edit"])
    raw["sentence_candidates"] = [decode_session_word(example) for example in raw.get("sentence_candidates", [])]
    return TokenizedWord(**raw)


def encode_session_line(line: LineLemmas) -> dict[str, Any]:
    raw = {name: getattr(line, name) for name in _LINE_FIELDS}
    raw["lemmas"] = sorted(line.lemmas)
    raw["fronts"] = sorted(line.fronts)
    return raw


def decode_session_line(payload: dict[str, Any]) -> LineLemmas:
    raw = dict(payload)
    for name in ("lemmas", "fronts"):
        raw[name] = frozenset(raw[name])
    for name in ("lemma_spans", "front_spans"):
        raw[name] = tuple(map(tuple, raw[name]))
    return LineLemmas(**raw)


def encode_draft_word(word: TokenizedWord) -> dict[str, Any]:
    return encode_session_word(word, include_examples=False)


def decode_draft_word(payload: object) -> TokenizedWord | None:
    try:
        return decode_session_word(payload)
    except (TypeError, ValueError, RecursionError):
        return None


class MiningSessionStore:
    """Atomic, local, versioned JSON checkpoints. No implicit delivery or provider work.

    Each instance can be used from GUI or workers; it holds no shared SQLite
    connection. A checkpoint is committed in full or not at all. A stage can
    be one reading item, batch item, or reusable processing artifact. Only
    serialize data needed to resume; never persist credentials or live objects.
    """

    def __init__(self, root: Path) -> None:
        self.path = root / "checkpoints-v1.sqlite3"

    @contextmanager
    def _open(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            if write:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                db = sqlite3.connect(self.path, timeout=3.0)
            else:
                # A lookup should not create a cache or race a deletion by
                # recreating the database. URI paths are escaped by as_uri().
                db = sqlite3.connect(self.path.absolute().as_uri() + "?mode=ro", uri=True, timeout=3.0)
            try:
                with db:
                    if write:
                        db.execute(
                            "CREATE TABLE IF NOT EXISTS checkpoints ("
                            "session_key TEXT NOT NULL, stage TEXT NOT NULL, payload TEXT NOT NULL,"
                            "PRIMARY KEY(session_key, stage))"
                        )
                    yield db
            finally:
                db.close()
        except (OSError, sqlite3.Error) as exc:
            raise MiningSessionError("Could not access saved mining sessions") from exc

    def load(self, key: str, stage: str) -> dict[str, Any] | None:
        """Load a single checkpoint. Missing/invalid JSON never becomes a cache hit."""
        if not self.path.exists():
            return None
        with self._open() as db:
            row = db.execute(
                "SELECT payload FROM checkpoints WHERE session_key=? AND stage=?", (key, stage)
            ).fetchone()
        if row is None:
            return None
        try:
            payload = json.loads(row[0])
        except (TypeError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None

    def save(self, key: str, stage: str, payload: Mapping[str, object]) -> None:
        """Replace one checkpoint without touching any other saved work."""
        if not key or not stage or not isinstance(payload, Mapping):
            raise ValueError("A checkpoint needs a session key, stage and object payload")
        encoded = json.dumps(dict(payload), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        with self._open(write=True) as db:
            db.execute(
                "INSERT INTO checkpoints VALUES (?, ?, ?) "
                "ON CONFLICT(session_key, stage) DO UPDATE SET payload=excluded.payload",
                (key, stage, encoded),
            )

    def delete(self, key: str) -> None:
        """Delete this session's saved work, without touching unrelated sessions or delivery."""
        if not self.path.exists():
            return
        with self._open(write=True) as db:
            db.execute("DELETE FROM checkpoints WHERE session_key=?", (key,))

