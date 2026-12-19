"""Local checkpoints for mining work, separate from delivery and AI caches."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_KEY_VERSION = 1
_FILE_CHUNK = 1024 * 1024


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
    if _stat_identity(before) != _stat_identity(after) or _stat_identity(after) != _stat_identity(path.stat()):
        raise OSError("Mining input changed while it was being fingerprinted")
    return {"size": after.st_size, "sha256": digest.hexdigest()}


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

