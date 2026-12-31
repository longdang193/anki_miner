"""Local checkpoints for mining work, separate from delivery and AI caches."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from anki_miner.models.learning_candidate import LearningCandidate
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
    return _curation_stage(words, source, None)


def enrichment_curation_stage(
    words: list[Any],
    source: str,
    *,
    needing_example: frozenset[int],
    no_discovery: frozenset[int],
    enriched: Mapping[int, LearningCandidate],
) -> str | None:
    """Identify a rebuilt mixed review, not a saved enrichment result."""
    return _curation_stage(
        words,
        source,
        {
            "needing_example": sorted(needing_example),
            "no_discovery": sorted(no_discovery),
            "enriched": dict(enriched),
        },
    )


def _draft_json_default(value: Any) -> object:
    if isinstance(value, LearningCandidate):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set) and all(isinstance(item, str) for item in value):
        return sorted(value)
    raise TypeError("Unsupported curation draft value")


def _curation_stage(words: list[Any], source: str, annotations: dict[str, Any] | None) -> str | None:
    mixed = annotations is not None
    digest = hashlib.sha256(b"enrichment-review-v1\n" if mixed else b"native-review-v2\n")
    encoder = json.JSONEncoder(
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
        sort_keys=mixed,
        default=_draft_json_default if mixed else None,
    )
    try:
        digest.update(encoder.encode(source).encode("ascii") + b"\n")
        if mixed:
            digest.update(encoder.encode(annotations).encode("ascii") + b"\n")
        for word in words:
            if isinstance(word, TokenizedWord):
                raw = encode_session_word(word)
                if mixed:
                    raw = {"word": raw}
            elif mixed and isinstance(word, LearningCandidate):
                raw = {"candidate": word}
            else:
                return None
            digest.update(encoder.encode(raw).encode("ascii") + b"\n")
    except (TypeError, ValueError, RecursionError):
        return None
    return ("enrichment-curation-" if mixed else "curation-") + digest.hexdigest()


def encode_session_word(word: TokenizedWord, *, include_examples: bool = True) -> dict[str, Any]:
    """Serialize a token to JSON primitives, with optional alternate occurrences."""
    raw = {name: getattr(word, name) for name in _WORD_FIELDS}
    if word.study_translation_pair is None:
        raw.pop("study_translation_pair")
    if not word.study_sentence_needs_review:
        # Preserve stage keys for existing drafts that have no unverified example.
        raw.pop("study_sentence_needs_review")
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
    if (pair := raw.get("study_translation_pair")) is not None:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not all(isinstance(value, str) and value for value in pair)
        ):
            raise ValueError("Invalid mining-session study translation")
        raw["study_translation_pair"] = tuple(pair)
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
    raw["phrase_proposals"] = tuple(
        (expression, tuple(map(tuple, spans))) for expression, spans in raw.get("phrase_proposals", ())
    )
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
            row = db.execute("SELECT payload FROM checkpoints WHERE session_key=? AND stage=?", (key, stage)).fetchone()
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
