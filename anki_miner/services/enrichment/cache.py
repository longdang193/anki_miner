"""Durable, token-validated cache for sentence enrichment results."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
import unicodedata
from collections.abc import Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal
from urllib.parse import parse_qsl, urlsplit

from anki_miner.services.enrichment.schemas import ValidationFlag, bound_validation_flags

CacheState = Literal["pending", "running", "succeeded", "partial", "failed", "cancelled"]
_FINAL_STATES = {"succeeded", "partial", "failed", "cancelled"}
NONRETRYABLE_ERROR_CODES = frozenset({"connection_error", "ai_not_configured", "ai_credential_unavailable"})
_CREDENTIAL_NAME = re.compile(
    r"(?:credential|secret|password|authorization|api.?key|access.?token|refresh.?token)", re.I
)


class EnrichmentCacheError(RuntimeError):
    """The cache could not safely read or persist enrichment data."""


@dataclass(frozen=True)
class CacheEntry:
    state: CacheState
    attempt_count: int
    owner_id: str | None
    updated_at: float
    error_code: str | None
    token_texts: tuple[str, ...]
    items: dict[str, object]
    diagnostics: tuple[ValidationFlag, ...] = ()
    logical_run_id: str = ""
    sentence_translation: str | None = None
    correction_consumed: bool = False


def enrichment_cache_key(
    *,
    source: str,
    context: str,
    source_language: str,
    provider_endpoint: str,
    model: str,
    tokenizer_version: str,
    prompt_version: str,
    schema_version: str,
    extraction_settings: Mapping[str, object],
) -> str:
    """Hash normalized request inputs; credential fields and credentialed endpoints are rejected."""
    if not isinstance(extraction_settings, Mapping):
        raise ValueError("extraction_settings must be a mapping")
    _reject_credentials(extraction_settings)
    endpoint = urlsplit(provider_endpoint)
    if (
        endpoint.username
        or endpoint.password
        or endpoint.fragment
        or any(_is_credential_name(key) for key, _ in parse_qsl(endpoint.query))
    ):
        raise ValueError("provider_endpoint must not contain credentials")
    payload = {
        "source": _normalize(source),
        "context": _normalize(context),
        "source_language": source_language,
        "provider_endpoint": provider_endpoint,
        "model": model,
        "tokenizer_version": tokenizer_version,
        "prompt_version": prompt_version,
        "schema_version": schema_version,
        "extraction_settings": extraction_settings,
    }
    try:
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("extraction settings must contain only JSON values") from exc
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def _reject_credentials(value: object, path: str = "extraction_settings") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("extraction setting keys must be strings")
            if _is_credential_name(key):
                raise ValueError(f"credential-like setting is not accepted: {path}.{key}")
            _reject_credentials(item, f"{path}.{key}")
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            _reject_credentials(item, f"{path}[{index}]")


def _is_credential_name(name: str) -> bool:
    normalized = name.casefold().replace("-", "_").replace(".", "_")
    return bool(
        _CREDENTIAL_NAME.search(normalized)
        or normalized in {"key", "auth", "token", "bearer"}
        or normalized.endswith(("_key", "_token", "_secret", "_credential"))
    )


class EnrichmentCache:
    """SQLite sentence cache; payload ranges use token indices, never source character positions."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=5)) as db:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS sentences (
                        cache_key TEXT NOT NULL,
                        sentence_id TEXT NOT NULL,
                        state TEXT NOT NULL,
                        token_texts TEXT NOT NULL,
                        attempt_count INTEGER NOT NULL,
                        owner_id TEXT,
                        updated_at REAL NOT NULL,
                        error_code TEXT,
                        diagnostics TEXT NOT NULL DEFAULT '[]',
                        logical_run_id TEXT NOT NULL DEFAULT '',
                        PRIMARY KEY (cache_key, sentence_id)
                    );
                    CREATE TABLE IF NOT EXISTS items (
                        cache_key TEXT NOT NULL,
                        sentence_id TEXT NOT NULL,
                        item_id TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        PRIMARY KEY (cache_key, sentence_id, item_id),
                        FOREIGN KEY (cache_key, sentence_id)
                            REFERENCES sentences (cache_key, sentence_id) ON DELETE CASCADE
                    );
                    CREATE TABLE IF NOT EXISTS ai_translations (
                        translation_key TEXT PRIMARY KEY,
                        translation TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS ai_study_sentences (
                        study_key TEXT PRIMARY KEY,
                        study_sentence TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS ai_study_retry_budget (
                        study_key TEXT PRIMARY KEY
                    );
                    CREATE TABLE IF NOT EXISTS phrase_study_attempts (
                        study_key TEXT PRIMARY KEY,
                        attempts INTEGER NOT NULL,
                        owner_id TEXT,
                        lease_until REAL NOT NULL DEFAULT 0
                    );
                    CREATE TABLE IF NOT EXISTS phrase_study_drafts (
                        study_key TEXT PRIMARY KEY,
                        study_sentence TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS phrase_study_owners ON phrase_study_attempts(owner_id)
                        WHERE owner_id IS NOT NULL;
                    CREATE TABLE IF NOT EXISTS correction_budgets (
                        cache_key TEXT NOT NULL,
                        sentence_id TEXT NOT NULL,
                        logical_run_id TEXT NOT NULL,
                        consumed INTEGER NOT NULL DEFAULT 1,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (cache_key, sentence_id, logical_run_id),
                        FOREIGN KEY (cache_key, sentence_id)
                            REFERENCES sentences (cache_key, sentence_id) ON DELETE CASCADE
                    );
                    """)
                cols = {row[1] for row in db.execute("PRAGMA table_info(sentences)").fetchall()}
                if "diagnostics" not in cols:
                    db.execute("ALTER TABLE sentences ADD COLUMN diagnostics TEXT NOT NULL DEFAULT '[]'")
                if "logical_run_id" not in cols:
                    db.execute("ALTER TABLE sentences ADD COLUMN logical_run_id TEXT NOT NULL DEFAULT ''")
                if "sentence_translation" not in cols:
                    db.execute("ALTER TABLE sentences ADD COLUMN sentence_translation TEXT")
                db.execute(
                    "UPDATE sentences SET logical_run_id=COALESCE("
                    "(SELECT logical_run_id FROM correction_budgets "
                    "WHERE correction_budgets.cache_key=sentences.cache_key "
                    "AND correction_budgets.sentence_id=sentences.sentence_id "
                    "AND correction_budgets.logical_run_id != '__sentence_budget__' "
                    "ORDER BY updated_at DESC LIMIT 1), NULLIF(owner_id, ''), "
                    "'legacy:' || cache_key || ':' || sentence_id) WHERE logical_run_id=''"
                )
                db.execute(
                    "INSERT OR IGNORE INTO correction_budgets "
                    "(cache_key, sentence_id, logical_run_id, consumed, updated_at) "
                    "SELECT budget.cache_key, budget.sentence_id, sentence.logical_run_id, "
                    "budget.consumed, budget.updated_at FROM correction_budgets AS budget "
                    "JOIN sentences AS sentence USING (cache_key, sentence_id) "
                    "WHERE budget.logical_run_id='__sentence_budget__'"
                )
                db.execute("DELETE FROM correction_budgets WHERE logical_run_id='__sentence_budget__'")
                db.commit()
        except (OSError, sqlite3.Error) as exc:
            raise EnrichmentCacheError("could not initialize enrichment cache") from exc

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        try:
            with closing(sqlite3.connect(self.path, timeout=5)) as db:
                db.execute("PRAGMA foreign_keys = ON")
                db.execute("BEGIN IMMEDIATE")
                try:
                    yield db
                    db.commit()
                except BaseException:
                    db.rollback()
                    raise
        except (OSError, sqlite3.Error) as exc:
            raise EnrichmentCacheError("could not write enrichment cache") from exc

    def claim(
        self,
        cache_key: str,
        sentence_id: str,
        token_texts: Sequence[str],
        *,
        owner_id: str,
        stale_after: float = 900,
        allow_cancelled: bool = True,
        allow_nonretryable: bool = False,
        logical_run_id: str | None = None,
        allow_succeeded: bool = False,
    ) -> bool:
        """Claim retryable work and increment its attempt count; return False for a hit or live owner."""
        tokens = _tokens(token_texts)
        if not owner_id or not math.isfinite(stale_after) or stale_after < 0:
            raise ValueError("owner_id must be non-empty and stale_after non-negative")
        now = time.time()
        with self._write() as db:
            row = db.execute(
                "SELECT state, token_texts, updated_at, error_code, logical_run_id "
                "FROM sentences WHERE cache_key=? AND sentence_id=?",
                (cache_key, sentence_id),
            ).fetchone()
            encoded_tokens = _json(tokens)
            if row is None:
                db.execute(
                    "INSERT INTO sentences "
                    "(cache_key, sentence_id, state, token_texts, attempt_count, owner_id, updated_at, error_code, diagnostics, logical_run_id) "
                    "VALUES (?, ?, 'running', ?, 1, ?, ?, NULL, '[]', ?)",
                    (cache_key, sentence_id, encoded_tokens, owner_id, now, logical_run_id or owner_id),
                )
                return True
            state, stored_tokens, updated_at, error_code, stored_logical_run_id = row
            same_tokens = _decode_tokens(stored_tokens) == tokens
            if state == "succeeded" and same_tokens and not allow_succeeded:
                return False
            if state == "running" and same_tokens and now - updated_at < stale_after:
                return False
            if state == "cancelled" and same_tokens and not allow_cancelled:
                return False
            if state == "failed" and same_tokens and error_code in NONRETRYABLE_ERROR_CODES and not allow_nonretryable:
                return False
            if not same_tokens:
                db.execute("DELETE FROM items WHERE cache_key=? AND sentence_id=?", (cache_key, sentence_id))
                db.execute(
                    "DELETE FROM correction_budgets WHERE cache_key=? AND sentence_id=?", (cache_key, sentence_id)
                )
                db.execute(
                    "UPDATE sentences SET state='running', token_texts=?, attempt_count=attempt_count+1, "
                    "owner_id=?, updated_at=?, error_code=NULL, diagnostics='[]', logical_run_id=? "
                    "WHERE cache_key=? AND sentence_id=?",
                    (encoded_tokens, owner_id, now, logical_run_id or owner_id, cache_key, sentence_id),
                )
            else:
                db.execute(
                    "UPDATE sentences SET state='running', token_texts=?, attempt_count=attempt_count+1, "
                    "owner_id=?, updated_at=?, error_code=NULL, logical_run_id=? WHERE cache_key=? AND sentence_id=?",
                    (
                        encoded_tokens,
                        owner_id,
                        now,
                        logical_run_id or stored_logical_run_id or owner_id,
                        cache_key,
                        sentence_id,
                    ),
                )
            return True

    def enqueue(self, cache_key: str, sentence_id: str, token_texts: Sequence[str]) -> None:
        """Persist pending work; repeated enqueue leaves any same-token state intact."""
        tokens = _tokens(token_texts)
        with self._write() as db:
            row = db.execute(
                "SELECT token_texts FROM sentences WHERE cache_key=? AND sentence_id=?",
                (cache_key, sentence_id),
            ).fetchone()
            if row is None:
                db.execute(
                    "INSERT INTO sentences "
                    "(cache_key, sentence_id, state, token_texts, attempt_count, owner_id, updated_at, error_code, diagnostics) "
                    "VALUES (?, ?, 'pending', ?, 0, NULL, ?, NULL, '[]')",
                    (cache_key, sentence_id, _json(tokens), time.time()),
                )
            elif _decode_tokens(row[0]) != tokens:
                db.execute("DELETE FROM items WHERE cache_key=? AND sentence_id=?", (cache_key, sentence_id))
                db.execute(
                    "DELETE FROM correction_budgets WHERE cache_key=? AND sentence_id=?", (cache_key, sentence_id)
                )
                db.execute(
                    "UPDATE sentences SET state='pending', token_texts=?, owner_id=NULL, updated_at=?, "
                    "error_code=NULL, diagnostics='[]', logical_run_id='' WHERE cache_key=? AND sentence_id=?",
                    (_json(tokens), time.time(), cache_key, sentence_id),
                )

    def merge_items(
        self,
        cache_key: str,
        sentence_id: str,
        *,
        owner_id: str,
        items: Mapping[str, object],
        replace_existing: bool = False,
    ) -> None:
        """Write validated items for the current owner without marking work complete."""
        encoded = _encode_items(items)
        with self._write() as db:
            row = db.execute(
                "SELECT state FROM sentences WHERE cache_key=? AND sentence_id=? AND owner_id=?",
                (cache_key, sentence_id, owner_id),
            ).fetchone()
            if row is None or row[0] not in {"running", "partial"}:
                raise EnrichmentCacheError("sentence is not owned by this enrichment run")
            _store_items(db, cache_key, sentence_id, encoded, replace_existing=replace_existing)
            db.execute(
                "UPDATE sentences SET updated_at=? WHERE cache_key=? AND sentence_id=?",
                (time.time(), cache_key, sentence_id),
            )

    def finish(
        self,
        cache_key: str,
        sentence_id: str,
        *,
        owner_id: str,
        state: Literal["succeeded", "partial", "failed", "cancelled"],
        error_code: str | None = None,
        diagnostics: Sequence[ValidationFlag] | None = None,
        items: Mapping[str, object] | None = None,
        replace_existing: bool = False,
    ) -> None:
        """Atomically checkpoint the owned sentence state and any supplied validated items."""
        if state not in _FINAL_STATES:
            raise ValueError("state must be succeeded, partial, failed, or cancelled")
        encoded = _encode_items(items) if items is not None else None
        encoded_diagnostics: str | None = None
        if state == "succeeded":
            encoded_diagnostics = "[]"
        elif diagnostics is not None:
            encoded_diagnostics = _encode_diagnostics(diagnostics)
        with self._write() as db:
            if encoded_diagnostics is not None:
                cursor = db.execute(
                    "UPDATE sentences SET state=?, updated_at=?, error_code=?, diagnostics=? "
                    "WHERE cache_key=? AND sentence_id=? AND owner_id=? AND state IN ('running', 'partial')",
                    (state, time.time(), error_code, encoded_diagnostics, cache_key, sentence_id, owner_id),
                )
            else:
                cursor = db.execute(
                    "UPDATE sentences SET state=?, updated_at=?, error_code=? "
                    "WHERE cache_key=? AND sentence_id=? AND owner_id=? AND state IN ('running', 'partial')",
                    (state, time.time(), error_code, cache_key, sentence_id, owner_id),
                )
            if not cursor.rowcount:
                raise EnrichmentCacheError("sentence is not owned by this enrichment run")
            if encoded is not None:
                _store_items(db, cache_key, sentence_id, encoded, replace_existing=replace_existing)

    def has_correction_budget_consumed(self, cache_key: str, sentence_id: str, logical_run_id: str) -> bool:
        """Return whether this logical run consumed the sentence correction budget."""
        if not logical_run_id:
            return False
        try:
            with closing(sqlite3.connect(self.path, timeout=5)) as db:
                row = db.execute(
                    "SELECT consumed FROM correction_budgets "
                    "WHERE cache_key=? AND sentence_id=? AND logical_run_id=?",
                    (cache_key, sentence_id, logical_run_id),
                ).fetchone()
            return bool(row is not None and row[0])
        except (OSError, sqlite3.Error) as exc:
            raise EnrichmentCacheError("could not read correction budget") from exc

    def try_consume_correction_budget(
        self,
        cache_key: str,
        sentence_id: str,
        *,
        logical_run_id: str,
        owner_id: str,
    ) -> bool:
        """Atomically consume the durable correction budget for this logical run."""
        if not logical_run_id or not owner_id:
            raise ValueError("logical_run_id and owner_id must be non-empty")
        now = time.time()
        with self._write() as db:
            row = db.execute(
                "SELECT state FROM sentences WHERE cache_key=? AND sentence_id=? AND owner_id=?",
                (cache_key, sentence_id, owner_id),
            ).fetchone()
            if row is None or row[0] not in {"running", "partial"}:
                raise EnrichmentCacheError("sentence is not owned by this enrichment run")
            existing = db.execute(
                "SELECT consumed FROM correction_budgets " "WHERE cache_key=? AND sentence_id=? AND logical_run_id=?",
                (cache_key, sentence_id, logical_run_id),
            ).fetchone()
            if existing is not None and existing[0]:
                return False
            db.execute(
                "INSERT INTO correction_budgets (cache_key, sentence_id, logical_run_id, consumed, updated_at) "
                "VALUES (?, ?, ?, 1, ?)",
                (cache_key, sentence_id, logical_run_id, now),
            )
            db.execute(
                "UPDATE sentences SET state='running', updated_at=? WHERE cache_key=? AND sentence_id=?",
                (now, cache_key, sentence_id),
            )
            return True

    def get_entries(
        self,
        requests: Mapping[str, str],
        *,
        fallback_run_id: str = "",
        override_run_id: str | None = None,
    ) -> dict[str, CacheEntry]:
        """Read exact sentence/cache-key pairs and their items from one SQLite snapshot."""
        if not requests:
            return {}
        pairs = tuple((cache_key, sentence_id) for sentence_id, cache_key in requests.items())
        entries: dict[str, CacheEntry] = {}
        try:
            with closing(sqlite3.connect(self.path, timeout=5)) as db:
                db.execute("BEGIN")
                # Stay comfortably below SQLite's compatibility limit for SQL bind parameters.
                for start in range(0, len(pairs), 200):
                    block = pairs[start : start + 200]
                    values = ",".join("(?,?)" for _ in block)
                    parameters = [value for pair in block for value in pair]
                    rows = db.execute(
                        f"WITH requested(cache_key, sentence_id) AS (VALUES {values}) "
                        "SELECT s.sentence_id, s.state, s.token_texts, s.attempt_count, s.owner_id, s.updated_at, "
                        "s.error_code, s.diagnostics, s.logical_run_id, s.sentence_translation, "
                        "b.consumed, i.item_id, i.payload "
                        "FROM requested r JOIN sentences s ON (s.cache_key, s.sentence_id) = (r.cache_key, r.sentence_id) "
                        "LEFT JOIN correction_budgets b ON (b.cache_key, b.sentence_id) = (s.cache_key, s.sentence_id) "
                        "AND b.logical_run_id = COALESCE(?, NULLIF(s.logical_run_id, ''), ?) "
                        "LEFT JOIN items i ON (i.cache_key, i.sentence_id) = (s.cache_key, s.sentence_id) "
                        "ORDER BY s.sentence_id, i.item_id",
                        (*parameters, override_run_id, fallback_run_id),
                    )
                    for row in rows:
                        (
                            sid,
                            state,
                            tokens,
                            attempts,
                            owner,
                            updated,
                            error,
                            diagnostics,
                            run_id,
                            translation,
                            correction_consumed,
                            item_id,
                            payload,
                        ) = row
                        entry = entries.get(sid)
                        if entry is None:
                            if state not in {"pending", "running", "succeeded", "partial", "failed", "cancelled"}:
                                raise ValueError("unknown cache state")
                            entry = CacheEntry(
                                state,
                                attempts,
                                owner,
                                updated,
                                error,
                                _decode_tokens(tokens),
                                {},
                                _decode_diagnostics(diagnostics),
                                run_id,
                                translation,
                                bool(correction_consumed),
                            )
                            entries[sid] = entry
                        if item_id is not None:
                            entry.items[item_id] = json.loads(payload)
            return entries
        except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
            raise EnrichmentCacheError("could not read enrichment cache") from exc

    def get_entry(self, cache_key: str, sentence_id: str) -> CacheEntry | None:
        """Read durable status and partial items, regardless of whether they are reusable as a hit."""
        return self.get_entries({sentence_id: cache_key}).get(sentence_id)

    def get_success(self, cache_key: str, sentence_id: str, token_texts: Sequence[str]) -> CacheEntry | None:
        """Return a succeeded result (including empty) only for the exact current token text sequence."""
        entry = self.get_entry(cache_key, sentence_id)
        if entry is None or entry.state != "succeeded" or entry.token_texts != _tokens(token_texts):
            return None
        return entry

    def set_sentence_translation(self, cache_key: str, sentence_id: str, *, owner_id: str, translation: str) -> None:
        """Persist a validated AI translation without changing extraction state."""
        if not translation.strip():
            raise ValueError("translation must be non-empty")
        with self._write() as db:
            cursor = db.execute(
                "UPDATE sentences SET sentence_translation=COALESCE(sentence_translation, ?), updated_at=? "
                "WHERE cache_key=? AND sentence_id=? AND owner_id=? AND state IN ('running', 'partial')",
                (translation.strip(), time.time(), cache_key, sentence_id, owner_id),
            )
            if not cursor.rowcount:
                raise EnrichmentCacheError("sentence is not owned by this enrichment run")

    def get_ai_translation(self, translation_key: str) -> str | None:
        try:
            with closing(sqlite3.connect(self.path, timeout=5)) as db:
                row = db.execute(
                    "SELECT translation FROM ai_translations WHERE translation_key=?", (translation_key,)
                ).fetchone()
            return row[0] if row else None
        except (OSError, sqlite3.Error) as exc:
            raise EnrichmentCacheError("could not read translation cache") from exc

    def put_ai_translation(self, translation_key: str, translation: str) -> None:
        """Cache reusable AI translations only; subtitle translations never call this method."""
        if not translation.strip():
            raise ValueError("translation must be non-empty")
        with self._write() as db:
            db.execute(
                "INSERT OR IGNORE INTO ai_translations (translation_key, translation) VALUES (?, ?)",
                (translation_key, translation.strip()),
            )

    def get_ai_translations(self, keys: Sequence[str]) -> dict[str, str]:
        found: dict[str, str] = {}
        if not keys:
            return found
        try:
            with closing(sqlite3.connect(self.path, timeout=5)) as db:
                for start in range(0, len(keys), 500):
                    chunk = keys[start : start + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    found.update(
                        db.execute(
                            f"SELECT translation_key, translation FROM ai_translations WHERE translation_key IN ({placeholders})",
                            chunk,
                        )
                    )
            return found
        except (OSError, sqlite3.Error) as exc:
            raise EnrichmentCacheError("could not read translation cache") from exc

    def put_ai_translations(self, translations: Mapping[str, str]) -> None:
        if any(not value.strip() for value in translations.values()):
            raise ValueError("translations must be non-empty")
        if translations:
            with self._write() as db:
                db.executemany(
                    "INSERT OR IGNORE INTO ai_translations (translation_key, translation) VALUES (?, ?)",
                    ((key, value.strip()) for key, value in translations.items()),
                )

    def get_study_sentences(self, study_keys: Sequence[str]) -> dict[str, str]:
        if not study_keys:
            return {}
        found: dict[str, str] = {}
        try:
            # One connection per run, bounded IN clauses for older SQLite.
            with closing(sqlite3.connect(self.path, timeout=5)) as db:
                for start in range(0, len(study_keys), 500):
                    chunk = study_keys[start : start + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    found.update(
                        db.execute(
                            f"SELECT study_key, study_sentence FROM ai_study_sentences WHERE study_key IN ({placeholders})",
                            chunk,
                        )
                    )
            return found
        except (OSError, sqlite3.Error) as exc:
            raise EnrichmentCacheError("could not read study sentence cache") from exc

    def get_study_retry_attempts(self, study_keys: Sequence[str]) -> set[str]:
        if not study_keys:
            return set()
        found: set[str] = set()
        try:
            with closing(sqlite3.connect(self.path, timeout=5)) as db:
                for start in range(0, len(study_keys), 500):
                    chunk = study_keys[start : start + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    found.update(
                        key
                        for (key,) in db.execute(
                            f"SELECT study_key FROM ai_study_retry_budget WHERE study_key IN ({placeholders})",
                            chunk,
                        )
                    )
            return found
        except (OSError, sqlite3.Error) as exc:
            raise EnrichmentCacheError("could not read study sentence retry budget") from exc

    def try_consume_study_retries(self, study_keys: Sequence[str]) -> set[str]:
        """Reserve one explicit retry per key in a single transaction."""
        claimed: set[str] = set()
        if not study_keys:
            return claimed
        with self._write() as db:
            for key in dict.fromkeys(study_keys):
                cursor = db.execute("INSERT OR IGNORE INTO ai_study_retry_budget VALUES (?)", (key,))
                if cursor.rowcount == 1:
                    claimed.add(key)
        return claimed

    def claim_phrase_study_attempts(
        self,
        study_keys: Sequence[str],
        *,
        owner_id: str,
        lease_seconds: float,
        observed: Mapping[str, str] | None = None,
    ) -> set[str]:
        """Reserve at most two normal calls and one bounded crash recovery."""
        if not owner_id or not math.isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("An owner and positive finite lease are required")
        claimed: set[str] = set()
        if not study_keys:
            return claimed
        now = time.time()
        with self._write() as db:
            for key in dict.fromkeys(study_keys):
                saved = db.execute("SELECT study_sentence FROM ai_study_sentences WHERE study_key=?", (key,)).fetchone()
                if saved and (observed is None or saved[0] != observed.get(key)):
                    continue  # Another worker published after our read.
                row = db.execute(
                    "SELECT attempts, owner_id, lease_until FROM phrase_study_attempts WHERE study_key=?",
                    (key,),
                ).fetchone()
                if row is None:
                    # Older releases wrote untimed markers. Honor spent
                    # recovery and salvage only their already-spent initial.
                    legacy = {
                        row[0]
                        for row in db.execute(
                            "SELECT study_key FROM ai_study_retry_budget WHERE study_key IN (?, ?)",
                            (f"phrase-initial:{key}", f"phrase-recovery:{key}"),
                        )
                    }
                    attempts = 2 if f"phrase-recovery:{key}" in legacy else int(bool(legacy))
                    owner, until = None, 0
                else:
                    attempts, owner, until = row
                if owner is not None and until > now:
                    continue
                # A crash may consume its slot without recording an outcome.
                # A third send is possible only after an expired second lease.
                if attempts >= (3 if owner is not None else 2):
                    continue
                db.execute(
                    "INSERT INTO phrase_study_attempts VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(study_key) DO UPDATE SET attempts=excluded.attempts,"
                    "owner_id=excluded.owner_id,lease_until=excluded.lease_until",
                    (key, attempts + 1, owner_id, now + lease_seconds),
                )
                claimed.add(key)
        return claimed

    def renew_phrase_study_attempts(self, owner_id: str, lease_seconds: float) -> None:
        with self._write() as db:
            db.execute(
                "UPDATE phrase_study_attempts SET lease_until=? WHERE owner_id=?",
                (time.time() + lease_seconds, owner_id),
            )

    def refund_phrase_study_attempts(self, owner_id: str) -> None:
        """Return reserved slots when the request could not produce a completion."""
        with self._write() as db:
            db.execute(
                "UPDATE phrase_study_attempts SET attempts=attempts-1,"
                "owner_id=CASE WHEN attempts=3 THEN '' ELSE NULL END,lease_until=0 WHERE owner_id=?",
                (owner_id,),
            )

    def get_phrase_study_drafts(self, keys: Sequence[str]) -> dict[str, str]:
        """Read the latest readable drafts, independent of the attempt count."""
        if not keys:
            return {}
        result: dict[str, str] = {}
        try:
            with closing(sqlite3.connect(self.path, timeout=5)) as db:
                for start in range(0, len(keys), 500):
                    chunk = keys[start : start + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    result.update(
                        db.execute(
                            "SELECT study_key, study_sentence FROM phrase_study_drafts "
                            f"WHERE study_key IN ({placeholders})",
                            chunk,
                        )
                    )
        except (OSError, sqlite3.Error) as exc:
            raise EnrichmentCacheError("could not read final study drafts") from exc
        return result

    def finish_phrase_study_attempts(
        self,
        study_keys: Sequence[str],
        *,
        owner_id: str,
        valid: Mapping[str, str],
        observed: Mapping[str, str],
        drafts: Mapping[str, str] | None = None,
    ) -> None:
        """Release owned leases and retain verified results or provisional drafts."""
        with self._write() as db:
            for key in study_keys:
                done = db.execute(
                    "UPDATE phrase_study_attempts SET owner_id=NULL, lease_until=0 " "WHERE study_key=? AND owner_id=?",
                    (key, owner_id),
                )
                if done.rowcount != 1:
                    continue
                if key not in valid:
                    if drafts and key in drafts:
                        db.execute(
                            "INSERT INTO phrase_study_drafts VALUES (?, ?) ON CONFLICT(study_key) "
                            "DO UPDATE SET study_sentence=excluded.study_sentence",
                            (key, drafts[key]),
                        )
                    continue
                if drafts is not None:
                    db.execute("DELETE FROM phrase_study_drafts WHERE study_key=?", (key,))
                value = valid[key]
                db.execute("INSERT OR IGNORE INTO ai_study_sentences VALUES (?, ?)", (key, value))
                if key in observed:
                    db.execute(
                        "UPDATE ai_study_sentences SET study_sentence=? WHERE study_key=? AND study_sentence=?",
                        (value, key, observed[key]),
                    )

    def put_study_sentences(
        self,
        study_sentences: Mapping[str, str],
        *,
        replacing: Mapping[str, str] | None = None,
    ) -> None:
        """Store validated values, optionally replacing an exact previously read unsafe value."""
        if any(not value.strip() for value in study_sentences.values()):
            raise ValueError("study sentences must be non-empty")
        if not study_sentences:
            return
        with self._write() as db:
            db.executemany(
                "INSERT OR IGNORE INTO ai_study_sentences (study_key, study_sentence) VALUES (?, ?)",
                ((key, value.strip()) for key, value in study_sentences.items()),
            )
            if replacing:
                db.executemany(
                    "UPDATE ai_study_sentences SET study_sentence=? WHERE study_key=? AND study_sentence=?",
                    (
                        (value.strip(), key, replacing[key])
                        for key, value in study_sentences.items()
                        if key in replacing
                    ),
                )


def _encode_items(items: Mapping[str, object]) -> list[tuple[str, str]]:
    encoded = [(item_id, _json(payload)) for item_id, payload in items.items()]
    if any(not isinstance(item_id, str) or not item_id for item_id, _ in encoded):
        raise ValueError("item IDs must be non-empty strings")
    return encoded


def _store_items(
    db: sqlite3.Connection,
    cache_key: str,
    sentence_id: str,
    encoded: Sequence[tuple[str, str]],
    *,
    replace_existing: bool,
) -> None:
    if replace_existing:
        db.execute("DELETE FROM items WHERE cache_key=? AND sentence_id=?", (cache_key, sentence_id))
    db.executemany(
        "INSERT INTO items VALUES (?, ?, ?, ?) ON CONFLICT(cache_key, sentence_id, item_id) "
        "DO UPDATE SET payload=excluded.payload",
        ((cache_key, sentence_id, item_id, payload) for item_id, payload in encoded),
    )


def _tokens(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, str | bytes) or any(not isinstance(token, str) for token in values):
        raise ValueError("token_texts must contain only strings")
    return tuple(values)


def _decode_tokens(value: str) -> tuple[str, ...]:
    try:
        tokens = json.loads(value)
        if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
            raise ValueError("invalid token sequence")
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise EnrichmentCacheError("invalid token data in enrichment cache") from exc
    return tuple(tokens)


def _json(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise EnrichmentCacheError("cache values must be finite JSON data") from exc


def _encode_diagnostics(flags: Sequence[ValidationFlag]) -> str:
    bounded = bound_validation_flags(flags)
    payload = [{"code": flag.code, "message": flag.message, "item_index": flag.item_index} for flag in bounded]
    return _json(payload)


def _decode_diagnostics(raw: object) -> tuple[ValidationFlag, ...]:
    if raw is None or raw == "":
        return ()
    if not isinstance(raw, str):
        raise EnrichmentCacheError("invalid diagnostics data in enrichment cache")
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise EnrichmentCacheError("invalid diagnostics JSON in enrichment cache") from exc
    if not isinstance(parsed, list):
        raise EnrichmentCacheError("invalid diagnostics list in enrichment cache")
    flags: list[ValidationFlag] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        code = entry.get("code")
        message = entry.get("message")
        item_index = entry.get("item_index")
        if not isinstance(code, str) or not code or not isinstance(message, str):
            continue
        if item_index is not None and (
            isinstance(item_index, bool) or not isinstance(item_index, int) or item_index < 0
        ):
            item_index = None
        flags.append(ValidationFlag(code, message, item_index))
    return bound_validation_flags(flags)
