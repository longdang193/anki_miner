from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from anki_miner.services.enrichment.cache import (
    EnrichmentCache,
    EnrichmentCacheError,
    enrichment_cache_key,
)

TOKENS = ("I", "like", "tea.")
ITEM = {"expression": "like tea", "ranges": [[1, 2]]}


def test_succeeded_result_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / "enrichment.sqlite3"
    cache = EnrichmentCache(path)
    assert cache.claim("key", "sentence", TOKENS, owner_id="run-1")
    cache.merge_items("key", "sentence", owner_id="run-1", items={"item-1": ITEM})
    cache.finish("key", "sentence", owner_id="run-1", state="succeeded")

    hit = EnrichmentCache(path).get_success("key", "sentence", TOKENS)

    assert hit is not None
    assert hit.items == {"item-1": ITEM}
    assert hit.attempt_count == 1


def test_successful_empty_result_is_a_hit(tmp_path: Path) -> None:
    cache = EnrichmentCache(tmp_path / "cache.sqlite3")
    cache.claim("key", "empty", (), owner_id="run-1")
    cache.finish("key", "empty", owner_id="run-1", state="succeeded")

    hit = cache.get_success("key", "empty", ())

    assert hit is not None
    assert hit.items == {}


def test_partial_items_merge_and_upsert_idempotently(tmp_path: Path) -> None:
    cache = EnrichmentCache(tmp_path / "cache.sqlite3")
    cache.claim("key", "sentence", TOKENS, owner_id="run-1")
    cache.merge_items("key", "sentence", owner_id="run-1", items={"one": ITEM})
    cache.merge_items("key", "sentence", owner_id="run-1", items={"one": ITEM, "two": {"x": 2}})
    cache.merge_items("key", "sentence", owner_id="run-1", items={"one": ITEM})
    cache.finish("key", "sentence", owner_id="run-1", state="partial")

    entry = cache.get_entry("key", "sentence")
    assert entry is not None
    assert entry.state == "partial"
    assert entry.items == {"one": ITEM, "two": {"x": 2}}


def test_enqueue_persists_pending_state_and_claim_starts_first_attempt(tmp_path: Path) -> None:
    cache = EnrichmentCache(tmp_path / "cache.sqlite3")
    cache.enqueue("key", "sentence", TOKENS)
    cache.enqueue("key", "sentence", TOKENS)
    pending = cache.get_entry("key", "sentence")
    assert pending is not None
    assert (pending.state, pending.attempt_count) == ("pending", 0)

    assert cache.claim("key", "sentence", TOKENS, owner_id="run-1")
    running = cache.get_entry("key", "sentence")
    assert running is not None
    assert (running.state, running.attempt_count) == ("running", 1)


@pytest.mark.parametrize("state", ["failed", "cancelled", "partial"])
def test_retryable_states_increment_attempts_and_clear_error(tmp_path: Path, state: str) -> None:
    cache = EnrichmentCache(tmp_path / "cache.sqlite3")
    assert cache.claim("key", "sentence", TOKENS, owner_id="run-1")
    cache.finish("key", "sentence", owner_id="run-1", state=state, error_code="temporary")  # type: ignore[arg-type]

    assert cache.claim("key", "sentence", TOKENS, owner_id="run-2")
    entry = cache.get_entry("key", "sentence")
    assert entry is not None
    assert (entry.state, entry.attempt_count, entry.owner_id, entry.error_code) == ("running", 2, "run-2", None)


def test_running_sentence_is_not_claimed_until_stale_then_keeps_valid_items(tmp_path: Path) -> None:
    path = tmp_path / "cache.sqlite3"
    cache = EnrichmentCache(path)
    cache.claim("key", "sentence", TOKENS, owner_id="run-1")
    cache.merge_items("key", "sentence", owner_id="run-1", items={"one": ITEM})
    assert not cache.claim("key", "sentence", TOKENS, owner_id="run-2", stale_after=60)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE sentences SET updated_at = 1 WHERE cache_key = 'key'")

    assert cache.claim("key", "sentence", TOKENS, owner_id="run-2", stale_after=60)
    entry = cache.get_entry("key", "sentence")
    assert entry is not None
    assert entry.items == {"one": ITEM}
    assert (entry.attempt_count, entry.owner_id) == (2, "run-2")


def test_partial_or_token_mismatch_is_not_a_success_hit(tmp_path: Path) -> None:
    cache = EnrichmentCache(tmp_path / "cache.sqlite3")
    cache.claim("key", "sentence", TOKENS, owner_id="run-1")
    cache.finish("key", "sentence", owner_id="run-1", state="partial")
    assert cache.get_success("key", "sentence", TOKENS) is None
    assert cache.claim("key", "sentence", TOKENS, owner_id="run-2")
    cache.finish("key", "sentence", owner_id="run-2", state="succeeded")

    assert cache.get_success("key", "sentence", TOKENS) is not None
    assert cache.get_success("key", "sentence", ("I", "really", "like", "tea.")) is None


def test_token_equivalence_ignores_character_offsets(tmp_path: Path) -> None:
    cache = EnrichmentCache(tmp_path / "cache.sqlite3")
    cache.claim("key", "sentence", TOKENS, owner_id="run-1")
    cache.finish("key", "sentence", owner_id="run-1", state="succeeded")

    assert cache.get_success("key", "sentence", tuple(token for token in TOKENS)) is not None


def test_cache_key_is_canonical_and_rejects_credentials() -> None:
    base = {
        "source": "  Ａ  sentence\n",
        "context": "previous   line",
        "source_language": "en",
        "provider_endpoint": "https://api.example.test/v1",
        "model": "model-a",
        "tokenizer_version": "tok-1",
        "prompt_version": "prompt-2",
        "schema_version": "schema-3",
    }
    left = enrichment_cache_key(**base, extraction_settings={"limit": 3, "include": ["a", "b"]})
    right = enrichment_cache_key(**base, extraction_settings={"include": ["a", "b"], "limit": 3})
    assert left == right
    assert left == enrichment_cache_key(
        **{**base, "source": "A sentence", "context": "previous line"},
        extraction_settings={"limit": 3, "include": ["a", "b"]},
    )
    assert len(left) == 64
    with pytest.raises(ValueError, match="credential"):
        enrichment_cache_key(**base, extraction_settings={"api_key": "never-store-this"})
    with pytest.raises(ValueError, match="credential"):
        enrichment_cache_key(
            **{**base, "provider_endpoint": "https://example.test/?access_token=secret"}, extraction_settings={}
        )


def test_database_failure_raises_typed_error(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x", encoding="utf-8")

    with pytest.raises(EnrichmentCacheError):
        EnrichmentCache(blocker / "cache.sqlite3")


def test_database_write_failure_raises_typed_error(tmp_path: Path) -> None:
    cache = EnrichmentCache(tmp_path / "cache.sqlite3")
    with sqlite3.connect(cache.path) as db:
        db.execute("DROP TABLE sentences")

    with pytest.raises(EnrichmentCacheError):
        cache.claim("key", "sentence", TOKENS, owner_id="run-1")
