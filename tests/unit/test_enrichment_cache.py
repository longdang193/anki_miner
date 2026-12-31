from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from anki_miner.services.enrichment.cache import (
    EnrichmentCache,
    EnrichmentCacheError,
    enrichment_cache_key,
)
from anki_miner.services.enrichment.schemas import MAX_DIAGNOSTICS_PER_SENTENCE, ValidationFlag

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


def test_diagnostics_and_correction_budget_persist_and_clear_on_token_change(tmp_path: Path) -> None:
    path = tmp_path / "cache.sqlite3"
    cache = EnrichmentCache(path)
    assert cache.claim("key", "s1", TOKENS, owner_id="run-1")
    cache.merge_items("key", "s1", owner_id="run-1", items={"one": ITEM})
    many_flags = [ValidationFlag("invalid_item", f"reason {i}", item_index=i) for i in range(20)]
    cache.finish("key", "s1", owner_id="run-1", state="partial", error_code="invalid_item", diagnostics=many_flags)

    reopened = EnrichmentCache(path)
    entry = reopened.get_entry("key", "s1")
    assert entry is not None
    assert len(entry.diagnostics) == MAX_DIAGNOSTICS_PER_SENTENCE
    assert reopened.try_consume_correction_budget("key", "s1", logical_run_id="run-1", owner_id="run-1") is True
    assert reopened.try_consume_correction_budget("key", "s1", logical_run_id="run-1", owner_id="run-1") is False
    assert reopened.has_correction_budget_consumed("key", "s1", "run-1") is True
    assert reopened.has_correction_budget_consumed("key", "s1", "new-process-run") is False
    reopened.finish("key", "s1", owner_id="run-1", state="partial", error_code="invalid_item")
    assert reopened.claim("key", "s1", TOKENS, owner_id="run-2", logical_run_id="explicit-run-2")
    assert (
        reopened.try_consume_correction_budget("key", "s1", logical_run_id="explicit-run-2", owner_id="run-2") is True
    )
    assert reopened.has_correction_budget_consumed("key", "s1", "explicit-run-2") is True
    reopened.finish("key", "s1", owner_id="run-2", state="partial", error_code="invalid_item")

    # Token mismatch clears items, diagnostics, and correction budgets.
    assert reopened.claim("key", "s1", ("I", "love", "coffee."), owner_id="run-1")
    reset_entry = reopened.get_entry("key", "s1")
    assert reset_entry is not None
    assert reset_entry.items == {}
    assert reset_entry.diagnostics == ()
    assert reopened.has_correction_budget_consumed("key", "s1", "run-1") is False


def test_legacy_global_budget_is_migrated_to_persisted_logical_run(tmp_path: Path) -> None:
    path = tmp_path / "legacy-budget.sqlite3"
    cache = EnrichmentCache(path)
    assert cache.claim("key", "s1", TOKENS, owner_id="logical-run-1")
    cache.finish("key", "s1", owner_id="logical-run-1", state="partial", error_code="invalid_item")
    with sqlite3.connect(path) as db:
        db.execute("UPDATE sentences SET logical_run_id='' WHERE cache_key='key' AND sentence_id='s1'")
        db.execute(
            "INSERT INTO correction_budgets "
            "(cache_key, sentence_id, logical_run_id, consumed, updated_at) VALUES (?, ?, ?, 1, ?)",
            ("key", "s1", "__sentence_budget__", 1.0),
        )

    migrated = EnrichmentCache(path)

    assert migrated.has_correction_budget_consumed("key", "s1", "logical-run-1")


def test_legacy_cache_without_diagnostics_column_migrates_and_stays_resumable(tmp_path: Path) -> None:
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE sentences (
                cache_key TEXT NOT NULL,
                sentence_id TEXT NOT NULL,
                state TEXT NOT NULL,
                token_texts TEXT NOT NULL,
                attempt_count INTEGER NOT NULL,
                owner_id TEXT,
                updated_at REAL NOT NULL,
                error_code TEXT,
                PRIMARY KEY (cache_key, sentence_id)
            );
            CREATE TABLE items (
                cache_key TEXT NOT NULL,
                sentence_id TEXT NOT NULL,
                item_id TEXT NOT NULL,
                payload TEXT NOT NULL,
                PRIMARY KEY (cache_key, sentence_id, item_id)
            );
            """)
        db.execute(
            "INSERT INTO sentences VALUES ('key', 's1', 'partial', '[\"I\",\"like\",\"tea.\"]', 1, 'old-run', 100.0, 'invalid_item')"
        )
        db.execute("INSERT INTO items VALUES ('key', 's1', 'one', '{\"expression\":\"like tea\",\"ranges\":[[1,2]]}')")

    migrated = EnrichmentCache(path)
    entry = migrated.get_entry("key", "s1")
    assert entry is not None
    assert entry.state == "partial"
    assert entry.diagnostics == ()
    assert "one" in entry.items
    assert migrated.claim("key", "s1", TOKENS, owner_id="run-2") is True


def test_claim_respects_cancelled_and_nonretryable_flags(tmp_path: Path) -> None:
    cache = EnrichmentCache(tmp_path / "cache.sqlite3")
    assert cache.claim("key", "s_auth", TOKENS, owner_id="run-1")
    cache.finish("key", "s_auth", owner_id="run-1", state="failed", error_code="connection_error")
    assert cache.claim("key", "s_auth", TOKENS, owner_id="run-2", allow_nonretryable=False) is False
    assert cache.claim("key", "s_auth", TOKENS, owner_id="run-2", allow_nonretryable=True) is True

    assert cache.claim("key", "s_cancel", TOKENS, owner_id="run-1")
    cache.finish("key", "s_cancel", owner_id="run-1", state="cancelled", error_code="cancelled")
    assert cache.claim("key", "s_cancel", TOKENS, owner_id="run-2", allow_cancelled=False) is False
    assert cache.claim("key", "s_cancel", TOKENS, owner_id="run-2", allow_cancelled=True) is True


def test_snapshot_matches_exact_pairs_across_chunks_and_reads_one_run_budget(tmp_path):
    cache = EnrichmentCache(tmp_path / "enrichment.sqlite3")
    for key, sid, owner in [("key-a", "one", "run-a"), ("key-b", "two", "run-b"), ("old", "two", "other")]:
        assert cache.claim(key, sid, TOKENS, owner_id=owner)
        assert cache.try_consume_correction_budget(key, sid, logical_run_id=owner, owner_id=owner)
        cache.finish(key, sid, owner_id=owner, state="succeeded", items={owner: ITEM})

    lookup = {"one": "key-a", **{f"absent-{n}": "key-a" for n in range(220)}, "two": "key-b"}
    entries = cache.get_entries(lookup)
    assert set(entries) == {"one", "two"}
    assert entries["two"].items == {"run-b": ITEM}
    assert all(entry.correction_consumed for entry in entries.values())
    assert not any(entry.correction_consumed for entry in cache.get_entries(lookup, override_run_id="new").values())


def test_checkpoint_rolls_back_the_state_and_old_items_if_new_items_fail(tmp_path):
    path = tmp_path / "enrichment.sqlite3"
    cache = EnrichmentCache(path)
    assert cache.claim("key", "sentence", TOKENS, owner_id="owner")
    cache.finish("key", "sentence", owner_id="owner", state="partial", items={"old": ITEM})
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TRIGGER reject_test_item BEFORE INSERT ON items
                      WHEN NEW.item_id = 'broken'
                      BEGIN SELECT RAISE(ABORT, 'fixture write failure'); END""")

    with pytest.raises(EnrichmentCacheError):
        cache.finish(
            "key", "sentence", owner_id="owner", state="succeeded", items={"broken": ITEM}, replace_existing=True
        )

    entry = cache.get_entry("key", "sentence")
    assert entry is not None
    assert (entry.state, entry.items) == ("partial", {"old": ITEM})
    with pytest.raises(EnrichmentCacheError):
        cache.finish(
            "key",
            "sentence",
            owner_id="different-owner",
            state="succeeded",
            items={"unauthorized": ITEM},
            replace_existing=True,
        )
    assert cache.get_entry("key", "sentence") == entry
