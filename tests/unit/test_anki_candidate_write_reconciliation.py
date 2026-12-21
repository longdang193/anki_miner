"""Durable reconciliation for uncertain AI candidate adds."""

import sqlite3
from contextlib import contextmanager
from dataclasses import replace

import pytest

from anki_miner.exceptions import AnkiActionError, AnkiConnectionError
from anki_miner.models import CardPayload, MediaData
from anki_miner.models.learning_candidate import LearningCandidate
from anki_miner.services.anki_service import AnkiService
from anki_miner.services.stats_service import StatsService


def _payload(candidate):
    return CardPayload(word=candidate, media=MediaData(), definition="")


def _candidate():
    return LearningCandidate(
        kind="phrase",
        canonical_expression="in Betracht kommen",
        surface="kommt in Betracht",
        category="phrase",
        extraction_method="ai",
    )


def _ready(service, monkeypatch, matches=lambda _candidate: []):
    monkeypatch.setattr(service, "_matching_candidate_note_ids", matches)
    monkeypatch.setattr(service, "_probe_duplicates", lambda notes: [False] * len(notes))
    monkeypatch.setattr(service, "_validate_notes_addible", lambda notes: None)


def test_snapshot_is_durable_before_add_and_contains_no_secrets(test_config, monkeypatch):
    test_config = replace(test_config, ankiconnect_url="http://user:password@localhost:8765/?apiKey=top-secret")
    service = AnkiService(test_config)
    candidate = _candidate()
    _ready(service, monkeypatch, lambda _candidate: [4, 8])

    def submit(_notes):
        record = StatsService(test_config.stats_db_path).get_pending_anki_candidate_add(
            candidate.candidate_id, service._candidate_write_target()
        )
        assert record == [4, 8]
        raise AnkiConnectionError("connection lost")

    monkeypatch.setattr(service, "_submit_add_notes", submit)
    with pytest.raises(AnkiConnectionError):
        service.create_cards_batch([_payload(candidate)])

    with sqlite3.connect(test_config.stats_db_path) as db:
        columns = [row[1] for row in db.execute("PRAGMA table_info(pending_anki_candidate_adds)")]
        row = db.execute("SELECT candidate_id, target, note_ids FROM pending_anki_candidate_adds").fetchone()
    assert columns == ["candidate_id", "target", "note_ids"]
    assert candidate.candidate_id in row[0]
    assert "in Betracht kommen" not in repr(row)
    assert "ankiconnect" not in repr(row).lower()
    assert "user:password" not in repr(row)
    assert "top-secret" not in repr(row)


def test_one_new_match_resolves_without_an_add(test_config, monkeypatch):
    service = AnkiService(test_config)
    candidate = _candidate()
    service._stats_service.save_pending_anki_candidate_add(candidate.candidate_id, service._candidate_write_target(), [3])
    _ready(service, monkeypatch, lambda _candidate: [3, 42])
    monkeypatch.setattr(service, "_submit_add_notes", lambda _notes: pytest.fail("must not add"))

    assert service.create_cards_batch([_payload(candidate)]) == [42]
    assert service._stats_service.get_pending_anki_candidate_add(candidate.candidate_id, service._candidate_write_target()) is None


def test_no_new_match_allows_retry(test_config, monkeypatch):
    service = AnkiService(test_config)
    candidate = _candidate()
    service._stats_service.save_pending_anki_candidate_add(candidate.candidate_id, service._candidate_write_target(), [3])
    _ready(service, monkeypatch, lambda _candidate: [3])
    monkeypatch.setattr(service, "_submit_add_notes", lambda notes: [42])

    assert service.create_cards_batch([_payload(candidate)]) == [42]
    assert service._stats_service.get_pending_anki_candidate_add(candidate.candidate_id, service._candidate_write_target()) is None


@pytest.mark.parametrize("matches", [[4, 5], AnkiConnectionError("unavailable")])
def test_multiple_or_unavailable_matches_remain_unresolved_without_add(test_config, monkeypatch, matches):
    service = AnkiService(test_config)
    candidate = _candidate()
    service._stats_service.save_pending_anki_candidate_add(candidate.candidate_id, service._candidate_write_target(), [3])

    def read(_candidate):
        if isinstance(matches, Exception):
            raise matches
        return matches

    _ready(service, monkeypatch, read)
    monkeypatch.setattr(service, "_submit_add_notes", lambda _notes: pytest.fail("must not add"))

    assert service.create_cards_batch([_payload(candidate)]) == []
    assert service.last_not_created == {f"candidate:{candidate.candidate_id}": "uncertain"}
    assert service._stats_service.get_pending_anki_candidate_add(candidate.candidate_id, service._candidate_write_target()) == [3]


def test_pending_state_survives_service_reinstantiation(test_config, monkeypatch):
    candidate = _candidate()
    first = AnkiService(test_config)
    first._stats_service.save_pending_anki_candidate_add(candidate.candidate_id, first._candidate_write_target(), [5])
    restarted = AnkiService(test_config)
    _ready(restarted, monkeypatch, lambda _candidate: [77, 5])
    monkeypatch.setattr(restarted, "_submit_add_notes", lambda _notes: pytest.fail("must not add"))

    assert restarted.create_cards_batch([_payload(candidate)]) == [77]


def test_corrupt_pending_state_is_never_retried(test_config, monkeypatch):
    service = AnkiService(test_config)
    candidate = _candidate()
    service._stats_service.save_pending_anki_candidate_add(candidate.candidate_id, service._candidate_write_target(), [5])
    with sqlite3.connect(test_config.stats_db_path) as db:
        db.execute("UPDATE pending_anki_candidate_adds SET note_ids='invalid'")
    _ready(service, monkeypatch)
    monkeypatch.setattr(service, "_submit_add_notes", lambda _notes: pytest.fail("must not add"))

    assert service.create_cards_batch([_payload(candidate)]) == []
    assert service.last_not_created == {f"candidate:{candidate.candidate_id}": "uncertain"}

def test_multi_candidate_batch_has_one_save_and_clear_transaction(test_config, monkeypatch):
    service = AnkiService(test_config)
    _ready(service, monkeypatch, lambda candidate: [len(candidate.canonical_expression)])
    items = [
        _payload(replace(_candidate(), candidate_id=f"candidate-{i}", canonical_expression=f"Ausdruck {i}"))
        for i in range(25)
    ]
    stats = service._stats_service
    original = stats._connect

    mutations = []

    @contextmanager
    def connect():
        with original() as conn:
            commands = []
            conn.set_trace_callback(commands.append)
            yield conn
        if any(sql.lstrip().startswith(("INSERT", "DELETE")) for sql in commands):
            mutations.append(commands)

    monkeypatch.setattr(stats, "_connect", connect)

    def submit(notes):
        assert len(mutations) == 1
        db = StatsService(test_config.stats_db_path)
        assert all(db.get_pending_anki_candidate_add(item.word.candidate_id, service._candidate_write_target())
                   == [len(item.word.canonical_expression)] for item in items)
        return list(range(1, len(notes) + 1))

    monkeypatch.setattr(service, "_submit_add_notes", submit)
    assert service.create_cards_batch(items) == list(range(1, 26))
    assert len(mutations) == 2
    assert all(stats.get_pending_anki_candidate_add(item.word.candidate_id, service._candidate_write_target())
               is None for item in items)


def test_cancel_after_first_fallback_write_leaves_later_candidates_unattempted(test_config, monkeypatch):
    service = AnkiService(test_config)
    _ready(service, monkeypatch)
    items = [
        _payload(replace(_candidate(), candidate_id=f"candidate-{i}", canonical_expression=f"Ausdruck {i}"))
        for i in range(3)
    ]
    cancelled = False
    service.set_cancelled_check(lambda: cancelled)

    def rollback(_notes):
        raise AnkiActionError("rejected", "batch rejection")

    def add_one(_note):
        nonlocal cancelled
        assert not cancelled
        cancelled = True
        return 42, None

    monkeypatch.setattr(service, "_submit_add_notes", rollback)
    monkeypatch.setattr(service, "_add_note_alone", add_one)
    assert service.create_cards_batch(items) == [42]
    assert service.last_not_created == {}
    assert all(service._stats_service.get_pending_anki_candidate_add(
        item.word.candidate_id, service._candidate_write_target(),
    ) is None for item in items)


def test_baseline_read_rejection_never_enters_single_note_fallback(test_config, monkeypatch):
    service = AnkiService(test_config)
    candidate = _candidate()
    reads = 0

    def lookup(_candidate):
        nonlocal reads
        reads += 1
        if reads == 1:
            raise AnkiActionError("read rejected", "findNotes unavailable")
        return []

    _ready(service, monkeypatch, lookup)
    monkeypatch.setattr(service, "_submit_add_notes", lambda _: pytest.fail("must not submit after failed preflight"))
    monkeypatch.setattr(service, "_add_note_alone", lambda _: pytest.fail("must not fall back after failed preflight"))
    with pytest.raises(AnkiActionError, match="read rejected"):
        service.create_cards_batch([_payload(candidate)])
    assert reads == 1
    assert service.last_not_created == {}


def test_cancel_during_baseline_read_prevents_write_and_clears_unsent_journal(test_config, monkeypatch):
    service = AnkiService(test_config)
    candidate = _candidate()
    cancelled = False
    service.set_cancelled_check(lambda: cancelled)

    def lookup(_candidate):
        nonlocal cancelled
        cancelled = True
        return [7]

    _ready(service, monkeypatch, lookup)
    monkeypatch.setattr(service, "_submit_add_notes", lambda _: pytest.fail("must not submit after cancellation"))
    assert service.create_cards_batch([_payload(candidate)]) == []
    assert service._stats_service.get_pending_anki_candidate_add(
        candidate.candidate_id, service._candidate_write_target(),
    ) is None
