"""Durable reconciliation for uncertain AI candidate adds."""

import json as json_lib
import sqlite3
from contextlib import contextmanager
from dataclasses import replace

import pytest
import requests

import anki_miner.services.anki_service as anki_module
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
    monkeypatch.setattr(
        service,
        "_matching_candidate_note_ids_batch",
        lambda candidates: {candidate.candidate_id: matches(candidate) for candidate in candidates},
    )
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
    service._stats_service.save_pending_anki_candidate_add(
        candidate.candidate_id, service._candidate_write_target(), [3]
    )
    _ready(service, monkeypatch, lambda _candidate: [3, 42])
    monkeypatch.setattr(service, "_submit_add_notes", lambda _notes: pytest.fail("must not add"))

    assert service.create_cards_batch([_payload(candidate)]) == [42]
    assert (
        service._stats_service.get_pending_anki_candidate_add(candidate.candidate_id, service._candidate_write_target())
        is None
    )


def test_no_new_match_allows_retry(test_config, monkeypatch):
    service = AnkiService(test_config)
    candidate = _candidate()
    service._stats_service.save_pending_anki_candidate_add(
        candidate.candidate_id, service._candidate_write_target(), [3]
    )
    _ready(service, monkeypatch, lambda _candidate: [3])
    monkeypatch.setattr(service, "_submit_add_notes", lambda notes: [42])

    assert service.create_cards_batch([_payload(candidate)]) == [42]
    assert (
        service._stats_service.get_pending_anki_candidate_add(candidate.candidate_id, service._candidate_write_target())
        is None
    )


@pytest.mark.parametrize("matches", [[4, 5], AnkiConnectionError("unavailable")])
def test_multiple_or_unavailable_matches_remain_unresolved_without_add(test_config, monkeypatch, matches):
    service = AnkiService(test_config)
    candidate = _candidate()
    service._stats_service.save_pending_anki_candidate_add(
        candidate.candidate_id, service._candidate_write_target(), [3]
    )

    def read(_candidate):
        if isinstance(matches, Exception):
            raise matches
        return matches

    _ready(service, monkeypatch, read)
    monkeypatch.setattr(service, "_submit_add_notes", lambda _notes: pytest.fail("must not add"))

    assert service.create_cards_batch([_payload(candidate)]) == []
    assert service.last_not_created == {f"candidate:{candidate.candidate_id}": "uncertain"}
    assert service._stats_service.get_pending_anki_candidate_add(
        candidate.candidate_id, service._candidate_write_target()
    ) == [3]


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
    service._stats_service.save_pending_anki_candidate_add(
        candidate.candidate_id, service._candidate_write_target(), [5]
    )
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
        assert all(
            db.get_pending_anki_candidate_add(item.word.candidate_id, service._candidate_write_target())
            == [len(item.word.canonical_expression)]
            for item in items
        )
        return list(range(1, len(notes) + 1))

    monkeypatch.setattr(service, "_submit_add_notes", submit)
    assert service.create_cards_batch(items) == list(range(1, 26))
    assert len(mutations) == 2
    assert all(
        stats.get_pending_anki_candidate_add(item.word.candidate_id, service._candidate_write_target()) is None
        for item in items
    )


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
    assert all(
        service._stats_service.get_pending_anki_candidate_add(
            item.word.candidate_id,
            service._candidate_write_target(),
        )
        is None
        for item in items
    )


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
    assert (
        service._stats_service.get_pending_anki_candidate_add(
            candidate.candidate_id,
            service._candidate_write_target(),
        )
        is None
    )


def test_initial_100_candidate_upload_batches_reads_and_preserves_exact_baselines(test_config, monkeypatch):
    cfg = replace(test_config, allow_duplicate_cards=True)
    service = AnkiService(cfg)
    items = [
        _payload(replace(_candidate(), candidate_id=f"candidate-{i}", canonical_expression=f"Ausdruck {i}"))
        for i in range(100)
    ]
    expected = {
        service._candidate_note_query(item.word.canonical_expression): (i + 1, item.word.canonical_expression)
        for i, item in enumerate(items)
    }
    reads = []
    word_field = cfg.anki_fields["word"]

    def multi(_url, actions, timeout):
        reads.append(len(actions))
        assert all(action["action"] == "findNotes" for action in actions)
        return [{"result": [expected[action["params"]["query"]][0], 101], "error": None} for action in actions]

    def post(_url, action, *, params, timeout):
        assert action == "notesInfo"
        reads.append(action)
        assert set(params["notes"]) == set(range(1, 102))
        return [
            {
                "noteId": nid,
                "modelName": cfg.anki_note_type,
                "fields": {
                    word_field: {"value": "<b>Ausdruck</b> " + str(nid - 1) if nid < 101 else "Different expression"},
                },
            }
            for nid in params["notes"]
        ]

    monkeypatch.setattr(anki_module, "post_multi", multi)
    monkeypatch.setattr(anki_module, "post_action", post)
    monkeypatch.setattr(service, "_start_duplicate_run", lambda: None)
    monkeypatch.setattr(service, "_probe_duplicates", lambda notes: [False] * len(notes))
    monkeypatch.setattr(service, "_validate_notes_addible", lambda notes: None)

    def submit(notes):
        assert len(notes) == 100
        assert reads == [24, 24, 24, 24, 4, "notesInfo"]
        stats = StatsService(cfg.stats_db_path)
        assert [
            stats.get_pending_anki_candidate_add(item.word.candidate_id, service._candidate_write_target())
            for item in items
        ] == [[i + 1] for i in range(100)]
        return list(range(1_000, 1_100))

    monkeypatch.setattr(service, "_submit_add_notes", submit)
    assert service.create_cards_batch(items) == list(range(1_000, 1_100))


@pytest.mark.parametrize("reply", [[[1]], [[1], {"error": "server error"}], [[True], []], [None, []]])
def test_bad_batched_search_response_never_becomes_an_empty_baseline(test_config, monkeypatch, reply):
    service = AnkiService(test_config)
    items = [_payload(_candidate()), _payload(replace(_candidate(), candidate_id="b", canonical_expression="anderes"))]
    monkeypatch.setattr(anki_module, "post_multi", lambda *args, **kwargs: reply)
    monkeypatch.setattr(service, "_start_duplicate_run", lambda: None)
    monkeypatch.setattr(service, "_probe_duplicates", lambda notes: [False] * len(notes))
    monkeypatch.setattr(service, "_validate_notes_addible", lambda notes: None)
    monkeypatch.setattr(service, "_submit_add_notes", lambda _: pytest.fail("must not write"))
    monkeypatch.setattr(service, "_add_note_alone", lambda _: pytest.fail("must not fall back to writes"))
    with pytest.raises(AnkiConnectionError):
        service.create_cards_batch(items)
    assert service.last_not_created == {}


@pytest.mark.parametrize(
    ("multi_reply", "expected_actions"),
    [
        ({"result": None, "error": "Unsupported action"}, ["multi", "findNotes", "findNotes", "addNotes"]),
        ({"result": None, "error": "API key required"}, ["multi"]),
        ({"result": [[]], "error": None}, ["multi"]),
        (requests.exceptions.Timeout("read timed out"), ["multi"]),
    ],
    ids=["unsupported", "api-rejection", "malformed", "timeout"],
)
def test_candidate_lookup_fallback_uses_real_anki_http_response_handler(
    test_config,
    monkeypatch,
    multi_reply,
    expected_actions,
):
    service = AnkiService(test_config)
    candidates = [_candidate(), replace(_candidate(), candidate_id="b", canonical_expression="anderes")]
    actions = []

    def post(_url, *, json, timeout):
        action = json["action"]
        actions.append(action)
        if action == "multi":
            if isinstance(multi_reply, Exception):
                raise multi_reply
            payload = multi_reply
        elif action == "findNotes":
            payload = {"result": [], "error": None}
        elif action == "addNotes":
            payload = {"result": [501, 502], "error": None}
        else:
            pytest.fail(f"unexpected Anki action: {action}")
        response = requests.Response()
        response.status_code = 200
        response._content = json_lib.dumps(payload).encode("utf-8")
        return response

    monkeypatch.setattr("anki_miner.services._ankiconnect.requests.post", post)
    monkeypatch.setattr(service, "_start_duplicate_run", lambda: None)
    monkeypatch.setattr(service, "_probe_duplicates", lambda notes: [False] * len(notes))
    monkeypatch.setattr(service, "_validate_notes_addible", lambda notes: None)
    if len(expected_actions) > 1:
        assert service.create_cards_batch([_payload(c) for c in candidates]) == [501, 502]
    else:
        with pytest.raises(AnkiConnectionError):
            service.create_cards_batch([_payload(c) for c in candidates])
    assert actions == expected_actions


def test_candidate_lookup_stops_between_groups(test_config, monkeypatch):
    service = AnkiService(test_config)
    items = [
        _payload(replace(_candidate(), candidate_id=str(i), canonical_expression=f"Ausdruck {i}")) for i in range(50)
    ]
    count = 0

    def multi(_url, actions, timeout):
        nonlocal count
        count += 1
        return [[] for _ in actions]

    service.set_cancelled_check(lambda: count > 0)
    monkeypatch.setattr(anki_module, "post_multi", multi)
    monkeypatch.setattr(service, "_start_duplicate_run", lambda: None)
    monkeypatch.setattr(service, "_probe_duplicates", lambda notes: [False] * len(notes))
    monkeypatch.setattr(service, "_validate_notes_addible", lambda notes: None)
    monkeypatch.setattr(service, "_submit_add_notes", lambda _: pytest.fail("must not write"))
    assert service.create_cards_batch(items) == []
    assert count == 1
    assert service.last_not_created == {}
