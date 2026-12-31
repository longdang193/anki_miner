from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

import pytest
from PyQt6.QtCore import Qt

from anki_miner.config import create_default_config
from anki_miner.gui.widgets._mining_tab_base import MiningTabBase
from anki_miner.gui.widgets.dialogs.word_curation_dialog import WordCurationDialog
from anki_miner.models.learning_candidate import LearningCandidate
from anki_miner.models.word import SentenceEdit, TokenizedWord
from anki_miner.services.mining_sessions import (
    MiningSessionStore,
    decode_draft_word,
    decode_session_word,
    encode_draft_word,
    encode_session_word,
    enrichment_curation_stage,
    file_identity,
    native_curation_stage,
    session_key,
)
from tests.unit._curation_harness import choose_study


def test_matching_content_and_policy_only(tmp_path):
    source = tmp_path / "chapter.md"
    copied = tmp_path / "copy.md"
    source.write_bytes(b"one")
    copied.write_bytes(b"one")
    first = file_identity(source)
    assert first == file_identity(copied)

    def key(identity, policy, mode="novels"):
        return session_key(mode, {"source": identity}, policy)

    assert key(first, {"language": "de", "parser": 1}) == key(file_identity(copied), {"parser": 1, "language": "de"})
    assert key(first, {"language": "de"}) != key(first, {"language": "en"})
    assert key(first, {"language": "de"}) != key(first, {"language": "de"}, mode="audiobooks")
    source.write_bytes(b"two")
    assert key(first, {}) != key(file_identity(source), {})


def test_atomic_checkpoint_and_scoped_delete(tmp_path):
    path = tmp_path / "cache #1"
    store = MiningSessionStore(path)
    assert store.load("novel", "parsed") is None
    assert not path.exists()
    store.save("novel", "parsed", {"source": "Überraschung"})
    store.save("novel", "curation", {"selected": [2]})
    store.save("video", "chapter-1", {"done": True})
    with pytest.raises(ValueError):
        store.save("novel", "parsed", {"bad": float("nan")})
    reopened = MiningSessionStore(path)
    assert reopened.load("novel", "parsed") == {"source": "Überraschung"}
    assert reopened.load("novel", "curation") == {"selected": [2]}
    reopened.delete("novel")
    assert reopened.load("novel", "parsed") is None
    assert reopened.load("novel", "curation") is None
    assert reopened.load("video", "chapter-1") == {"done": True}


def test_parallel_item_checkpoints_do_not_overwrite_each_other(tmp_path):
    store = MiningSessionStore(tmp_path)

    def save(n):
        store.save("batch", f"track-{n}", {"index": n})

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(save, range(16)))
    assert [store.load("batch", f"track-{i}") for i in range(16)] == [{"index": i} for i in range(16)]


def _word(text, sentence):
    return TokenizedWord(text, text, "", sentence, 2.5, 3.5, 1.0, surface_start=0, surface_end=len(text))


def test_compact_word_preserves_copy_and_saved_alternates(tmp_path):
    first = replace(
        _word("Hallo", "Hallo zusammen."),
        video_file=tmp_path / "source.mp4",
        sentence_audio_window=(2.6, 3.2),
        study_sentence="Hallo ihr alle!",
        study_sentence_source="ai",
        study_sentence_needs_review=True,
    )
    second = replace(first, start_time=4.0, end_time=5.0, sentence_audio_window=(4.1, 4.8))
    word = replace(first, sentence_candidates=[first, second])
    assert not hasattr(first, "__dict__")
    assert ref(first)() is first
    shallow = copy(word)
    assert shallow == word and shallow is not word
    assert shallow.sentence_candidates is word.sentence_candidates
    deep = deepcopy(word)
    assert deep == word and deep.sentence_candidates[0] is not first
    # The repeated text has two different provenances/timing windows.
    payload = json.loads(json.dumps(encode_session_word(word)))
    hydrated = decode_session_word(payload)
    assert hydrated == word
    assert all(not hasattr(candidate, "__dict__") for candidate in hydrated.sentence_candidates)
    assert native_curation_stage([hydrated], "chapter") == native_curation_stage([word], "chapter")


def test_review_draft_keys_detect_reordered_rows_changed_examples_and_distinct_sources():
    one, two = _word("Hallo", "Hallo zusammen."), _word("Guten", "Guten Morgen.")
    baseline = native_curation_stage([one, two], "ch1")
    assert baseline != native_curation_stage([two, one], "ch1")
    assert baseline != native_curation_stage([one, two], "ch2")
    assert baseline != native_curation_stage([replace(one, sentence_candidates=[two]), two], "ch1")


@pytest.mark.parametrize(
    "change",
    [
        {"expression_audio_available": True},
        {"occurrence_count": 3},
        {"line_unknown_count": 4},
        {"sentence_translation": "Hello."},
        {"clip_override": (2.1, 3.2)},
        {"line_expansion": (1, 0)},
    ],
)
def test_review_draft_keys_detect_changed_offered_row_state(change):
    original = _word("Hallo", "Hallo zusammen.")
    alternate = _word("Hallo", "Hallo Alex.")
    assert native_curation_stage([original], "ch1") != native_curation_stage([replace(original, **change)], "ch1")
    assert native_curation_stage([replace(original, sentence_candidates=[alternate])], "ch1") != native_curation_stage(
        [replace(original, sentence_candidates=[replace(alternate, **change)])], "ch1"
    )


def test_review_without_fingerprintable_row_can_still_open():
    original = _word("Hallo", "Hallo zusammen.")
    assert native_curation_stage([replace(original, duration=float("nan"))], "ch1") is None


def test_draft_token_roundtrip_keeps_edit_and_media_intent(tmp_path):
    word = replace(
        _word("Hallo", "Hallo zusammen."),
        video_file=tmp_path / "video.mkv",
        clip_override=(2.0, 3.5),
        frequency_sources=[("freq", 1, None)],
        sentence_edit=SentenceEdit("Hallo Welt.", 0, 5),
    )
    assert decode_draft_word(json.loads(json.dumps(encode_draft_word(word)))) == word
    assert decode_draft_word({"surface": "Hallo"}) is None


def test_draft_roundtrip_restores_checked_and_unchecked_over_initial_defaults(qtbot):
    items = [
        LearningCandidate("phrase", "Alpha Beta", "Alpha Beta", "collocation", curation_state="rejected"),
        _word("Hallo", "Hallo zusammen."),
    ]
    first = WordCurationDialog(items)
    qtbot.addWidget(first)
    rejected = first._visual_row_for_index(0)
    included = first._visual_row_for_index(1)
    assert rejected is not None and included is not None
    assert first.table.item(rejected, 0).checkState() == Qt.CheckState.Unchecked
    assert first.table.item(included, 0).checkState() == Qt.CheckState.Checked
    first._set_check_state([rejected], Qt.CheckState.Checked)
    first._set_check_state([included], Qt.CheckState.Unchecked)
    payload = json.loads(json.dumps(first.native_session_draft()))
    first.close()

    reopened = WordCurationDialog(items)
    qtbot.addWidget(reopened)
    reopened.restore_native_session_draft(payload)
    kept = reopened.get_selected_words()
    assert len(kept) == 1
    assert isinstance(kept[0], LearningCandidate)
    assert kept[0].canonical_expression == "Alpha Beta"


def test_preexisting_exclusions_only_native_draft_still_restores(qtbot):
    words = [_word("Hallo", "Hallo zusammen."), _word("Guten", "Guten Morgen.")]
    reopened = WordCurationDialog(words)
    qtbot.addWidget(reopened)
    reopened.restore_native_session_draft({"excluded": [0]})
    assert reopened.get_selected_words() == words[1:]


class _MiningTab(MiningTabBase):
    def _commit_known_words(self, forms):
        raise AssertionError("Pause/reopen must not write known words")


def test_pausing_actual_curator_restores_inclusions_and_edits_without_prefetch(qtbot, tmp_path):
    words = [_word("Hallo", "Hallo zusammen."), _word("Guten", "Guten Morgen.")]
    picked = _word("Hallo", "Hallo Leute.")
    edited = _word("Guten", "Guten Abend.")

    def tab():
        screen = _MiningTab()
        screen.config = create_default_config()
        screen._init_curation_bridge()
        screen.worker_thread = SimpleNamespace(
            curation_session_store=MiningSessionStore(tmp_path),
            curation_session_key="novel-1",
            curation_session_item="chapter.md",
            curation_session_resuming=True,
            cancel=Mock(),
        )
        screen._curation_audio_fetch_fn = Mock(side_effect=AssertionError("Must not start audio prefetch"))
        qtbot.addWidget(screen)
        return screen

    first = tab()
    first._show_curation_dialog(words, None, None)
    dialog = first._active_curation_dialog
    assert isinstance(dialog, WordCurationDialog)
    assert dialog.cancel_button.text() == "Pause session"
    assert dialog.cancel_button.accessibleName() == "Pause session"
    row = dialog._visual_row_for_index(0)
    assert row is not None
    # Keep the first checkbox's pre-Known state, but do not save the pending
    # Known Words operation itself.
    dialog._set_check_state([row], Qt.CheckState.Unchecked)
    dialog._stage_rows_known([row])
    dialog._chosen[0] = picked
    dialog._apply_sentence_edit(1, edited)
    assert dialog.close()
    assert first._curation_event.is_set()
    first.worker_thread.cancel.assert_called_once()

    reopened = tab()
    reopened._show_curation_dialog(words, None, None)
    dialog = reopened._active_curation_dialog
    assert dialog is not None
    assert dialog.pending_known_forms() == set()
    assert dialog._resolved_word(0).sentence == picked.sentence
    selected = dialog.get_selected_words()
    assert len(selected) == 1
    assert selected[0].sentence_edit == SentenceEdit(edited.sentence, 0, 5)
    reopened._curation_audio_fetch_fn.assert_not_called()
    dialog.close()

    # Same visible words, changed audio metadata: don't load stale checkboxes
    # or sentence/media edits over the newly offered review.
    changed = tab()
    current_words = [replace(words[0], expression_audio_available=True), words[1]]
    changed._show_curation_dialog(current_words, None, None)
    dialog = changed._active_curation_dialog
    assert dialog is not None
    assert dialog.get_selected_words() == current_words
    dialog.close()


def test_mixed_review_key_preserves_order_and_checks_annotations():
    word = _word("Hallo", "Hallo zusammen.")
    candidate = LearningCandidate("phrase", "Alpha Beta", "Alpha Beta", "collocation", review_flags={"one", "two"})

    def key(items, **overrides):
        annotations = {"needing_example": frozenset(), "no_discovery": frozenset(), "enriched": {}}
        annotations.update(overrides)
        return enrichment_curation_stage(items, "chapter", **annotations)

    baseline = key([word, candidate])
    assert baseline != key([candidate, word])
    assert baseline != key([word, candidate], needing_example=frozenset({0}))
    assert baseline != key([word, candidate], no_discovery=frozenset({0}))
    assert baseline != key([word, candidate], enriched={0: candidate})
    assert baseline == key([word, replace(candidate, review_flags={"two", "one"})])


def test_pausing_enrichment_review_restores_mixed_choices(qtbot, tmp_path):
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview
    from anki_miner.models.curation import CandidateEdit

    words = [
        replace(_word("Hallo", "Hallo zusammen."), study_sentence="Hallo alle.", study_sentence_source="ai"),
        LearningCandidate("phrase", "Alpha Beta", "Alpha Beta", "collocation"),
        LearningCandidate("phrase", "Gamma Delta", "Gamma Delta", "collocation"),
    ]
    review = EnrichmentReview(frozenset(), frozenset(), {})

    def open_dialog(items, *, resuming):
        screen = _MiningTab()
        screen.READING_STUDY_SUGGESTIONS = True
        screen.config = replace(create_default_config(), ai_reading_sentence_repair_enabled=True)
        screen._init_curation_bridge()
        screen.worker_thread = SimpleNamespace(
            curation_session_store=MiningSessionStore(tmp_path),
            curation_session_key="test-session",
            curation_session_item="test-source",
            curation_session_resuming=resuming,
            cancel=Mock(),
        )
        screen._curation_audio_fetch_fn = Mock(side_effect=AssertionError("Must not start audio prefetch"))
        qtbot.addWidget(screen)
        screen._show_curation_dialog(items, None, None, enrichment_review=review)
        dialog = screen._active_curation_dialog
        assert dialog is not None
        return dialog

    first = open_dialog(words, resuming=False)
    assert first.cancel_button.text() == "Pause session"
    row = first._visual_row_for_index(0)
    assert row is not None
    first.table.setCurrentCell(row, 1)
    first._on_row_focus_changed()
    first._focus_timer.stop()
    first._on_focus_timer_fired()
    choose_study(first, "original")
    first._candidate_edits[1] = CandidateEdit(definition="My gloss")
    unchecked = first._visual_row_for_index(2)
    assert unchecked is not None
    first._set_check_state([unchecked], Qt.CheckState.Unchecked)
    first.table.sortItems(0, Qt.SortOrder.DescendingOrder)
    assert first.close()

    reopened = open_dialog(words, resuming=True)
    selected = reopened.get_selected_words()
    assert len(selected) == 2
    native = next(item for item in selected if isinstance(item, TokenizedWord))
    discovery = next(item for item in selected if isinstance(item, LearningCandidate))
    assert native.study_sentence_source == "original"
    assert discovery.definition == "My gloss"
    reopened.close()

    changed = open_dialog([*words[:2], replace(words[2], definition="Provider update")], resuming=True)
    selected = changed.get_selected_words()
    assert len(selected) == 3
    assert selected[0].study_sentence == "Hallo alle."
    assert selected[1].definition is None
    changed.close()


@pytest.mark.parametrize("outcome", ["ready", "cancel", "close", "failed", "finish-failed"])
def test_large_review_yields_without_exposing_partial_rows(qtbot, tmp_path, monkeypatch, outcome):
    import itertools

    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QDialog

    from anki_miner.gui.capabilities import CapabilityTarget
    from anki_miner.gui.controllers.task_registry import TaskRegistry
    from anki_miner.gui.widgets import _mining_tab_base as bridge
    from anki_miner.gui.widgets.dialogs import word_curation_dialog as curator

    # Exercise the real asynchronous bridge without building thousands of Qt
    # objects in every test. One row exceeds the fake slice clock's budget.
    monkeypatch.setattr(bridge, "_DEFER_CURATOR_ROWS", 2)
    ticks = itertools.count()
    monkeypatch.setattr(curator, "perf_counter", lambda: next(ticks) / 100)
    words = [
        replace(_word(text, f"{text} steht hier."), frequency_rank=rank)
        for text, rank in zip(("Buch", "Anfang", "Tag"), (10, 20, 30), strict=True)
    ]
    store = MiningSessionStore(tmp_path)
    stage = native_curation_stage(words, "chapter.md")
    assert stage is not None
    original_draft = {"checked": {"0": False, "1": True, "2": True}}
    store.save("novel-1", stage, original_draft)

    screen = _MiningTab()
    screen.config = create_default_config()
    screen._init_curation_bridge()
    registry = TaskRegistry()
    qtbot.addWidget(screen)
    screen.TASK_ID = "test_large_review"
    screen.TASK_OWNER = CapabilityTarget("reading", "novels")
    screen.bind_task_registry(registry)
    screen._publish_task_start("Reading")
    screen._publish_task_stage(2, 4, "Filtering")
    screen.worker_thread = SimpleNamespace(
        curation_session_store=store,
        curation_session_key="novel-1",
        curation_session_item="chapter.md",
        curation_session_resuming=True,
        cancel=Mock(),
    )
    screen._curation_audio_fetch_fn = Mock(side_effect=AssertionError("Must not fetch on resume"))
    failure = Mock()
    monkeypatch.setattr(screen, "_show_run_failure", failure)

    populate = WordCurationDialog._populate_table_row
    heartbeat: list[list[int]] = []
    seen: list[int] = []

    def spy(dialog, row, item):
        seen.append(row)
        if outcome == "failed":
            raise ValueError("fixture failure while filling a row")
        populate(dialog, row, item)
        if row == 0:

            def between_slices():
                heartbeat.append(seen.copy())
                assert not dialog.isVisible()
                if outcome == "cancel":
                    screen._cancel_active_curation_dialog()

            QTimer.singleShot(0, between_slices)

    monkeypatch.setattr(WordCurationDialog, "_populate_table_row", spy)
    if outcome == "finish-failed":

        def fail_layout(_dialog):
            raise ValueError("fixture failure after all rows were filled")

        monkeypatch.setattr(WordCurationDialog, "_restore_ready_table_layout", fail_layout)

    screen._show_curation_dialog(words, None, None)
    dialog = screen._active_curation_dialog
    assert isinstance(dialog, WordCurationDialog)
    assert not dialog.isVisible()
    snapshot = registry.snapshot(screen.TASK_ID)
    assert snapshot is not None and snapshot.stage_name == "Preparing word review..."
    # The window is hidden, but even a shortcut or direct Qt Confirm can't
    # accept its partial table or release the parked worker.
    qtbot.keyClick(dialog, Qt.Key.Key_Return, modifier=Qt.KeyboardModifier.ControlModifier)
    dialog.accept()
    dialog.done(QDialog.DialogCode.Accepted)
    assert not screen._curation_event.is_set()

    if outcome in ("ready", "close"):
        qtbot.waitUntil(dialog.isVisible, timeout=3000)
        snapshot = registry.snapshot(screen.TASK_ID)
        assert snapshot is not None and snapshot.stage_name == "Waiting for your word review"
        assert heartbeat == [[0]]
        assert seen == [0, 1, 2]
        assert dialog.table.isSortingEnabled()
        assert dialog.get_selected_words() == words[1:]
        bar = dialog.corpus_filters
        assert bar is not None
        bar.rank_min.setValue(20)
        bar.rank_max.setValue(25)
        assert [dialog._index_for_row(row) for row in dialog._visible_rows()] == [1]
        bar.rank_min.setValue(0)
        bar.rank_max.setValue(0)
        assert dialog.get_selected_words() == words[1:]
        if outcome == "ready":
            dialog.accept()
            assert screen._curation_result == words[1:]
            screen.worker_thread.cancel.assert_not_called()
        else:
            assert dialog.close()
            assert screen._curation_result is None
            screen.worker_thread.cancel.assert_called_once()
            snapshot = registry.snapshot(screen.TASK_ID)
            assert snapshot is not None and snapshot.stage_name == "Filtering"
        assert screen._curation_event.is_set()
        failure.assert_not_called()
    else:
        qtbot.waitUntil(screen._curation_event.is_set, timeout=3000)
        assert screen._active_curation_dialog is None
        assert screen._curation_result is None
        assert store.load("novel-1", stage) == original_draft
        assert seen == ([0, 1, 2] if outcome == "finish-failed" else [0])
        if outcome in ("failed", "finish-failed"):
            failure.assert_called_once()
        else:
            assert heartbeat == [[0]]
            failure.assert_not_called()
        snapshot = registry.snapshot(screen.TASK_ID)
        assert snapshot is not None and snapshot.stage_name == "Filtering"
    screen._curation_audio_fetch_fn.assert_not_called()
    registry.shutdown()


@pytest.mark.parametrize("reason", ["incomplete_binding", "unsupported_rows"])
def test_unavailable_review_draft_explains_cancel_and_does_not_clear_saved_parse(
    qtbot,
    tmp_path,
    monkeypatch,
    caplog,
    reason,
):
    from anki_miner.gui.widgets import _mining_tab_base as bridge

    screen = _MiningTab()
    screen.config = create_default_config()
    screen._init_curation_bridge()
    qtbot.addWidget(screen)
    store = MiningSessionStore(tmp_path)
    store.save("novel-1", "parse-index", {"words": []})
    screen.worker_thread = SimpleNamespace(
        curation_session_store=store,
        curation_session_key="novel-1" if reason == "unsupported_rows" else None,
        curation_session_item="chapter.md",
        curation_session_resuming=True,
        cancel=Mock(),
    )
    if reason == "unsupported_rows":
        monkeypatch.setattr(bridge, "native_curation_stage", lambda *_args: None)

    with caplog.at_level("INFO", logger=bridge.__name__):
        screen._show_curation_dialog([_word("Buch", "Das Buch.")], None, None)
    dialog = screen._active_curation_dialog
    assert isinstance(dialog, WordCurationDialog)
    assert dialog.cancel_button.text() == "Cancel"
    assert "Cancel without saving these choices." in dialog.cancel_button.toolTip()
    assert f"draft_status={reason}" in caplog.text
    dialog.reject()
    assert screen._curation_event.is_set()
    assert store.load("novel-1", "parse-index") == {"words": []}
