from __future__ import annotations

from dataclasses import dataclass
from threading import Event, get_ident
from unittest.mock import Mock

import pytest
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QWidget

from anki_miner.gui.widgets.dialogs.word_curation_dialog import (
    CurationMediaContext,
    ExamplePickerResult,
    WordCurationDialog,
)
from anki_miner.models import TokenizedWord
from anki_miner.services.enrichment.example_selection import local_source_examples


def _word(sentence: str, *, expression: str = "example", start: float = 1.0) -> TokenizedWord:
    return TokenizedWord(
        surface=expression, lemma=expression, reading="", sentence=sentence,
        start_time=start, end_time=start + 1, duration=1,
    )


@dataclass
class _GeneratedWord(TokenizedWord):
    example_is_generated: bool = True


def _focus(dialog: WordCurationDialog, index: int = 0) -> int:
    row = dialog._visual_row_for_index(index)
    assert row is not None
    dialog.table.setCurrentCell(row, 1)
    dialog._on_focus_timer_fired()
    return row


def test_novel_local_example_uses_complete_original_and_keeps_raw_context_without_ai(qtbot):
    source = _word("preiswerte Kleinwagen, praktische Kombis", expression="Kleinwagen")
    complete = _word("Kleinwagen passen auch in enge Parkl\u00fccken.", expression="Kleinwagen", start=4)
    complete.position_label = "Absatz 7"
    source.sentence_candidates = [source, complete]
    options = local_source_examples(source, "de")
    assert options == (complete,)
    request_ai = Mock(side_effect=AssertionError("Before enrichment must not call AI"))
    dialog = WordCurationDialog([source], source_examples={0: options}, example_suggestion_fn=request_ai)
    qtbot.addWidget(dialog)

    row = _focus(dialog)

    assert "Kleinwagen passen" in dialog.table.item(row, 4).text()
    assert dialog.source_context_label.text() == "Source context: " + source.sentence
    assert dialog.get_selected_words() == [complete]
    assert dialog.get_selected_words()[0].position_label == "Absatz 7"
    assert source.sentence == "preiswerte Kleinwagen, praktische Kombis"
    assert dialog.table.item(row, 0).checkState() == Qt.CheckState.Checked
    assert dialog.sentence_list.item(dialog.sentence_list.count() - 1).text().startswith("Source context only:")
    dialog.sentence_list.setCurrentRow(dialog.sentence_list.count() - 1)
    assert dialog.get_selected_words() == [source]
    assert "No complete example yet" in dialog.chosen_sentence_label.text()
    dialog.sentence_list.setCurrentRow(0)
    assert dialog.get_selected_words() == [complete]
    request_ai.assert_not_called()


def test_novel_fragment_remains_selectable_as_source_only_when_no_complete_example(qtbot):
    source = _word("preiswerte Kleinwagen, praktische Kombis", expression="Kleinwagen")
    options = local_source_examples(source, "de")
    assert options == ()
    request_ai = Mock(side_effect=AssertionError("Before enrichment must not call AI"))
    dialog = WordCurationDialog([source], source_examples={0: options}, example_suggestion_fn=request_ai)
    qtbot.addWidget(dialog)

    row = _focus(dialog)

    assert dialog.table.item(row, 4).text() == "No complete example yet"
    assert "No complete example yet" in dialog.chosen_sentence_label.text()
    assert dialog.source_context_label.text() == "Source context: " + source.sentence
    dialog.table.item(row, 0).setCheckState(Qt.CheckState.Unchecked)
    assert dialog.get_selected_words() == []
    dialog.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
    assert dialog.get_selected_words() == [source]  # Explicitly skipping AI still keeps source evidence.
    request_ai.assert_not_called()


def test_novel_local_default_preserves_an_explicit_prior_pick_when_restoring(qtbot):
    source = _word("preiswerte Kleinwagen, praktische Kombis", expression="Kleinwagen")
    clean = _word("Ein Kleinwagen passt hier hinein.", expression="Kleinwagen", start=4)
    manual = _word("Dieser Kleinwagen geh\u00f6rt meinem Bruder.", expression="Kleinwagen", start=9)
    first = WordCurationDialog([source])
    qtbot.addWidget(first)
    first._chosen[0] = manual
    draft = first.native_session_draft()
    reopened = WordCurationDialog([source], source_examples={0: (clean,)})
    qtbot.addWidget(reopened)
    reopened.restore_native_session_draft(draft)

    _focus(reopened)

    assert reopened.get_selected_words()[0].sentence == manual.sentence
    assert any("meinem Bruder" in reopened.sentence_list.item(i).text() for i in range(reopened.sentence_list.count()))


def test_recommendation_ranks_authentic_occurrence_without_changing_pick(qtbot):
    original = _word("The original example.")
    alternative = _word("This is a clearer example.", start=5.0)
    original.sentence_candidates = [original, alternative, _word("A foreign word.", expression="foreign")]
    caller_thread = get_ident()
    calls = []

    def suggest(word, cancelled):
        calls.append((word, get_ident(), cancelled()))
        return ExamplePickerResult(recommended=alternative)

    dialog = WordCurationDialog([original], example_suggestion_fn=suggest)
    qtbot.addWidget(dialog)
    row = _focus(dialog)
    check = dialog.table.item(row, 0)
    check.setCheckState(Qt.CheckState.Unchecked)
    assert not dialog.recommend_example_button.isEnabled()
    check.setCheckState(Qt.CheckState.Checked)
    assert dialog.recommend_example_button.isEnabled()
    assert "configured AI provider" in dialog.recommend_example_button.accessibleDescription()
    assert not calls

    dialog.recommend_example_button.click()
    qtbot.waitUntil(lambda: dialog._example_request_index is None)
    assert calls[0][0] is original
    assert calls[0][1] != caller_thread
    assert calls[0][2] is False
    assert dialog.sentence_list.count() == 2
    assert dialog.sentence_list.item(0).text().startswith("Recommended:")
    assert dialog.sentence_list.currentRow() == 1
    assert dialog.get_selected_words() == [original]
    assert not dialog.recommend_example_button.isEnabled()
    dialog.sentence_list.setCurrentRow(0)
    assert dialog.get_selected_words() == [alternative]
    assert dialog.get_selected_words()[0].mined_form == original.mined_form
    assert dialog.sentence_list.item(dialog.sentence_list.currentRow()).text().startswith("Recommended:")
    assert not dialog.recommend_example_button.isEnabled()


def test_generated_is_explicit_and_never_uses_source_preview_or_overrides(qtbot, monkeypatch):
    original = _word("The source example.")
    generated = _GeneratedWord(
        surface="example", lemma="example", reading="", sentence="An example made for practice.",
        start_time=0, end_time=0, duration=0,
    )
    dialog = WordCurationDialog([original], example_suggestion_fn=lambda _word, _check: ExamplePickerResult(
        generated=generated
    ))
    qtbot.addWidget(dialog)
    _focus(dialog)
    seek = Mock()
    monkeypatch.setattr(dialog, "_preview_scene", seek)
    dialog.recommend_example_button.click()
    qtbot.waitUntil(lambda: dialog._example_request_index is None)
    assert dialog.sentence_list.item(1).text().startswith("AI-generated:")
    assert dialog.get_selected_words() == [original]
    dialog._clip_overrides[0] = (1, 2)
    dialog._screenshot_overrides[0] = 1.5
    dialog._line_expansions[0] = (1, 1)
    dialog.sentence_list.setCurrentRow(1)
    dialog._on_focus_timer_fired()
    seek.assert_not_called()
    selected, = dialog.get_selected_words()
    assert selected.sentence == generated.sentence
    assert selected.mined_form == original.mined_form
    assert selected.example_is_generated
    assert selected.clip_override is None
    assert selected.screenshot_override is None
    assert selected.line_expansion == (0, 0)

    dialog.sentence_list.setCurrentRow(0)
    assert dialog.get_selected_words() == [original]


@pytest.mark.parametrize("restore_before_tick", [False, True])
def test_generated_pick_hides_paused_video_and_invalidates_queued_preview(
    qtbot, monkeypatch, tmp_path, restore_before_tick
):
    source = tmp_path / "source.mkv"
    source.touch()
    player = QWidget()
    player.seek_seconds = Mock()
    player.pause = Mock()
    player.set_play_from = Mock()
    player.release = Mock()
    monkeypatch.setattr(WordCurationDialog, "_create_player_widget", lambda _self: player)

    original = _word("The source example.")
    alternative = _word("Another source example.", start=5.0)
    original.sentence_candidates = [original, alternative]
    generated = _GeneratedWord(
        surface="example", lemma="example", reading="", sentence="An example made for practice.",
        start_time=0, end_time=0, duration=0,
    )
    dialog = WordCurationDialog(
        [original],
        media_context=CurationMediaContext(video_file=source, subtitle_entries=[], offset=0.0),
        example_suggestion_fn=lambda _word, _check: ExamplePickerResult(generated=generated),
    )
    qtbot.addWidget(dialog)
    dialog.show()
    _focus(dialog)
    dialog._focus_timer.stop()
    dialog.recommend_example_button.click()
    qtbot.waitUntil(lambda: dialog._example_request_index is None)
    assert player.isVisible()
    (original_frame,), _ = player.seek_seconds.call_args
    player.seek_seconds.reset_mock()
    player.pause.reset_mock()

    assert dialog.sentence_list.item(2).text().startswith("AI-generated:")
    # Queue an authentic preview, then switch to generated before it can run.
    dialog._defer_scene_preview(alternative.start_time, source)
    dialog.sentence_list.setCurrentRow(2)
    assert not player.isVisible()
    player.pause.assert_called_once()
    if not restore_before_tick:
        queued_tick = Event()
        QTimer.singleShot(0, queued_tick.set)
        qtbot.waitUntil(queued_tick.is_set)
        assert not player.isVisible()
        player.seek_seconds.assert_not_called()

    dialog.sentence_list.setCurrentRow(0)
    qtbot.waitUntil(player.isVisible)
    player.seek_seconds.assert_called_once_with(original_frame)
    player.set_play_from.assert_called_with(original.start_time)


def test_dialog_close_cancels_pending_recommendation(qtbot):
    original = _word("The original example.")
    started, cancelled = Event(), Event()

    def suggest(_word, check):
        started.set()
        while not check():
            cancelled.wait(0.005)
        cancelled.set()
        return ExamplePickerResult()

    dialog = WordCurationDialog([original], example_suggestion_fn=suggest)
    qtbot.addWidget(dialog)
    _focus(dialog)
    dialog.recommend_example_button.click()
    qtbot.waitUntil(started.is_set)
    dialog.reject()
    qtbot.waitUntil(cancelled.is_set)
    assert not dialog._example_results


def test_changed_occurrence_invalidates_inflight_result_and_empty_can_retry(qtbot):
    original = _word("Original use of the example.")
    alternative = _word("Here example has another meaning.", start=5.0)
    original.sentence_candidates = [original, alternative]
    calls = []
    started, release = Event(), Event()

    def suggest(word, _check):
        calls.append(word.sentence)
        if len(calls) == 1:
            started.set()
            assert release.wait(5)
            return ExamplePickerResult(recommended=original)
        return ExamplePickerResult()

    dialog = WordCurationDialog([original], example_suggestion_fn=suggest)
    qtbot.addWidget(dialog)
    _focus(dialog)
    dialog.recommend_example_button.click()
    qtbot.waitUntil(started.is_set)
    dialog.sentence_list.setCurrentRow(1)
    release.set()
    qtbot.waitUntil(lambda: dialog._example_request_index is None)
    assert dialog.get_selected_words() == [alternative]
    assert not dialog._example_results
    assert dialog.recommend_example_button.isEnabled()
    dialog.recommend_example_button.click()
    qtbot.waitUntil(lambda: dialog._example_request_index is None)
    assert calls == [original.sentence, alternative.sentence]
    assert dialog.recommend_example_button.isEnabled()


def test_cancel_recommendation_ignores_result_and_allows_retry(qtbot):
    original = _word("The original example.")
    started, cancelled = Event(), Event()

    def suggest(_word, check):
        started.set()
        while not check():
            cancelled.wait(0.005)
        cancelled.set()
        return ExamplePickerResult(recommended=original)

    dialog = WordCurationDialog([original], example_suggestion_fn=suggest)
    qtbot.addWidget(dialog)
    _focus(dialog)
    dialog.recommend_example_button.click()
    qtbot.waitUntil(started.is_set)
    assert dialog.recommend_example_button.text() == "Cancel recommendation"
    dialog.recommend_example_button.click()
    qtbot.waitUntil(cancelled.is_set)
    qtbot.waitUntil(lambda: dialog._example_request_index is None)
    assert not dialog._example_results
    assert dialog.recommend_example_button.isEnabled()
