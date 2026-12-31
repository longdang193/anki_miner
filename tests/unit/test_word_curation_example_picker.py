from __future__ import annotations

import json
from dataclasses import dataclass, replace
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


def _word(sentence: str, *, expression: str = "example", start: float = 1.0) -> TokenizedWord:
    return TokenizedWord(
        surface=expression,
        lemma=expression,
        reading="",
        sentence=sentence,
        start_time=start,
        end_time=start + 1,
        duration=1,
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


def test_timed_preview_shows_exact_cue_excerpt_without_replacing_clip_or_source(qtbot):
    text = "Engagement f\u00fcr Jugendliche Wie soll es nach dem Schulabschluss weitergehen?"
    question = "Wie soll es nach dem Schulabschluss weitergehen?"
    source = _word(text, expression="Schulabschluss", start=4.5)
    source.surface_start = text.index(source.surface)
    source.surface_end = source.surface_start + len(source.surface)
    source.sentence_audio_window = (4.6, 5.2)
    dialog = WordCurationDialog([source], timed_source_language="de")
    qtbot.addWidget(dialog)

    row = _focus(dialog)

    assert question in dialog.chosen_sentence_label.text()
    assert "Engagement" not in dialog.table.item(row, 4).text()
    assert text in dialog.timed_source_context_label.text()
    (selected,) = dialog.get_selected_words()
    assert selected is source
    assert (selected.start_time, selected.end_time, selected.sentence_audio_window) == (4.5, 5.5, (4.6, 5.2))
    assert not hasattr(dialog, "recommend_example_button")


def test_timed_fragment_remains_source_only_and_a_clean_other_cue_requires_manual_pick(qtbot):
    source = _word("preiswerte Kleinwagen, praktische Kombis", expression="Kleinwagen", start=2)
    alternative = _word("Ein Kleinwagen passt hier hinein.", expression="Kleinwagen", start=11)
    source.sentence_candidates = [source, alternative]
    request_ai = Mock(side_effect=AssertionError("Before enrichment must not call AI"))
    dialog = WordCurationDialog([source], timed_source_language="de", example_suggestion_fn=request_ai)
    qtbot.addWidget(dialog)

    row = _focus(dialog)

    assert dialog.table.item(row, 4).text() == "No complete example yet"
    assert "No complete example yet" in dialog.chosen_sentence_label.text()
    assert source.sentence in dialog.timed_source_context_label.text()
    assert dialog.table.item(row, 0).checkState() == Qt.CheckState.Checked
    assert dialog.get_selected_words() == [source]
    assert dialog.sentence_list.item(0).text().startswith("Source context only:")
    dialog.sentence_list.setCurrentRow(1)
    assert dialog.get_selected_words() == [alternative]
    assert dialog.get_selected_words()[0].start_time == 11
    reopened = WordCurationDialog([source], timed_source_language="de", example_suggestion_fn=request_ai)
    qtbot.addWidget(reopened)
    reopened.restore_native_session_draft(dialog.native_session_draft())
    _focus(reopened)
    assert reopened.get_selected_words()[0].sentence == alternative.sentence
    assert reopened.get_selected_words()[0].start_time == 11
    request_ai.assert_not_called()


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
        surface="example",
        lemma="example",
        reading="",
        sentence="An example made for practice.",
        start_time=0,
        end_time=0,
        duration=0,
    )
    dialog = WordCurationDialog(
        [original], example_suggestion_fn=lambda _word, _check: ExamplePickerResult(generated=generated)
    )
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
    (selected,) = dialog.get_selected_words()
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
        surface="example",
        lemma="example",
        reading="",
        sentence="An example made for practice.",
        start_time=0,
        end_time=0,
        duration=0,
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


@pytest.mark.parametrize("later_page", [False, True])
def test_complete_example_action_is_explicit_and_picks_the_verified_source(qtbot, later_page):
    source = _word("Ich hab mir nur", expression="hab", start=2)
    alternative = _word("Ich hab mir heute Zeit genommen.", expression="hab", start=100)
    alternative.sentence_audio_window = (100.15, 100.9)
    distractors = [_word("Ich hab mir nur", expression="hab", start=3.0 + n) for n in range(50)] if later_page else []
    source.sentence_candidates = [source, *distractors, alternative]
    ai = Mock(side_effect=AssertionError("A source pick must not use AI"))
    dialog = WordCurationDialog([source], timed_source_language="de", example_suggestion_fn=ai)
    qtbot.addWidget(dialog)
    dialog.show()
    row = _focus(dialog)
    assert dialog.get_selected_words() == [source]
    assert dialog.complete_example_button.isVisible()
    dialog.complete_example_button.click()
    [chosen] = dialog.get_selected_words()
    assert chosen.sentence == alternative.sentence
    assert (chosen.start_time, chosen.end_time, chosen.sentence_audio_window) == (100, 101, (100.15, 100.9))
    assert dialog.table.item(row, 0).checkState() == Qt.CheckState.Checked
    assert alternative.sentence in dialog.chosen_sentence_label.text()
    assert dialog.complete_example_button.isHidden()
    assert dialog._candidate_page_start == (50 if later_page else 0)
    if later_page:
        dialog.sentence_previous_page.click()
    dialog.sentence_list.setCurrentRow(0)
    assert dialog.get_selected_words() == [source]
    assert dialog.complete_example_button.isVisible()
    ai.assert_not_called()


def test_no_complete_example_action_when_only_fragments_available(qtbot):
    source = _word("Ich hab mir nur", expression="hab")
    source.sentence_candidates = [source, _word("Ich hab doch", expression="hab", start=5)]
    dialog = WordCurationDialog([source], timed_source_language="de")
    qtbot.addWidget(dialog)
    _focus(dialog)
    assert dialog.complete_example_button.isHidden()
    assert dialog.get_selected_words() == [source]


@pytest.mark.parametrize("with_other_picker", [False, True])
def test_complete_example_action_selects_sole_alternative_without_displayed_list(qtbot, with_other_picker):
    source = _word("Ich hab mir nur", expression="hab", start=2)
    alternative = _word("Ich hab mir heute Zeit genommen.", expression="hab", start=11)
    alternative.sentence_audio_window = (11.15, 11.9)
    source.sentence_candidates = [alternative]
    words = [source]
    if with_other_picker:
        other = _word("Die Kinder spielen.", expression="Kinder")
        other.sentence_candidates = [other, _word("Die Kinder lachen.", expression="Kinder", start=6)]
        words.append(other)
    dialog = WordCurationDialog(words, timed_source_language="de")
    qtbot.addWidget(dialog)
    dialog.show()
    row = _focus(dialog)
    assert dialog.sentence_list.count() == 0
    assert dialog.sentence_list.isHidden()
    assert dialog.complete_example_button.isVisible()
    dialog.complete_example_button.click()
    [chosen] = [word for word in dialog.get_selected_words() if word.mined_form == "hab"]
    assert chosen.sentence == alternative.sentence
    assert chosen.start_time == 11 and chosen.sentence_audio_window == (11.15, 11.9)
    assert alternative.sentence in dialog.chosen_sentence_label.text()
    assert dialog.complete_example_button.isHidden()
    assert dialog.table.item(row, 0).checkState() == Qt.CheckState.Checked


@pytest.fixture
def clip_video(monkeypatch, tmp_path):
    video = tmp_path / "source.mkv"
    video.touch()
    player = QWidget()
    player.backend_available = False
    player.seek_seconds = Mock()
    player.pause = Mock()
    player.set_play_from = Mock()
    player.release = Mock()
    monkeypatch.setattr(WordCurationDialog, "_create_player_widget", lambda _self: player)
    return video


def test_complete_example_action_recovers_neighbouring_cues_without_silent_repick(qtbot, clip_video):
    source = _word("Zuerst wegen der Nachricht", expression="Nachricht", start=10)
    alternative = _word("Wir alle warteten auf eine Nachricht", expression="Nachricht", start=20)
    alternative.sentence_audio_window = (20.15, 20.95)
    suffix = "und hofften auf gute Neuigkeiten."
    source.sentence_candidates = [source, alternative]
    entries = [
        (source.start_time, source.end_time, source.sentence),
        (11.1, 13, "und dann wegen ihrer Folgen,"),
        (alternative.start_time, alternative.end_time, alternative.sentence),
        (21.1, 23, suffix),
    ]
    ctx = CurationMediaContext(video_file=clip_video, subtitle_entries=entries)
    ai = Mock(side_effect=AssertionError("A source pick must not use AI"))
    dialog = WordCurationDialog([source], media_context=ctx, timed_source_language="de", example_suggestion_fn=ai)
    qtbot.addWidget(dialog)
    dialog.show()
    row = _focus(dialog)
    assert dialog.get_selected_words() == [source]
    dialog.clip_editor.set_edge(10.2, out=False)
    assert dialog.get_selected_words()[0].clip_override is not None
    assert dialog.complete_example_button.isVisible()
    dialog.complete_example_button.click()
    [chosen] = dialog.get_selected_words()
    assert chosen.sentence == alternative.sentence
    assert chosen.clip_override is None
    assert (chosen.start_time, chosen.line_expansion) == (alternative.start_time, (0, 1))
    assert f"{alternative.sentence} {suffix}" in dialog.chosen_sentence_label.text()
    assert dialog.table.item(row, 4).text().startswith(alternative.sentence)
    assert dialog.table.item(row, 0).checkState() == Qt.CheckState.Checked
    ai.assert_not_called()


@pytest.mark.parametrize("barrier", ["none", "touching", "overlap", "gap", "speaker", "uncertain", "changed"])
def test_complete_example_action_uses_only_exact_neighbouring_source(qtbot, barrier):
    source = _word("Die Nachbarin betrachtet den Garten", expression="Garten", start=10)
    suffix = "und gießt die Blumen."
    current_cue = source.sentence if barrier != "changed" else "Ein anderes Wort im Garten"
    entries = [(10, 11, current_cue), (14 if barrier == "gap" else 11.1, 15, suffix)]
    if barrier in {"touching", "overlap"}:
        entries[1] = (11 if barrier == "touching" else 10.9, 15, suffix)
    if barrier == "speaker":
        entries[1] = (11.1, 15, f"- {suffix}")
    elif barrier == "uncertain":
        entries.insert(1, (10, 11.05, current_cue))
    ctx = CurationMediaContext(video_file=None, subtitle_entries=entries)
    dialog = WordCurationDialog([source], media_context=ctx, timed_source_language="de")
    qtbot.addWidget(dialog)
    dialog.show()
    _focus(dialog)
    assert dialog.complete_example_button.isVisible() == (barrier in {"none", "touching"})
    if barrier not in {"none", "touching"}:
        return
    assert "nearby cues" in dialog.complete_example_button.text()
    dialog.complete_example_button.click()
    [chosen] = dialog.get_selected_words()
    assert chosen.line_expansion == (0, 1)
    assert chosen.sentence == source.sentence
    assert f"{source.sentence} {suffix}" in dialog.chosen_sentence_label.text()
    reopened = WordCurationDialog([source], media_context=ctx, timed_source_language="de")
    qtbot.addWidget(reopened)
    reopened.restore_native_session_draft(json.loads(json.dumps(dialog.native_session_draft())))
    _focus(reopened)
    assert reopened.get_selected_words()[0].line_expansion == (0, 1)
    assert f"{source.sentence} {suffix}" in reopened.chosen_sentence_label.text()


def test_expanded_cue_uses_merged_audio_unless_the_user_trimmed_it(qtbot, test_config):
    from anki_miner.services.media_extractor import resolve_audio_window
    from anki_miner.services.word_filter import WordFilterService

    source = _word("Ich hab mir nur", expression="hab", start=10)
    source.sentence_audio_window = (10.15, 10.85)
    entries = [(10, 11, source.sentence), (11.1, 12, "noch ein Glas Wasser geholt.")]
    dialog = WordCurationDialog(
        [source],
        media_context=CurationMediaContext(video_file=None, subtitle_entries=entries),
        timed_source_language="de",
    )
    qtbot.addWidget(dialog)
    _focus(dialog)
    dialog.complete_example_button.click()
    [chosen] = dialog.get_selected_words()
    service = WordFilterService(test_config)
    expanded = service.expand_word_lines(chosen, entries)
    assert source.sentence_audio_window == (10.15, 10.85)
    assert expanded.sentence_audio_window is None
    assert resolve_audio_window(expanded, 0) == (10, 2)
    trimmed = service.expand_word_lines(replace(chosen, clip_override=(10.1, 11.9)), entries)
    assert resolve_audio_window(trimmed, 0) == pytest.approx((10.1, 1.8))


@pytest.mark.parametrize("speaker_prefix", ["", "- ", "\u2013 ", "\u2014 "])
def test_complete_example_action_respects_speaker_marker_on_first_preceding_cue(qtbot, speaker_prefix):
    source = _word("wir gestern den Garten", expression="Garten", start=11.1)
    entries = [
        (10, 11, f"{speaker_prefix}Er sagt, dass"),
        (11.1, 12.1, source.sentence),
        (12.2, 13, "gemeinsam umgestaltet haben."),
    ]
    dialog = WordCurationDialog(
        [source],
        media_context=CurationMediaContext(video_file=None, subtitle_entries=entries),
        timed_source_language="de",
    )
    qtbot.addWidget(dialog)
    dialog.show()
    _focus(dialog)
    assert dialog.complete_example_button.isVisible() == (not speaker_prefix)
    if not speaker_prefix:
        dialog.complete_example_button.click()
        assert dialog.get_selected_words()[0].line_expansion == (1, 1)


def test_recovering_same_cue_preserves_existing_manual_trim(qtbot, test_config, clip_video):
    from anki_miner.services.media_extractor import resolve_audio_window
    from anki_miner.services.word_filter import WordFilterService

    source = _word("Ich hab mir nur", expression="hab", start=10)
    entries = [(10, 11, source.sentence), (11.1, 12, "noch ein Glas Wasser geholt.")]
    dialog = WordCurationDialog(
        [source],
        media_context=CurationMediaContext(video_file=clip_video, subtitle_entries=entries),
        timed_source_language="de",
    )
    qtbot.addWidget(dialog)
    _focus(dialog)
    dialog.clip_editor.set_edge(10.2, out=False)
    dialog.clip_editor.set_edge(10.9, out=True)
    assert dialog.get_selected_words()[0].clip_override == (10.2, 10.9)
    dialog.complete_example_button.click()
    [chosen] = dialog.get_selected_words()
    assert chosen.line_expansion == (0, 1)
    assert chosen.clip_override == dialog.clip_editor.current_window() == (10.2, 10.9)
    expanded = WordFilterService(test_config).expand_word_lines(chosen, entries)
    assert resolve_audio_window(expanded, 0) == pytest.approx((10.2, 0.7))


def test_complete_example_action_preserves_a_staged_sentence_edit(qtbot):
    source = _word("Die Nachbarin betrachtet den Garten", expression="Garten", start=10)
    entries = [(10, 11, source.sentence), (11.1, 12, "und gießt die Blumen.")]
    dialog = WordCurationDialog(
        [source],
        media_context=CurationMediaContext(video_file=None, subtitle_entries=entries),
        timed_source_language="de",
    )
    qtbot.addWidget(dialog)
    dialog.show()
    _focus(dialog)
    assert dialog.complete_example_button.isVisible()
    manual = replace(source, sentence="Mein kurzer Garten", surface_start=12, surface_end=18)
    dialog._apply_sentence_edit(0, manual)
    assert not dialog.complete_example_button.isVisible()

    # Even a direct/queued invocation cannot consume the staged edit.
    dialog._choose_complete_source_option()
    [chosen] = dialog.get_selected_words()
    assert chosen.sentence_edit is not None
    assert chosen.sentence_edit.text == manual.sentence
    assert chosen.line_expansion == (0, 0)
    dialog._reset_sentence_edit(0)
    assert dialog.complete_example_button.isVisible()
