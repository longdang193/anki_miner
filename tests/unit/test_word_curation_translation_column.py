"""Tests for the curator's Translation column (secondary-language subtitles, F7)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from PyQt6.QtWidgets import QApplication, QMenu, QToolButton, QWidget

from anki_miner.gui.utils.qt_helpers import COPY_ROLE, SORT_ROLE
from anki_miner.gui.widgets.dialogs.word_curation_dialog import (
    TRANSLATION_COLUMN,
    CurationMediaContext,
    WordCurationDialog,
)
from anki_miner.models import TokenizedWord

PRIMARY = [(1.0, 3.0, "前の行です"), (5.0, 7.0, "食べるのテスト"), (9.0, 11.0, "次の行です")]
SECONDARY = [(0.5, 3.5, "The line before."), (4.8, 7.2, "A test of eating."), (8.5, 11.0, "The line after.")]


def _word(start: float = 5.0, sentence: str = "食べるのテスト") -> TokenizedWord:
    return TokenizedWord(
        surface="食べた",
        lemma="食べる",
        reading="タベル",
        sentence=sentence,
        start_time=start,
        end_time=start + 2.0,
        duration=2.0,
        pos="動詞",
    )


def _dialog(qtbot, tmp_path, *, secondary=SECONDARY, secondary_offset=0.0):
    video = tmp_path / "ep.mkv"
    video.write_bytes(b"\x00")
    ctx = CurationMediaContext(
        video_file=video,
        subtitle_entries=list(PRIMARY),
        secondary_entries=list(secondary),
        secondary_offset=secondary_offset,
    )
    with patch.object(WordCurationDialog, "_create_player_widget", return_value=QWidget()):
        dlg = WordCurationDialog([_word()], media_context=ctx)
    qtbot.addWidget(dlg)
    dlg.player_widget = MagicMock()
    return dlg


def _focus(dlg: WordCurationDialog, row: int) -> None:
    dlg.table.setCurrentCell(row, 0)
    dlg._on_row_focus_changed()
    dlg._focus_timer.stop()
    dlg._on_focus_timer_fired()


def test_column_is_hidden_and_unlisted_without_a_second_track(qtbot, tmp_path):
    dlg = _dialog(qtbot, tmp_path, secondary=[])
    assert dlg.table.columnCount() == 12
    assert dlg.table.isColumnHidden(TRANSLATION_COLUMN)
    assert TRANSLATION_COLUMN not in dlg._column_menu_actions()


def test_column_shows_the_overlapping_secondary_line(qtbot, tmp_path):
    dlg = _dialog(qtbot, tmp_path)
    assert not dlg.table.isColumnHidden(TRANSLATION_COLUMN)
    assert TRANSLATION_COLUMN in dlg._column_menu_actions()
    assert dlg.table.horizontalHeaderItem(TRANSLATION_COLUMN).text() == "Translation"
    assert dlg.table.item(0, TRANSLATION_COLUMN).text() == "A test of eating."


def test_the_secondary_offset_moves_the_match(qtbot, tmp_path):
    # +4.0 s puts "The line before." (0.5-3.5) at 4.5-7.5, over the word's 5.0-7.0.
    dlg = _dialog(qtbot, tmp_path, secondary=[(0.5, 3.5, "The line before.")], secondary_offset=4.0)
    assert dlg.table.item(0, TRANSLATION_COLUMN).text() == "The line before."


def test_a_line_expansion_widens_the_translation(qtbot, tmp_path):
    dlg = _dialog(qtbot, tmp_path)
    _focus(dlg, 0)
    dlg._on_expand_line(-1)
    assert dlg.table.item(0, TRANSLATION_COLUMN).text() == "The line before. A test of eating."
    dlg._on_expand_reset()
    assert dlg.table.item(0, TRANSLATION_COLUMN).text() == "A test of eating."


def test_reset_columns_keeps_the_forced_hide(qtbot, tmp_path):
    dlg = _dialog(qtbot, tmp_path, secondary=[])
    dlg._reset_columns()
    assert dlg.table.isColumnHidden(TRANSLATION_COLUMN)


def test_search_matches_the_translation_column(qtbot, tmp_path):
    dlg = _dialog(qtbot, tmp_path)
    dlg.search_input.setText("eating")
    dlg._apply_search()
    assert not dlg.table.isRowHidden(0)

    dlg.search_input.setText("zzz")
    dlg._apply_search()
    assert dlg.table.isRowHidden(0)


def test_search_ignores_the_translation_column_without_a_second_track(qtbot, tmp_path):
    dlg = _dialog(qtbot, tmp_path, secondary=[])
    dlg.search_input.setText("eating")
    dlg._apply_search()
    assert dlg.table.isRowHidden(0)


def test_the_player_receives_the_second_track(qtbot, tmp_path):
    class _Stub(QWidget):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.set_source = MagicMock()
            self.subtitles_button = QToolButton()

    stub = _Stub()
    video = tmp_path / "ep.mkv"
    video.write_bytes(b"\x00")
    ctx = CurationMediaContext(
        video_file=video, subtitle_entries=list(PRIMARY), secondary_entries=list(SECONDARY), secondary_offset=0.5
    )
    with patch("anki_miner.gui.widgets.subtitle_player_widget.SubtitlePlayerWidget", return_value=stub):
        dlg = WordCurationDialog([_word()], media_context=ctx)
    qtbot.addWidget(dlg)
    stub.set_source.assert_called_once_with(
        video, PRIMARY, 0.0, audio_track_override=None, secondary_entries=SECONDARY, secondary_offset=0.5
    )


def _assert_full_cue_copy(dlg, cue):
    item = dlg.table.item(0, 4)
    assert item.data(COPY_ROLE) == cue  # Ctrl+C reads the full copy payload.
    clipboard = MagicMock()
    with (
        patch.object(QApplication, "clipboard", return_value=clipboard),
        patch.object(QMenu, "exec", lambda menu, _pos: menu.actions()[1]),
    ):
        dlg._on_table_context_menu(dlg.table.visualItemRect(item).center())
    clipboard.setText.assert_called_once_with(cue)


def test_media_review_shows_exact_excerpt_without_changing_original_or_clip(qtbot):
    from dataclasses import replace

    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview

    target = "dickköpfig"
    excerpt = f"In dem Alter können Sie wirklich {target} sein."
    cue = f"Die Jungs haben sich mal wieder gestritten. {excerpt} Ich versuche doch alles."
    left = cue.index(target)
    word = replace(
        _word(sentence=cue),
        lemma=target,
        surface=target,
        surface_start=left,
        surface_end=left + len(target),
    )
    dlg = WordCurationDialog(
        [word],
        timed_source_language="de",
        study_suggestions_allowed=False,
        enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}),
        expect_enrichment_translation=True,
    )
    qtbot.addWidget(dlg)
    _focus(dlg, 0)
    assert dlg.media_excerpt_label.text().endswith(excerpt)
    assert not dlg.media_excerpt_label.isHidden()
    assert dlg.chosen_sentence_label.text() == f"Full source cue: {cue}"
    cell = dlg.table.item(0, 4)
    assert cell.text() == excerpt
    _assert_full_cue_copy(dlg, cue)
    assert cell.toolTip() == f"Exact excerpt: {excerpt}\n\nFull source cue: {cue}"
    assert not dlg.table.isColumnHidden(TRANSLATION_COLUMN)
    assert dlg.table.item(0, TRANSLATION_COLUMN).text() == "Not translated"
    [selected] = dlg.get_selected_words()
    assert (selected.sentence, selected.start_time, selected.end_time) == (cue, 5, 7)


def test_media_discovery_table_excerpt_does_not_replace_original_audio_or_translation(qtbot):
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview
    from anki_miner.models.learning_candidate import LearningCandidate
    from anki_miner.services.enrichment.schemas import tokenize_whitespace

    target = "Klamotten anderer Leute"
    excerpt = f"Ich trag doch nicht die ollen {target} auf."
    cue = f"Mach dir keine Sorgen wegen Kleidung. Was? {excerpt} Beides zusammen ist nicht m\u00f6glich."
    source_translation = "Don't worry about clothes. What? I don't wear other people's old clothes. You can't do both."
    tokens = tokenize_whitespace(cue)
    start = next(index for index, token in enumerate(tokens) if token.text == "Klamotten")
    candidate = LearningCandidate(
        candidate_id="phrase",
        kind="phrase",
        canonical_expression=target,
        category="collocation",
        surface=target,
        source_sentence=cue,
        source_spans=((start, start + 2),),
        cue_start=705.345,
        cue_end=716.785,
        sentence_translation=source_translation,
    )
    dlg = WordCurationDialog(
        [candidate],
        timed_source_language="de",
        study_suggestions_allowed=False,
        enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}),
        expect_enrichment_translation=True,
    )
    qtbot.addWidget(dlg)
    _focus(dlg, 0)
    assert dlg.table.item(0, 4).text() == excerpt
    _assert_full_cue_copy(dlg, cue)
    assert dlg.table.item(0, 4).toolTip() == f"Exact excerpt: {excerpt}\n\nFull source cue: {cue}"
    assert dlg.table.item(0, TRANSLATION_COLUMN).toolTip() == f"Full source cue translation: {source_translation}"
    assert dlg.chosen_sentence_label.text() == f"Full source cue: {cue}"
    dlg.search_input.setText("Mach dir keine Sorgen")
    dlg._apply_search()
    assert not dlg.table.isRowHidden(0)
    [selected] = dlg.get_selected_words()
    assert (selected.source_sentence, selected.cue_start, selected.cue_end) == (cue, 705.345, 716.785)
    assert selected.sentence_translation == source_translation
    assert selected.study_sentence is None


def test_media_discovery_does_not_guess_when_spans_cross_sentence_boundaries(qtbot):
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview
    from anki_miner.models.learning_candidate import LearningCandidate

    cue = "Das ist ein Test. Wir bleiben hier."
    candidate = LearningCandidate(
        candidate_id="phrase",
        kind="phrase",
        canonical_expression="Test bleiben",
        category="collocation",
        surface="Test. Wir bleiben",
        source_sentence=cue,
        source_spans=((3, 5),),
        cue_start=1.0,
        cue_end=5.0,
    )
    dlg = WordCurationDialog(
        [candidate],
        timed_source_language="de",
        study_suggestions_allowed=False,
        enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}),
    )
    qtbot.addWidget(dlg)
    _focus(dlg, 0)
    assert dlg.table.item(0, 4).text() == cue
    assert dlg.table.item(0, 4).toolTip() == f"Full source cue: {cue}"
    assert dlg.media_excerpt_label.isHidden()


@pytest.mark.parametrize("media", [True, False])
def test_candidate_length_tracks_the_correct_text_when_study_sentence_is_edited(qtbot, media):
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview
    from anki_miner.models.curation import CandidateEdit
    from anki_miner.models.learning_candidate import LearningCandidate

    cue = "Das ist der vollst\u00e4ndige Untertitel. Mehr steht hier."
    study = "Ein Untertitel."
    replacement = "Ein anderer Untertitel."
    item = LearningCandidate(
        "phrase",
        "Untertitel",
        "Untertitel",
        "collocation",
        source_sentence=cue,
        study_sentence=study,
        study_sentence_source="manual",
    )
    dlg = WordCurationDialog(
        [item],
        timed_source_language="de" if media else None,
        study_suggestions_allowed=not media,
        enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}),
    )
    qtbot.addWidget(dlg)

    def check(expected):
        cell = dlg.table.item(0, 8)
        assert cell.text() == str(len(expected))
        assert cell.data(SORT_ROLE) == float(len(expected))

    check(cue if media else study)
    dlg._candidate_edits[0] = CandidateEdit(study_sentence=replacement)
    dlg._repaint_candidate_row(0)
    assert dlg.table.item(0, 4).text() == replacement
    check(cue if media else replacement)


def test_native_media_length_uses_original_cue_after_manual_edit(qtbot):
    from dataclasses import replace

    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview

    cue = "Der ganze Untertitel bleibt erhalten. Auch beim Bearbeiten."
    edited = "Nur ein Satz."
    word = _word(sentence=cue)
    dlg = WordCurationDialog(
        [word],
        timed_source_language="de",
        study_suggestions_allowed=False,
        enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}),
    )
    qtbot.addWidget(dlg)
    changed = replace(word, sentence=edited)
    dlg._sentence_edits[0] = changed
    dlg._apply_pick_to_row(0, changed)
    assert dlg.table.item(0, 4).text() == edited
    cell = dlg.table.item(0, 8)
    assert cell.text() == str(len(cue))
    assert cell.data(SORT_ROLE) == float(len(cue))


def test_media_review_flags_repeated_clause_marker_without_changing_cue(qtbot):
    from dataclasses import replace

    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview
    from anki_miner.services.reading.source_quality import repeated_german_clause_marker

    excerpt = "Wir laden ihn ein zu einem selbst gekochten Essen."
    cue = f"Das ist so \u00fcblich, wenn wenn jemand Neues in die Nachbarschaft zieht. {excerpt}"
    start = cue.index("Essen")
    word = replace(_word(sentence=cue), lemma="Essen", surface="Essen", surface_start=start, surface_end=start + 5)
    dlg = WordCurationDialog(
        [word, _word(sentence="Das ist ein Test.")],
        timed_source_language="de",
        enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}),
    )
    qtbot.addWidget(dlg)
    _focus(dlg, 0)
    assert dlg.table.item(0, 4).text() == excerpt
    assert not dlg.source_quality_label.isHidden()
    assert "wenn wenn" in dlg.source_quality_label.text()
    assert dlg.get_selected_words()[0].sentence == cue
    _focus(dlg, 1)
    assert dlg.source_quality_label.isHidden()
    assert repeated_german_clause_marker(cue, "en") is None
    assert repeated_german_clause_marker("wenn, wenn jemand kommt", "de") is None
    assert repeated_german_clause_marker("das das Kind kennt", "de") is None


def test_media_review_labels_cue_timing_and_flags_detached_complement(qtbot):
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import POSITION_COLUMN, EnrichmentReview
    from anki_miner.models.learning_candidate import LearningCandidate
    from anki_miner.services.enrichment.schemas import tokenize_whitespace
    from anki_miner.services.reading.source_quality import has_detached_german_complement

    excerpt = "Allerdings hatte Eddie nicht bedacht."
    cue = f"Die zweite Runde lief. {excerpt} Wen ich schon immer gemocht hab. Dass Susan noch jemanden hatte."
    left = next(i for i, t in enumerate(tokenize_whitespace(cue)) if t.text == "Allerdings")
    candidate = LearningCandidate(
        "phrase",
        "etwas nicht bedacht haben",
        "hatte Eddie nicht bedacht",
        "collocation",
        source_sentence=cue,
        cue_start=2143.11,
        cue_end=2153.595,
        source_spans=((left + 1, left + 4),),
        sentence_translation="The second round was underway.",
    )
    dlg = WordCurationDialog(
        [candidate],
        timed_source_language="de",
        study_suggestions_allowed=False,
        enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}),
    )
    qtbot.addWidget(dlg)
    _focus(dlg, 0)
    assert dlg.table.horizontalHeaderItem(POSITION_COLUMN).text() == "Cue start"
    assert dlg.table.horizontalHeaderItem(TRANSLATION_COLUMN).text() == "Cue translation"
    position = dlg.table.item(0, POSITION_COLUMN)
    assert position.text() == "00:35:43"
    assert position.data(SORT_ROLE) == 2143.11
    assert "00:35:43.110 to 00:35:53.595" in position.toolTip()
    assert "before audio padding" in dlg.media_timing_label.text()
    assert "Verified" not in dlg.media_timing_label.text()
    assert not dlg.source_quality_label.isHidden()
    assert "Needs context" in dlg.source_quality_label.text()
    assert not has_detached_german_complement(cue, excerpt, "en")
    assert not has_detached_german_complement(
        "Das hatte Eddie nicht bedacht. Dass Susan ging.", "Das hatte Eddie nicht bedacht.", "de"
    )


def test_media_only_labels_verified_clip_when_original_assets_still_match(qtbot, tmp_path):
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview
    from anki_miner.models.learning_candidate import CandidateOccurrence, LearningCandidate
    from anki_miner.services.sentence_audio import audio_source_stamp

    media = tmp_path / "source.wav"
    subtitle = tmp_path / "source.srt"
    media.write_bytes(b"synthetic audio")
    subtitle.write_text("Das ist der Satz.", encoding="utf-8")
    sentence = "Das ist der Satz."
    original = "Das ist der Anfang. Das ist der Satz."
    occ = CandidateOccurrence(
        source=str(subtitle),
        source_sentence=sentence,
        cue_start=5,
        cue_end=15,
        video_file=media,
        sentence_audio_window=(8.1, 10.1),
        sentence_audio_sources=(audio_source_stamp(subtitle), audio_source_stamp(media)),
        sentence_audio_original=(original, ((7, 7),)),
    )
    candidate = LearningCandidate(
        "phrase",
        "Satz",
        "Satz",
        "collocation",
        source_sentence=sentence,
        cue_start=5,
        cue_end=15,
        video_file=media,
        occurrences=[occ],
    )
    dlg = WordCurationDialog(
        [candidate],
        timed_source_language="de",
        enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}),
    )
    qtbot.addWidget(dlg)
    _focus(dlg, 0)
    assert "Verified sentence audio: 00:00:08.100 to 00:00:10.100" in dlg.media_timing_label.text()
    assert dlg.chosen_sentence_label.text() == f"Full source cue: {original}"
    media.write_bytes(b"changed")
    _focus(dlg, 0)
    assert "Verified sentence audio" not in dlg.media_timing_label.text()


def test_media_review_discloses_manual_clip_separately_from_cue(qtbot):
    from dataclasses import replace

    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview

    word = replace(_word(sentence="Das ist der Satz."), clip_override=(5.25, 6.5))
    dlg = WordCurationDialog(
        [word],
        timed_source_language="de",
        enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}),
    )
    qtbot.addWidget(dlg)
    _focus(dlg, 0)
    assert "Source cue: 00:00:05.000 to 00:00:07.000" in dlg.media_timing_label.text()
    assert "Manual audio clip: 00:00:05.250 to 00:00:06.500" in dlg.media_timing_label.text()
    assert dlg.get_selected_words()[0].clip_override == (5.25, 6.5)
