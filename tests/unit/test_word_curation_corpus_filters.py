"""Local vocabulary metadata is shared by Video, Reading, and Audiobook review."""

import json
from pathlib import Path

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import Qt

from anki_miner.gui.utils.config_manager import GUIConfigManager
from anki_miner.gui.widgets.dialogs._corpus_filters import CorpusEvidence
from anki_miner.gui.widgets.dialogs.word_curation_dialog import WordCurationDialog
from anki_miner.models import TokenizedWord
from anki_miner.services.frequency.storage import CATEGORICAL_RANK


@pytest.fixture(autouse=True)
def _isolated_ui_state(tmp_path, monkeypatch):
    monkeypatch.setattr(GUIConfigManager, "CONFIG_FILE", tmp_path / "gui_config.json")


def _word(text, *, rank=None, sources=(), source_file=None):
    return TokenizedWord(
        surface=text,
        lemma=text,
        reading="",
        sentence=f"Beispiel mit {text}.",
        start_time=0.0,
        end_time=1.0,
        duration=1.0,
        video_file=source_file,
        frequency_rank=rank,
        frequency_sources=list(sources),
    )


def _visible(dialog):
    return {dialog.table.item(row, 1).text() for row in dialog._visible_rows()}


def _row(dialog, expression):
    return next(row for row in range(dialog.table.rowCount()) if dialog.table.item(row, 1).text() == expression)


@pytest.mark.parametrize(
    "source_file", [Path("show.mp4"), None, Path("book.m4b")], ids=["video", "reading", "audiobook"]
)
def test_corpus_filters_compose_and_do_not_change_inclusion(qtbot, source_file):
    frequent = _word(
        "Buch",
        rank=100,
        sources=[("Corpus rank", 100, None), ("Course", CATEGORICAL_RANK, "A2")],
        source_file=source_file,
    )
    rare = _word(
        "Buchruecken",
        rank=650,
        sources=[("Corpus rank", 650, None), ("Course", CATEGORICAL_RANK, "B2")],
        source_file=source_file,
    )
    unknown = _word("Bucheinband", source_file=source_file)
    dialog = WordCurationDialog([frequent, rare, unknown])
    qtbot.addWidget(dialog)
    bar = dialog.corpus_filters
    assert bar is not None
    assert _visible(dialog) == {"Buch", "Buchruecken", "Bucheinband"}

    level_col = dialog._corpus_level_column
    assert level_col is not None
    first = _row(dialog, "Buch")
    assert dialog.table.item(first, 5).text() == "100"
    assert dialog.table.item(first, 5).toolTip() == "Corpus rank"
    assert dialog.table.item(first, level_col).text() == "A2"
    assert dialog.table.item(first, level_col).toolTip() == "A2: Course"
    missing = _row(dialog, "Bucheinband")
    assert dialog.table.item(missing, level_col).text() == "Unknown"
    assert dialog.table.item(missing, 5).text() == "Unknown"

    dialog.table.item(_row(dialog, "Buchruecken"), 0).setCheckState(Qt.CheckState.Unchecked)
    bar.level_min.setCurrentText("B1")
    assert _visible(dialog) == {"Buchruecken"}
    bar.rank_max.setValue(300)
    assert not _visible(dialog)
    bar.level_min.setCurrentIndex(0)
    assert _visible(dialog) == {"Buch"}
    dialog.search_input.setText("non-matching")
    dialog._apply_search()
    assert not _visible(dialog)
    dialog.search_input.clear()
    bar.rank_max.setValue(0)
    assert _visible(dialog) == {"Buch", "Buchruecken", "Bucheinband"}
    assert {word.mined_form for word in dialog.get_selected_words()} == {"Buch", "Bucheinband"}


def test_disable_controls_independently_when_data_is_missing(qtbot):
    word = _word("Buch", sources=[("Course", CATEGORICAL_RANK, "B1")])
    dialog = WordCurationDialog([word])
    qtbot.addWidget(dialog)
    bar = dialog.corpus_filters
    assert bar is not None and bar.level_min.isEnabled()
    assert not bar.rank_min.isEnabled()

    freqs = _word("lesen", rank=123, sources=[("Source", 123, "B2")])
    dialog = WordCurationDialog([freqs])
    qtbot.addWidget(dialog)
    bar = dialog.corpus_filters
    assert bar is not None and bar.rank_min.isEnabled()
    assert not bar.level_min.isEnabled()
    assert _visible(dialog) == {"lesen"}


def test_duplicate_label_provenance_and_non_cefr_labels():
    word = _word(
        "Buch",
        rank=25,
        sources=[
            ("First", CATEGORICAL_RANK, " a2 "),
            ("First", CATEGORICAL_RANK, "a2"),
            ("Second", CATEGORICAL_RANK, "B1"),
            ("JLPT", CATEGORICAL_RANK, "N1"),
            ("Ranked", 25, "C2"),
            ("Also ranked", 25, None),
        ],
    )
    evidence = CorpusEvidence.from_word(word)
    assert evidence.level_label == "A2 / B1"
    assert evidence.levels == (("A2", "First"), ("B1", "Second"))
    assert evidence.rank_sources == ("Ranked", "Also ranked")


def test_filter_changes_implicit_offers_without_dropping_an_explicit_selection(qtbot):
    rare = _word("Buchruecken", rank=650)
    frequent = _word("Buch", rank=100)
    unknown = _word("Bucheinband")
    dialog = WordCurationDialog([frequent, rare, unknown])
    qtbot.addWidget(dialog)
    rare_checkbox = dialog.table.item(_row(dialog, "Buchruecken"), 0)
    rare_checkbox.setCheckState(Qt.CheckState.Unchecked)
    rare_checkbox.setCheckState(Qt.CheckState.Checked)
    assert dialog.corpus_filters is not None
    dialog.corpus_filters.rank_max.setValue(300)
    assert _visible(dialog) == {"Buch"}
    assert {word.mined_form for word in dialog.get_selected_words()} == {"Buch", "Buchruecken"}
    draft = dialog.native_session_draft()
    assert sum(draft["checked"].values()) == 2
    dialog.corpus_filters.rank_max.setValue(0)
    assert {word.mined_form for word in dialog.get_selected_words()} == {"Buch", "Buchruecken", "Bucheinband"}


def test_frequency_rank_can_be_typed_directly_from_any_and_cleared(qtbot):
    from PyQt6.QtWidgets import QLineEdit

    words = [_word("Buch", rank=100), _word("Buchruecken", rank=650), _word("Bucheinband")]
    dialog = WordCurationDialog(words)
    qtbot.addWidget(dialog)
    dialog.show()
    bar = dialog.corpus_filters
    assert bar is not None
    maximum = bar.rank_max if isinstance(bar.rank_max, QLineEdit) else bar.rank_max.findChild(QLineEdit)
    assert maximum is not None
    qtbot.waitUntil(dialog.isActiveWindow)

    qtbot.mouseClick(maximum, Qt.MouseButton.LeftButton, pos=maximum.rect().center())
    assert bar.rank_max.hasFocus() or maximum.hasFocus()
    qtbot.keyClicks(maximum, "300")
    assert maximum.text() == "300"
    assert bar.bounds().max_rank == 0
    qtbot.keyClick(maximum, Qt.Key.Key_Return)
    assert bar.bounds().max_rank == 300
    assert _visible(dialog) == {"Buch"}

    qtbot.mouseClick(maximum, Qt.MouseButton.LeftButton, pos=maximum.rect().center())
    qtbot.keyClick(maximum, Qt.Key.Key_A, modifier=Qt.KeyboardModifier.ControlModifier)
    qtbot.keyClick(maximum, Qt.Key.Key_Backspace)
    dialog.search_input.setFocus()
    assert bar.bounds().max_rank == 0
    assert _visible(dialog) == {"Buch", "Buchruecken", "Bucheinband"}
    assert dialog.isVisible()


def test_frequency_rank_range_commits_on_tab_without_prematurely_adjusting_other_bound(qtbot):
    dialog = WordCurationDialog([_word("Buch", rank=100), _word("Buchruecken", rank=650), _word("Bucheinband")])
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(dialog.isActiveWindow)
    bar = dialog.corpus_filters
    assert bar is not None
    bar.rank_min.setValue(500)
    bar.rank_max.setFocus()
    qtbot.keyClicks(bar.rank_max, "700")
    assert bar.bounds().min_rank == 500
    assert bar.bounds().max_rank == 0
    qtbot.keyClick(bar.rank_max, Qt.Key.Key_Tab)
    assert (bar.bounds().min_rank, bar.bounds().max_rank) == (500, 700)
    assert _visible(dialog) == {"Buchruecken"}
    assert dialog.isVisible()


def test_pause_restores_corpus_filters_and_preserves_original_checkbox_intent(qtbot):
    # The first word is an explicit choice, the second is only hidden by the
    # filter, the third is in the rank range, the fourth was deliberately
    # unchecked. The first two share the same outside rank to test intent.
    words = [
        _word("Buch", rank=100),
        _word("Einband", rank=100),
        _word("Buchruecken", rank=1400),
        _word("Rand", rank=1600),
    ]
    first = WordCurationDialog(words)
    qtbot.addWidget(first)
    included = first.table.item(_row(first, "Buch"), 0)
    included.setCheckState(Qt.CheckState.Unchecked)
    included.setCheckState(Qt.CheckState.Checked)
    first.table.item(_row(first, "Rand"), 0).setCheckState(Qt.CheckState.Unchecked)
    bar = first.corpus_filters
    assert bar is not None
    bar.rank_min.setValue(1000)
    assert _visible(first) == {"Buchruecken", "Rand"}
    before = {word.mined_form for word in first.get_selected_words()}
    assert before == {"Buch", "Buchruecken"}
    payload = json.loads(json.dumps(first.native_session_draft()))
    assert sum(payload["checked"].values()) == 2  # legacy-compatible effective selection

    reopened = WordCurationDialog(words)
    qtbot.addWidget(reopened)
    reopened.restore_native_session_draft(payload)
    bar = reopened.corpus_filters
    assert bar is not None and bar.rank_min.text() == "1000"
    assert _visible(reopened) == {"Buchruecken", "Rand"}
    assert {word.mined_form for word in reopened.get_selected_words()} == before
    assert reopened.table.item(_row(reopened, "Einband"), 0).checkState() == Qt.CheckState.Checked

    bar.rank_min.setValue(0)
    assert _visible(reopened) == {word.mined_form for word in words}
    assert {word.mined_form for word in reopened.get_selected_words()} == {"Buch", "Einband", "Buchruecken"}
    bar.rank_min.setValue(1000)
    assert {word.mined_form for word in reopened.get_selected_words()} == before


@pytest.mark.parametrize("bounds", [[0, 0, 1000, 500], [False, 0, 1000, 0], [0, 0, 1, 2**31], None])
def test_bad_corpus_draft_falls_back_to_saved_effective_selection(qtbot, bounds):
    words = [_word("Buch", rank=100), _word("Einband", rank=1200)]
    dialog = WordCurationDialog(words)
    qtbot.addWidget(dialog)
    dialog.restore_native_session_draft(
        {
            "checked": {"0": False, "1": True},
            "corpus": {"bounds": bounds, "explicit_includes": [0], "implicit_checks": [0]},
        }
    )
    bar = dialog.corpus_filters
    assert bar is not None and not bar.bounds().active
    assert _visible(dialog) == {"Buch", "Einband"}
    assert [word.mined_form for word in dialog.get_selected_words()] == ["Einband"]
