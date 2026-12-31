"""Tests for the WordCurationDialog's column control (reorder, hide, reset)."""

from __future__ import annotations

import dataclasses

from PyQt6.QtCore import QByteArray
from PyQt6.QtWidgets import QHeaderView

from anki_miner.gui.utils import session_state
from anki_miner.gui.utils.config_manager import GUIConfigManager
from anki_miner.gui.widgets.dialogs.word_curation_dialog import (
    _DEFAULT_HIDDEN_COLUMNS,
    AUDIO_COLUMN,
    TRANSLATION_COLUMN,
    WordCurationDialog,
)
from anki_miner.models import TokenizedWord

_READING_COL = 3


def _word(lemma: str = "食べる") -> TokenizedWord:
    return TokenizedWord(
        surface=lemma,
        lemma=lemma,
        reading="たべる",
        sentence=f"{lemma}のテスト",
        start_time=0.0,
        end_time=1.0,
        duration=1.0,
    )


def test_sections_are_movable(qtbot):
    dlg = WordCurationDialog([_word()])
    qtbot.addWidget(dlg)

    assert dlg.table.horizontalHeader().sectionsMovable()


def test_header_menu_hides_a_column(qtbot):
    dlg = WordCurationDialog([_word()])
    qtbot.addWidget(dlg)

    actions = dlg._column_menu_actions()
    actions[_READING_COL].setChecked(False)

    assert dlg.table.isColumnHidden(_READING_COL)


def test_the_include_column_is_never_hideable(qtbot):
    """Hiding column 0 would leave no way to include or exclude a word."""
    dlg = WordCurationDialog([_word()])
    qtbot.addWidget(dlg)

    assert 0 not in dlg._column_menu_actions()


def test_reset_restores_the_first_run_arrangement(qtbot):
    """Reset is the way back to the first-run (D5) view: logical order, the
    default hides, and every other column shown."""
    dlg = WordCurationDialog([_word()])
    qtbot.addWidget(dlg)
    header = dlg.table.horizontalHeader()
    dlg.table.setColumnHidden(_READING_COL, True)
    for column in _DEFAULT_HIDDEN_COLUMNS:
        dlg.table.setColumnHidden(column, False)
    header.moveSection(header.visualIndex(1), 4)

    dlg._reset_columns()

    assert not dlg.table.isColumnHidden(_READING_COL)
    assert all(dlg.table.isColumnHidden(column) for column in _DEFAULT_HIDDEN_COLUMNS)
    assert [header.logicalIndex(v) for v in range(dlg.table.columnCount())] == list(range(dlg.table.columnCount()))
    assert not header.stretchLastSection()
    assert header.sectionResizeMode(0) == QHeaderView.ResizeMode.ResizeToContents
    assert all(
        header.sectionResizeMode(col) == QHeaderView.ResizeMode.Interactive for col in range(1, dlg.table.columnCount())
    )


def test_hiding_translation_preserves_manually_resized_sentence_column(qtbot):
    """The fork keeps every data column user-resizable, including after hide/show."""
    dlg = WordCurationDialog([_word()])
    qtbot.addWidget(dlg)
    dlg.resize(1280, 800)
    dlg.show()
    header = dlg.table.horizontalHeader()
    header.resizeSection(4, 385)
    dlg.table.setColumnHidden(TRANSLATION_COLUMN, False)
    assert header.sectionSize(4) == 385
    dlg.table.setColumnHidden(TRANSLATION_COLUMN, True)
    assert header.sectionSize(4) == 385


def test_reset_then_close_saves_the_first_run_arrangement(qtbot, tmp_path, monkeypatch):
    """The save in done() writes what Reset showed, not a leftover "all shown"."""
    monkeypatch.setattr(GUIConfigManager, "CONFIG_FILE", tmp_path / "gui_config.json")
    first = WordCurationDialog([_word()])
    qtbot.addWidget(first)
    for column in _DEFAULT_HIDDEN_COLUMNS:
        first.table.setColumnHidden(column, False)
    first._reset_columns()
    first.reject()

    # Every signal column has data here, so no empty-column gate hides one.
    signals = dataclasses.replace(_word(), frequency_rank=10, line_unknown_count=1)
    second = WordCurationDialog([signals])
    qtbot.addWidget(second)

    assert all(second.table.isColumnHidden(column) for column in _DEFAULT_HIDDEN_COLUMNS)


def test_the_arrangement_is_saved_on_close_and_restored_next_time(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(GUIConfigManager, "CONFIG_FILE", tmp_path / "gui_config.json")

    first = WordCurationDialog([_word()])
    qtbot.addWidget(first)
    first.table.setColumnHidden(_READING_COL, True)
    first.reject()

    second = WordCurationDialog([_word()])
    qtbot.addWidget(second)

    assert second.table.isColumnHidden(_READING_COL)


def test_a_state_from_a_different_column_count_is_ignored(qtbot, tmp_path, monkeypatch):
    """The stale-arrangement guard, seen from the dialog."""
    monkeypatch.setattr(GUIConfigManager, "CONFIG_FILE", tmp_path / "gui_config.json")
    session_state.save_curator_columns(QByteArray(b"garbage"), 99)

    dlg = WordCurationDialog([_word()])
    qtbot.addWidget(dlg)

    gated = (TRANSLATION_COLUMN, AUDIO_COLUMN, *dlg._empty_columns, 2, 7, 8)
    assert not any(dlg.table.isColumnHidden(c) for c in range(dlg.table.columnCount()) if c not in gated)


def test_data_columns_are_interactive_with_bounded_starting_widths(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(GUIConfigManager, "CONFIG_FILE", tmp_path / "gui_config.json")
    long_word = dataclasses.replace(
        _word("これは非常に長いフレーズで自動拡張されるとテーブル全体を押し出してしまう"),
        sentence="とても長い例文がここに続きますが、初期列幅は常識的な範囲に収まるべきです。",
    )
    dlg = WordCurationDialog([long_word])
    qtbot.addWidget(dlg)
    header = dlg.table.horizontalHeader()

    assert header is not None
    assert header.sectionResizeMode(0) == QHeaderView.ResizeMode.ResizeToContents
    for col in range(1, dlg.table.columnCount()):
        assert header.sectionResizeMode(col) == QHeaderView.ResizeMode.Interactive
    # Long expressions must not blow up column 1 or starve column 4 (Sentence).
    assert 0 < header.sectionSize(1) < 420
    assert header.sectionSize(4) >= 160


def test_user_resized_column_widths_persist_across_opens(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(GUIConfigManager, "CONFIG_FILE", tmp_path / "gui_config.json")

    first = WordCurationDialog([_word()])
    qtbot.addWidget(first)
    first_header = first.table.horizontalHeader()
    assert first_header is not None
    first_header.resizeSection(1, 245)
    first_header.resizeSection(4, 330)
    first.reject()

    second = WordCurationDialog([_word()])
    qtbot.addWidget(second)
    second_header = second.table.horizontalHeader()
    assert second_header is not None
    assert second_header.sectionResizeMode(1) == QHeaderView.ResizeMode.Interactive
    assert second_header.sectionResizeMode(4) == QHeaderView.ResizeMode.Interactive
    assert second_header.sectionSize(1) == 245
    assert second_header.sectionSize(4) == 330
