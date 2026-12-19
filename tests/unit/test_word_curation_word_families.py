from __future__ import annotations

import json

import pytest
from PyQt6.QtCore import Qt

from anki_miner.gui.widgets.dialogs.word_curation_dialog import WordCurationDialog
from anki_miner.models import TokenizedWord


def _word(lemma: str, pos: str = "NOUN", *, sentence: str = "") -> TokenizedWord:
    return TokenizedWord(
        surface=lemma, lemma=lemma, pos=pos, reading="", sentence=sentence or lemma,
        start_time=0, end_time=1, duration=1,
    )


def _row_indices(dialog: WordCurationDialog) -> list[int | None]:
    return [dialog._index_for_row(row) for row in range(dialog.table.rowCount())]


def test_families_are_opt_in_and_keep_focus_picks_checks_and_export_order(qtbot, tmp_path):
    base = _word("arbeiten", "VERB")
    unrelated = _word("Buch")
    relative = _word("Arbeiter", sentence="Ein Arbeiter kam.")
    alternative = _word("Arbeiter", sentence="Der Arbeiter arbeitet.")
    relative.sentence_candidates = [relative, alternative]
    path = tmp_path / "de-v1.json"
    path.write_text(json.dumps({"version": 1, "entries": [
        {"lemma": "Arbeiter", "pos": "NOUN", "base": "arbeiten", "base_pos": "VERB",
         "kind": "relative", "sources": ["german_dictionary"]},
    ]}), encoding="utf-8")
    path_requests = []

    def index_path():
        path_requests.append(path)
        return path

    dialog = WordCurationDialog([relative, unrelated, base], word_family_index_path=index_path)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.table.sortItems(1, Qt.SortOrder.AscendingOrder)
    assert not dialog.word_family_toggle.isChecked()
    assert not path_requests
    before = _row_indices(dialog)
    dialog.table.item(dialog._visual_row_for_index(1), 0).setCheckState(Qt.CheckState.Unchecked)
    dialog.table.setCurrentCell(dialog._visual_row_for_index(0), 1)
    dialog._on_focus_timer_fired()
    dialog.sentence_list.setCurrentRow(1)
    exported_before = dialog.get_selected_words()
    assert alternative in exported_before
    dialog.search_input.setText("arbeit")
    dialog._apply_search()
    assert dialog.table.isRowHidden(dialog._visual_row_for_index(1))

    dialog.word_family_toggle.click()
    qtbot.waitUntil(lambda: dialog._word_family_column is not None)
    assert path_requests == [path]
    assert _row_indices(dialog) == [2, 0, 1]
    assert dialog._focused_word()[1] == 0
    assert dialog.table.item(0, dialog._word_family_column).text().endswith("Base")
    assert "german_dictionary" in dialog.table.item(1, dialog._word_family_column).toolTip()
    assert dialog.table.item(2, dialog._word_family_column).text() == "Ungrouped"
    assert dialog.table.isRowHidden(2)
    assert dialog.get_selected_words() == exported_before

    dialog.word_family_toggle.click()
    assert _row_indices(dialog) == before
    assert dialog._focused_word()[1] == 0
    assert dialog.get_selected_words() == exported_before
    assert dialog.table.horizontalHeader().sectionsClickable()
    assert dialog.table.isRowHidden(dialog._visual_row_for_index(1))


@pytest.mark.parametrize(
    ("index_content", "notice"),
    [(None, "No local German word-family index found"), ("not JSON", "could not be read")],
)
def test_unavailable_family_data_keeps_normal_review(qtbot, tmp_path, index_content, notice):
    path = tmp_path / "de-v1.json"
    if index_content is not None:
        path.write_text(index_content, encoding="utf-8")
    dialog = WordCurationDialog([_word("Buch")], word_family_index_path=lambda: path)
    qtbot.addWidget(dialog)
    before = dialog.table.columnCount()
    dialog.word_family_toggle.click()
    qtbot.waitUntil(lambda: dialog.word_family_toggle.isEnabled() and not dialog.word_family_toggle.isChecked())
    assert notice in dialog.word_family_status.text()
    assert dialog.table.columnCount() == before
    assert len(dialog.get_selected_words()) == 1
