from __future__ import annotations

import json

import pytest
from PyQt6.QtCore import Qt

from anki_miner.gui.widgets.dialogs import word_curation_dialog
from anki_miner.gui.widgets.dialogs.word_curation_dialog import WordCurationDialog
from anki_miner.models import TokenizedWord
from anki_miner.services.reading import word_family_resource


def _word(lemma: str, pos: str = "NOUN", *, sentence: str = "") -> TokenizedWord:
    return TokenizedWord(
        surface=lemma,
        lemma=lemma,
        pos=pos,
        reading="",
        sentence=sentence or lemma,
        start_time=0,
        end_time=1,
        duration=1,
    )


def _row_indices(dialog: WordCurationDialog) -> list[int | None]:
    return [dialog._index_for_row(row) for row in range(dialog.table.rowCount())]


def _write_index(path, relative, base):
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [
                    {
                        "lemma": relative,
                        "pos": "NOUN",
                        "base": base,
                        "base_pos": "VERB",
                        "kind": "relative",
                        "sources": ["german_dictionary"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )


def test_families_are_opt_in_and_keep_focus_picks_checks_and_export_order(qtbot, tmp_path):
    base = _word("arbeiten", "VERB")
    unrelated = _word("Buch")
    relative = _word("Arbeiter", sentence="Ein Arbeiter kam.")
    relative.surface_start, relative.surface_end = 4, 12
    alternative = _word("Arbeiter", sentence="Der Arbeiter arbeitet.")
    relative.sentence_candidates = [relative, alternative]
    path = tmp_path / "de-v1.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [
                    {
                        "lemma": "Arbeiter",
                        "pos": "NOUN",
                        "base": "arbeiten",
                        "base_pos": "VERB",
                        "kind": "relative",
                        "sources": ["german_dictionary"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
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
    family_cell = dialog.table.item(1, dialog._word_family_column)
    assert "Source example: Ein Arbeiter kam." in family_cell.text()
    assert "Source example: Ein Arbeiter kam." in family_cell.toolTip()
    assert "Der Arbeiter arbeitet." not in family_cell.toolTip()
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


def test_curator_explains_hidden_verified_step_without_adding_word(qtbot):
    dialog = WordCurationDialog(
        [_word("Lesbarkeit"), _word("Buch"), _word("lesen", "VERB")],
        word_family_index_path=word_family_resource.bundled_german_word_family_index_path,
    )
    qtbot.addWidget(dialog)
    selected = dialog.get_selected_words()
    dialog.word_family_toggle.click()
    qtbot.waitUntil(lambda: dialog._word_family_column is not None)
    assert _row_indices(dialog) == [2, 0, 1]
    assert "via lesbar" in dialog.table.item(1, dialog._word_family_column).toolTip()
    assert dialog.get_selected_words() == selected


def test_family_order_follows_latest_table_sort_including_while_loading(qtbot, tmp_path, monkeypatch):
    words = [
        _word("tragen", "VERB"),
        _word("Träger"),
        _word("arbeiten", "VERB"),
        _word("Arbeiter"),
        _word("Makrele"),
        _word("Hafen"),
    ]
    path = tmp_path / "de-v1.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [
                    {
                        "lemma": relative,
                        "pos": "NOUN",
                        "base": base,
                        "base_pos": "VERB",
                        "kind": "relative",
                        "sources": ["german_dictionary"],
                    }
                    for relative, base in (("Träger", "tragen"), ("Arbeiter", "arbeiten"))
                ],
            }
        ),
        encoding="utf-8",
    )
    pending = []

    def fake_off_thread(_parent, work, on_done, _on_error):
        pending.append((work, on_done))

    monkeypatch.setattr(word_curation_dialog, "run_off_thread", fake_off_thread)

    def complete_group_request():
        work, done = pending.pop(0)
        done(work())

    dialog = WordCurationDialog(words, word_family_index_path=lambda: path)
    qtbot.addWidget(dialog)
    dialog.table.sortItems(1, Qt.SortOrder.DescendingOrder)
    dialog.word_family_toggle.click()
    dialog.table.sortItems(1, Qt.SortOrder.AscendingOrder)
    asc = _row_indices(dialog)
    complete_group_request()
    assert dialog._word_family_column is None  # The unseen old sort must not flash on screen.
    complete_group_request()
    assert _row_indices(dialog) == [2, 3, 0, 1, 5, 4]
    dialog.word_family_toggle.click()
    assert _row_indices(dialog) == asc

    dialog.table.sortItems(1, Qt.SortOrder.DescendingOrder)
    desc = _row_indices(dialog)
    dialog.word_family_toggle.click()
    complete_group_request()
    assert _row_indices(dialog) == [0, 1, 2, 3, 4, 5]
    assert dialog.get_selected_words() == [words[i] for i in desc]
    assert not pending


def test_invalid_override_only_uses_bundle_after_click_and_retries_override(qtbot, tmp_path, monkeypatch):
    bundle = tmp_path / "bundled.json"
    _write_index(bundle, "Arbeiter", "arbeiten")
    monkeypatch.setattr(word_family_resource, "bundled_german_word_family_index_path", lambda: bundle)
    override = tmp_path / "override.json"
    override.write_text("invalid", encoding="utf-8")
    dialog = WordCurationDialog([_word("Arbeiter"), _word("arbeiten", "VERB")], word_family_index_path=lambda: override)
    qtbot.addWidget(dialog)
    dialog.word_family_toggle.click()
    qtbot.waitUntil(lambda: dialog.word_family_toggle.isEnabled() and not dialog.word_family_toggle.isChecked())
    assert not dialog.word_family_bundled_button.isHidden()
    assert dialog._word_family_column is None

    dialog.word_family_bundled_button.click()
    qtbot.waitUntil(lambda: dialog._word_family_column is not None)
    assert "Using the bundled index" in dialog.word_family_status.text()
    assert dialog.word_family_toggle.isChecked()
    dialog.word_family_toggle.click()

    _write_index(override, "Haustierhalter", "halten")
    dialog.word_family_toggle.click()
    qtbot.waitUntil(lambda: dialog.word_family_toggle.isEnabled() and not dialog.word_family_toggle.isChecked())
    assert "No supported word families" in dialog.word_family_status.text()
    assert dialog.word_family_bundled_button.isHidden()
    assert dialog._word_family_column is None


def test_valid_nonmatching_pack_is_cached_and_a_replaced_pack_is_reloaded(qtbot, tmp_path, monkeypatch):
    override = tmp_path / "override.json"
    _write_index(override, "Haustierhalter", "halten")
    loads = []
    real_loader = word_family_resource.load_word_family_index

    def track_load(path):
        loads.append(path)
        return real_loader(path)

    monkeypatch.setattr(word_family_resource, "load_word_family_index", track_load)
    dialog = WordCurationDialog([_word("Arbeiter"), _word("arbeiten", "VERB")], word_family_index_path=lambda: override)
    qtbot.addWidget(dialog)
    for _ in range(2):
        dialog.word_family_toggle.click()
        qtbot.waitUntil(lambda: dialog.word_family_toggle.isEnabled() and not dialog.word_family_toggle.isChecked())
        assert "No supported word families" in dialog.word_family_status.text()
    assert loads == [override]

    replacement = tmp_path / "replacement.json"
    _write_index(replacement, "Arbeiter", "arbeiten")
    replacement.replace(override)
    dialog.word_family_toggle.click()
    qtbot.waitUntil(lambda: dialog._word_family_column is not None)
    assert loads == [override, override]
