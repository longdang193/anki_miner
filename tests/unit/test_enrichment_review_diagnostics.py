"""Presentation of actionable warnings and optional diagnostics in AI Enrichment."""

from dataclasses import replace

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from anki_miner.gui.widgets.dialogs.word_curation_dialog import METHOD_COLUMN, WordCurationDialog
from anki_miner.models import TokenizedWord
from anki_miner.models.learning_candidate import LearningCandidate


def _word(term: str) -> TokenizedWord:
    return TokenizedWord(term, term, "", f"Source {term}.", 1.0, 2.0, 1.0)


def _discovery(term: str) -> LearningCandidate:
    return LearningCandidate(
        kind="phrase",
        canonical_expression=term,
        surface=term,
        category="collocation",
        definition="Brief meaning",
        source_sentence="A suitable example is present.",
        extraction_method="ai",
    )


def _row(dialog, index):
    row = dialog._visual_row_for_index(index)
    assert row is not None
    return row


@pytest.mark.parametrize("matched", [False, True])
def test_review_diagnostics_are_opt_in_and_do_not_warn_on_optional_fields(qtbot, matched):
    from PyQt6.QtCore import QUrl

    from anki_miner.gui.widgets.dialogs.word_curation_dialog import POSITION_COLUMN, EnrichmentReview

    phrase = replace(
        _discovery("etwas umfassen"),
        source_sentence="Der Kurs umfasste eine Schulung.",
        sentence_id="reading:opaque:source",
        episode="Reading",
        review_flags={"missing_cefr", "missing_example_sentence", "missing_grammar_pattern", "missing_learning_reason"},
    )
    words = [_word("umfassen")] if matched else [phrase]
    dialog = WordCurationDialog(
        words,
        enrichment_review=EnrichmentReview(
            frozenset(),
            frozenset(),
            {0: phrase} if matched else {},
        ),
    )
    qtbot.addWidget(dialog)
    row = _row(dialog, 0)
    dialog.table.setCurrentCell(row, 4)
    dialog._on_row_focus_changed()
    dialog._focus_timer.stop()
    dialog._on_focus_timer_fired()

    shown = dialog.definition_view.toPlainText()
    assert phrase.definition in shown and phrase.source_sentence in shown
    assert "missing_cefr" not in shown and phrase.sentence_id not in shown
    assert "Show details" in shown
    if not matched:
        assert dialog.table.item(row, POSITION_COLUMN).text() == "Reading"
        assert dialog.table.item(row, METHOD_COLUMN).text() == "AI discovery"

    details = QUrl("am-review:details")
    dialog.definition_view.anchorClicked.emit(details)
    shown = dialog.definition_view.toPlainText()
    assert "Diagnostics:" in shown
    assert "missing_cefr" in shown and phrase.sentence_id in shown
    dialog.definition_view.anchorClicked.emit(details)
    assert "missing_cefr" not in dialog.definition_view.toPlainText()
    assert phrase.review_flags == {
        "missing_cefr",
        "missing_example_sentence",
        "missing_grammar_pattern",
        "missing_learning_reason",
    }


def test_review_keeps_actionable_study_warning_visible(qtbot):
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview
    from anki_miner.models.learning_candidate import STUDY_NEEDS_REVIEW_FLAG

    phrase = replace(_discovery("etwas umfassen"), review_flags={STUDY_NEEDS_REVIEW_FLAG, "missing_cefr"})
    dialog = WordCurationDialog([phrase], enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}))
    qtbot.addWidget(dialog)
    row = _row(dialog, 0)
    dialog.table.setCurrentCell(row, 4)
    dialog._on_row_focus_changed()
    dialog._focus_timer.stop()
    dialog._on_focus_timer_fired()
    assert "Check the study example against the original." in dialog.definition_view.toPlainText()
    assert "missing_cefr" not in dialog.definition_view.toPlainText()
    assert "Needs review" in dialog.table.item(row, METHOD_COLUMN).text()


@pytest.mark.parametrize(
    ("flag", "notice"),
    [
        ("partial_result", "Enrichment was incomplete"),
        ("invalid_item", "Enrichment was incomplete"),
        ("excess_items", "Enrichment was incomplete"),
        ("provider_error", "Enrichment was interrupted"),
        ("connection_error", "Enrichment was interrupted"),
    ],
)
def test_review_surfaces_incomplete_extraction_without_optional_flag_noise(qtbot, flag, notice):
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview

    phrase = replace(_discovery("etwas umfassen"), review_flags={flag, "missing_cefr"})
    dialog = WordCurationDialog([phrase], enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}))
    qtbot.addWidget(dialog)
    row = _row(dialog, 0)
    dialog.table.setCurrentCell(row, 4)
    dialog._on_row_focus_changed()
    dialog._focus_timer.stop()
    dialog._on_focus_timer_fired()
    assert notice in dialog.definition_view.toPlainText()
    assert "missing_cefr" not in dialog.definition_view.toPlainText()
    assert "Needs review" in dialog.table.item(row, METHOD_COLUMN).text()


def test_review_shows_spelling_and_study_example_warnings_together(qtbot):
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview
    from anki_miner.models.learning_candidate import STUDY_INFERRED_SPELLING_FLAG, STUDY_NEEDS_REVIEW_FLAG

    phrase = replace(
        _discovery("etwas umfassen"),
        study_sentence="Der Kurs umfasste eine Schulung.",
        study_sentence_source="ai",
        review_flags={STUDY_INFERRED_SPELLING_FLAG, STUDY_NEEDS_REVIEW_FLAG},
    )
    dialog = WordCurationDialog([phrase], enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}))
    qtbot.addWidget(dialog)
    dialog.table.setCurrentCell(_row(dialog, 0), 4)
    dialog._on_row_focus_changed()
    dialog._focus_timer.stop()
    dialog._on_focus_timer_fired()

    shown = dialog.definition_view.toPlainText()
    assert "Check the inferred spelling against the original." in shown
    assert "Check the study example against the original." in shown
