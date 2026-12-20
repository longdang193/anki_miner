"""Post-enrichment review keeps native rows and discoveries in the same selection."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import Qt, QThread

from anki_miner.config import create_default_config
from anki_miner.gui.widgets._mining_tab_base import MiningTabBase
from anki_miner.gui.widgets.dialogs.word_curation_dialog import (
    MEANING_COLUMN,
    METHOD_COLUMN,
    TRANSLATION_COLUMN,
    WordCurationDialog,
)
from anki_miner.gui.workers._queue_worker_base import _MemoizedCuration
from anki_miner.models import TokenizedWord
from anki_miner.models.learning_candidate import LearningCandidate
from tests.unit._curation_harness import drain_until


def _word(term: str) -> TokenizedWord:
    return TokenizedWord(
        surface=term, lemma=term, reading="", sentence=f"Source {term}.",
        start_time=1.0, end_time=2.0, duration=1.0,
    )


def _discovery(term: str) -> LearningCandidate:
    return LearningCandidate(
        kind="phrase", canonical_expression=term, surface=term, category="collocation", definition="Brief meaning",
        source_sentence="A suitable example is present.", extraction_method="ai",
    )


class _MiningTab(MiningTabBase):
    config = create_default_config()


class _Worker(QThread):
    def __init__(self, review, words, **kwargs):
        super().__init__()
        self.review = review
        self.words = words
        self.kwargs = kwargs
        self.result = None

    def run(self):
        self.result = self.review(self.words, **self.kwargs)


def _row(dialog, index):
    row = dialog._visual_row_for_index(index)
    assert row is not None
    return row


@pytest.mark.parametrize("use_memo", [False, True])
def test_shared_review_gate_keeps_all_selected_and_distinguishes_discoveries(qtbot, use_memo):
    tab = _MiningTab()
    qtbot.addWidget(tab)
    tab._init_curation_bridge()
    confirmed = replace(
        _word("repair"), study_sentence="They repair the clock.", study_sentence_source="ai",
        sentence_translation="Translation of Original", clip_override=(1.1, 1.9),
    )
    words = [confirmed, _word("needs example"), _word("no finding"), _word("matched")]
    review = tab.enrichment_curation_callback
    if use_memo:
        review = _MemoizedCuration(tab._curation_bridge).enrichment_curation_callback
    worker = _Worker(
        review, words, candidates=[_discovery("new collocation")], needing_example={1},
        no_discovery={2}, enriched={3: _discovery("matched")},
    )
    worker.start()
    try:
        assert drain_until(lambda: tab._active_curation_dialog is not None)
        dialog = tab._active_curation_dialog
        assert isinstance(dialog, WordCurationDialog)
        assert dialog.windowTitle() == "AI Enrichment"
        assert dialog.table.rowCount() == 5
        assert [dialog.table.item(_row(dialog, idx), METHOD_COLUMN).text() for idx in range(5)] == [
            "Selected word · Repaired study example",
            "Selected word · Needs example",
            "Selected word · No pattern found",
            "Selected word · Pattern found",
            "AI discovery",
        ]
        assert dialog.table.item(_row(dialog, 3), MEANING_COLUMN).text() == "Brief meaning"
        assert dialog.table.item(_row(dialog, 0), 4).text() == "They repair the clock."
        assert dialog.table.item(_row(dialog, 0), TRANSLATION_COLUMN).text() == ""

        dialog.table.setCurrentCell(_row(dialog, 0), 1)
        dialog._on_row_focus_changed()
        dialog._focus_timer.stop()
        dialog._on_focus_timer_fired()
        assert dialog.study_choice_combo.currentData() == "suggested"
        assert dialog.study_choice_combo.currentText() == "Repaired study example"
        dialog.study_choice_combo.setCurrentIndex(dialog.study_choice_combo.findData("original"))
        assert dialog.table.item(_row(dialog, 0), 4).text() == confirmed.sentence
        assert dialog.table.item(_row(dialog, 0), TRANSLATION_COLUMN).text() == "Translation of Original"
        assert dialog.table.item(_row(dialog, 0), METHOD_COLUMN).text() == "Selected word"

        dialog.table.item(_row(dialog, 4), 0).setCheckState(Qt.CheckState.Unchecked)
        dialog.accept()
        assert drain_until(worker.isFinished)
        assert isinstance(worker.result, list)
        assert worker.result[0] == replace(confirmed, study_sentence=None, study_sentence_source="original")
        assert worker.result[1:] == words[1:]
        decisions = tab.last_curation_decisions()
        assert decisions is not None and len(decisions.candidates) == 1
        assert decisions.candidates[0].curation_state == "rejected"
    finally:
        tab._poison_curation_gate()
        assert worker.wait(3000)


def test_native_only_enrichment_has_status_column_and_keeps_repair(qtbot):
    repaired = replace(_word("buy"), study_sentence="I buy some books.", study_sentence_source="ai")
    dialog = WordCurationDialog([repaired])
    qtbot.addWidget(dialog)
    assert dialog.table.columnCount() == 12
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview

    enriched = WordCurationDialog([repaired], enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}))
    qtbot.addWidget(enriched)
    assert enriched.table.item(_row(enriched, 0), METHOD_COLUMN).text() == "Selected word · Repaired study example"
    assert enriched.get_selected_words() == [repaired]


def test_mixed_review_memo_never_reuses_previous_word_or_batch_answer():
    native = Mock(return_value=[_word("picked")], spec=lambda *_: None)
    post = Mock(side_effect=[[_discovery("first")], [_discovery("second")], None], spec=lambda *_: None)
    memo = _MemoizedCuration(native, post)
    assert memo([])[0].mined_form == "picked"
    words = [_word("pick")]
    assert memo.enrichment_curation_callback(words, candidates=[_discovery("first")])[0].canonical_expression == "first"
    assert memo.enrichment_curation_callback(words, candidates=[_discovery("second")])[0].canonical_expression == "second"
    assert memo.enrichment_curation_callback(words, candidates=[_discovery("third")]) is None
    assert memo.is_terminal
    assert memo.enrichment_curation_callback(words, candidates=[_discovery("fourth")]) is None
    assert post.call_count == 3
