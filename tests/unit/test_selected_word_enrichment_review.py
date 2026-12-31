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
from tests.unit._curation_harness import choose_study, current_study, drain_until


def _word(term: str) -> TokenizedWord:
    return TokenizedWord(
        surface=term,
        lemma=term,
        reading="",
        sentence=f"Source {term}.",
        start_time=1.0,
        end_time=2.0,
        duration=1.0,
    )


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


class _MiningTab(MiningTabBase):
    READING_STUDY_SUGGESTIONS = True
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
        _word("repair"),
        study_sentence="They repair the clock.",
        study_sentence_source="ai",
        sentence_translation="Translation of Original",
        clip_override=(1.1, 1.9),
    )
    words = [confirmed, _word("needs example"), _word("no finding"), _word("matched")]
    review = tab.enrichment_curation_callback
    if use_memo:
        review = _MemoizedCuration(tab._curation_bridge).enrichment_curation_callback
    worker = _Worker(
        review,
        words,
        candidates=[_discovery("new collocation")],
        needing_example={1},
        no_discovery={2},
        enriched={3: _discovery("matched")},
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
        assert current_study(dialog) == "suggested"
        assert dialog.study_choice_list.currentItem().text().startswith("AI study example:")
        preference = dialog.prefer_study_examples_checkbox
        assert preference.isVisible() and preference.isChecked()
        preference.click()
        assert current_study(dialog) == "original"
        assert confirmed.sentence in dialog.chosen_sentence_label.text()
        assert dialog.table.item(_row(dialog, 0), TRANSLATION_COLUMN).text() == "Translation of Original"
        assert dialog.get_selected_words()[0].study_sentence_source == "original"
        preference.click()
        assert current_study(dialog) == "suggested"
        assert confirmed.study_sentence in dialog.chosen_sentence_label.text()
        assert dialog.table.item(_row(dialog, 0), TRANSLATION_COLUMN).text() == ""
        assert dialog.get_selected_words()[0] == confirmed

        # An explicit suggestion overrides the global Original default.
        preference.click()
        choose_study(dialog, "suggested")
        assert dialog.get_selected_words()[0] == confirmed
        preference.click()
        preference.click()
        assert current_study(dialog) == "suggested"

        choose_study(dialog, "original")
        preference.click()
        assert current_study(dialog) == "original"
        assert dialog.table.item(_row(dialog, 0), 4).text() == confirmed.sentence
        assert dialog.table.item(_row(dialog, 0), TRANSLATION_COLUMN).text() == "Translation of Original"
        assert dialog.table.item(_row(dialog, 0), METHOD_COLUMN).text() == "Selected word"

        dialog.table.setCurrentCell(_row(dialog, 1), 1)
        dialog._on_row_focus_changed()
        dialog._focus_timer.stop()
        dialog._on_focus_timer_fired()
        assert preference.isVisible()
        assert dialog.study_choice_list.isHidden()
        assert words[1].sentence in dialog.chosen_sentence_label.text()
        preference.click()
        assert words[1].sentence in dialog.chosen_sentence_label.text()
        assert dialog.get_selected_words()[1] == words[1]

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
    assert (
        memo.enrichment_curation_callback(words, candidates=[_discovery("second")])[0].canonical_expression == "second"
    )
    assert memo.enrichment_curation_callback(words, candidates=[_discovery("third")]) is None
    assert memo.is_terminal
    assert memo.enrichment_curation_callback(words, candidates=[_discovery("fourth")]) is None
    assert post.call_count == 3


@pytest.mark.parametrize("lineage", ["exact", "other occurrence", "other window", "broader citation"])
def test_mixed_review_links_finding_to_selected_token_in_wider_cue(qtbot, tmp_path, monkeypatch, lineage):
    import json
    from types import SimpleNamespace

    from anki_miner.languages.registry import get_profile
    from anki_miner.orchestration.episode_processor import EpisodeProcessor
    from anki_miner.services.enrichment import pipeline, service
    from anki_miner.services.enrichment.selected_words import build_selected_word_plan
    from tests.unit.test_enrichment_pipeline import CredentialBackend, configured

    cues = [(1.0, 2.0, "Wir hatten"), (2.1, 4.0, "keine Ahnung und haben bis heute keine Ahnung.")]
    token = "keine Ahnung"
    left = cues[1][2].index(token)
    native = TokenizedWord(
        token,
        token,
        "",
        cues[1][2],
        2.1,
        4.0,
        1.9,
        mined_form_override=token,
        surface_start=left,
        surface_end=left + len(token),
        clip_override=(2.2, 3.9),
    )
    bindings = pipeline.selected_media_cue_bindings(cues, source_language="de", audio_padding=0.0)
    plan = build_selected_word_plan([native], cues, "de", bindings=bindings)
    [example] = plan.pattern_examples
    assert (
        example.source[:2] == (1.0, 4.0) and example.text == "Wir hatten keine Ahnung und haben bis heute keine Ahnung."
    )

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            [record] = json.loads(messages[-1]["content"])["sentences"]
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "sentences": [
                            {
                                "sentence_id": record["sentence_id"],
                                "items": [
                                    {
                                        "expression": expr,
                                        "category": "collocation",
                                        "evidence_ranges": [{"start": first, "end": 3}],
                                        "meaning": "Learning detail.",
                                    }
                                    for expr, first in [(token, 2), ("hatten keine Ahnung", 1)]
                                ],
                            }
                        ]
                    }
                )
            )

    monkeypatch.setattr(service, "AIClient", Client)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path),
        source_key="source",
        episode="Media",
        source_language="de",
        entries=cues,
        selected_word_plan=plan,
        credential_backend=CredentialBackend(),
    )
    assert {candidate.canonical_expression for candidate in result.candidates} == {token, "hatten keine Ahnung"}
    exact = next(candidate for candidate in result.candidates if candidate.canonical_expression == token)
    [occurrence] = exact.occurrences
    assert (occurrence.cue_start, occurrence.cue_end) == (1.0, 4.0)
    if lineage != "exact":
        # Separate the review guard from provider validation: even a finding
        # carrying the expected sentence ID must cite the selected occurrence.
        overrides = {
            "other occurrence": {"source_spans": ((8, 9),)},
            "other window": {"cue_start": 0.9},
            "broader citation": {"source_spans": ((1, 3),)},
        }
        exact.occurrences = [replace(occurrence, **overrides[lineage])]

    confirmed = plan.apply([native], {})
    tab = _MiningTab()
    qtbot.addWidget(tab)
    tab._init_curation_bridge()
    processor = object.__new__(EpisodeProcessor)
    processor.profile = get_profile("de")
    ctx = SimpleNamespace(learning_candidates=result.candidates, reading_units_by_occurrence={})
    worker = _Worker(
        lambda words: processor._review_enrichment_selection(ctx, words, result, tab._curation_bridge),
        confirmed,
    )
    worker.start()
    try:
        assert drain_until(lambda: tab._active_curation_dialog is not None)
        dialog = tab._active_curation_dialog
        assert dialog.table.rowCount() == (2 if lineage == "exact" else 3)
        method = dialog.table.item(_row(dialog, 0), METHOD_COLUMN).text()
        assert ("Pattern found" in method) is (lineage == "exact")
        assert "hatten keine Ahnung" in [dialog.table.item(row, 1).text() for row in range(dialog.table.rowCount())]
        dialog.accept()
        assert drain_until(worker.isFinished)
        assert worker.result == confirmed
        assert worker.result[0].sentence == cues[1][2]
        assert worker.result[0].clip_override == native.clip_override
        assert worker.result[0].start_time == native.start_time
    finally:
        if (opened := tab._active_curation_dialog) is not None:
            opened.accept()
        tab._poison_curation_gate()
        assert worker.wait(3000)


def test_study_choices_round_trip_in_review_draft(qtbot):
    import json

    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview

    words = [
        replace(
            _word(term),
            study_sentence=f"Use {term}.",
            study_sentence_source="ai",
            sentence_translation=f"Original translation: {term}",
        )
        for term in ("default", "explicit", "original")
    ]
    review = EnrichmentReview(frozenset(), frozenset(), {})

    def curator():
        dialog = WordCurationDialog(words, enrichment_review=review)
        qtbot.addWidget(dialog)
        return dialog

    def focus(dialog, index):
        dialog.table.setCurrentCell(_row(dialog, index), 1)
        dialog._on_row_focus_changed()
        dialog._focus_timer.stop()
        dialog._on_focus_timer_fired()

    def choose(dialog, index, choice):
        focus(dialog, index)
        choose_study(dialog, choice)

    initial = curator()
    choose(initial, 2, "original")
    initial.prefer_study_examples_checkbox.setChecked(False)
    choose(initial, 1, "suggested")
    draft = json.loads(json.dumps(initial.native_session_draft()))
    initial.close()

    reopened = curator()
    reopened.restore_native_session_draft(draft)
    assert not reopened.prefer_study_examples_checkbox.isChecked()
    for index, choice in enumerate(("original", "suggested", "original")):
        row = _row(reopened, index)
        focus(reopened, index)
        word = words[index]
        suggested = choice == "suggested"
        sentence = word.study_sentence if suggested else word.sentence
        assert current_study(reopened) == choice
        assert reopened.chosen_sentence_label.text() == sentence
        assert reopened.table.item(row, 4).text() == sentence
        assert reopened.table.item(row, TRANSLATION_COLUMN).text() == ("" if suggested else word.sentence_translation)
    assert [w.study_sentence for w in reopened.get_selected_words()] == [None, words[1].study_sentence, None]

    reopened.prefer_study_examples_checkbox.setChecked(True)
    assert [w.study_sentence for w in reopened.get_selected_words()] == [
        words[0].study_sentence,
        words[1].study_sentence,
        None,
    ]

    older = curator()
    older.restore_native_session_draft({"excluded": [1]})
    assert older.prefer_study_examples_checkbox.isChecked()
    assert older.get_selected_words() == [words[0], words[2]]


@pytest.mark.parametrize("with_draft", [False, True])
def test_review_does_not_offer_locked_source_occurrences(qtbot, with_draft):
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview

    word = _word("ausgestattete")
    first = replace(word, sentence="Voll ausgestattete Küche")
    second = replace(word, sentence="Voll ausgestattete Wohnungen", start_time=4.0, end_time=5.0)
    word = replace(first, sentence_candidates=[first, second], occurrence_count=2)
    if with_draft:
        word = replace(
            word,
            study_sentence="Die Wohnung hat eine voll ausgestattete Küche.",
            study_sentence_source="ai",
            study_sentence_needs_review=True,
        )
    dialog = WordCurationDialog([word], enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}))
    qtbot.addWidget(dialog)
    row = _row(dialog, 0)
    cell = dialog.table.item(row, 4)
    assert not cell.text().endswith("(2)")
    assert "Choose a different source in Word Curation before running AI Enrichment." in cell.toolTip()
    assert dialog.table.item(row, 6).text() == "2"
    assert not dialog._has_candidates

    dialog.table.setCurrentCell(row, 1)
    dialog._on_row_focus_changed()
    dialog._focus_timer.stop()
    dialog._on_focus_timer_fired()
    assert dialog.study_choice_list.isHidden() is not with_draft
    if with_draft:
        assert dialog.study_choice_list.count() == 2

    before_enrichment = WordCurationDialog([word])
    qtbot.addWidget(before_enrichment)
    normal_cell = before_enrichment.table.item(_row(before_enrichment, 0), 4)
    assert normal_cell.text().endswith("(2)")
    assert "2 example sentences to pick from" in normal_cell.toolTip()
    assert before_enrichment._has_candidates


@pytest.mark.parametrize("with_draft", [True, False])
def test_double_click_selected_native_sentence_prefills_and_preserves_source(qtbot, with_draft):
    import json

    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview
    from anki_miner.models.learning_candidate import from_tokenized_word

    base = replace(
        _word("Kleinwagen"),
        sentence="Preiswerte Kleinwagen, geräumige Kleinbusse",
        sentence_translation="Inexpensive compact cars, spacious minibuses",
        clip_override=(1.1, 1.8),
    )
    proposal = "Wir vermiten preiswerte Kleinwagen." if with_draft else None
    word = replace(
        base,
        study_sentence=proposal,
        study_sentence_source="ai" if with_draft else None,
        study_sentence_needs_review=with_draft,
    )
    review = EnrichmentReview(frozenset() if with_draft else frozenset({0}), frozenset(), {})
    dialog = WordCurationDialog([word], enrichment_review=review)
    qtbot.addWidget(dialog)
    dialog.show()
    row = _row(dialog, 0)
    dialog.table.setCurrentCell(row, 4)
    dialog._on_row_focus_changed()
    dialog._focus_timer.stop()
    dialog._on_focus_timer_fired()

    assert dialog.study_example_button.isEnabled()
    if with_draft:
        assert dialog.study_choice_list.currentItem().text().startswith("AI draft (needs review):")
    qtbot.mouseDClick(dialog.chosen_sentence_label, Qt.MouseButton.LeftButton)
    editor = dialog._native_study_editor
    assert editor is not None
    assert editor.study_sentence_edit.toPlainText() == (proposal or base.sentence)
    revised = "Wir vermieten preiswerte Kleinwagen."
    editor.study_sentence_edit.setPlainText(revised)
    editor.accept()

    [edited] = dialog.get_selected_words()
    assert edited.sentence == base.sentence and edited.clip_override == base.clip_override
    assert edited.study_sentence == revised and edited.study_sentence_source == "manual"
    assert not edited.study_sentence_needs_review
    assert from_tokenized_word(edited).study_sentence_source == "manual"
    assert dialog.table.item(row, TRANSLATION_COLUMN).text() == ""
    assert dialog.chosen_sentence_label.text() == revised
    assert current_study(dialog) == "manual"

    reopened = WordCurationDialog([word], enrichment_review=review)
    qtbot.addWidget(reopened)
    reopened.restore_native_session_draft(json.loads(json.dumps(dialog.native_session_draft())))
    assert reopened.get_selected_words() == [edited]
    choose_study(dialog, "original")
    assert dialog.chosen_sentence_label.text() == base.sentence
    assert dialog.table.item(row, TRANSLATION_COLUMN).text() == base.sentence_translation
    choose_study(dialog, "manual")
    assert dialog.get_selected_words() == [edited]


def test_enrichment_search_clears_hidden_row_actions_and_preview(qtbot):
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview

    row = replace(
        _discovery("etwas umfassen"), study_sentence="Das Paket umfasst eine Schulung.", study_sentence_source="ai"
    )
    dialog = WordCurationDialog([row], enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}))
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.table.setCurrentCell(0, 4)
    dialog._on_row_focus_changed()
    dialog._focus_timer.stop()
    dialog._on_focus_timer_fired()
    assert dialog.study_example_button.isEnabled()
    assert dialog.study_choice_list.isVisible() and dialog.study_choice_list.count() == 2

    dialog.search_input.setText("no match here")
    dialog._apply_search()
    assert dialog.table.isRowHidden(0)
    assert dialog._focused_word() == (None, None)
    assert not dialog.study_example_button.isEnabled()
    assert dialog.study_choice_list.isHidden() and dialog.study_choice_list.count() == 0
    assert not dialog.chosen_sentence_label.text()
    assert not dialog.definition_view.toPlainText()
    dialog.study_example_button.click()
    assert dialog._candidate_editor is None
    assert len(dialog.get_selected_words()) == 1

    dialog.search_input.clear()
    dialog._apply_search()
    if dialog._focus_timer.isActive():
        dialog._focus_timer.stop()
        dialog._on_focus_timer_fired()
    assert dialog._focused_word()[1] == 0
    assert dialog.study_example_button.isEnabled()
    assert dialog.chosen_sentence_label.text() == row.study_sentence
    assert dialog.study_choice_list.isVisible() and dialog.study_choice_list.count() == 2


def test_enrichment_search_moves_focus_to_a_matching_row_without_changing_inclusion(qtbot):
    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview

    first = _discovery("etwas umfassen")
    second = _discovery("klarer Treffer")
    dialog = WordCurationDialog([first, second], enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}))
    qtbot.addWidget(dialog)
    dialog.table.setCurrentCell(_row(dialog, 0), 4)
    dialog.table.item(_row(dialog, 1), 0).setCheckState(Qt.CheckState.Unchecked)
    dialog._on_row_focus_changed()
    dialog._focus_timer.stop()
    dialog._on_focus_timer_fired()

    dialog.search_input.setText("klarer Treffer")
    dialog._apply_search()
    assert dialog._focused_word()[1] == 1
    assert dialog.table.item(_row(dialog, 0), 0).checkState() == Qt.CheckState.Checked
    assert dialog.table.item(_row(dialog, 1), 0).checkState() == Qt.CheckState.Unchecked
    dialog._focus_timer.stop()
    dialog._on_focus_timer_fired()
    assert "klarer Treffer" in dialog.definition_view.toPlainText()


@pytest.mark.parametrize(
    ("reading", "enabled", "allows_suggestions"),
    [
        (False, True, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_review_controls_follow_reading_policy_even_with_saved_suggestions(qtbot, reading, enabled, allows_suggestions):
    tab = _MiningTab()
    tab.READING_STUDY_SUGGESTIONS = reading
    tab.config = replace(tab.config, ai_reading_sentence_repair_enabled=enabled)
    qtbot.addWidget(tab)
    tab._init_curation_bridge()
    original = replace(
        _word("repair"),
        study_sentence="They repair the clock.",
        study_sentence_source="ai",
        sentence_translation="Translation of Original",
        clip_override=(1.1, 1.9),
    )
    candidate = replace(
        _discovery("test discovery"),
        study_sentence="Automatically proposed example.",
        study_sentence_source="ai",
    )
    worker = _Worker(tab.enrichment_curation_callback, [original], candidates=[candidate], needing_example={0})
    worker.start()
    try:
        assert drain_until(lambda: tab._active_curation_dialog is not None)
        dialog = tab._active_curation_dialog
        assert isinstance(dialog, WordCurationDialog)
        dialog.restore_enrichment_session_draft(
            {
                "prefer_study": True,
                "native_study": {"0": "suggested"},
                "candidate_study": {"1": "suggested"},
            }
        )

        for index in (0, 1):
            dialog.table.setCurrentCell(_row(dialog, index), 1)
            dialog._on_row_focus_changed()
            dialog._focus_timer.stop()
            dialog._on_focus_timer_fired()
            assert dialog.prefer_study_examples_checkbox.isVisible() is allows_suggestions
            assert dialog.study_choice_list.isVisible() is allows_suggestions
        [native, _] = dialog.get_selected_words()
        [discovery] = dialog.get_curation_decisions().candidates
        assert native.study_sentence == (original.study_sentence if allows_suggestions else None)
        assert discovery.study_sentence == (candidate.study_sentence if allows_suggestions else None)
        assert native.sentence == original.sentence and native.clip_override == original.clip_override
        assert native.sentence_translation == original.sentence_translation

        # The policy affects automatic proposals, not the user's own edit.
        if not allows_suggestions:
            dialog.restore_enrichment_session_draft(
                {
                    "native_study_edits": {"0": "Manual study edit."},
                    "native_study": {"0": "manual"},
                }
            )
            assert dialog.get_selected_words()[0].study_sentence == "Manual study edit."
    finally:
        if (opened := tab._active_curation_dialog) is not None:
            opened.reject()
        tab._poison_curation_gate()
        assert worker.wait(3000)
