"""GUI tests for WordCurationDialog shared word/phrase/grammar candidate curation."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import Qt

from anki_miner.config import create_default_config
from anki_miner.gui.widgets._mining_tab_base import MiningTabBase
from anki_miner.gui.widgets.dialogs.word_curation_dialog import (
    KIND_COLUMN,
    MEANING_COLUMN,
    METHOD_COLUMN,
    WordCurationDialog,
)
from anki_miner.models import TokenizedWord
from anki_miner.models.curation import merge_colliding_candidates_for_anki, resolve_candidate
from anki_miner.models.learning_candidate import (
    CandidateOccurrence,
    LearningCandidate,
    OccurrenceLearning,
    occurrence_identity,
)
from anki_miner.services.candidate_matching import merge_occurrences
from tests.unit._curation_harness import CurationWorker, drain_until


def _word(lemma: str = "食べる", surface: str = "食べた") -> TokenizedWord:
    return TokenizedWord(
        surface=surface,
        lemma=lemma,
        reading="たべる",
        sentence=f"毎日{surface}。",
        start_time=1.0,
        end_time=2.5,
        duration=1.5,
        pos="動詞",
        frequency_rank=100,
    )


def _phrase() -> LearningCandidate:
    occ1 = CandidateOccurrence(
        source="ep01.srt",
        episode="ep01",
        sentence_id="s1",
        source_sentence="Du musst gut aufpassen.",
        source_spans=((3, 3),),
        cue_start=5.0,
        cue_end=7.0,
    )
    occ2 = CandidateOccurrence(
        source="ep02.srt",
        episode="ep02",
        sentence_id="s4",
        source_sentence="Pass bitte auf dich auf!",
        source_spans=((0, 0), (4, 4)),
        cue_start=20.0,
        cue_end=22.0,
    )
    return LearningCandidate(
        kind="phrase",
        canonical_expression="aufpassen",
        surface="aufpassen",
        category="separable_verb",
        definition="to pay attention",
        source_sentence=occ1.source_sentence,
        grammar_pattern="auf + Akk aufpassen",
        example="Pass gut auf!",
        cefr="A2",
        reason="Useful conversational verb.",
        source=occ1.source,
        episode=occ1.episode,
        sentence_id=occ1.sentence_id,
        source_spans=occ1.source_spans,
        cue_start=occ1.cue_start,
        cue_end=occ1.cue_end,
        extraction_method="ai",
        review_flags={"multiple_anki_matches"},
        occurrences=[occ1, occ2],
    )


def _grammar() -> LearningCandidate:
    return LearningCandidate(
        kind="grammar",
        canonical_expression="je ... desto",
        surface="je … desto",
        category="grammar_pattern",
        definition="the more ... the more",
        source_sentence="Je mehr man übt, desto besser wird man.",
        source_spans=((0, 0), (4, 4)),
        cue_start=30.0,
        cue_end=33.0,
        extraction_method="ai",
    )


def _focus_row(dlg: WordCurationDialog, row: int) -> None:
    dlg.table.setCurrentCell(row, 1)
    dlg._on_row_focus_changed()
    dlg._focus_timer.stop()
    dlg._on_focus_timer_fired()


def test_legacy_word_only_dialog_keeps_12_columns_and_behavior(qtbot) -> None:
    dlg = WordCurationDialog([_word()])
    qtbot.addWidget(dlg)

    assert dlg.table.columnCount() == 12
    expr_header = dlg.table.horizontalHeaderItem(1)
    assert expr_header is not None
    assert expr_header.text() == "Word (mined)"
    selected = dlg.get_selected_words()
    assert len(selected) == 1
    assert isinstance(selected[0], TokenizedWord)


def test_mixed_dialog_shows_candidate_columns_and_skips_word_only_assumptions(qtbot) -> None:
    lookup_calls: list[str] = []
    parse_calls: list[str] = []

    def _lookup(term: str, *_args, **_kwargs) -> list[tuple[str, str]]:
        lookup_calls.append(term)
        return [("JMdict", f"def for {term}")]

    def _parse(text: str) -> list[TokenizedWord]:
        parse_calls.append(text)
        return []

    dlg = WordCurationDialog(
        [_word()],
        candidates=[_phrase(), _grammar()],
        lookup_fn=_lookup,
        parse_sentence_fn=_parse,
    )
    qtbot.addWidget(dlg)

    assert dlg.table.columnCount() == 15
    assert dlg.table.rowCount() == 3
    kind_1 = dlg.table.item(1, KIND_COLUMN)
    kind_2 = dlg.table.item(2, KIND_COLUMN)
    meaning_1 = dlg.table.item(1, MEANING_COLUMN)
    method_1 = dlg.table.item(1, METHOD_COLUMN)
    assert kind_1 is not None and kind_1.text() == "phrase"
    assert kind_2 is not None and kind_2.text() == "grammar"
    assert meaning_1 is not None and "to pay attention" in meaning_1.text()
    assert method_1 is not None and "multiple_anki_matches" in method_1.toolTip()

    lookup_calls.clear()
    _focus_row(dlg, 1)
    _focus_row(dlg, 2)
    assert lookup_calls == []

    # Double-clicking / F2 on a phrase candidate opens the lightweight field editor,
    # never SentenceEditDialog's native-word parser.
    dlg._edit_word(1)
    assert parse_calls == []
    assert dlg._candidate_editor is not None
    dlg._candidate_editor.reject()


def test_candidate_dialog_removes_details_and_collision_panels_and_shows_evidence(qtbot) -> None:
    phrase = _phrase()
    dlg = WordCurationDialog([phrase])
    qtbot.addWidget(dlg)

    assert not hasattr(dlg, "candidate_pane")
    assert not hasattr(dlg, "collision_panel")
    assert dlg._side_key == "sentences+dict"

    _focus_row(dlg, 0)
    view_text = dlg.definition_view.toPlainText()
    assert "aufpassen" in view_text
    assert "to pay attention" in view_text
    assert "auf + Akk aufpassen" in view_text
    assert "Du musst gut aufpassen." in view_text
    assert "ep01" in view_text


def test_editing_candidate_fields_preserves_source_evidence_and_occurs_selection(qtbot) -> None:
    phrase = _phrase()
    dlg = WordCurationDialog([phrase])
    qtbot.addWidget(dlg)

    _focus_row(dlg, 0)
    dlg._edit_word(0)
    editor = dlg._candidate_editor
    assert editor is not None
    editor.expression_edit.setText("aufpassen (auf)")
    editor.meaning_edit.setPlainText("to watch out carefully")
    editor.accept()

    dlg.sentence_list.setCurrentRow(1)
    assert "to watch out carefully" in dlg.definition_view.toPlainText()
    assert "Pass bitte auf dich auf!" in dlg.definition_view.toPlainText()

    selected = dlg.get_selected_words()
    assert len(selected) == 1
    edited = selected[0]
    assert isinstance(edited, LearningCandidate)
    assert edited.canonical_expression == "aufpassen (auf)"
    assert edited.definition == "to watch out carefully"
    assert edited.category == "separable_verb"
    assert edited.curation_state == "accepted"
    # Representative occurrence updated, and full provenance list kept intact.
    assert edited.source_sentence == "Pass bitte auf dich auf!"
    assert edited.source_spans == ((0, 0), (4, 4))
    assert len(edited.occurrences) == 2

    # Resetting edits restores original expression/meaning without touching occurrence choice.
    dlg._reset_candidate_edit(0)
    selected_after_reset = dlg.get_selected_words()[0]
    assert isinstance(selected_after_reset, LearningCandidate)
    assert selected_after_reset.canonical_expression == "aufpassen"
    assert selected_after_reset.definition == "to pay attention"
    assert selected_after_reset.source_sentence == "Pass bitte auf dich auf!"


def test_rejecting_candidate_excludes_output_and_never_marks_known(qtbot) -> None:
    committed: list[set[str]] = []

    def _commit(forms: set[str]) -> int:
        committed.append(forms)
        return len(forms)

    dlg = WordCurationDialog([_word()], candidates=[_phrase()], commit_known_callback=_commit)
    qtbot.addWidget(dlg)

    # Attempting Add to Known Words on phrase row must do nothing.
    _focus_row(dlg, 1)
    assert not dlg.add_known_button.isEnabled()
    dlg._on_add_to_known()
    assert dlg.pending_known_forms() == set()

    # Uncheck (reject) the phrase row and confirm.
    check_item = dlg.table.item(1, 0)
    assert check_item is not None
    check_item.setCheckState(Qt.CheckState.Unchecked)
    dlg.accept()

    decisions = dlg.get_curation_decisions()
    assert len(decisions.accepted) == 1
    assert isinstance(decisions.accepted[0], TokenizedWord)
    assert len(decisions.rejected) == 1
    rejected = decisions.rejected[0]
    assert isinstance(rejected, LearningCandidate)
    assert rejected.curation_state == "rejected"
    assert committed == []


def test_mining_tab_bridge_skips_audio_prefetch_for_candidates(qapp, qtbot) -> None:
    class _Tab(MiningTabBase):
        config = create_default_config()
        worker_thread: object = None

        def _commit_known_words(self, forms):
            return 0

    tab = _Tab()
    qtbot.addWidget(tab)
    tab._init_curation_bridge()

    fetched: list[str] = []

    def _fetch(word: TokenizedWord, _cancel=None) -> bool:
        fetched.append(word.lemma)
        return True

    worker = Mock()
    worker.curation_processor = Mock()
    worker.curation_processor.expression_audio_curation_fn = _fetch
    tab.worker_thread = worker

    created: list[WordCurationDialog] = []

    class _AutoAcceptCurator(WordCurationDialog):
        def show(self) -> None:
            created.append(self)
            super().show()
            self.accept()

    phrase = _phrase()
    word = _word()
    curation_worker = CurationWorker(tab, [word, phrase])
    with patch("anki_miner.gui.widgets._mining_tab_base.WordCurationDialog", _AutoAcceptCurator):
        curation_worker.start()
        assert drain_until(curation_worker.isFinished)
    curation_worker.wait()

    assert len(created) == 1
    assert fetched == ["食べる"]
    assert isinstance(curation_worker.result, list)
    assert len(curation_worker.result) == 2
    assert tab.last_curation_decisions() is not None


def test_word_curation_dialog_skips_colliding_anki_targets_and_retains_rich_export(qapp, qtbot) -> None:
    native = _word(lemma="aufpassen", surface="aufpassen")
    other = _word(lemma="lernen", surface="lernen")
    phrase = _phrase()  # canonical_expression="aufpassen"
    dialog = WordCurationDialog([native, other, phrase])
    qtbot.addWidget(dialog)

    assert not hasattr(dialog, "collision_panel")

    # Cross-kind Anki collision skips only the colliding target ("aufpassen") for Anki,
    # keeps non-colliding items ("lernen") for Anki, and retains all records for rich export.
    decisions = dialog.get_curation_decisions()
    assert len(decisions.accepted) == 3
    assert [
        item.lemma if isinstance(item, TokenizedWord) else item.canonical_expression
        for item in decisions.items_for_anki
    ] == ["lernen"]
    assert decisions.anki_conflict_targets == frozenset({"aufpassen"})
    assert len(decisions.candidates) == 1
    assert decisions.candidates[0].curation_state == "accepted"

    # Unchecking one colliding side resolves the conflict for Anki automatically.
    item0 = dialog.table.item(0, 0)
    assert item0 is not None
    item0.setCheckState(Qt.CheckState.Unchecked)
    resolved = dialog.get_curation_decisions()
    assert resolved.anki_conflict_targets == frozenset()
    assert len(resolved.items_for_anki) == 2


def test_resolve_candidate_updates_sentence_translation_and_provenance_from_chosen_occurrence() -> None:
    occ1 = CandidateOccurrence(
        source="ep01.srt",
        episode="ep01",
        sentence_id="s1",
        source_sentence="Satz eins.",
        source_spans=((0, 0),),
        cue_start=1.0,
        cue_end=2.0,
        sentence_translation="Sub 1",
        sentence_translation_source="subtitle",
    )
    occ2 = CandidateOccurrence(
        source="ep01.srt",
        episode="ep01",
        sentence_id="s2",
        source_sentence="Satz zwei.",
        source_spans=((0, 0),),
        cue_start=3.0,
        cue_end=4.0,
        sentence_translation=None,
        sentence_translation_source=None,
    )
    occ3 = CandidateOccurrence(
        source="ep02.srt",
        episode="ep02",
        sentence_id="s3",
        source_sentence="Satz drei.",
        source_spans=((0, 0),),
        cue_start=5.0,
        cue_end=6.0,
        sentence_translation="AI 3",
        sentence_translation_source="ai",
    )
    candidate = LearningCandidate(
        kind="phrase",
        canonical_expression="Satz",
        surface="Satz",
        category="collocation",
        extraction_method="ai",
        occurrences=[occ1, occ2, occ3],
    )
    assert candidate.sentence_translation == "Sub 1"
    assert candidate.sentence_translation_source == "subtitle"

    picked_missing = resolve_candidate(candidate, occurrence_index=1)
    assert picked_missing.source_sentence == "Satz zwei."
    assert picked_missing.sentence_translation is None
    assert picked_missing.sentence_translation_source is None

    picked_ai = resolve_candidate(candidate, occurrence_index=2)
    assert picked_ai.source_sentence == "Satz drei."
    assert picked_ai.sentence_translation == "AI 3"
    assert picked_ai.sentence_translation_source == "ai"


def test_merge_occurrences_preserves_distinct_translations_and_upgrades_same_occurrence() -> None:
    occ1_ai = CandidateOccurrence(
        source="ep01.srt",
        episode="ep01",
        sentence_id="s1",
        source_sentence="Satz eins.",
        source_spans=((0, 0),),
        cue_start=1.0,
        cue_end=2.0,
        sentence_translation="AI 1",
        sentence_translation_source="ai",
    )
    occ1_sub = CandidateOccurrence(
        source="ep01.srt",
        episode="ep01",
        sentence_id="s1",
        source_sentence="Satz eins.",
        source_spans=((0, 0),),
        cue_start=1.0,
        cue_end=2.0,
        sentence_translation="Sub 1",
        sentence_translation_source="subtitle",
    )
    occ2_none = CandidateOccurrence(
        source="ep01.srt",
        episode="ep01",
        sentence_id="s2",
        source_sentence="Satz zwei.",
        source_spans=((0, 0),),
        cue_start=3.0,
        cue_end=4.0,
        sentence_translation=None,
        sentence_translation_source=None,
    )
    assert occurrence_identity(occ1_ai) == occurrence_identity(occ1_sub)

    c1 = LearningCandidate(
        kind="phrase",
        canonical_expression="Satz",
        surface="Satz",
        category="collocation",
        extraction_method="ai",
        occurrences=[occ1_ai],
    )
    c1_sub = LearningCandidate(
        kind="phrase",
        canonical_expression="Satz",
        surface="Satz",
        category="collocation",
        extraction_method="ai",
        occurrences=[occ1_sub],
    )
    c2 = LearningCandidate(
        kind="phrase",
        canonical_expression="Satz",
        surface="Satz",
        category="collocation",
        extraction_method="ai",
        occurrences=[occ2_none],
    )

    merged_same = merge_occurrences(c1, c1_sub)
    assert len(merged_same.occurrences) == 1
    assert merged_same.occurrences[0].sentence_translation == "Sub 1"
    assert merged_same.occurrences[0].sentence_translation_source == "subtitle"
    assert merged_same.sentence_translation == "Sub 1"
    assert merged_same.sentence_translation_source == "subtitle"

    merged_diff = merge_occurrences(merged_same, c2)
    assert len(merged_diff.occurrences) == 2
    assert merged_diff.occurrences[0].sentence_translation == "Sub 1"
    assert merged_diff.occurrences[1].sentence_translation is None
    assert merged_diff.occurrences[1].sentence_translation_source is None
    assert merged_diff.sentence_translation == "Sub 1"


def test_merge_colliding_candidates_for_anki_never_mixes_translations_across_occurrences() -> None:
    primary_missing = LearningCandidate(
        kind="word",
        canonical_expression="aufpassen",
        surface="aufpassen",
        category="word",
        source="ep01.srt",
        episode="ep01",
        sentence_id="s1",
        source_sentence="Satz eins.",
        cue_start=1.0,
        cue_end=2.0,
        sentence_translation=None,
        occurrences=[
            CandidateOccurrence(
                source="ep01.srt",
                episode="ep01",
                sentence_id="s1",
                source_sentence="Satz eins.",
                cue_start=1.0,
                cue_end=2.0,
            )
        ],
    )
    other_occ = LearningCandidate(
        kind="phrase",
        canonical_expression="aufpassen",
        surface="aufpassen",
        category="separable_verb",
        source="ep02.srt",
        episode="ep02",
        sentence_id="s9",
        source_sentence="Ganz anderer Satz.",
        cue_start=20.0,
        cue_end=22.0,
        sentence_translation="Completely different sentence.",
        sentence_translation_source="ai",
        occurrences=[
            CandidateOccurrence(
                source="ep02.srt",
                episode="ep02",
                sentence_id="s9",
                source_sentence="Ganz anderer Satz.",
                cue_start=20.0,
                cue_end=22.0,
                sentence_translation="Completely different sentence.",
                sentence_translation_source="ai",
            )
        ],
    )
    merged_diff = merge_colliding_candidates_for_anki([primary_missing, other_occ])
    assert merged_diff.source_sentence == "Satz eins."
    assert merged_diff.sentence_translation is None
    assert merged_diff.sentence_translation_source is None

    same_occ_other = LearningCandidate(
        kind="phrase",
        canonical_expression="aufpassen",
        surface="aufpassen",
        category="separable_verb",
        source="ep01.srt",
        episode="ep01",
        sentence_id="s1",
        source_sentence="Satz eins.",
        cue_start=1.0,
        cue_end=2.0,
        sentence_translation="Sentence one.",
        sentence_translation_source="subtitle",
        occurrences=[
            CandidateOccurrence(
                source="ep01.srt",
                episode="ep01",
                sentence_id="s1",
                source_sentence="Satz eins.",
                cue_start=1.0,
                cue_end=2.0,
                sentence_translation="Sentence one.",
                sentence_translation_source="subtitle",
            )
        ],
    )
    merged_same = merge_colliding_candidates_for_anki([primary_missing, same_occ_other])
    assert merged_same.sentence_translation == "Sentence one."
    assert merged_same.sentence_translation_source == "subtitle"


def test_alternate_meaning_of_same_source_is_selectable_in_curator(qtbot) -> None:
    phrase = _phrase()
    source = phrase.occurrences[0]
    primary = replace(
        phrase,
        occurrences=[
            replace(
                source,
                learning=OccurrenceLearning("aufpassen", "collocation", "pay attention"),
            )
        ],
    )
    alternate = replace(
        phrase,
        occurrences=[
            replace(
                source,
                learning=OccurrenceLearning("aufpassen", "collocation", "be careful"),
            )
        ],
    )
    from anki_miner.services.enrichment.pipeline import _merge_candidate_evidence

    for merged in (
        merge_occurrences(primary, alternate),
        _merge_candidate_evidence([primary, alternate], {id(primary): None, id(alternate): None}),
    ):
        assert len(merged.occurrences) == 1
        assert occurrence_identity(merged.occurrences[0]) == occurrence_identity(source)
        dialog = WordCurationDialog([merged])
        qtbot.addWidget(dialog)
        _focus_row(dialog, 0)
        assert dialog.sentence_list.count() == 2
        assert "pay attention" in dialog.sentence_list.item(0).text()
        assert "be careful" in dialog.sentence_list.item(1).text()
        dialog.sentence_list.setCurrentRow(1)
        (chosen,) = dialog.get_curation_decisions().candidates
        assert chosen.definition == "be careful"
        assert chosen.source_sentence == source.source_sentence
        assert chosen.source_spans == source.source_spans
        assert chosen.candidate_id == phrase.candidate_id
        dialog.close()


def test_same_definition_with_distinct_patterns_is_selectable_in_curator(qtbot) -> None:
    phrase = _phrase()
    source = phrase.occurrences[0]
    primary = replace(
        phrase,
        occurrences=[
            replace(
                source,
                learning=OccurrenceLearning("aufpassen", "collocation", "pay attention", grammar_pattern="auf + Akk."),
            )
        ],
    )
    alternate = replace(
        phrase,
        occurrences=[
            replace(
                source,
                learning=OccurrenceLearning(
                    "aufpassen", "collocation", "pay attention", grammar_pattern="dass + Nebensatz"
                ),
            )
        ],
    )

    merged = merge_occurrences(primary, alternate)
    assert len(merged.occurrences) == 1
    assert occurrence_identity(merged.occurrences[0]) == occurrence_identity(source)
    dialog = WordCurationDialog([merged])
    qtbot.addWidget(dialog)
    _focus_row(dialog, 0)
    assert dialog.sentence_list.count() == 2
    assert "auf + Akk." in dialog.sentence_list.item(0).text()
    assert "dass + Nebensatz" in dialog.sentence_list.item(1).text()
    dialog.sentence_list.setCurrentRow(1)
    (chosen,) = dialog.get_curation_decisions().candidates
    assert chosen.definition == "pay attention"
    assert chosen.grammar_pattern == "dass + Nebensatz"
    assert chosen.candidate_id == phrase.candidate_id


def test_repeated_same_gloss_does_not_create_an_interpretation() -> None:
    phrase = _phrase()
    source = phrase.occurrences[0]
    first = replace(
        phrase,
        occurrences=[
            replace(
                source,
                learning=OccurrenceLearning("aufpassen", "collocation", "Pay attention"),
            )
        ],
    )
    duplicate = replace(
        phrase,
        occurrences=[
            replace(
                source,
                learning=OccurrenceLearning("aufpassen", "collocation", "pay  attention"),
            )
        ],
    )
    assert len(merge_occurrences(first, duplicate).occurrences[0].learning_options()) == 1
