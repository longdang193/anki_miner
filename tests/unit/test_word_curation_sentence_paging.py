from __future__ import annotations

import pytest

from anki_miner.gui.utils.qt_helpers import COPY_ROLE
from anki_miner.gui.widgets.dialogs.word_curation_dialog import (
    _SENTENCE_PAGE_SIZE,
    ExamplePickerResult,
    WordCurationDialog,
)
from anki_miner.models import TokenizedWord
from anki_miner.models.learning_candidate import CandidateOccurrence, LearningCandidate


def _word(index: int, lemma: str = "example") -> TokenizedWord:
    return TokenizedWord(
        surface=lemma,
        lemma=lemma,
        reading="",
        sentence=f"Line {index}.",
        start_time=index,
        end_time=index + 1,
        duration=1,
    )


def _focus(dialog: WordCurationDialog, index: int = 0) -> None:
    visual_row = dialog._visual_row_for_index(index)
    assert visual_row is not None
    dialog.table.setCurrentCell(visual_row, 0)
    dialog._on_focus_timer_fired()


def test_browsing_large_example_set_keeps_every_option_without_changing_pick(qtbot):
    count = _SENTENCE_PAGE_SIZE * 3 + 2
    word = _word(0)
    word.sentence_candidates = [word, *[_word(i) for i in range(1, count)]]
    other = _word(99, lemma="other")
    dialog = WordCurationDialog([word, other], example_suggestion_fn=lambda _w, _check: ExamplePickerResult())
    qtbot.addWidget(dialog)
    _focus(dialog)
    assert dialog.sentence_pane_label.text() == f"Sentences ({count})"
    assert not dialog.sentence_pager.isHidden()
    assert not dialog.sentence_previous_page.isEnabled()
    original_pick = dialog.get_selected_words()
    seen = []
    while True:
        assert dialog.sentence_list.count() <= _SENTENCE_PAGE_SIZE
        seen.extend(dialog.sentence_list.item(i).data(COPY_ROLE) for i in range(dialog.sentence_list.count()))
        assert dialog.get_selected_words() == original_pick
        if not dialog.sentence_next_page.isEnabled():
            break
        dialog.sentence_next_page.click()
    assert seen == [word.sentence for word in word.sentence_candidates]
    assert dialog.sentence_list.count() == 2

    dialog.sentence_list.setCurrentRow(1)
    assert dialog.get_selected_words()[0].sentence == f"Line {count - 1}."
    assert dialog.get_selected_words()[0].start_time == count - 1
    _focus(dialog, 1)
    assert dialog.sentence_pager.isHidden()
    _focus(dialog, 0)
    assert dialog.sentence_list.count() == 2
    assert dialog.sentence_list.currentRow() == 1


def test_sentence_keyboard_steps_cross_both_page_boundaries(qtbot):
    word = _word(0)
    word.sentence_candidates = [_word(i) for i in range(_SENTENCE_PAGE_SIZE + 1)]
    dialog = WordCurationDialog([word])
    qtbot.addWidget(dialog)
    _focus(dialog)

    dialog.sentence_list.setCurrentRow(_SENTENCE_PAGE_SIZE - 1)
    dialog._step_sentence(1)
    assert dialog.sentence_list.count() == 1
    assert dialog.sentence_list.currentRow() == 0
    assert dialog.get_selected_words()[0].start_time == _SENTENCE_PAGE_SIZE
    dialog._step_sentence(1)
    assert dialog.get_selected_words()[0].start_time == _SENTENCE_PAGE_SIZE
    dialog._step_sentence(-1)
    assert dialog.sentence_list.currentRow() == _SENTENCE_PAGE_SIZE - 1
    assert dialog.get_selected_words()[0].start_time == _SENTENCE_PAGE_SIZE - 1


def test_learning_candidate_page_index_points_to_real_occurrence(qtbot):
    occurrences = [
        CandidateOccurrence(episode=f"episode-{i // _SENTENCE_PAGE_SIZE}", source_sentence=f"Context {i}.")
        for i in range(_SENTENCE_PAGE_SIZE + 2)
    ]
    word = LearningCandidate(
        kind="phrase",
        canonical_expression="an example",
        surface="an example",
        category="example",
        occurrences=occurrences,
    )
    dialog = WordCurationDialog([word])
    qtbot.addWidget(dialog)
    _focus(dialog)

    assert dialog.sentence_list.item(0).text().startswith("[episode-0]")
    dialog.sentence_next_page.click()
    assert dialog.sentence_list.item(1).text() == f"[episode-1] Context {_SENTENCE_PAGE_SIZE + 1}."
    assert dialog._chosen_occurrences.get(0, 0) == 0
    dialog.sentence_list.setCurrentRow(1)
    assert dialog._chosen_occurrences[0] == _SENTENCE_PAGE_SIZE + 1
    assert dialog._effective_candidate(0).source_sentence == occurrences[-1].source_sentence


@pytest.mark.parametrize(("pick", "step", "expected"), [(2, 1, 3), (2, -1, 1), (0, -1, 0)])
def test_keyboard_steps_from_actual_pick_after_browsing_another_page(qtbot, pick, step, expected):
    word = _word(0)
    word.sentence_candidates = [_word(i) for i in range(_SENTENCE_PAGE_SIZE * 3)]
    dialog = WordCurationDialog([word])
    qtbot.addWidget(dialog)
    _focus(dialog)
    dialog.sentence_list.setCurrentRow(pick)
    dialog.sentence_next_page.click()
    dialog.sentence_next_page.click()
    assert dialog.sentence_list.currentRow() == -1
    assert dialog.get_selected_words()[0].start_time == pick

    dialog._step_sentence(step)

    assert dialog.get_selected_words()[0].start_time == expected
    # At the boundary, a step is a no-op, including the browsed page.
    assert dialog._candidate_page_start == (_SENTENCE_PAGE_SIZE * 2 if pick == expected else 0)


def test_refocusing_large_list_does_not_rescan_candidates(qtbot, monkeypatch):
    word = _word(0)
    count = _SENTENCE_PAGE_SIZE * 20
    word.sentence_candidates = [_word(i) for i in range(count)]
    other = _word(0, lemma="other")
    dialog = WordCurationDialog([word, other], example_suggestion_fn=lambda _w, _check: ExamplePickerResult())
    qtbot.addWidget(dialog)
    _focus(dialog, 0)
    dialog.sentence_next_page.click()
    dialog.sentence_list.setCurrentRow(3)
    _focus(dialog, 1)
    original_same_pick = dialog._same_pick
    comparisons = 0

    def counted(left, right):
        nonlocal comparisons
        comparisons += 1
        return original_same_pick(left, right)

    monkeypatch.setattr(dialog, "_same_pick", counted)
    _focus(dialog, 0)
    assert dialog.sentence_list.currentRow() == 3
    assert dialog.get_selected_words()[0].start_time == _SENTENCE_PAGE_SIZE + 3
    # Label comparisons for one visible page are fine; rechecking the entire
    # collection on every focus is not.
    assert comparisons <= _SENTENCE_PAGE_SIZE * 3


def test_large_list_rebuilds_when_recommendation_is_added_or_invalidated(qtbot):
    word = _word(0)
    word.sentence_candidates = [_word(i) for i in range(_SENTENCE_PAGE_SIZE * 2)]
    recommended = word.sentence_candidates[-1]
    dialog = WordCurationDialog(
        [word],
        example_suggestion_fn=lambda _w, _check: ExamplePickerResult(
            recommended=recommended,
        ),
    )
    qtbot.addWidget(dialog)
    _focus(dialog, 0)
    assert dialog.sentence_list.item(0).data(COPY_ROLE) == word.sentence

    dialog.recommend_example_button.click()
    qtbot.waitUntil(lambda: dialog._example_request_index is None)
    assert dialog.sentence_list.item(0).data(COPY_ROLE) == recommended.sentence
    assert dialog.get_selected_words()[0].start_time == 0

    dialog.sentence_list.setCurrentRow(2)  # Neither the request anchor nor the suggestion.
    assert dialog.get_selected_words()[0].start_time == 1
    assert dialog.sentence_list.item(0).data(COPY_ROLE) == word.sentence
    assert dialog.sentence_list.currentRow() == 1
