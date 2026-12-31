"""Study examples are explicit choices, not replacements for source evidence."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from anki_miner.config import AnkiMinerConfig
from anki_miner.gui.widgets.dialogs.word_curation_dialog import TRANSLATION_COLUMN, WordCurationDialog
from anki_miner.languages.registry import get_profile
from anki_miner.models.card_payload import CardPayload
from anki_miner.models.curation import CandidateEdit, resolve_candidate
from anki_miner.models.learning_candidate import CandidateOccurrence, LearningCandidate
from anki_miner.models.media import MediaData
from anki_miner.services.anki_note_builder import build_note
from anki_miner.services.rich_export import write_rich_export

_SOURCE = "Wir bieten PCs zu günstigen Preisen an. Schneller Versand und vieles mehr."
_EXAMPLE = "Der Laden verkauft gebrauchte Laptops zu günstigen Preisen."


def _phrase(*, example: str | None = None) -> LearningCandidate:
    occurrence = CandidateOccurrence(
        source="sample.srt",
        sentence_id="sample:1",
        source_sentence=_SOURCE,
        cue_start=20.0,
        cue_end=22.0,
        source_spans=((3, 5),),
        audio_ref="source.mp3",
        screenshot_ref="source.jpg",
        sentence_translation="Computers at low prices.",
        sentence_translation_source="subtitle",
    )
    return LearningCandidate(
        kind="phrase",
        category="fixed_expression",
        canonical_expression="zu günstigen Preisen",
        definition="At affordable prices.",
        surface="zu günstigen Preisen",
        source_sentence=_SOURCE,
        source_spans=((3, 5),),
        source="sample.srt",
        sentence_id="sample:1",
        cue_start=20.0,
        cue_end=22.0,
        example=example,
        extraction_method="ai",
        audio_ref="source.mp3",
        screenshot_ref="source.jpg",
        occurrences=[occurrence],
        review_flags=set() if example else {"missing_example_sentence"},
    )


@pytest.mark.parametrize("already_suggested", [True, False])
def test_select_or_enter_a_study_example_in_actual_curator(qtbot, already_suggested):
    phrase = _phrase(example=_EXAMPLE if already_suggested else None)
    fetch = Mock(side_effect=RuntimeError("AI must not be called"))
    review = WordCurationDialog(
        [], candidates=[phrase], example_suggestion_fn=fetch, content_style=get_profile("de").content_style
    )
    qtbot.addWidget(review)
    review.show()
    review.table.setCurrentCell(0, 4)
    review._on_row_focus_changed()
    review._on_focus_timer_fired()

    assert _SOURCE in review.chosen_sentence_label.text()
    assert review.table.item(0, TRANSLATION_COLUMN).text() == "Computers at low prices."
    assert review.get_curation_decisions().accepted[0].study_sentence is None
    assert review.study_example_button.isVisible()
    assert not review.recommend_example_button.isVisible()
    review.study_example_button.click()
    editor = review._candidate_editor
    assert editor is not None
    assert not editor.use_example_checkbox.isChecked()

    assert editor.study_sentence_edit.toPlainText() == _SOURCE
    assert editor.use_example_checkbox.isEnabled()
    editor.study_sentence_edit.setPlainText(_EXAMPLE)
    editor.use_example_checkbox.setChecked(True)
    editor.accept()

    accepted = review.get_curation_decisions().accepted[0]
    assert accepted.study_sentence == _EXAMPLE
    assert accepted.example == (_EXAMPLE if already_suggested else None)
    assert accepted.source_sentence == _SOURCE
    assert accepted.occurrences == phrase.occurrences
    assert accepted.audio_ref == phrase.audio_ref
    assert accepted.source_spans == phrase.source_spans
    assert "missing_example_sentence" not in accepted.review_flags
    assert _EXAMPLE in review.chosen_sentence_label.text()
    assert not review.table.item(0, TRANSLATION_COLUMN).text()
    assert _SOURCE in review.definition_view.toPlainText()
    assert phrase.study_sentence is None
    fetch.assert_not_called()

    # Withdrawing the choice brings back the original card sentence.
    review.study_example_button.click()
    editor = review._candidate_editor
    assert editor is not None
    editor.use_example_checkbox.setChecked(False)
    editor.accept()
    assert review.get_curation_decisions().accepted[0].study_sentence is None
    assert _SOURCE in review.chosen_sentence_label.text()
    assert review.table.item(0, TRANSLATION_COLUMN).text() == "Computers at low prices."

    # The source translation and media are still valid for an identical quote.
    review._apply_candidate_edit(0, CandidateEdit(study_sentence=_SOURCE))
    assert review.table.item(0, TRANSLATION_COLUMN).text() == "Computers at low prices."


def test_reopening_existing_distinct_study_sentence_preserves_example(qtbot):
    study = "Wir kaufen Bücher zu günstigen Preisen."
    phrase = replace(_phrase(example=_EXAMPLE), study_sentence=study)
    review = WordCurationDialog([phrase], content_style=get_profile("de").content_style)
    qtbot.addWidget(review)

    review._edit_word(0)
    assert review._candidate_editor is not None
    review._candidate_editor.accept()

    item = review.get_curation_decisions().accepted[0]
    assert isinstance(item, LearningCandidate)
    assert (item.example, item.study_sentence) == (_EXAMPLE, study)


def test_edit_study_sentence_without_replacing_provider_example(qtbot):
    phrase = _phrase(example=_EXAMPLE)
    own = "Auf dem Markt gibt es frisches Obst zu günstigen Preisen."
    updated = "Wir kaufen Bücher zu günstigen Preisen."
    review = WordCurationDialog([phrase], content_style=get_profile("de").content_style)
    qtbot.addWidget(review)

    def open_editor():
        review._edit_word(0, focus_example=True)
        assert review._candidate_editor is not None
        return review._candidate_editor

    def accepted():
        item = review.get_curation_decisions().accepted[0]
        assert isinstance(item, LearningCandidate)
        return item

    editor = open_editor()
    assert editor.study_sentence_edit.toPlainText() == _SOURCE
    assert editor.example_edit.text() == _EXAMPLE
    editor.study_sentence_edit.setPlainText(own)
    editor.use_example_checkbox.setChecked(True)
    editor.accept()
    assert (accepted().example, accepted().study_sentence) == (_EXAMPLE, own)

    editor = open_editor()
    assert editor.example_edit.text() == _EXAMPLE
    assert editor.study_sentence_edit.toPlainText() == own
    editor.accept()  # Unchanged dialog round trip.
    assert (accepted().example, accepted().study_sentence) == (_EXAMPLE, own)

    editor = open_editor()
    editor.study_sentence_edit.setPlainText(updated)
    editor.accept()
    assert (accepted().example, accepted().study_sentence) == (_EXAMPLE, updated)

    editor = open_editor()
    editor.use_example_checkbox.setChecked(False)
    editor.accept()
    assert (accepted().example, accepted().study_sentence) == (_EXAMPLE, None)
    assert accepted().source_sentence == _SOURCE


def test_explicit_study_sentence_is_used_for_anki_without_source_media_mismatch():
    phrase = _phrase(example=_EXAMPLE)
    config = AnkiMinerConfig(
        anki_fields={
            "word": "Word",
            "sentence": "Sentence",
            "definition": "Definition",
            "audio": "SentenceAudio",
            "picture": "Picture",
            "sentence_translation": "SentenceTranslation",
            "expression_audio": "WordAudio",
        }
    )
    media = MediaData(
        audio_filename="source.mp3",
        screenshot_filename="source.jpg",
        expression_audio_filename="word.mp3",
    )
    stored = {"source.mp3", "source.jpg", "word.mp3"}

    def fields(item: LearningCandidate):
        return build_note(CardPayload(word=item, media=media, definition=""), config, stored).note["fields"]

    default = fields(phrase)
    assert default["Sentence"] == _SOURCE
    assert default["SentenceAudio"] == "[sound:source.mp3]"
    assert default["SentenceTranslation"] == "Computers at low prices."

    accepted = resolve_candidate(phrase, edit=CandidateEdit(study_sentence=_EXAMPLE))
    note = fields(accepted)
    assert note["Sentence"] == _EXAMPLE
    assert note["SentenceAudio"] == note["Picture"] == note["SentenceTranslation"] == ""
    assert note["WordAudio"] == "[sound:word.mp3]"
    assert _SOURCE in note["Definition"]
    assert "Source translation" in note["Definition"]

    same_sentence = fields(replace(accepted, study_sentence=_SOURCE))
    assert same_sentence["SentenceAudio"] == "[sound:source.mp3]"

    custom_config = replace(config, anki_fields={"definition": "Meaning"})
    custom_fields = build_note(CardPayload(word=accepted, media=media, definition=""), custom_config, stored).note[
        "fields"
    ]
    assert f"<b>Study sentence:</b> {_EXAMPLE}" in custom_fields["Meaning"]


def test_export_distinguishes_selected_study_sentence_and_original_evidence(tmp_path):
    candidate = resolve_candidate(_phrase(), edit=CandidateEdit(example=_EXAMPLE, study_sentence=_EXAMPLE))
    path = tmp_path / "study.json"
    write_rich_export(path, [candidate], "json", ("study_sentence", "source_sentence", "audio"))
    payload = json.loads(path.read_text(encoding="utf-8"))["records"][0]

    assert payload["study_sentence"] == _EXAMPLE
    assert payload["source_sentence"] == _SOURCE
    assert payload["audio"] == "source.mp3"
    assert payload["occurrences"][0]["source_sentence"] == _SOURCE


@pytest.mark.parametrize("use_draft", [False, True])
def test_double_click_prefills_candidate_and_keeps_other_fields_editable(qtbot, use_draft):
    from PyQt6.QtCore import Qt

    phrase = _phrase()
    if use_draft:
        phrase = replace(phrase, study_sentence=_EXAMPLE, study_sentence_source="ai")
    review = WordCurationDialog([phrase], content_style=get_profile("de").content_style)
    qtbot.addWidget(review)
    review.show()
    review.table.setCurrentCell(0, 4)
    review._on_row_focus_changed()
    review._focus_timer.stop()
    review._on_focus_timer_fired()

    qtbot.mouseDClick(review.chosen_sentence_label, Qt.MouseButton.LeftButton)
    editor = review._candidate_editor
    assert editor is not None
    assert editor.study_sentence_edit.toPlainText() == (_EXAMPLE if use_draft else _SOURCE)
    revised = _EXAMPLE.replace("gebrauchte", "günstige")
    editor.study_sentence_edit.setPlainText(revised)
    editor.meaning_edit.setPlainText("At reasonable prices.")
    editor.accept()
    [accepted] = review.get_curation_decisions().accepted
    assert accepted.study_sentence == revised
    assert accepted.definition == "At reasonable prices."
    assert accepted.source_sentence == _SOURCE
    assert accepted.source_spans == phrase.source_spans


@pytest.mark.parametrize("row_type", ["mined word", "AI discovery"])
def test_review_rows_share_multiline_editor_and_read_only_source(qtbot, row_type):
    from PyQt6.QtCore import Qt

    from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview
    from anki_miner.models import TokenizedWord

    if row_type == "mined word":
        item = TokenizedWord(
            "Preisen", "Preis", "", _SOURCE, 0, 0, 0, study_sentence=_EXAMPLE, study_sentence_source="ai"
        )
    else:
        item = replace(_phrase(), study_sentence=_EXAMPLE, study_sentence_source="ai")
    review = WordCurationDialog(
        [item],
        enrichment_review=EnrichmentReview(frozenset(), frozenset(), {}),
        content_style=get_profile("de").content_style,
    )
    qtbot.addWidget(review)
    review.show()
    review.table.setCurrentCell(0, 4)
    review._on_row_focus_changed()
    review._focus_timer.stop()
    review._on_focus_timer_fired()

    qtbot.mouseDClick(review.chosen_sentence_label, Qt.MouseButton.LeftButton)
    editor = review._native_study_editor if row_type == "mined word" else review._candidate_editor
    assert editor is not None
    assert editor.windowTitle() == "Edit study sentence"
    assert editor.focusWidget() is editor.study_sentence_edit
    assert editor.study_sentence_edit.toPlainText() == _EXAMPLE
    assert editor.source_sentence_view.isReadOnly()
    assert editor.source_sentence_view.toPlainText() == _SOURCE
    assert not editor.study_sentence_edit.isReadOnly()
    assert hasattr(editor, "meaning_edit") is (row_type == "AI discovery")

    editor.reject()
    [accepted] = review.get_curation_decisions().accepted
    assert accepted.study_sentence == _EXAMPLE and accepted.study_sentence_source == "ai"
