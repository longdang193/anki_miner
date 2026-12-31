"""A verified merged cue is a study option, not a replacement media window."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from anki_miner.gui.widgets.dialogs.word_curation_dialog import EnrichmentReview, WordCurationDialog
from anki_miner.models import CardPayload, MediaData, TokenizedWord
from anki_miner.services.anki_note_builder import build_note
from anki_miner.services.enrichment import pipeline, service
from anki_miner.services.enrichment.selected_words import build_selected_word_plan
from tests.unit._curation_harness import choose_study, current_study
from tests.unit.test_enrichment_pipeline import CredentialBackend, configured


@pytest.mark.parametrize("mode", ["video", "audiobook"])
def test_selected_merged_cue_in_enrichment_review_keeps_original_media(mode, qtbot, tmp_path, monkeypatch):
    prior = (0.0, 2.0, "Wenn das Licht ausgeht,")
    cue = (2.1, 4.0, "wird es auf der Bühne dunkel.")
    entries = [prior, cue]
    word = TokenizedWord(
        "Bühne",
        "Bühne",
        "",
        cue[2],
        cue[0],
        cue[1],
        cue[1] - cue[0],
        surface_start=cue[2].index("Bühne"),
        surface_end=cue[2].index("Bühne") + len("Bühne"),
        sentence_audio_window=(2.2, 3.9),
        sentence_translation="Original cue translation",
        video_file=tmp_path / ("lesson.mp4" if mode == "video" else "lesson.m4b"),
    )
    bindings = pipeline.selected_media_cue_bindings(entries, source_language="de", audio_padding=0.0)
    assert cue in bindings
    plan = build_selected_word_plan([word], entries, "de", bindings=bindings)
    expected = f"{prior[2]} {cue[2]}"
    [ready] = plan.pattern_examples
    assert ready.text == expected
    assert not plan.repair_inputs
    repair = Mock(side_effect=AssertionError("verified source excerpt must not ask AI for repair"))
    monkeypatch.setattr(pipeline, "repair_phrase_study_sentences", repair)
    calls = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            [record] = json.loads(messages[-1]["content"])["sentences"]
            calls.append(record)
            assert record["text"] == expected
            assert "study_sentence_forms" not in record
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "sentences": [{"sentence_id": record["sentence_id"], "items": []}],
                    }
                )
            )

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = configured(tmp_path)
    outcome = pipeline.enrich_subtitle_entries(
        cfg,
        source_key=mode,
        episode="Merged cue",
        source_language="de",
        entries=entries,
        selected_word_plan=plan,
        credential_backend=CredentialBackend(),
    )
    assert len(calls) == 1
    assert outcome.selected_word_plan is plan
    repair.assert_not_called()
    selected = plan.apply([word], outcome.selected_word_repairs)
    dialog = WordCurationDialog(selected, enrichment_review=EnrichmentReview(frozenset(), frozenset({0}), {}))
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.table.setCurrentCell(0, 1)
    dialog._on_row_focus_changed()
    dialog._focus_timer.stop()
    dialog._on_focus_timer_fired()
    assert dialog.study_choice_list.isVisible()
    assert current_study(dialog) == "suggested"
    assert dialog.study_choice_list.currentItem().text().startswith("Clean source excerpt:")
    [chosen] = dialog.get_selected_words()
    assert chosen.study_sentence == expected
    assert chosen == replace(word, study_sentence=expected, study_sentence_source="source_excerpt")

    fields_cfg = replace(
        cfg,
        anki_fields={
            **cfg.anki_fields,
            "sentence": "Sentence",
            "definition": "Meaning",
            "audio": "Audio",
            "picture": "Picture",
            "sentence_translation": "Translation",
        },
    )
    media = MediaData(
        audio_filename="original.mp3",
        audio_source_range=(2.2, 3.9),
        screenshot_filename="original.png",
    )
    fields = build_note(
        CardPayload(word=chosen, media=media, definition="Stage"),
        fields_cfg,
        {"original.mp3", "original.png"},
    ).note["fields"]
    assert fields["Sentence"] == expected
    assert f"Source sentence:</b> {cue[2]}" in fields["Meaning"]
    assert fields["Audio"] == "<b>Source audio:</b> [sound:original.mp3]"
    assert fields["Translation"] == fields["Picture"] == ""

    choose_study(dialog, "original")
    [chosen_original] = dialog.get_selected_words()
    assert chosen_original == replace(word, study_sentence_source="original")
