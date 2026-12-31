"""Regression coverage for detached address lines in German reading input."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from anki_miner.gui.widgets.dialogs.word_curation_dialog import WordCurationDialog
from anki_miner.languages.registry import get_profile
from anki_miner.services.enrichment import pipeline
from anki_miner.services.enrichment.schemas import validate_enrichment_response
from anki_miner.services.reading.example_sentence import usable_source_sentence_span
from tests.unit._curation_harness import choose_study, current_study
from tests.unit.test_enrichment_pipeline import CredentialBackend, configured

_PROMPT = "Sie haben eine Versicherung abgeschlossen."
_ADDRESS = "42 \u00b7 12345 Musterstadt"
_SOURCE = f"{_ADDRESS} {_PROMPT}"


def test_address_is_not_part_of_the_suggested_example_or_its_translation(tmp_path, monkeypatch, qtbot):
    def extract(sentences, *_args, **_kwargs):
        [sentence] = sentences
        assert sentence.text == _SOURCE
        response = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentence.sentence_id,
                        "sentence_translation": "42 \u00b7 12345 Musterstadt You took out insurance.",
                        "items": [
                            {
                                "expression": "eine Versicherung abschlie\u00dfen",
                                "category": "collocation",
                                "meaning": "to take out insurance",
                                "evidence_ranges": [{"start": 6, "end": 8}],
                            }
                        ],
                    }
                ]
            },
            sentences,
            source_language="de",
        )
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=sentence.sentence_id,
                    result=response.sentences[0],
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=(),
                )
            ],
            warning_codes=(),
        )

    translate = Mock(return_value={_PROMPT: "You took out insurance."})
    repair = Mock(side_effect=AssertionError("an exact excerpt needs no repair"))
    monkeypatch.setattr(pipeline, "enrich_sentences", extract)
    monkeypatch.setattr(pipeline, "translate_study_examples", translate)
    monkeypatch.setattr(pipeline, "repair_phrase_study_sentences", repair)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path, ai_sentence_translation_enabled=True),
        source_key="reading:address-boundary",
        episode="Synthetic reading exercise",
        source_language="de",
        entries=[(1.0, 2.0, _SOURCE)],
        reading_units=True,
        merge_cues=False,
        prefer_ai_study_examples=True,
        credential_backend=CredentialBackend(),
    )
    [candidate] = result.candidates
    assert candidate.study_sentence == _PROMPT
    assert candidate.study_sentence_source == "source_excerpt"
    assert candidate.source_spans == ((6, 8),)
    repair.assert_not_called()
    assert translate.call_args.args[0]
    assert set(translate.call_args.args[0]) == {_PROMPT}

    dialog = WordCurationDialog([candidate], content_style=get_profile("de").content_style)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.table.setCurrentCell(0, 4)
    dialog._on_row_focus_changed()
    dialog._on_focus_timer_fired()

    assert current_study(dialog) == "suggested"
    [chosen] = dialog.get_curation_decisions().candidates
    assert chosen.study_sentence == _PROMPT
    assert chosen.study_translation == "You took out insurance."
    assert chosen.source_sentence == _SOURCE

    choose_study(dialog, "original")
    [original] = dialog.get_curation_decisions().candidates
    assert original.study_sentence is None
    assert original.source_sentence == _SOURCE
    assert original.sentence_translation == "42 \u00b7 12345 Musterstadt You took out insurance."
    assert original.study_translation is None


@pytest.mark.parametrize("address", [_ADDRESS, "14a \u00b7 12345 Neustadt am Wald"])
def test_address_split_produces_exact_offsets_only_for_the_prompt(address):
    text = f"{address} {_PROMPT}"
    assert usable_source_sentence_span(text, text.index("Versicherung"), len(text), "de") == (
        len(address) + 1,
        len(text),
    )
    assert usable_source_sentence_span(text, 0, len(address), "de") is None


@pytest.mark.parametrize(
    "text",
    [
        "Im Jahr 12345 werden Sie eine Versicherung abschlie\u00dfen.",
        "42 Meter vom Bahnhof entfernt haben Sie eine Versicherung abgeschlossen.",
        "42 \u00b7 12345 Musterstadt und Sie haben eine Versicherung abgeschlossen.",
    ],
)
def test_no_address_seam_guessed_without_layout_and_clause_cues(text):
    assert usable_source_sentence_span(text, text.index("Versicherung"), len(text), "de") == (0, len(text))
