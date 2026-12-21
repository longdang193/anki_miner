"""Selected-word provider work is scoped by attested evidence, not repaired text."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from anki_miner.models.word import TokenizedWord
from anki_miner.services.enrichment import pipeline, service
from anki_miner.services.enrichment.selected_words import build_selected_word_plan
from tests.unit.test_enrichment_pipeline import CredentialBackend, configured


def _word(entry, surface):
    start, end, text = entry
    offset = text.index(surface)
    return TokenizedWord(
        surface, surface.lower(), "", text, start, end, end - start,
        surface_start=offset, surface_end=offset + len(surface),
    )


@pytest.mark.parametrize("mode", ["reading", "video", "audiobook"])
def test_scoped_selected_word_transport_and_cache(mode, tmp_path, monkeypatch):
    end = 0.0 if mode == "reading" else 4.0
    source = (0.0, end, "Ich habe keine Ahnung und er steht unter Druck.")
    fragment = (5.0, 5 + end, "eine eingebaute Lupe für die genaue Arbeit")
    unselected = (10.0, 10 + end, "Ein nicht ausgewählter Satz.")
    selected = [_word(source, "Ahnung"), _word(fragment, "Lupe")]
    entries = [source, fragment, unselected]
    plan = build_selected_word_plan(selected, entries, "de")
    requests = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            [record] = json.loads(messages[-1]["content"])["sentences"]
            requests.append(record)
            sid = record["sentence_id"]
            if "study_sentence_forms" in record:
                assert record["text"] == fragment[2]
                assert "pattern_target_ranges" not in record
                result = {"sentence_id": sid, "items": [], "study_sentence": "Es gibt eine eingebaute Lupe für die genaue Arbeit."}
            else:
                assert record["text"] == source[2]
                assert record["pattern_target_ranges"] == [{"start": 3, "end": 3}]
                result = {"sentence_id": sid, "items": [
                    {"expression": expr, "category": "collocation",
                     "evidence_ranges": [{"start": first, "end": last}], "meaning": "Short meaning."}
                    for expr, first, last in [("keine Ahnung", 2, 3), ("unter Druck", 7, 8)]
                ]}
            return SimpleNamespace(text=json.dumps({"sentences": [result]}))

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path), ai_cache_enabled=True)
    for _ in range(2):
        events = []
        result = pipeline.enrich_subtitle_entries(
            cfg, source_key=mode, episode=mode, source_language="de", entries=entries,
            merge_cues=False, reading_units=mode == "reading", selected_word_plan=plan,
            credential_backend=CredentialBackend(), prefer_ai_study_examples=True, progress_callback=events.append,
        )
        assert all(event.state in {"queued", "in_progress"} for event in events)
        repairs = [event for event in events if getattr(event, "stage", "") == "study_repair"]
        assert [(event.completed_sentences, event.total_sentences) for event in repairs] == [(0, 1), (1, 1)]
        assert repairs[-1].succeeded_sentences == 1
        assert [c.canonical_expression for c in result.candidates] == ["keine Ahnung"]
        assert result.candidates[0].source_sentence == source[2]
        reviewed = plan.apply(selected, result.selected_word_repairs)
        assert [word.sentence for word in reviewed] == [source[2], fragment[2]]
        assert reviewed[1].study_sentence == "Es gibt eine eingebaute Lupe für die genaue Arbeit."
        assert reviewed[1].study_sentence_source == "ai"
    assert len(requests) == 2  # Pattern and repair were both reused on the second run.
    assert ["pattern_target_ranges" in record for record in requests] == [True, False]



def test_cancelling_repair_keeps_completed_discovery(tmp_path, monkeypatch):
    source = (0.0, 4.0, "Ich habe keine Ahnung.")
    fragment = (5.0, 9.0, "eine eingebaute Lupe für die genaue Arbeit")
    plan = build_selected_word_plan(
        [_word(source, "Ahnung"), _word(fragment, "Lupe")], [source, fragment], "de",
    )
    was_cancelled = False
    stages = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _conn, messages, **_kwargs):
            nonlocal was_cancelled
            [record] = json.loads(messages[-1]["content"])["sentences"]
            sid = record["sentence_id"]
            if "study_sentence_forms" in record:
                stages.append("repair")
                was_cancelled = True
                raise service.CancelledError()
            stages.append("discovery")
            return SimpleNamespace(text=json.dumps({"sentences": [{
                "sentence_id": sid, "items": [{
                    "expression": "keine Ahnung", "category": "collocation",
                    "evidence_ranges": [{"start": 2, "end": 3}], "meaning": "No idea.",
                }],
            }]}))

    monkeypatch.setattr(service, "AIClient", Client)
    cfg = replace(configured(tmp_path), ai_cache_enabled=False)
    result = pipeline.enrich_subtitle_entries(
        cfg, source_key="selected-cancel", episode="selected", source_language="de",
        entries=[source, fragment], merge_cues=False, selected_word_plan=plan,
        credential_backend=CredentialBackend(), cancelled=lambda: was_cancelled,
    )
    assert stages == ["discovery", "repair"]
    assert result.state == "cancelled"
    assert [candidate.canonical_expression for candidate in result.candidates] == ["keine Ahnung"]
    assert result.selected_word_repairs == {}


def test_repair_keeps_the_condition_but_not_adjacent_listing_fields():
    source = (
        "Viel Zubehör ob Sand oder Hausstaub, von mir bleibt nichts verschont "
        "Rückerstattung des Kaufpreises, wenn Sie unzufrieden sind Mein Preis: 20 Euro Bestellen Sie online."
    )
    entry = (1.0, 1.0, source)
    words = [_word(entry, "Kaufpreises")]
    plan = build_selected_word_plan(words, [entry], "de")
    [repair] = plan.repair_inputs
    assert not plan.pattern_examples
    assert repair.text == "Rückerstattung des Kaufpreises, wenn Sie unzufrieden sind"
    corrected = plan.apply(words, {repair.sentence_id: "Es gibt eine Rückerstattung des Kaufpreises, wenn Sie unzufrieden sind."})
    # The scoped offer has no source determiner. Do not turn it into
    # a default existential statement by inventing the article.
    assert corrected == words
    assert plan.apply(words, {repair.sentence_id: "Es gibt eine Rückerstattung des Kaufpreises."}) == words
