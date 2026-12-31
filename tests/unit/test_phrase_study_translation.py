from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from anki_miner.gui.widgets.dialogs.word_curation_dialog import TRANSLATION_COLUMN, WordCurationDialog
from anki_miner.models import CardPayload, MediaData
from anki_miner.models.curation import CandidateEdit, resolve_candidate
from anki_miner.models.learning_candidate import LearningCandidate
from anki_miner.services.anki_note_builder import build_note
from anki_miner.services.enrichment import pipeline, service
from anki_miner.services.enrichment.cache import EnrichmentCache
from anki_miner.services.enrichment.schemas import validate_enrichment_response
from anki_miner.services.rich_export import write_rich_export
from tests.unit.test_anki_note_builder import _config
from tests.unit.test_enrichment_pipeline import CredentialBackend, configured
from tests.unit.test_enrichment_service import options

STUDY = "Kommen Sie zum Probeliegen in unser Geschäft."
SOURCE = "Besuchen Sie unsere Ausstellung. Kommen Sie zum Probeliegen."
STUDY_EN = "Come to our shop to try lying down."
SOURCE_EN = "Visit our showroom. Come and try lying down."


def candidate():
    return LearningCandidate(
        kind="phrase",
        canonical_expression="zum Probeliegen kommen",
        surface="Kommen Sie zum Probeliegen",
        category="collocation",
        source_sentence=SOURCE,
        study_sentence=STUDY,
        study_sentence_source="ai",
        study_translations={STUDY: STUDY_EN},
        sentence_translation=SOURCE_EN,
        sentence_translation_source="subtitle",
    )


def test_study_translation_column_shows_even_without_source_translation(qtbot):
    item = replace(candidate(), sentence_translation=None, sentence_translation_source=None)
    dialog = WordCurationDialog([item])
    qtbot.addWidget(dialog)
    assert not dialog.table.isColumnHidden(TRANSLATION_COLUMN)
    assert dialog._translation_cell_values(0)[0][-1] == STUDY_EN


def test_study_translation_preview_and_exports_follow_the_exact_choice(qtbot, tmp_path):
    item = candidate()
    dialog = WordCurationDialog([item])
    qtbot.addWidget(dialog)
    assert dialog._translation_cell_values(0)[0][-1] == STUDY_EN
    dialog._candidate_study_choices[0] = "original"
    assert dialog._translation_cell_values(0)[0][-1] == SOURCE_EN
    dialog._candidate_study_choices[0] = "manual"
    dialog._candidate_edits[0] = CandidateEdit(study_sentence="Heute ist Probeliegen möglich.")
    assert dialog._translation_cell_values(0)[0][-1] == ""

    variants = [
        (resolve_candidate(item, study_choice="suggested"), STUDY, STUDY_EN),
        (resolve_candidate(item, study_choice="original"), SOURCE, SOURCE_EN),
        (
            resolve_candidate(item, edit=CandidateEdit(study_sentence="Probeliegen ist jetzt möglich.")),
            "Probeliegen ist jetzt möglich.",
            None,
        ),
    ]
    config = _config(sentence="Sentence", definition="Meaning", sentence_translation="Translation")
    for idx, (variant, expected_sentence, translation) in enumerate(variants):
        fields = build_note(CardPayload(word=variant, media=MediaData(), definition=""), config, set()).note["fields"]
        assert fields["Sentence"] == expected_sentence
        assert fields["Translation"] == (translation or "")
        if expected_sentence != SOURCE:
            assert SOURCE_EN in fields["Meaning"]
        path = tmp_path / f"{idx}.json"
        assert write_rich_export(path, [variant], "json") == 1
        record = json.loads(path.read_text(encoding="utf-8"))["records"][0]
        assert record["sentence_translation"] == translation
        assert record["source_sentence"] == SOURCE
        if expected_sentence != SOURCE:
            assert record["source_sentence_translation"] == SOURCE_EN


def test_translates_only_exact_unique_study_text_and_reuses_versioned_cache(monkeypatch, tmp_path):
    calls = []

    class Client:
        def __init__(self, *, cancelled, timeout, max_retries):
            assert not cancelled()
            assert timeout <= 25
            assert max_retries == 0

        def complete(self, _connection, messages):
            payload = json.loads(messages[-1]["content"])
            calls.append(payload)
            assert payload["source_language"] == "de"
            assert payload["translation_language"] == "en"
            assert payload["sentences"] == [{"id": "0", "study_sentence": STUDY}]
            return SimpleNamespace(text=json.dumps({"translations": [{"id": "0", "translation": STUDY_EN}]}))

    monkeypatch.setattr(service, "AIClient", Client)
    path = tmp_path / "cache.sqlite3"
    run_options = options(source_language="de", explanation_language="en")
    got = service.translate_study_examples([STUDY, STUDY], options=run_options, cache=EnrichmentCache(path))
    assert got == {STUDY: STUDY_EN}
    assert service.translate_study_examples([STUDY], options=run_options, cache=EnrichmentCache(path)) == got
    assert len(calls) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_pipeline_adds_study_translation_only_with_opt_in(tmp_path, monkeypatch, enabled):
    def enrich(sentences, options, cache, *, cancelled):
        sentence = sentences[0]
        item = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentence.sentence_id,
                        "sentence_translation": SOURCE_EN,
                        "items": [
                            {
                                "expression": "zum Probeliegen",
                                "category": "collocation",
                                "meaning": "to try lying down",
                                "evidence_ranges": [{"start": 5, "end": 7}],
                            }
                        ],
                    }
                ]
            },
            sentences,
            source_language="de",
        ).sentences[0]
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=sentence.sentence_id,
                    result=item,
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=[],
                )
            ],
            warning_codes=[],
        )

    real_candidate = candidate()
    real_candidate.study_translations = {}
    seen = []

    def translate(texts, **_kwargs):
        seen.extend(texts)
        return {STUDY: STUDY_EN}

    def enrich_from_live_input(sentences, options, cache, *, cancelled):
        real_candidate.sentence_id = sentences[0].sentence_id
        real_candidate.source_spans = ((5, 7),)
        return enrich(sentences, options, cache, cancelled=cancelled)

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich_from_live_input)
    monkeypatch.setattr(pipeline, "learning_candidates", lambda *_, **kw: [real_candidate])
    monkeypatch.setattr(pipeline, "translate_study_examples", translate)
    result = pipeline.enrich_subtitle_entries(
        configured(tmp_path, ai_sentence_translation_enabled=enabled),
        source_key="study-test",
        episode="sample",
        source_language="de",
        entries=[(1, 2, SOURCE)],
        credential_backend=CredentialBackend(),
    )
    assert seen == ([STUDY] if enabled else [])
    assert len(result.candidates) == 1
    assert result.candidates[0].study_translation == (STUDY_EN if enabled else None)


@pytest.mark.parametrize("fail_midway", [False, True])
def test_study_translates_all_bounded_batches_or_keeps_prior_batches_on_failure(
    monkeypatch,
    tmp_path,
    fail_midway,
):
    from anki_miner.services.ai.client import AIError

    texts = [f"Beispiel {idx} fuer Preis." for idx in range(5)]
    calls = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def complete(self, _connection, messages):
            rows = json.loads(messages[-1]["content"])["sentences"]
            calls.append([row["study_sentence"] for row in rows])
            if fail_midway and len(calls) == 2:
                raise AIError("test outage")
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "translations": [
                            {"id": row["id"], "translation": f"EN {row['study_sentence']}"} for row in rows
                        ],
                    }
                )
            )

    monkeypatch.setattr(service, "AIClient", Client)
    path = tmp_path / "cache.sqlite3"
    run_options = options(source_language="de", batch_size=2)
    result = service.translate_study_examples(texts, options=run_options, cache=EnrichmentCache(path))
    assert calls == ([texts[:2], texts[2:4]] if fail_midway else [texts[:2], texts[2:4], texts[4:]])
    assert list(result) == (texts[:2] if fail_midway else texts)
    if not fail_midway:
        reused = service.translate_study_examples(texts, options=run_options, cache=EnrichmentCache(path))
        assert reused == result
        assert len(calls) == 3
