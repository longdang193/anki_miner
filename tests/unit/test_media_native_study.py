"""Native media cards preserve original sentence and clip through interactive enrichment."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from anki_miner.models.curation import PostCurationHandoffDecision
from anki_miner.orchestration import episode_processor as ep
from anki_miner.presenters import NullPresenter
from anki_miner.services.enrichment import pipeline
from anki_miner.services.enrichment.pipeline import EpisodeEnrichment
from anki_miner.services.enrichment.schemas import SentenceResult
from anki_miner.services.enrichment.service import SentenceEnrichment
from tests.conftest import build_processor
from tests.unit._processor_fixtures import make_word

_BAD = "Computer und Zubehör große Auswahl zu günstigen Preisen"
_STUDY = "Computer und Zubehör gibt es zu günstigen Preisen."
_CLEAN = "Ich habe keine Ahnung davon."


def _word(surface, source, start):
    offset = source.index(surface)
    return replace(
        make_word(lemma=surface, surface=surface, start_time=start, pos="NOUN"),
        sentence=source,
        end_time=start + 1,
        duration=1,
        surface_start=offset,
        surface_end=offset + len(surface),
    )


@pytest.mark.parametrize(("audio_only", "outer_kind"), [(False, None), (True, None), (False, "youtube")])
@pytest.mark.parametrize("enrich", [True, False])
def test_media_handoff_keeps_source_sentence_and_clip(
    tmp_path, test_config, mock_services, monkeypatch, audio_only, outer_kind, enrich
):
    processor = build_processor(
        config=replace(test_config, language="de", ai_enabled=True, merge_incomplete_cues=False),
        **mock_services,
        presenter=NullPresenter(),
    )
    native = [_word("Preisen", _BAD, 1.0), _word("Ahnung", _CLEAN, 3.0)]
    native[0].clip_override = (0.5, 2.5)
    native[0].sentence_translation = "source translation"
    raw = [(w.start_time, w.end_time, w.sentence, w.sentence) for w in native]
    bad_key = raw[0][:3]
    media = tmp_path / ("test.mp3" if audio_only else "test.mkv")
    sub = tmp_path / "test.srt"
    media.touch()
    sub.touch()
    mock_services["subtitle_parser"].parse_subtitle_file.return_value = native
    mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = (native, [])
    mock_services["subtitle_parser"].parse_raw_entries_with_source.return_value = raw
    mock_services["anki_service"].get_existing_vocabulary.return_value = set()
    mock_services["anki_service"].create_cards_batch.side_effect = AssertionError("not a live Anki test")
    mock_services["word_filter"].filter_unknown.return_value = native

    paid, outputs, contexts = [], [], []

    def fake_enrich(_config, **kwargs):
        paid.append(kwargs)
        return EpisodeEnrichment(
            study_sentences={bad_key: _STUDY},
            study_retryable_entries={bad_key},
            run_id="first",
            media_source_translations={raw[1][:3]: ("Exact cue translation", "ai")},
        )

    monkeypatch.setattr(ep, "enrich_subtitle_entries", fake_enrich)
    monkeypatch.setattr(processor, "_write_learning_export", lambda _ctx, words, _defs, **_: outputs.extend(words))

    def handoff(context):
        if context.stage == "post_native":
            return PostCurationHandoffDecision(
                run_ai_enrichment=enrich,
                output_mode="export_only",
                output_selected=not enrich,
            )
        contexts.append(context)
        assert context.audio_only is audio_only
        assert not context.native_study_examples
        assert context.unresolved_native_study_units == context.retryable_native_study_units == 0
        return PostCurationHandoffDecision(output_mode="export_only")

    processor.process_episode(
        media,
        sub,
        curation_callback=lambda _words: native,
        handoff_callback=handoff,
        audio_only=audio_only,
        _outer_kind=outer_kind,
    )

    assert len(paid) == len(contexts) == int(enrich)
    if paid:
        assert paid[0]["media_verbatim"] is True
        assert "study_sentence_forms" not in paid[0]
    assert len(outputs) == len(native)
    assert outputs[0] == native[0]
    assert not outputs[1].study_sentence
    assert outputs[1].sentence == _CLEAN
    assert (outputs[1].sentence_translation or "") == ("Exact cue translation" if enrich else "")


@pytest.mark.parametrize("audio_only", [False, True])
@pytest.mark.parametrize("mode", ["selected", "fragment", "all", "offline"])
def test_merged_enrichment_keeps_each_original_clip_and_uses_one_unit(
    tmp_path,
    test_config,
    mock_services,
    monkeypatch,
    audio_only,
    mode,
):
    processor = build_processor(
        config=replace(
            test_config,
            language="de",
            ai_enabled=True,
            merge_incomplete_cues=True,
            ai_provider="openai",
            ai_default_model="synthetic",
            ai_provider_base_urls={"openai": "https://example.test/v1"},
            ai_cache_enabled=False,
        ),
        **mock_services,
        presenter=NullPresenter(),
    )
    native = [_word("Computer", "Wir verkaufen Computer", 1.0), _word("Preisen", "zu günstigen Preisen.", 2.2)]
    other = _word("Ahnung", _CLEAN, 7.0)
    native[1].clip_override = (2.1, 3.4)
    native[0].sentence_translation = "source translation"
    raw = [(w.start_time, w.end_time, w.sentence, w.sentence) for w in [*native, other]]
    media = tmp_path / ("test.mp3" if audio_only else "test.mkv")
    sub = tmp_path / "test.srt"
    media.touch()
    sub.touch()
    mock_services["subtitle_parser"].parse_subtitle_file.return_value = [*native, other]
    mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([*native, other], [])
    mock_services["subtitle_parser"].parse_raw_entries_with_source.return_value = raw
    mock_services["anki_service"].get_existing_vocabulary.return_value = set()
    mock_services["anki_service"].create_cards_batch.side_effect = AssertionError("not a live Anki test")
    mock_services["word_filter"].filter_unknown.return_value = [*native, other]
    monkeypatch.setattr(
        pipeline,
        "OSKeyringCredentialBackend",
        lambda: SimpleNamespace(get_api_key=lambda _: "" if mode == "offline" else "test"),
    )

    merged = "Wir verkaufen Computer zu günstigen Preisen."
    repair = "Wir verkaufen hier Computer zu günstigen Preisen."
    if mode == "fragment":
        # Incomplete authentic text may be analyzed, but never rewritten.
        native[1].sentence = native[1].sentence[:-1]
        raw[1] = (native[1].start_time, native[1].end_time, native[1].sentence, native[1].sentence)
        merged = merged[:-1]
    paid = []

    def enrich(sentences, _options, _cache, **kwargs):
        paid.append((list(sentences), kwargs))
        outcomes = [
            SentenceEnrichment(
                sentence.sentence_id,
                SentenceResult(
                    sentence.sentence_id,
                    "success",
                    (),
                    (),
                    study_sentence=repair,
                ),
                "uncached",
                study_retry_available=True,
            )
            for sentence in sentences
        ]
        return SimpleNamespace(sentences=outcomes, warning_codes=[], state="completed")

    monkeypatch.setattr(pipeline, "enrich_sentences", enrich)
    outputs = []
    output_contexts = []
    monkeypatch.setattr(processor, "_write_learning_export", lambda _ctx, words, _defs, **_: outputs.extend(words))

    def handoff(context):
        if context.stage == "post_native":
            return PostCurationHandoffDecision(
                run_ai_enrichment=True,
                ai_sentence_scope="all" if mode == "all" else "with_unknown",
                output_mode="export_only",
                output_selected=False,
            )
        output_contexts.append(context)
        assert context.unresolved_native_study_units == context.retryable_native_study_units == 0
        assert not context.native_study_examples
        return PostCurationHandoffDecision(output_mode="export_only")

    processor.process_episode(
        media, sub, curation_callback=lambda _words: native, handoff_callback=handoff, audio_only=audio_only
    )

    assert len(paid) == int(mode != "offline")
    if paid:
        assert [sentence.text for sentence in paid[0][0]] == [merged, *([_CLEAN] if mode == "all" else [])]
        assert all(not sentence.study_sentence_forms for sentence in paid[0][0])
        assert not paid[0][1].get("retry_study_sentences")
    assert outputs == native


def test_merged_study_binding_does_not_assign_overlapping_or_duplicate_source_cues():
    entries = [(1.0, 2.0, "Alpha"), (2.1, 3.0, "Beta"), (3.1, 4.0, "Gamma")]
    left = (1.0, 3.0, "Alpha Beta")
    right = (2.1, 4.0, "Beta Gamma")
    bindings = pipeline._exact_study_cue_bindings(
        entries,
        [(left, ((0, 0, 5), (1, 6, 10))), (right, ((1, 0, 4), (2, 5, 10)))],
    )
    assert bindings == {entries[0]: (left, 0), entries[2]: (right, 5)}
    assert not pipeline._exact_study_cue_bindings(
        [entries[0], entries[0]],
        [((1.0, 2.0, "Alpha Alpha"), ((0, 0, 5), (1, 6, 11)))],
    )
