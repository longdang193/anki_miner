"""Native study sentence preparation through the shared interactive media entry point."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from anki_miner.models.curation import PostCurationHandoffDecision
from anki_miner.models.learning_candidate import CandidateOccurrence, LearningCandidate
from anki_miner.orchestration import episode_processor as ep
from anki_miner.presenters import NullPresenter
from anki_miner.services.enrichment.pipeline import EpisodeEnrichment
from anki_miner.services.enrichment.schemas import SentenceResult
from anki_miner.services.enrichment.service import SentenceEnrichment
from tests.conftest import build_processor
from tests.unit._processor_fixtures import make_word

_BAD = "Computer und Zubehör große Auswahl zu günstigen Preisen"
_STUDY = "Computer und Zubehör gibt es zu günstigen Preisen."
_CLEAN = "Ich habe keine Ahnung davon."
_FLAT = "Engagement für Jugendliche Wie soll es nach dem Schulabschluss weitergehen?"
_EXCERPT = "Wie soll es nach dem Schulabschluss weitergehen?"


def _word(surface, source, start):
    offset = source.index(surface)
    return replace(
        make_word(lemma=surface, surface=surface, start_time=start, pos="NOUN"),
        sentence=source, end_time=start + 1, duration=1, surface_start=offset, surface_end=offset + len(surface),
    )


@pytest.mark.parametrize(("audio_only", "outer_kind"), [(False, None), (True, None), (False, "youtube")])
@pytest.mark.parametrize("mode", ["accept", "original", "retry", "skip"])
def test_media_handoff_study_scope_retry_and_original(
    tmp_path, test_config, mock_services, monkeypatch, audio_only, outer_kind, mode
):
    processor = build_processor(
        config=replace(test_config, language="de", ai_enabled=True, merge_incomplete_cues=False),
        **mock_services,
        presenter=NullPresenter(),
    )
    native = [_word("Preisen", _BAD, 1.0), _word("Ahnung", _CLEAN, 3.0), _word("Schulabschluss", _FLAT, 5.0)]
    uncured = _word("Zubehör", "Computer und Zubehör", 7.0)
    native[0].clip_override = (0.5, 2.5)
    native[0].sentence_translation = "source translation"
    raw = [(w.start_time, w.end_time, w.sentence, w.sentence) for w in [*native, uncured]]
    bad_key = raw[0][:3]
    media = tmp_path / ("test.mp3" if audio_only else "test.mkv")
    sub = tmp_path / "test.srt"
    media.touch()
    sub.touch()
    mock_services["subtitle_parser"].parse_subtitle_file.return_value = [*native, uncured]
    mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([*native, uncured], [])
    mock_services["subtitle_parser"].parse_raw_entries_with_source.return_value = raw
    mock_services["anki_service"].get_existing_vocabulary.return_value = set()
    mock_services["anki_service"].create_cards_batch.side_effect = AssertionError("not a live Anki test")
    mock_services["word_filter"].filter_unknown.return_value = [*native, uncured]

    paid = []
    first = SentenceEnrichment("native", SentenceResult("native", "success", (), ()), "miss", study_retry_available=True)

    def fake_enrich(_config, **kwargs):
        paid.append(kwargs)
        if mode == "retry" and len(paid) == 1:
            return EpisodeEnrichment(sentences=(first,), run_id="first", study_retryable_entries={bad_key, raw[1][:3]})
        return EpisodeEnrichment(study_sentences={bad_key: _STUDY}, run_id="first")

    monkeypatch.setattr(ep, "enrich_subtitle_entries", fake_enrich)
    outputs = []
    contexts = []

    def export(_ctx, words, _definitions, **_kwargs):
        outputs.append(list(words))

    monkeypatch.setattr(processor, "_write_learning_export", export)

    def handoff(context):
        if context.stage == "post_native":
            return PostCurationHandoffDecision(
                run_ai_enrichment=mode != "skip", output_mode="export_only", output_selected=mode == "skip",
            )
        contexts.append(context)
        if mode == "retry" and len(contexts) == 1:
            assert context.retryable_native_study_units == context.unresolved_native_study_units == 1
            assert [row.study for row in context.native_study_examples] == [_EXCERPT]
            return PostCurationHandoffDecision(
                output_mode="export_only", output_selected=False, retry_native_study_sentences=True,
                rich_export_path=tmp_path / "draft.json",
                native_use_original_units=(context.native_study_examples[0].unit,),
            )
        if mode == "retry":
            assert context.prior_output_decision.rich_export_path == tmp_path / "draft.json"
            assert context.retryable_native_study_units == 0
            assert context.prior_output_decision.native_use_original_units == (context.native_study_examples[0].unit,)
        assert context.audio_only is audio_only
        assert context.unresolved_native_study_units == 0
        assert {row.study for row in context.native_study_examples} == {_STUDY, _EXCERPT}
        assert all(isinstance(row.unit, str) and row.source_media_available for row in context.native_study_examples)
        return PostCurationHandoffDecision(
            output_mode="export_only",
            native_use_original_units=tuple(row.unit for row in context.native_study_examples) if mode == "original" else (),
        )

    processor.process_episode(
        media, sub, curation_callback=lambda _words: native, handoff_callback=handoff, audio_only=audio_only,
        _outer_kind=outer_kind,
    )
    assert len(paid) == {"skip": 0, "retry": 2}.get(mode, 1)
    if paid:
        assert paid[0]["study_sentence_forms"] == {bad_key: ("Preisen",), raw[1][:3]: ("Ahnung",)}
        assert paid[0]["entries"] == raw[:3]
        assert "retry_study_sentences" not in paid[0]
    if mode == "retry":
        assert paid[1]["retry_study_sentences"] is True
        assert paid[1]["entries"] == paid[0]["entries"]
        assert paid[1]["study_sentence_forms"] == {bad_key: ("Preisen",)}
        assert paid[1]["prior_sentences"] == (first,) and paid[1]["run_id"] == "first"
    assert len(outputs) == 1
    for mined, original, study in zip(outputs[0], native, [_STUDY, None, _EXCERPT], strict=True):
        assert replace(mined, study_sentence=None, study_sentence_source=None) == original
        assert mined.study_sentence == (study if mode in {"accept", "retry"} else None)
        expected_origin = (
            None if study is None or mode == "skip"
            else "original" if mode == "original"
            else "ai" if study == _STUDY else "source_excerpt"
        )
        assert mined.study_sentence_source == expected_origin


def test_full_cue_allows_small_non_target_typo_repair_but_preserves_original():
    source = "Ich habe immernoch Ahnung davon."
    original = _word("Ahnung", source, 1.0)
    words = [original]
    study = ep._MediaNativeStudies()
    key = (original.start_time, original.end_time, source)
    study.select(words, {key}, "de")

    assert study.suspect_units == set()
    assert study.forms == {key: ("Ahnung",)}
    study.accept({key: "Ich habe immer noch Angst davon."}, "de")
    assert not study.suggestions
    repaired = "Ich habe immer noch Ahnung davon."
    study.accept({key: repaired}, "de")
    study.apply(words, (), [], subtitle_file=Path("local.srt"), episode="test")
    assert words[0].study_sentence == repaired
    assert words[0].study_sentence_source == "ai"
    assert replace(words[0], study_sentence=None, study_sentence_source=None) == original


def test_media_original_switch_applies_only_to_exact_chosen_auto_occurrence(tmp_path):
    native = _word("Preisen", _BAD, 1.0)
    key = (native.start_time, native.end_time, _BAD)
    subtitle = tmp_path / "test.srt"
    exact = CandidateOccurrence(
        source=str(subtitle), episode="test", sentence_id="one",
        source_sentence=_BAD, source_spans=((3, 5),), cue_start=1.0, cue_end=2.0,
    )
    candidate = LearningCandidate(
        kind="phrase", canonical_expression="zu günstigen Preisen", surface="zu günstigen Preisen",
        category="collocation", source=exact.source, episode=exact.episode,
        sentence_id=exact.sentence_id, source_sentence=exact.source_sentence,
        source_spans=exact.source_spans, cue_start=exact.cue_start, cue_end=exact.cue_end,
        study_sentence=_STUDY, study_sentence_source="ai", occurrences=[exact], extraction_method="ai",
    )
    invalid = [
        replace(candidate, study_sentence_source="manual"),
        replace(candidate, source="unrelated.srt"),
        replace(candidate, cue_start=99.0),
        replace(candidate, occurrences=[replace(exact, sentence_id="unproven")]),
        replace(candidate, occurrences=[exact, exact]),
    ]
    reviewed = [candidate, *invalid]
    words = [native]
    state = ep._MediaNativeStudies()
    state.select(words, {key}, "de")
    state.accept({key: _STUDY}, "de")
    state.apply(words, (state.unit(key),), reviewed, subtitle_file=subtitle, episode="test")

    assert words[0].study_sentence is None and words[0].study_sentence_source == "original"
    assert reviewed[0] == replace(candidate, study_sentence=None, study_sentence_source="original")
    assert reviewed[0].occurrences == [exact]
    assert reviewed[1:] == invalid
