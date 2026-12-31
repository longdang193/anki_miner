"""AI candidate media uses the selected occurrence and the shared batch extractor."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from anki_miner.models import CardPayload, MediaData
from anki_miner.models.learning_candidate import CandidateOccurrence, LearningCandidate
from anki_miner.orchestration.episode_processor import PostCurationHandoffDecision, _EpisodeContext
from anki_miner.presenters import NullPresenter
from anki_miner.services.anki_note_builder import build_note
from anki_miner.services.anki_service import AnkiService
from anki_miner.services.candidate_matching import DuplicateCheck, DuplicateCheckStatus
from tests.conftest import build_processor


def _candidate(expression: str, video: Path | None, start: float | None, end: float | None) -> LearningCandidate:
    earlier = CandidateOccurrence(
        source_sentence="Earlier line",
        cue_start=1.0,
        cue_end=2.0,
        video_file=video,
    )
    representative = CandidateOccurrence(
        source_sentence="Selected line",
        cue_start=start,
        cue_end=end,
        video_file=video,
    )
    return LearningCandidate(
        kind="phrase",
        canonical_expression=expression,
        surface=expression,
        category="phrase",
        source_sentence="Selected line",
        cue_start=start,
        cue_end=end,
        extraction_method="ai",
        occurrences=[earlier, representative],
    )


def _context(video: Path) -> _EpisodeContext:
    return _EpisodeContext(
        start_time=0.0,
        video_file_str=str(video),
        subtitle_file_str="episode.ass",
        episode_name="episode",
        series_name="series",
        source_label="series / episode",
    )


def test_ai_media_batches_selected_occurrence_windows_and_attaches_partial_success(
    test_config, mock_services, tmp_path
):
    video = tmp_path / "episode.mkv"
    video.touch()
    processor = build_processor(config=test_config, **mock_services, presenter=NullPresenter())
    candidates = [_candidate("one phrase", video, 10.0, 12.0), _candidate("another phrase", video, 10.0, 12.0)]
    mock_services["anki_service"].match_existing_candidates.return_value = [
        DuplicateCheck(DuplicateCheckStatus.NO_MATCH),
        DuplicateCheck(DuplicateCheckStatus.NO_MATCH),
    ]

    def extract(source, words, *args, **kwargs):
        assert source == video
        assert len(words) == 2
        assert {(word.start_time, word.end_time, word.sentence) for word in words} == {(10.0, 12.0, "Selected line")}
        assert kwargs["keep_partial"] is True
        assert kwargs["audio_track_override"] is None
        assert kwargs["audio_only"] is False
        screenshot = tmp_path / "selected.jpg"
        screenshot.write_bytes(b"jpg")
        audio = tmp_path / "selected.mp3"
        audio.write_bytes(b"mp3")
        return [
            (
                words[0],
                MediaData(
                    screenshot_path=screenshot,
                    screenshot_filename=screenshot.name,
                    audio_path=audio,
                    audio_filename=audio.name,
                ),
            )
        ]

    mock_services["media_extractor"].extract_media_batch.side_effect = extract
    payloads = [CardPayload(candidate, MediaData(), "") for candidate in candidates]

    temp_folder = processor._prepare_ai_candidate_media(_context(video), payloads, None)

    assert temp_folder is not None
    assert mock_services["media_extractor"].extract_media_batch.call_count == 1
    assert payloads[0].media.screenshot_path == tmp_path / "selected.jpg"
    assert payloads[0].media.audio_path == tmp_path / "selected.mp3"
    assert payloads[1].media.screenshot_path is None
    shutil.rmtree(temp_folder, ignore_errors=True)


def test_representative_occurrence_overrides_stale_candidate_sentence_timing_and_video(
    test_config, mock_services, tmp_path
):
    stale_video = tmp_path / "stale.mkv"
    selected_video = tmp_path / "selected.mkv"
    stale_video.touch()
    selected_video.touch()
    processor = build_processor(config=test_config, **mock_services, presenter=NullPresenter())
    candidate = LearningCandidate(
        kind="phrase",
        canonical_expression="selected phrase",
        surface="selected phrase",
        category="phrase",
        source_sentence="Stale flat sentence",
        cue_start=2.0,
        cue_end=3.0,
        extraction_method="ai",
        video_file=stale_video,
        occurrences=[
            CandidateOccurrence(
                source_sentence="Chosen occurrence sentence",
                cue_start=20.0,
                cue_end=22.5,
                video_file=selected_video,
            )
        ],
    )
    mock_services["anki_service"].match_existing_candidates.return_value = [
        DuplicateCheck(DuplicateCheckStatus.NO_MATCH),
    ]

    def extract(source, words, *_args, **_kwargs):
        assert source == selected_video
        assert len(words) == 1
        assert words[0].start_time == 20.0
        assert words[0].end_time == 22.5
        assert words[0].sentence == "Chosen occurrence sentence"
        return []

    mock_services["media_extractor"].extract_media_batch.side_effect = extract
    payload = CardPayload(candidate, MediaData(), "")

    temp_folder = processor._prepare_ai_candidate_media(_context(stale_video), [payload], None)

    assert temp_folder is not None
    mock_services["media_extractor"].extract_media_batch.assert_called_once()
    shutil.rmtree(temp_folder, ignore_errors=True)


def test_duplicate_candidates_and_missing_timing_do_not_trigger_extraction(test_config, mock_services, tmp_path):
    video = tmp_path / "episode.mkv"
    processor = build_processor(config=test_config, **mock_services, presenter=NullPresenter())
    duplicate = _candidate("already there", video, 10.0, 12.0)
    no_timing = _candidate("no timing", video, None, None)
    mock_services["anki_service"].match_existing_candidates.return_value = [
        DuplicateCheck(DuplicateCheckStatus.MATCH),
        DuplicateCheck(DuplicateCheckStatus.NO_MATCH),
    ]
    payloads = [CardPayload(duplicate, MediaData(), ""), CardPayload(no_timing, MediaData(), "")]

    temp_folder = processor._prepare_ai_candidate_media(_context(video), payloads, None)

    assert temp_folder is None
    mock_services["media_extractor"].extract_media_batch.assert_not_called()
    assert [payload.word.canonical_expression for payload in payloads] == ["already there", "no timing"]


def test_different_study_sentence_skips_anki_source_media_preparation(test_config, mock_services, tmp_path):
    video = tmp_path / "episode.mkv"
    video.touch()
    processor = build_processor(config=test_config, **mock_services, presenter=NullPresenter())
    candidate = replace(_candidate("one phrase", video, 10.0, 12.0), study_sentence="Use one phrase every day.")
    payloads = [CardPayload(candidate, MediaData(), "")]

    assert processor._prepare_ai_candidate_media(_context(video), payloads, None) is None
    mock_services["anki_service"].match_existing_candidates.assert_not_called()
    mock_services["media_extractor"].extract_media_batch.assert_not_called()
    assert payloads[0].expected_source_media == ()
    assert payloads[0].word is candidate
    assert payloads[0].word.source_sentence == "Selected line"


def test_missing_source_video_keeps_text_candidate_without_extraction(test_config, mock_services, tmp_path):
    video = tmp_path / "not-downloaded.mkv"
    processor = build_processor(config=test_config, **mock_services, presenter=NullPresenter())
    candidate = _candidate("keep without video", video, 10.0, 12.0)
    mock_services["anki_service"].match_existing_candidates.return_value = [
        DuplicateCheck(DuplicateCheckStatus.NO_MATCH),
    ]
    payload = CardPayload(candidate, MediaData(), "")

    temp_folder = processor._prepare_ai_candidate_media(_context(video), [payload], None)

    assert temp_folder is None
    mock_services["media_extractor"].extract_media_batch.assert_not_called()
    assert payload.word is candidate


def test_duplicate_probe_failure_preserves_candidate_and_skips_optional_media(test_config, mock_services, tmp_path):
    video = tmp_path / "episode.mkv"
    processor = build_processor(config=test_config, **mock_services, presenter=NullPresenter())
    candidate = _candidate("keep text", video, 10.0, 12.0)
    mock_services["anki_service"].match_existing_candidates.side_effect = RuntimeError("probe failed")
    payload = CardPayload(candidate, MediaData(), "")

    temp_folder = processor._prepare_ai_candidate_media(_context(video), [payload], None)

    assert temp_folder is None
    mock_services["media_extractor"].extract_media_batch.assert_not_called()
    assert payload.word is candidate
    assert payload.media.screenshot_path is None


def test_duplicate_probe_uses_deck_scope_when_duplicate_cards_are_allowed(
    test_config, mock_services, tmp_path, monkeypatch
):
    video = tmp_path / "episode.mkv"
    video.touch()
    config = replace(
        test_config,
        allow_duplicate_cards=True,
        anki_deck_name="Target",
        anki_note_type="Basic",
        anki_fields={**test_config.anki_fields, "word": "Expression"},
    )
    service = AnkiService(config)
    queries = []
    monkeypatch.setattr(service, "note_type_field_names", lambda _note_type: {"Expression"})
    monkeypatch.setattr(service, "_find_note_ids", lambda query: queries.append(query) or [])
    processor = build_processor(config=config, **{**mock_services, "anki_service": service}, presenter=NullPresenter())
    candidate = _candidate("allowed in another deck", video, 10.0, 12.0)
    payload = CardPayload(candidate, MediaData(), "")
    mock_services["media_extractor"].extract_media_batch.return_value = []

    processor._prepare_ai_candidate_media(_context(video), [payload], None)

    assert queries == ['note:"Basic" deck:"Target" -deck:"Target::*"']
    mock_services["media_extractor"].extract_media_batch.assert_called_once()


def test_resumed_candidate_delivery_cancels_media_extraction_before_anki_writes(
    test_config, mock_services, tmp_path, monkeypatch
):
    video = tmp_path / "episode.mkv"
    video.touch()
    config = replace(test_config, media_temp_folder=tmp_path / "media-temp")
    processor = build_processor(config=config, **mock_services, presenter=NullPresenter())
    anki_service = AnkiService(config)
    monkeypatch.setattr(anki_service, "_ordered_note_type_field_names", lambda _note_type: ["word"])
    monkeypatch.setattr(
        anki_service,
        "match_existing_candidates",
        lambda candidates, _fields: [DuplicateCheck(DuplicateCheckStatus.NO_MATCH) for _ in candidates],
    )
    write_probes = {
        method_name: Mock(side_effect=AssertionError(f"unsafe Anki side effect: {method_name}"))
        for method_name in (
            "_probe_duplicates",
            "_store_media_files_batch",
            "_upload_dict_media_batch",
            "_submit_add_notes",
            "_save_candidate_add_snapshots",
        )
    }
    for method_name, spy in write_probes.items():
        monkeypatch.setattr(anki_service, method_name, spy)
    processor.anki_service = anki_service
    candidate = _candidate("cancel resumed delivery", video, 10.0, 12.0)
    state = {"cancelled": False}

    def extract(_video, words, *_args, **kwargs):
        state["cancelled"] = True
        assert kwargs["cancelled_check"]() is True
        return []

    mock_services["media_extractor"].extract_media_batch.side_effect = extract
    monkeypatch.setattr(processor, "_preflight_card_target", lambda: None)

    result = processor.deliver_candidates_for_handoff(
        [candidate],
        PostCurationHandoffDecision(output_mode="anki_only"),
        subtitle_file=tmp_path / "episode.ass",
        video_file=video,
        cancelled_check=lambda: state["cancelled"],
    )

    assert result.cards_created == 0
    assert mock_services["media_extractor"].extract_media_batch.call_count == 1
    for spy in write_probes.values():
        spy.assert_not_called()


def test_candidate_source_position_uses_representative_timing_through_note_rendering(
    test_config, mock_services, tmp_path
):
    config = replace(
        test_config,
        anki_fields={**test_config.anki_fields, "picture": "", "audio": "", "source": "Source"},
    )
    processor = build_processor(config=config, **mock_services, presenter=NullPresenter())
    candidate = LearningCandidate(
        kind="phrase",
        canonical_expression="representative position",
        surface="representative position",
        category="phrase",
        extraction_method="ai",
        cue_start=2.0,
        cue_end=3.0,
        occurrences=[
            CandidateOccurrence(
                source_sentence="Selected sentence",
                cue_start=20.0,
                cue_end=22.0,
            )
        ],
    )
    ctx = _context(tmp_path / "episode.mkv")

    processor._phase5_create(ctx, [], [], [], [], None, candidates=[candidate])

    payload = mock_services["anki_service"].create_cards_batch.call_args.args[0][0]
    rendered = build_note(payload, config, set()).note["fields"]
    assert rendered["Source"] == "series / episode @ 00:00:20"


def test_resumed_anki_delivery_uses_original_video_track_and_audio_only_setting(test_config, mock_services, tmp_path):
    video = tmp_path / "episode.mkv"
    video.touch()
    config = replace(test_config, screenshot_animated=True, screenshot_animated_format="avif")
    processor = build_processor(config=config, **mock_services, presenter=NullPresenter())
    candidate = _candidate("resumed phrase", video, 10.0, 12.0)
    candidate.curation_state = "accepted"
    mock_services["anki_service"].match_existing_candidates.return_value = [
        DuplicateCheck(DuplicateCheckStatus.NO_MATCH),
    ]
    mock_services["anki_service"].create_cards_batch.return_value = [99]
    audio = tmp_path / "resumed.mp3"
    audio.write_bytes(b"audio")
    mock_services["media_extractor"].extract_media_batch.side_effect = lambda _video, words, *_a, **_kw: [
        (words[0], MediaData(audio_path=audio, audio_filename=audio.name))
    ]

    result = processor.deliver_candidates_for_handoff(
        [candidate],
        PostCurationHandoffDecision(output_mode="anki_only"),
        subtitle_file=tmp_path / "episode.ass",
        video_file=video,
        audio_track_override=2,
        audio_only=True,
    )

    assert result.card_ids == [99]
    kwargs = mock_services["media_extractor"].extract_media_batch.call_args.kwargs
    assert kwargs["audio_track_override"] == 2
    assert kwargs["audio_only"] is True
    assert kwargs["animated_format"] is None
    submitted = mock_services["anki_service"].create_cards_batch.call_args.args[0]
    assert submitted[0].media.audio_path == audio


def test_export_only_resumed_delivery_skips_ai_media_preparation(test_config, mock_services, tmp_path):
    video = tmp_path / "episode.mkv"
    video.touch()
    processor = build_processor(config=test_config, **mock_services, presenter=NullPresenter())
    candidate = _candidate("export only phrase", video, 10.0, 12.0)
    candidate.curation_state = "accepted"

    result = processor.deliver_candidates_for_handoff(
        [candidate],
        PostCurationHandoffDecision(output_mode="export_only", rich_export_path=tmp_path / "out.md"),
        subtitle_file=tmp_path / "episode.ass",
        video_file=video,
    )

    assert result.cards_created == 0
    mock_services["media_extractor"].extract_media_batch.assert_not_called()
    mock_services["anki_service"].create_cards_batch.assert_not_called()


def test_ai_media_uses_resolved_animated_screenshot_format(test_config, mock_services, tmp_path):
    video = tmp_path / "episode.mkv"
    video.touch()
    config = replace(test_config, screenshot_animated=True, screenshot_animated_format="avif")
    processor = build_processor(config=config, **mock_services, presenter=NullPresenter())
    mock_services["media_extractor"].resolve_animated_format.return_value = "webp"
    mock_services["anki_service"].match_existing_candidates.return_value = [
        DuplicateCheck(DuplicateCheckStatus.NO_MATCH),
    ]
    candidate = _candidate("animated screenshot", video, 10.0, 12.0)
    payload = CardPayload(candidate, MediaData(), "")
    mock_services["media_extractor"].extract_media_batch.return_value = []

    temp_folder = processor._prepare_ai_candidate_media(_context(video), [payload], None)

    assert temp_folder is not None
    assert mock_services["media_extractor"].extract_media_batch.call_args.kwargs["animated_format"] == "webp"
    shutil.rmtree(temp_folder, ignore_errors=True)


@pytest.mark.parametrize(("keep_temp", "preserve_folder"), [(False, False), (True, True)])
def test_cancellation_during_ai_media_preparation_skips_anki_writes_and_obeys_temp_policy(
    test_config, mock_services, tmp_path, monkeypatch, keep_temp, preserve_folder
):
    video = tmp_path / "episode.mkv"
    video.touch()
    config = replace(test_config, media_temp_folder=tmp_path / "media-temp")
    if keep_temp:
        monkeypatch.setenv("ANKI_MINER_KEEP_TEMP", "1")
    else:
        monkeypatch.delenv("ANKI_MINER_KEEP_TEMP", raising=False)
    processor = build_processor(config=config, **mock_services, presenter=NullPresenter())
    anki_service = AnkiService(config)
    monkeypatch.setattr(anki_service, "_ordered_note_type_field_names", lambda _note_type: ["word"])
    monkeypatch.setattr(
        anki_service,
        "match_existing_candidates",
        lambda candidates, _fields: [DuplicateCheck(DuplicateCheckStatus.NO_MATCH) for _ in candidates],
    )
    write_probes = {
        method_name: Mock(side_effect=AssertionError(f"unsafe Anki side effect: {method_name}"))
        for method_name in (
            "_probe_duplicates",
            "_store_media_files_batch",
            "_upload_dict_media_batch",
            "_submit_add_notes",
            "_save_candidate_add_snapshots",
        )
    }
    for method_name, spy in write_probes.items():
        monkeypatch.setattr(anki_service, method_name, spy)
    processor.anki_service = anki_service

    candidate = _candidate("cancel me", video, 10.0, 12.0)
    extraction_temp: dict[str, Path] = {}

    def extract(_video, words, *_args, **kwargs):
        folder = kwargs["temp_folder"]
        artifact = folder / "interrupted.mp3"
        artifact.write_bytes(b"partial media")
        extraction_temp["folder"] = folder
        extraction_temp["artifact"] = artifact
        processor.cancel()
        assert kwargs["cancelled_check"]() is True
        return []

    mock_services["media_extractor"].extract_media_batch.side_effect = extract
    ctx = _context(video)

    cards_created, note_ids, _mined = processor._phase5_create(
        ctx,
        [],
        [],
        [],
        [],
        None,
        candidates=[candidate],
    )

    assert (cards_created, note_ids) == (0, [])
    assert extraction_temp["folder"].exists() is preserve_folder
    assert extraction_temp["artifact"].exists() is preserve_folder
    if preserve_folder:
        assert config.media_temp_folder in extraction_temp["folder"].parents
    for spy in write_probes.values():
        spy.assert_not_called()


def _real_anki_delivery(test_config, mock_services, monkeypatch):
    config = replace(
        test_config,
        anki_fields={**test_config.anki_fields, "word": "Expression", "picture": "Picture", "audio": "SentenceAudio"},
    )
    anki = AnkiService(config)
    monkeypatch.setattr(
        anki, "_ordered_note_type_field_names", lambda _note_type: ["Expression", "Picture", "SentenceAudio"]
    )
    monkeypatch.setattr(anki, "_reconcile_candidate_add", lambda _candidate: ("new", None))
    monkeypatch.setattr(anki, "_save_candidate_add_snapshots", Mock())
    monkeypatch.setattr(anki, "_upload_dict_media_batch", Mock())
    monkeypatch.setattr(
        anki,
        "match_existing_candidates",
        lambda candidates, _fields: [
            DuplicateCheck(
                DuplicateCheckStatus.MATCH
                if candidate.canonical_expression == "existing"
                else DuplicateCheckStatus.NO_MATCH
            )
            for candidate in candidates
        ],
    )
    monkeypatch.setattr(
        anki, "_probe_duplicates", lambda notes: [note["fields"]["Expression"] == "existing" for note in notes]
    )
    submitted = Mock(side_effect=lambda notes: list(range(1, len(notes) + 1)))
    monkeypatch.setattr(anki, "_submit_add_notes", submitted)
    processor = build_processor(config=config, **{**mock_services, "anki_service": anki}, presenter=Mock())
    monkeypatch.setattr(processor, "_preflight_card_target", Mock())
    return processor, anki, submitted


def test_new_ai_notes_surface_missing_extraction_and_store_failures_without_bad_references(
    test_config, mock_services, tmp_path, monkeypatch
):
    video = tmp_path / "source.mkv"
    video.write_bytes(b"fixture")
    missing_video = tmp_path / "missing.mkv"
    candidates = [
        _candidate("existing", video, 10.0, 12.0),
        _candidate("missing timing", video, None, None),
        _candidate("missing video", missing_video, 10.0, 12.0),
        _candidate("partial", video, 10.0, 12.0),
    ]
    processor, anki, submitted = _real_anki_delivery(test_config, mock_services, monkeypatch)
    screenshot = tmp_path / "empty.jpg"
    screenshot.touch()
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"fixture")

    def extract(_video, words, *_args, **_kwargs):
        assert [word.surface for word in words] == ["partial"]
        return [(words[0], MediaData(screenshot, audio, screenshot.name, audio.name))]

    def store(batch):
        assert all(item.media.screenshot_path is None for item in batch)
        assert [item.media.audio_path for item in batch if item.media.audio_path] == [audio]
        anki.last_media_store_failures = 1
        return set()

    mock_services["media_extractor"].extract_media_batch.side_effect = extract
    monkeypatch.setattr(anki._media_store, "store_by_path_only", Mock(return_value={}))
    monkeypatch.setattr(anki, "_store_media_files_batch", store)
    result = processor.deliver_candidates_for_handoff(
        candidates,
        PostCurationHandoffDecision(output_mode="anki_only"),
        subtitle_file=tmp_path / "source.ass",
        video_file=video,
    )

    assert result.card_ids == [1, 2, 3]
    assert not result.success
    assert anki.last_missing_candidate_media == 6
    assert any("6 requested media field(s)" in error and "before retrying" in error for error in result.errors)
    assert all(
        not note["fields"]["Picture"] and not note["fields"]["SentenceAudio"] for note in submitted.call_args.args[0]
    )


@pytest.mark.parametrize(("with_video", "by_path"), [(False, False), (True, False), (True, True)])
def test_text_and_audio_only_handoffs_do_not_require_screenshot(
    test_config, mock_services, tmp_path, monkeypatch, with_video, by_path
):
    video = tmp_path / "source.mkv" if with_video else None
    if video is not None:
        video.write_bytes(b"fixture")
    processor, anki, submitted = _real_anki_delivery(test_config, mock_services, monkeypatch)
    candidate = _candidate("new phrase", video, 10.0, 12.0)
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"fixture")
    extract = mock_services["media_extractor"].extract_media_batch
    extract.side_effect = lambda _video, words, *_args, **_kwargs: [
        (words[0], MediaData(audio_path=audio, audio_filename=audio.name))
    ]
    monkeypatch.setattr(
        anki._media_store, "store_by_path_only", Mock(return_value={audio.name: audio.name} if by_path else {})
    )
    monkeypatch.setattr(anki, "_store_media_files_batch", Mock(return_value={audio.name}))
    result = processor.deliver_candidates_for_handoff(
        [candidate],
        PostCurationHandoffDecision(output_mode="anki_only"),
        subtitle_file=tmp_path / "source.ass",
        video_file=video,
        audio_only=with_video,
    )

    assert result.card_ids == [1] and result.success
    assert anki.last_missing_candidate_media == 0
    note = submitted.call_args.args[0][0]
    fields = note["fields"]
    assert fields["Picture"] == ""
    if with_video:
        assert extract.call_args.kwargs["include_screenshot"] is False
        if by_path:
            assert note["audio"][0]["fields"] == ["SentenceAudio"]
            assert fields["SentenceAudio"] == ""
        else:
            assert fields["SentenceAudio"] == "[sound:clip.mp3]"
    else:
        extract.assert_not_called()
        assert fields["SentenceAudio"] == ""


def test_video_handoff_with_lost_reference_reports_missing_requested_media(
    test_config, mock_services, tmp_path, monkeypatch
):
    processor, anki, submitted = _real_anki_delivery(test_config, mock_services, monkeypatch)
    candidate = _candidate("new phrase", None, 10.0, 12.0)

    result = processor.deliver_candidates_for_handoff(
        [candidate],
        PostCurationHandoffDecision(output_mode="anki_only"),
        subtitle_file=tmp_path / "source.ass",
        video_source_expected=True,
    )

    assert result.card_ids == [1]
    assert not result.success
    assert anki.last_missing_candidate_media == 2
    assert any("2 requested media field(s)" in error for error in result.errors)
    fields = submitted.call_args.args[0][0]["fields"]
    assert fields["Picture"] == fields["SentenceAudio"] == ""
    mock_services["media_extractor"].extract_media_batch.assert_not_called()
