"""Rich export media is local, complete, and independent of Anki writes."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from unittest.mock import Mock

import pytest

from anki_miner.models.export import RichExportPolicy
from anki_miner.models.learning_candidate import CandidateOccurrence, LearningCandidate
from anki_miner.models.media import MediaData
from anki_miner.services.rich_export_media import export_with_selected_media


def _candidate(expression: str, video: Path | None, start: float | None = 1.0) -> LearningCandidate:
    chosen = CandidateOccurrence(
        source_sentence="Chosen subtitle.",
        cue_start=start,
        cue_end=3.0 if start is not None else None,
        video_file=video,
    )
    return LearningCandidate(
        kind="phrase",
        canonical_expression=expression,
        surface=expression,
        category="collocation",
        source_sentence=chosen.source_sentence,
        cue_start=chosen.cue_start,
        cue_end=chosen.cue_end,
        occurrences=[CandidateOccurrence(source_sentence="Other subtitle.", cue_start=8.0, cue_end=9.0), chosen],
        extraction_method="ai",
    )


def _extract(source, words, _progress, *, temp_folder, include_screenshot, include_audio, **kwargs):
    assert source.is_file()
    assert kwargs["keep_partial"] is True
    assert {word.start_time for word in words} <= {1.0, 2.0}
    results = []
    for index, word in enumerate(words):
        audio = temp_folder / f"clip-{index}.mp3" if include_audio else None
        image = temp_folder / f"frame-{index}.png" if include_screenshot else None
        if audio:
            audio.write_bytes(b"synthetic audio")
        if image:
            image.write_bytes(b"synthetic screenshot")
        results.append((word, MediaData(audio_path=audio, screenshot_path=image)))
    return results


@pytest.mark.parametrize(("format_name", "suffix"), [("json", "json"), ("csv", "csv"), ("markdown", "md")])
def test_export_all_candidates_reference_durable_media_and_share_cue_windows(tmp_path, format_name, suffix):
    video = tmp_path / "synthetic.mp4"
    video.touch()
    candidates = [_candidate("first", video), _candidate("second", video), _candidate("third", video, 2.0)]
    extractor = Mock(extract_media_batch=Mock(side_effect=_extract))
    target = tmp_path / f"export.{suffix}"

    outcome = export_with_selected_media(
        target, candidates, format=format_name, fields=("expression", "audio", "screenshot"), extractor=extractor
    )

    assert outcome.status == "succeeded"
    assert outcome.expected_count == outcome.published_count == 3
    assert extractor.extract_media_batch.call_count == 1
    assert len(extractor.extract_media_batch.call_args.args[1]) == 2  # Three entries, only two actual cue windows.
    raw = target.read_text()
    if format_name == "json":
        records = json.loads(raw)["records"]
        pairs = [(r["audio"], r["screenshot"]) for r in records]
        for record in records:
            assert record["occurrences"][0]["audio_ref"] is None
            assert record["occurrences"][1]["audio_ref"] == record["audio"]
            assert record["occurrences"][1]["screenshot_ref"] == record["screenshot"]
    elif format_name == "csv":
        pairs = [(r["audio"], r["screenshot"]) for r in csv.DictReader(raw.splitlines())]
    else:
        audio = re.findall(r"\[Audio\]\(([^)]+)\)", raw)
        image = re.findall(r"!\[Screenshot\]\(([^)]+)\)", raw)
        pairs = list(zip(audio, image, strict=True))
    assert len(pairs) == 3
    assert pairs[0] == pairs[1] != pairs[2]
    for audio, image in pairs:
        assert not Path(audio).is_absolute()
        assert (target.parent / audio).read_bytes() == b"synthetic audio"
        assert (target.parent / image).read_bytes() == b"synthetic screenshot"
    assert len(list(tmp_path.glob("anki-media-*/*"))) == 4
    assert all(candidate.audio_ref is None and candidate.screenshot_ref is None for candidate in candidates)


def test_rewritten_study_export_marks_actual_clip_as_source_audio(tmp_path):
    media_file = tmp_path / "source.mp4"
    media_file.touch()
    candidate = _candidate("subtitle", media_file)
    candidate.study_sentence = "Edited subtitle."
    candidate.study_sentence_source = "ai"
    extractor = Mock(extract_media_batch=Mock(side_effect=_extract))
    fields = ("expression", "study_sentence", "source_sentence", "audio")
    for kind, suffix in (("markdown", "md"), ("json", "json")):
        path = tmp_path / f"study.{suffix}"
        outcome = export_with_selected_media(path, [candidate], format=kind, fields=fields, extractor=extractor)
        assert outcome.status == "succeeded"
        output = path.read_text(encoding="utf-8")
        if kind == "markdown":
            assert "- **Source audio:** [Source audio](" in output
        else:
            record = json.loads(output)["records"][0]
            assert record["audio_origin"] == "source"
            assert record["source_sentence"] == "Chosen subtitle."
            assert record["study_sentence"] == candidate.study_sentence
            assert (tmp_path / record["audio"]).read_bytes() == b"synthetic audio"

    # Selected-fields mode still exports exactly what the caller chose.
    selected_path = tmp_path / "minimal.json"
    assert (
        export_with_selected_media(
            selected_path,
            [candidate],
            format="json",
            fields=("audio",),
            extractor=extractor,
            policy=RichExportPolicy(json_scope="selected_fields"),
        ).status
        == "succeeded"
    )
    selected = json.loads(selected_path.read_text(encoding="utf-8"))["records"][0]
    assert set(selected) == {"audio"}


@pytest.mark.parametrize("failure", ["no_timing", "missing_file", "zero_size"])
def test_missing_required_media_prevents_publication_and_cleans_only_own_files(tmp_path, failure):
    video = tmp_path / "synthetic.mp4"
    video.touch()
    candidates = [_candidate("first", video), _candidate("second", video, None if failure == "no_timing" else 2.0)]
    target = tmp_path / "export.json"
    target.write_text("original output")

    def extract(*args, **kwargs):
        results = _extract(*args, **kwargs)
        if failure != "no_timing":
            bad = results[1][1].audio_path
            assert bad is not None
            if failure == "missing_file":
                bad.unlink()
            else:
                bad.write_bytes(b"")
        return results

    outcome = export_with_selected_media(
        target,
        candidates,
        format="json",
        fields=("expression", "audio", "screenshot"),
        extractor=Mock(extract_media_batch=Mock(side_effect=extract)),
    )
    assert outcome.status == "failed"
    assert outcome.error_code == "export_required_media_missing"
    assert outcome.expected_count == 2
    assert outcome.failed_count == 1
    assert outcome.published_count == 0
    assert target.read_text() == "original output"
    assert not list(tmp_path.glob("export (2).*"))
    assert not list(tmp_path.glob("anki-media-*"))


def test_text_only_export_does_not_require_or_fabricate_media(tmp_path):
    extractor = Mock()
    target = tmp_path / "reading.json"
    outcome = export_with_selected_media(
        target, [_candidate("text only", None, None)], format="json", fields=("expression",), extractor=extractor
    )
    assert outcome.status == "succeeded"
    assert json.loads(target.read_text())["records"][0]["audio_ref"] is None
    extractor.extract_media_batch.assert_not_called()
    assert not list(tmp_path.glob("anki-media-*"))


def test_json_selected_fields_does_not_export_nested_occurrence_text(tmp_path):
    extractor = Mock()
    candidate = _candidate("example", None, None)
    target = tmp_path / "selected.json"
    result = export_with_selected_media(
        target,
        [candidate],
        format="json",
        fields=("expression",),
        extractor=extractor,
        policy=RichExportPolicy(json_scope="selected_fields"),
    )
    assert result.status == "succeeded"
    document = json.loads(target.read_text())
    assert document == {"schema_version": 2, "records": [{"expression": "example"}]}
    extractor.extract_media_batch.assert_not_called()
    full = tmp_path / "legacy.json"
    export_with_selected_media(full, [candidate], format="json", fields=("expression",), extractor=extractor)
    assert json.loads(full.read_text())["records"][0]["occurrences"][0]["source_sentence"] == "Other subtitle."


@pytest.mark.parametrize("filename", ["mixed.json", "mixed.csv", "mixed.md"])
def test_available_media_marks_missing_assets_and_keeps_all_candidates(tmp_path, filename):
    video = tmp_path / "synthetic.mp4"
    video.touch()
    candidates = [_candidate("first", video), _candidate("no source", None, None)]
    path = tmp_path / filename

    def extract(*args, **kwargs):
        results = _extract(*args, **kwargs)
        results[0][1].screenshot_path.write_bytes(b"")
        # Container stops earlier than the requested end (e.g. EOF).
        results[0][1].audio_source_range = (0.75, 4.25)
        return results

    extractor = Mock(
        extract_media_batch=Mock(side_effect=extract), probe_exported_audio_duration=Mock(return_value=2.0)
    )
    result = export_with_selected_media(
        path,
        candidates,
        format={".md": "markdown", ".csv": "csv", ".json": "json"}[path.suffix],
        fields=("expression", "start_time", "end_time", "audio", "screenshot", "audio_clip_start", "audio_clip_end"),
        extractor=extractor,
        policy=RichExportPolicy(json_scope="selected_fields", media_policy="available"),
    )
    assert result.status == "succeeded"
    assert result.published_count == result.missing_media_count == 2
    (asset,) = list(tmp_path.glob("anki-media-*/*"))
    assert asset.suffix == ".mp3"
    extractor.probe_exported_audio_duration.assert_called_once_with(asset.resolve())
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix == ".json":
        first, second = json.loads(raw)["records"]
        assert first["start_time"] == 1.0 and first["end_time"] == 3.0
        assert first["audio_clip_start"] == 0.75 and first["audio_clip_end"] == 2.75
        assert first["audio_status"] == "available" and first["screenshot_status"] == "missing"
        assert first["screenshot"] is None
        assert second["audio"] is None and second["audio_clip_end"] is None and second["audio_status"] == "missing"
        assert "occurrences" not in first
    elif path.suffix == ".csv":
        first, second = csv.DictReader(raw.splitlines())
        assert first["audio_status"] == "available" and first["screenshot_status"] == "missing"
        assert second["audio_status"] == "missing" and not second["audio"]
    else:
        assert "[Audio](" in raw
        assert "**Screenshot status:** missing" in raw
        assert "**Audio status:** missing" in raw


def test_available_media_report_can_be_all_missing_without_empty_sidecar_folder(tmp_path):
    target = tmp_path / "available.json"
    extractor = Mock()
    result = export_with_selected_media(
        target,
        [_candidate("no source", None)],
        format="json",
        fields=("expression", "audio"),
        extractor=extractor,
        policy=RichExportPolicy(media_policy="available"),
    )
    assert result.status == "succeeded" and result.missing_media_count == 1
    assert json.loads(target.read_text())["records"][0]["audio_status"] == "missing"
    assert not list(tmp_path.glob("anki-media-*"))
    extractor.extract_media_batch.assert_not_called()


@pytest.mark.parametrize("start,end", [(None, None), (float("nan"), 3.0), (2.0, 1.0)])
def test_export_falls_back_to_candidate_timing_for_the_same_untimed_occurrence(tmp_path, start, end):
    video = tmp_path / "synthetic.mp4"
    video.touch()
    candidate = _candidate("timed candidate", video)
    candidate.occurrences = [
        CandidateOccurrence(source_sentence=candidate.source_sentence, cue_start=start, cue_end=end, video_file=video)
    ]
    target = tmp_path / "export.json"
    extractor = Mock(extract_media_batch=Mock(side_effect=_extract))

    outcome = export_with_selected_media(
        target, [candidate], format="json", fields=("audio", "screenshot"), extractor=extractor
    )

    assert outcome.status == "succeeded"
    source, words, _ = extractor.extract_media_batch.call_args.args
    assert source == video
    assert [(word.start_time, word.end_time) for word in words] == [(1.0, 3.0)]
    record = json.loads(target.read_text())["records"][0]
    assert record["occurrences"][0]["cue_start"] == 1.0
    assert record["occurrences"][0]["cue_end"] == 3.0
    assert (target.parent / record["audio"]).is_file()


@pytest.mark.parametrize(("window", "expected"), [((1.5, 2.25), (1.5, 0.75)), ((1.5, 1.0), (1.0, 2.0))])
def test_export_preserves_verified_sentence_audio_when_only_candidate_has_cue_bounds(tmp_path, window, expected):
    from anki_miner.services.media_extractor import resolve_audio_window

    video = tmp_path / "synthetic.mp4"
    video.touch()
    candidate = _candidate("timed candidate", video)
    candidate.occurrences = [
        CandidateOccurrence(source_sentence=candidate.source_sentence, video_file=video, sentence_audio_window=window)
    ]

    def extract(source, words, *args, **kwargs):
        (word,) = words
        assert resolve_audio_window(word, padding=0.0) == expected
        assert (word.start_time, word.end_time) == (1.0, 3.0)
        return _extract(source, words, *args, **kwargs)

    outcome = export_with_selected_media(
        tmp_path / "export.json",
        [candidate],
        format="json",
        fields=("audio", "screenshot"),
        extractor=Mock(extract_media_batch=Mock(side_effect=extract)),
    )
    assert outcome.status == "succeeded"


def test_export_never_pairs_candidate_timing_with_a_different_occurrence_video(tmp_path):
    candidate_video = tmp_path / "candidate.mp4"
    occurrence_video = tmp_path / "occurrence.mp4"
    candidate_video.touch()
    occurrence_video.touch()
    candidate = _candidate("timed candidate", candidate_video)
    candidate.video_file = candidate_video
    candidate.occurrences = [
        CandidateOccurrence(
            source_sentence=candidate.source_sentence, video_file=occurrence_video, sentence_audio_window=(1.5, 2.25)
        )
    ]
    target = tmp_path / "export.json"
    extractor = Mock()

    outcome = export_with_selected_media(target, [candidate], format="json", fields=("audio",), extractor=extractor)

    assert outcome.error_code == "export_required_media_missing"
    assert not target.exists()
    extractor.extract_media_batch.assert_not_called()
