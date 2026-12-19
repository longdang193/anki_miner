from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from anki_miner.cli import entry
from anki_miner.gui.utils.profile_store import ProfileStore
from anki_miner.services.enrichment import pipeline as enrichment_pipeline
from anki_miner.services.enrichment.schemas import validate_enrichment_response
from anki_miner.services.media_extractor import MediaExtractorService
from tests.unit.test_cli_discover import _setup_pipeline, _sub, _word
from tests.unit.test_cli_discover import booted as booted
from tests.unit.test_cli_discover import out as out


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg required")
def test_discover_real_video_audio_and_images_for_native_and_ai(booted, monkeypatch, out, tmp_path: Path):
    sub = _sub(tmp_path)
    video = tmp_path / "synthetic.mkv"
    report = tmp_path / "media.json"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x240:r=12:d=4",
            "-f",
            "lavfi",
            "-i",
            "sine=f=500:d=4",
            "-c:v",
            "mpeg4",
            "-threads",
            "2",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        check=True,
    )
    ai_profile = replace(booted, language="de", ai_enabled=True, ai_default_model="mock-model", ai_cache_enabled=False)
    ProfileStore.write_profile("probe-ai", ai_profile, name="Synthetic probe")
    sentence = "Die Katze hat sich Mühe gegeben."
    env = _setup_pipeline(monkeypatch, words=[_word("Katze", sentence, 1, 2)])
    real_extractor = MediaExtractorService(replace(ai_profile, media_temp_folder=tmp_path / "codec-temp"))
    env.extractor.extract_media_batch.side_effect = real_extractor.extract_media_batch
    env.extractor.resolve_animated_format.side_effect = real_extractor.resolve_animated_format
    env.extractor.probe_exported_audio_duration.side_effect = real_extractor.probe_exported_audio_duration
    env.parser.parse_raw_entries.return_value = [(1.0, 2.0, sentence)]
    env.parser.parse_raw_entries_with_source.return_value = [(1.0, 2.0, sentence, sentence)]

    def fake_enrich(sentences, options, cache, *, cancelled):
        results = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentences[0].sentence_id,
                        "items": [
                            {
                                "expression": "sich Mühe geben",
                                "category": "collocation",
                                "evidence_ranges": [{"start": 3, "end": 5}],
                                "meaning": "to make an effort",
                            }
                        ],
                    }
                ]
            },
            sentences,
        )
        return SimpleNamespace(
            sentences=[
                SimpleNamespace(
                    sentence_id=sentences[0].sentence_id,
                    result=results.sentences[0],
                    cache_state="succeeded",
                    error_code=None,
                    warning_codes=(),
                )
            ],
            warning_codes=(),
        )

    monkeypatch.setattr(
        enrichment_pipeline, "OSKeyringCredentialBackend", lambda: SimpleNamespace(get_api_key=lambda _: "test-only")
    )
    monkeypatch.setattr(enrichment_pipeline, "enrich_sentences", fake_enrich)
    monkeypatch.setattr("anki_miner.cli.runner.get_profile", lambda _: SimpleNamespace(unavailable_reason=None))
    rc = entry.main(
        [
            "discover",
            str(sub),
            "--profile",
            "probe-ai",
            "--output",
            str(report),
            "--format",
            "json",
            "--fields",
            "expression,extraction_method,audio,screenshot",
            "--video",
            str(video),
        ]
    )
    events = out()
    assert rc == 0, events
    records = json.loads(report.read_text())["records"]
    assert {row["extraction_method"] for row in records} == {"native", "ai"}
    for row in records:
        assert row["cue_start"] == 1.0 and row["cue_end"] == 2.0
        assert row["audio_clip_start"] == pytest.approx(max(0.0, 1.0 - ai_profile.audio_padding))
        assert row["audio_clip_start"] < row["audio_clip_end"] <= 2.0 + ai_profile.audio_padding
        for field, stream in (("audio", "audio"), ("screenshot", "video")):
            value = row.get(field) or row.get(f"{field}_ref")
            assert isinstance(value, str) and value, (row["extraction_method"], field)
            file = report.parent / value
            assert file.is_file() and file.stat().st_size
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(file)],
                capture_output=True,
                check=True,
                text=True,
            )
            assert stream in probe.stdout
    env.anki.create_cards_batch.assert_not_called()
