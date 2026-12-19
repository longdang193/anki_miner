from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from anki_miner.config import AnkiMinerConfig
from anki_miner.services.asr import deepgram, long_audio
from anki_miner.services.asr.subtitle_generation import SubtitleGenStatus, generate_subtitle_one


class _Extractor:
    def __init__(self) -> None:
        self.wav: Path | None = None

    def extract_full_audio(self, source, wav, *, cancel_event):
        self.wav = wav
        wav.write_bytes(b"RIFF-audio-test")
        return True


def _successful_payload():
    return {
        "results": {
            "channels": [
                {
                    "alternatives": [
                        {
                            "transcript": "Hallo Welt.",
                            "words": [
                                {"word": "hallo", "punctuated_word": "Hallo", "start": 0.1, "end": 0.4},
                                {"word": "welt", "punctuated_word": "Welt.", "start": 0.5, "end": 1.0},
                            ],
                        }
                    ]
                }
            ],
            "utterances": [{"transcript": "Hallo Welt.", "start": 0.1, "end": 1.0}],
        },
    }


def _response(payload=None, *, status=200):
    class Response:
        status_code = status

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def json(self):
            assert status == 200
            return payload

    return Response()


def test_generate_subtitle_streams_audio_and_keeps_word_times(monkeypatch, tmp_path):
    extractor = _Extractor()
    monkeypatch.setenv("DEEPGRAM_API_KEY", "synthetic-key")
    local = Mock(side_effect=AssertionError("Deepgram must not call local Whisper"))
    monkeypatch.setattr(long_audio, "transcribe_media", local)
    calls = []

    def post(url, **kwargs):
        assert kwargs["data"].read() == b"RIFF-audio-test"
        calls.append((url, kwargs))
        return _response(_successful_payload())

    monkeypatch.setattr(deepgram.requests, "post", post)
    wav_source = tmp_path / "source.wav"
    wav_source.write_bytes(b"synthetic-input")
    srt = tmp_path / "subtitles.srt"
    config = AnkiMinerConfig(
        language="de", asr_provider="deepgram", deepgram_model="nova-2", media_temp_folder=tmp_path
    )
    result = generate_subtitle_one(config, extractor, wav_source, srt, provider="deepgram", language="de")
    assert result.status == SubtitleGenStatus.SUCCESS
    assert "Hallo Welt." in srt.read_text(encoding="utf-8-sig")
    assert extractor.wav is not None and not extractor.wav.exists()
    ((url, kwargs),) = calls
    assert url == "https://api.deepgram.com/v1/listen"
    assert kwargs["params"] == {
        "model": "nova-2",
        "language": "de",
        "smart_format": "true",
        "utterances": "true",
        "mip_opt_out": "true",
    }
    assert kwargs["headers"]["Authorization"] == "Token synthetic-key"
    assert kwargs["allow_redirects"] is False
    from anki_miner.services.word_timing import read_word_timings

    assert read_word_timings(srt, wav_source, track_language="de") == (
        ("Hallo", 0.1, 0.4),
        ("Welt.", 0.5, 1.0),
    )
    local.assert_not_called()


def test_default_generate_subtitle_never_uploads_even_with_deepgram_preference(monkeypatch, tmp_path):
    post = Mock(side_effect=AssertionError("Non-UI callers must not upload audio"))
    monkeypatch.setattr(deepgram.requests, "post", post)
    local = Mock(return_value=long_audio.LongAudioResult(long_audio.LongAudioStatus.OK, [(0, 1, "local")]))
    monkeypatch.setattr(long_audio, "transcribe_media", local)
    path = tmp_path / "out.srt"
    result = generate_subtitle_one(AnkiMinerConfig(asr_provider="deepgram"), _Extractor(), tmp_path / "a.mp4", path)
    assert result.status == SubtitleGenStatus.SUCCESS
    local.assert_called_once()
    post.assert_not_called()


def test_missing_key_and_unsupported_language_never_extract_or_upload(monkeypatch, tmp_path):
    extractor = Mock()
    post = Mock()
    monkeypatch.setattr(deepgram.requests, "post", post)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    config = AnkiMinerConfig(
        language="de", asr_provider="deepgram", deepgram_model="nova-2", media_temp_folder=tmp_path
    )
    with pytest.raises(deepgram.DeepgramError, match="DEEPGRAM_API_KEY"):
        deepgram.transcribe_media(config, extractor, tmp_path / "a.mp4", language="de")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-token")
    with pytest.raises(deepgram.DeepgramError, match="does not support"):
        deepgram.transcribe_media(config, extractor, tmp_path / "a.mp4", language="ar")
    extractor.extract_full_audio.assert_not_called()
    post.assert_not_called()


def test_cancel_after_upload_does_not_publish_and_cleans_temp(monkeypatch, tmp_path):
    cancel = threading.Event()
    extractor = _Extractor()

    def post(_url, **_kwargs):
        cancel.set()
        return _response(_successful_payload())

    monkeypatch.setattr(deepgram.requests, "post", post)
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-token")
    output = tmp_path / "out.srt"
    result = generate_subtitle_one(
        AnkiMinerConfig(media_temp_folder=tmp_path),
        extractor,
        tmp_path / "a.mp4",
        output,
        provider="deepgram",
        cancel_event=cancel,
    )
    assert result.status == SubtitleGenStatus.CANCELLED
    assert not output.exists()
    assert extractor.wav is not None and not extractor.wav.exists()


def test_auth_error_does_not_read_response_body_or_publish(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "never-print-me")
    monkeypatch.setattr(deepgram.requests, "post", lambda *_args, **_kwargs: _response(status=401))
    with pytest.raises(deepgram.DeepgramError, match="denied") as error:
        deepgram.transcribe_media(
            AnkiMinerConfig(media_temp_folder=tmp_path), _Extractor(), tmp_path / "a.mp4", language="ja"
        )
    assert "never-print-me" not in str(error.value)


def test_missing_utterances_use_word_intervals_instead_of_one_long_cue():
    payload = _successful_payload()
    result = payload["results"]
    result.pop("utterances")
    line = result["channels"][0]["alternatives"][0]
    line["words"] += [{"word": "wiedersehen", "punctuated_word": "Wiedersehen.", "start": 12, "end": 13}]
    assert deepgram._read_result(payload, "de").segments == [(0.1, 1.0, "Hallo Welt."), (12, 13, "Wiedersehen.")]


def test_smart_format_retains_display_numbers_in_timing_payload():
    payload = _successful_payload()
    results = payload["results"]
    alternative = results["channels"][0]["alternatives"][0]
    alternative["transcript"] = "33 Bücher."
    alternative["words"] = [
        {"word": "dreiunddreißig", "punctuated_word": "33", "start": 0.1, "end": 0.4},
        {"word": "bücher", "punctuated_word": "Bücher.", "start": 0.5, "end": 1.0},
    ]
    results["utterances"] = [{"start": 0.1, "end": 1.0, "transcript": "33 Bücher."}]
    result = deepgram._read_result(payload, "de")
    assert result.segments == [(0.1, 1.0, "33 Bücher.")]
    assert result.words == (("33", 0.1, 0.4), ("Bücher.", 0.5, 1.0))
