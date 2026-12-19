from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock

import pytest

from anki_miner.config import AnkiMinerConfig
from anki_miner.gui.workers.subtitle_gen_worker import SubtitleGenWorker
from anki_miner.services.asr import deepgram, deepgram_credentials, long_audio
from anki_miner.services.asr.subtitle_generation import SubtitleGenStatus, generate_subtitle_one


@pytest.fixture(autouse=True)
def _no_real_credential_store(monkeypatch):
    backend = Mock()
    backend.get_api_key.return_value = None
    monkeypatch.setattr(deepgram_credentials, "OSKeyringCredentialBackend", lambda: backend)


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


def test_generate_subtitle_streams_audio_and_keeps_word_times(monkeypatch, tmp_path):
    extractor = _Extractor()
    monkeypatch.setenv("DEEPGRAM_API_KEY", "synthetic-key")
    local = Mock(side_effect=AssertionError("Deepgram must not call local Whisper"))
    monkeypatch.setattr(long_audio, "transcribe_media", local)
    calls = []

    def post(wav, **kwargs):
        assert wav.read_bytes() == b"RIFF-audio-test"
        calls.append(kwargs)
        payload = _successful_payload()
        alternative = payload["results"]["channels"][0]["alternatives"][0]
        alternative["transcript"] = "Hallo Welt. Tschüss."
        alternative["words"].append({"punctuated_word": "Tschüss.", "start": 2.0, "end": 2.6})
        return 200, json.dumps(payload).encode()

    monkeypatch.setattr(deepgram, "_post_audio", post)
    wav_source = tmp_path / "source.wav"
    wav_source.write_bytes(b"synthetic-input")
    srt = tmp_path / "subtitles.srt"
    config = AnkiMinerConfig(
        language="de", asr_provider="deepgram", deepgram_model="nova-2", media_temp_folder=tmp_path
    )
    result = generate_subtitle_one(config, extractor, wav_source, srt, provider="deepgram", language="de")
    assert result.status == SubtitleGenStatus.SUCCESS
    subtitle = srt.read_text(encoding="utf-8-sig")
    assert subtitle.count("Hallo Welt.") == subtitle.count("Tschüss.") == 1
    assert subtitle.index("Hallo Welt.") < subtitle.index("Tschüss.")
    assert extractor.wav is not None and not extractor.wav.exists()
    (kwargs,) = calls
    assert kwargs["params"] == {
        "model": "nova-2",
        "language": "de",
        "smart_format": "true",
        "utterances": "true",
        "mip_opt_out": "true",
    }
    assert kwargs["key"] == "synthetic-key"
    from anki_miner.services.word_timing import read_word_timings

    assert read_word_timings(srt, wav_source, track_language="de") == (
        ("Hallo", 0.1, 0.4),
        ("Welt.", 0.5, 1.0),
        ("Tschüss.", 2.0, 2.6),
    )
    local.assert_not_called()


def test_default_generate_subtitle_never_uploads_even_with_deepgram_preference(monkeypatch, tmp_path):
    post = Mock(side_effect=AssertionError("Non-UI callers must not upload audio"))
    monkeypatch.setattr(deepgram, "_post_audio", post)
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
    monkeypatch.setattr(deepgram, "_post_audio", post)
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

    def post(_wav, **_kwargs):
        cancel.set()
        return 200, json.dumps(_successful_payload()).encode()

    monkeypatch.setattr(deepgram, "_post_audio", post)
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
    monkeypatch.setattr(deepgram, "_post_audio", lambda *_args, **_kwargs: (401, b"private text"))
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


def test_partial_utterances_keep_valid_cues_and_recover_all_uncovered_speech():
    payload = _successful_payload()
    results = payload["results"]
    alternative = results["channels"][0]["alternatives"][0]
    alternative["transcript"] = "Heute hallo. Noch Text. Eine Pause. Ende."
    alternative["words"] = [
        {"word": "heute", "punctuated_word": "Heute.", "start": 0.10, "end": 0.20},
        {"word": "hallo", "punctuated_word": "Hallo.", "start": 0.8, "end": 1.01},
        {"word": "noch", "punctuated_word": "Noch", "start": 1.2, "end": 1.4},
        {"word": "text", "punctuated_word": "Text.", "start": 1.4, "end": 1.7},
        {"word": "ende", "punctuated_word": "Ende.", "start": 4.0, "end": 4.7},
    ]
    results["utterances"] = [
        {"transcript": "Hallo!", "start": 1.0, "end": 1.2},
        {"transcript": "Eine Pause.", "start": 2.0, "end": 3.0},
    ]
    assert deepgram._read_result(payload, "de").segments == [
        (0.10, 0.20, "Heute."),
        (1.0, 1.2, "Hallo!"),
        (1.2, 1.7, "Noch Text."),
        (2.0, 3.0, "Eine Pause."),
        (4.0, 4.7, "Ende."),
    ]


def test_recovered_word_runs_do_not_cross_valid_utterance_or_long_pause():
    payload = _successful_payload()
    results = payload["results"]
    alternative = results["channels"][0]["alternatives"][0]
    alternative["transcript"] = "Eins, Pause! zwei drei."
    alternative["words"] = [
        {"word": "eins", "punctuated_word": "Eins", "start": 0.1, "end": 0.4},
        {"word": "zwei", "start": 0.8, "end": 1.0},
        {"word": "drei", "punctuated_word": "drei.", "start": 8.0, "end": 8.6},
    ]
    results["utterances"] = [{"transcript": "Pause!", "start": 0.4, "end": 0.8}, {"transcript": "broken"}]
    assert deepgram._read_result(payload, "de").segments == [
        (0.1, 0.4, "Eins"),
        (0.4, 0.8, "Pause!"),
        (0.8, 1.0, "zwei"),
        (8.0, 8.6, "drei."),
    ]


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


@pytest.mark.network  # Ephemeral loopback only; neither a key nor a request is sent to Deepgram.
@pytest.mark.parametrize("stage", ["upload", "response"])
def test_cancel_subtitle_worker_aborts_stalled_http_request(qtbot, monkeypatch, tmp_path, stage):
    entered, release = threading.Event(), threading.Event()
    received = []

    class StallingHandler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - standard library handler
            length = int(self.headers["Content-Length"])
            if stage == "response":
                self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Length", "200")
                self.end_headers()
                self.wfile.write(b"{")
                self.wfile.flush()
            entered.set()
            if release.wait(timeout=10) and stage == "upload":
                self.connection.settimeout(3)
                total = 0
                try:
                    while total < length:
                        chunk = self.rfile.read1(min(65536, length - total))
                        if not chunk:
                            break
                        total += len(chunk)
                except ConnectionResetError:
                    pass  # Qt can abort with an RST rather than a graceful EOF.
                received.append(total)

    class BigExtractor(_Extractor):
        def extract_full_audio(self, source, wav, *, cancel_event):
            super().extract_full_audio(source, wav, cancel_event=cancel_event)
            if stage == "upload":
                with wav.open("r+b") as output:
                    output.truncate(32 * 1024 * 1024)
            return True

    server = ThreadingHTTPServer(("127.0.0.1", 0), StallingHandler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    monkeypatch.setattr(deepgram, "_ENDPOINT", f"http://127.0.0.1:{server.server_port}/listen")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "synthetic-only")
    extractor = BigExtractor()
    path = tmp_path / "source.wav"
    path.write_bytes(b"synthetic-input")
    config = AnkiMinerConfig(asr_provider="deepgram", media_temp_folder=tmp_path)
    worker = SubtitleGenWorker(config, [path], extractor=extractor)
    try:
        worker.start()
        qtbot.waitUntil(entered.is_set, timeout=3000)
        worker.cancel()
        qtbot.waitUntil(lambda: not worker.isRunning(), timeout=1000)
        assert not path.with_suffix(".srt").exists()
        assert extractor.wav is not None and not extractor.wav.exists()
        if stage == "upload":
            release.set()
            qtbot.waitUntil(lambda: bool(received), timeout=2000)
            assert received[0] < 32 * 1024 * 1024  # The socket closed during the upload.
    finally:
        release.set()
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()
        assert worker.wait(3500)


@pytest.mark.network  # Ephemeral loopback with deliberately slow filler bytes.
def test_total_http_deadline_expires_despite_a_trickling_response(qapp, monkeypatch, tmp_path):
    sent = []

    class TrickleHandler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - standard library handler
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", "200")
            self.end_headers()
            for _ in range(40):
                try:
                    self.wfile.write(b"x")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    break
                sent.append(1)
                time.sleep(0.03)

    server = ThreadingHTTPServer(("127.0.0.1", 0), TrickleHandler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    monkeypatch.setattr(deepgram, "_ENDPOINT", f"http://127.0.0.1:{server.server_port}/listen")
    monkeypatch.setattr(deepgram, "_REQUEST_DEADLINE_MS", 350)
    path = tmp_path / "synthetic.wav"
    path.write_bytes(b"synthetic-input")
    try:
        started = time.monotonic()
        with pytest.raises(deepgram.DeepgramError, match="reached its time limit"):
            deepgram._post_audio(path, key="synthetic", params={}, cancel_event=None)
        assert time.monotonic() - started < 1
        assert len(sent) >= 2
    finally:
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()


@pytest.mark.network  # The redirect destination is another path on the same loopback server.
def test_post_loads_no_redirect_and_sends_one_wav(qapp, monkeypatch, tmp_path):
    seen = []

    class RedirectHandler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - standard library handler
            seen.append(
                (
                    self.path,
                    self.headers["Authorization"],
                    self.headers["Content-Type"],
                    self.rfile.read(int(self.headers["Content-Length"])),
                )
            )
            self.send_response(307 if self.path.startswith("/listen?") else 200)
            self.send_header("Location", "/do-not-upload-again")
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    monkeypatch.setattr(deepgram, "_ENDPOINT", f"http://127.0.0.1:{server.server_port}/listen")
    path = tmp_path / "synthetic.wav"
    path.write_bytes(b"synthetic-input")
    try:
        assert deepgram._post_audio(path, key="synthetic", params={"language": "de"}, cancel_event=None) == (307, b"")
        assert seen == [("/listen?language=de", "Token synthetic", "audio/wav", b"synthetic-input")]
    finally:
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()
