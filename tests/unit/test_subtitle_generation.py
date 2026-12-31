"""Unit tests for :func:`anki_miner.services.asr.subtitle_generation.generate_subtitle_one`.

Exercises the per-file transcription policy directly (no QThread, no real ffmpeg /
ASR): the extractor is a stand-in and ``wav_to_float32`` / ``transcribe`` /
``segments_to_srt`` are patched at their canonical modules.
"""

from __future__ import annotations

import threading
import wave
from pathlib import Path

import pytest

from anki_miner.config import AnkiMinerConfig
from anki_miner.services.asr.subtitle_generation import (
    SubtitleGenStatus,
    generate_subtitle_one,
)

# Importing the transcriber module transitively pulls numpy (faster-whisper).
pytestmark = pytest.mark.asr

_FAKE_SEGMENTS = [(0.0, 1.0, "こんにちは"), (1.0, 2.0, "世界")]


def test_wav_normalization_reuses_the_owned_float_buffer(tmp_path, monkeypatch):
    """The float32 output is preallocated exactly once and scaled in place.

    Pins the peak-memory fix: ``wav_to_float32`` must never hold a whole-file
    int16 buffer and a separately-allocated whole-file float32 buffer at the
    same time. Tracking ``np.empty`` (not ``np.frombuffer``, which now only
    ever views small per-chunk reads) proves there is exactly one float32
    allocation, and that the returned array IS that allocation — i.e. the
    ``/= 32768.0`` scaling happened in place, not into a second buffer.
    """
    np = pytest.importorskip("numpy")

    from anki_miner.services.media_extractor import wav_to_float32

    pcm = np.array([-32768, -16384, 0, 16384, 32767], dtype=np.int16)
    expected = pcm.astype(np.float32)
    expected /= 32768.0
    wav_path = tmp_path / "samples.wav"
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(pcm.tobytes())

    float_buffer_addresses: list[int] = []
    real_empty = np.empty

    def tracking_empty(*args, **kwargs):
        result = real_empty(*args, **kwargs)
        if result.dtype == np.float32:
            float_buffer_addresses.append(result.ctypes.data)
        return result

    with monkeypatch.context() as context:
        context.setattr(np, "empty", tracking_empty)
        samples, sample_rate, duration = wav_to_float32(wav_path)

    np.testing.assert_array_equal(samples, expected)
    assert samples.dtype == np.float32
    assert sample_rate == 16000
    assert duration == pytest.approx(len(pcm) / 16000)
    assert len(set(float_buffer_addresses)) == 1
    assert samples.ctypes.data == float_buffer_addresses[0]


def _make_config(tmp_path: Path) -> AnkiMinerConfig:
    return AnkiMinerConfig(
        asr_model="large-v3",
        asr_models_root=tmp_path / "models",
        media_temp_folder=tmp_path / "temp",
    )


class _FakeExtractor:
    def __init__(self, *, fail: bool = False, cancel: bool = False) -> None:
        self._fail = fail
        self._cancel = cancel
        self.calls: list[dict] = []

    def extract_full_audio(self, video_file, out_wav, *, cancel_event=None):
        self.calls.append({"video_file": video_file, "out_wav": out_wav, "cancel_event": cancel_event})
        out_wav.write_bytes(b"")
        if self._cancel and cancel_event is not None:
            cancel_event.set()
        return not self._fail


def _patch_pipeline(monkeypatch, *, segments=None, transcribe_exc=None, cancel_on_transcribe=None, srt_exc=None):
    import anki_miner.services.asr.srt_writer as sw
    import anki_miner.services.asr.transcriber as t
    import anki_miner.services.media_extractor as me

    monkeypatch.setattr(me, "wav_to_float32", lambda path: (object(), 16000, 2.0))
    # The windowed path probes the duration with ffprobe first; "unknown" keeps
    # every test on the whole-file path without spawning a process.
    monkeypatch.setattr(
        "anki_miner.services.asr.long_audio.get_media_duration_seconds", lambda path, ffprobe_cmd="ffprobe": None
    )

    # Exercise the stricter valid-masked cache path regardless of whether
    # the local test environment happens to have onnxruntime installed.
    monkeypatch.setattr(t, "vad_available", lambda _root=None: True)

    def _fake_transcribe(audio, *, progress_cb=None, cancel_event=None, mask_outcome=None, **kwargs):
        if transcribe_exc is not None:
            raise transcribe_exc
        if cancel_on_transcribe is not None and cancel_event is not None:
            cancel_event.set()
        if mask_outcome is not None and not (cancel_event is not None and cancel_event.is_set()):
            mask_outcome.applied = True
        if progress_cb is not None:
            progress_cb(1.0)
        return _FAKE_SEGMENTS if segments is None else segments

    monkeypatch.setattr(t, "transcribe", _fake_transcribe)

    def _fake_write(segs, out_path):
        if srt_exc is not None:
            raise srt_exc
        out_path.write_text("SRT")

    monkeypatch.setattr(sw, "segments_to_srt", _fake_write)


def test_success_writes_srt_and_cleans_temp(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    video = tmp_path / "ep01.mkv"
    video.write_bytes(b"")
    out_srt = tmp_path / "ep01.srt"
    _patch_pipeline(monkeypatch)

    result = generate_subtitle_one(config, _FakeExtractor(), video, out_srt)

    assert result.status is SubtitleGenStatus.SUCCESS
    assert result.out_srt == out_srt
    assert out_srt.read_text() == "SRT"
    assert list(config.media_temp_folder.glob("asr_*.wav")) == []


def test_no_speech_surfaced_no_srt(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    video = tmp_path / "silent.mkv"
    video.write_bytes(b"")
    out_srt = tmp_path / "silent.srt"
    _patch_pipeline(monkeypatch, segments=[])

    result = generate_subtitle_one(config, _FakeExtractor(), video, out_srt)

    assert result.status is SubtitleGenStatus.NO_SPEECH
    assert not out_srt.exists()


def test_all_degenerate_segments_report_no_speech(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    video = tmp_path / "silent.mkv"
    video.write_bytes(b"")
    out_srt = tmp_path / "silent.srt"
    _patch_pipeline(monkeypatch, segments=[(0.0, 0.0, "text"), (1.0, 2.0, "  ")])

    result = generate_subtitle_one(config, _FakeExtractor(), video, out_srt)

    assert result.status is SubtitleGenStatus.NO_SPEECH
    assert not out_srt.exists()


def test_extraction_failure(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    video = tmp_path / "ep01.mkv"
    video.write_bytes(b"")
    _patch_pipeline(monkeypatch)

    result = generate_subtitle_one(config, _FakeExtractor(fail=True), video, tmp_path / "ep01.srt")

    assert result.status is SubtitleGenStatus.EXTRACTION_FAILED


def test_a_file_without_audio_is_its_own_outcome(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    video = tmp_path / "Silent.mkv"
    video.write_bytes(b"")
    _patch_pipeline(monkeypatch)
    monkeypatch.setattr("anki_miner.services.asr.subtitle_generation.has_no_audio", lambda *_a: True)

    result = generate_subtitle_one(config, _FakeExtractor(fail=True), video, tmp_path / "Silent.srt")

    assert result.status is SubtitleGenStatus.NO_AUDIO


def test_cancel_after_extraction(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    video = tmp_path / "ep01.mkv"
    video.write_bytes(b"")
    _patch_pipeline(monkeypatch)
    cancel = threading.Event()

    events: list[str] = []

    result = generate_subtitle_one(
        config,
        _FakeExtractor(cancel=True),
        video,
        tmp_path / "ep01.srt",
        cancel_event=cancel,
        on_transcribe_start=lambda: events.append("transcribe"),
    )

    assert result.status is SubtitleGenStatus.CANCELLED
    assert events == []  # a cancel during extraction never announces transcription


def test_cancel_during_transcribe(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    video = tmp_path / "ep01.mkv"
    video.write_bytes(b"")
    _patch_pipeline(monkeypatch, cancel_on_transcribe=True)
    cancel = threading.Event()

    result = generate_subtitle_one(config, _FakeExtractor(), video, tmp_path / "ep01.srt", cancel_event=cancel)

    assert result.status is SubtitleGenStatus.CANCELLED


def test_transcribe_exception_propagates_and_cleans_temp(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    video = tmp_path / "ep01.mkv"
    video.write_bytes(b"")
    _patch_pipeline(monkeypatch, transcribe_exc=RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        generate_subtitle_one(config, _FakeExtractor(), video, tmp_path / "ep01.srt")

    assert list(config.media_temp_folder.glob("asr_*.wav")) == []


def test_on_extract_start_and_progress_callbacks(tmp_path, monkeypatch):
    config = _make_config(tmp_path)
    video = tmp_path / "ep01.mkv"
    video.write_bytes(b"")
    _patch_pipeline(monkeypatch)

    events: list[str] = []
    fractions: list[float] = []

    generate_subtitle_one(
        config,
        _FakeExtractor(),
        video,
        tmp_path / "ep01.srt",
        on_extract_start=lambda: events.append("extract"),
        on_transcribe_start=lambda: events.append("transcribe"),
        transcribe_progress_cb=fractions.append,
    )

    assert events == ["extract", "transcribe"]
    assert fractions == [1.0]


def test_generate_delegates_to_transcribe_media(tmp_path, monkeypatch):
    """Stages 1–3 live in long_audio now; the SRT write and the status mapping stay here."""
    import anki_miner.services.asr.long_audio as la
    import anki_miner.services.asr.srt_writer as sw

    seen: dict = {}

    def fake_transcribe_media(config, extractor, media_path, **kwargs):
        seen["media"] = media_path
        seen["kwargs"] = kwargs
        return la.LongAudioResult(la.LongAudioStatus.OK, list(_FAKE_SEGMENTS))

    monkeypatch.setattr(la, "transcribe_media", fake_transcribe_media)
    written: dict = {}
    monkeypatch.setattr(sw, "segments_to_srt", lambda segs, out: written.update(segs=segs, out=out))

    out = tmp_path / "ep.srt"
    result = generate_subtitle_one(_make_config(tmp_path), _FakeExtractor(), tmp_path / "ep.mkv", out, language="ko")

    assert result.status is SubtitleGenStatus.SUCCESS and result.out_srt == out
    assert seen["media"] == tmp_path / "ep.mkv"
    assert seen["kwargs"]["language"] == "ko"
    assert written["segs"] == _FAKE_SEGMENTS


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("EXTRACTION_FAILED", SubtitleGenStatus.EXTRACTION_FAILED),
        ("CANCELLED", SubtitleGenStatus.CANCELLED),
    ],
)
def test_generate_maps_long_audio_statuses(tmp_path, monkeypatch, status, expected):
    import anki_miner.services.asr.long_audio as la

    monkeypatch.setattr(
        la, "transcribe_media", lambda *a, **k: la.LongAudioResult(getattr(la.LongAudioStatus, status), [])
    )
    result = generate_subtitle_one(_make_config(tmp_path), _FakeExtractor(), tmp_path / "ep.mkv", tmp_path / "ep.srt")
    assert result.status is expected


def test_generate_reports_no_speech_for_empty_transcript(tmp_path, monkeypatch):
    import anki_miner.services.asr.long_audio as la

    monkeypatch.setattr(la, "transcribe_media", lambda *a, **k: la.LongAudioResult(la.LongAudioStatus.OK, []))
    result = generate_subtitle_one(_make_config(tmp_path), _FakeExtractor(), tmp_path / "ep.mkv", tmp_path / "ep.srt")
    assert result.status is SubtitleGenStatus.NO_SPEECH


# --- MS-21 sentence rules, F-12 shared transcript cache -----------------------


@pytest.fixture
def cache_dir(tmp_path, monkeypatch) -> Path:
    from anki_miner.services.asr import transcript_cache

    folder = tmp_path / "transcripts"
    monkeypatch.setattr(transcript_cache, "cache_root", lambda: folder)
    return folder


def test_generate_asks_for_the_cache_and_the_mining_languages_sentence_rules(tmp_path, monkeypatch):
    import dataclasses

    import anki_miner.services.asr.long_audio as la
    from anki_miner.languages.registry import get_profile

    seen: dict = {}

    def fake_transcribe_media(config, extractor, media_path, **kwargs):
        seen.update(kwargs)
        return la.LongAudioResult(la.LongAudioStatus.OK, list(_FAKE_SEGMENTS))

    monkeypatch.setattr(la, "transcribe_media", fake_transcribe_media)
    monkeypatch.setattr("anki_miner.services.asr.srt_writer.segments_to_srt", lambda segs, out: None)
    config = dataclasses.replace(_make_config(tmp_path), language="es")

    generate_subtitle_one(config, _FakeExtractor(), tmp_path / "ep.mkv", tmp_path / "ep.srt", language="es")

    assert seen["use_cache"] is True
    assert seen["sentence_rules"] is get_profile("es").sentence_rules


def test_audiobook_sync_reuses_the_transcript_generate_saved(tmp_path, monkeypatch, cache_dir):
    """R16: one cache for Generate and Audiobook Sync — the second tool never extracts or transcribes."""
    from anki_miner.services.book_sync.aligner import BookCursor, BookText
    from anki_miner.services.book_sync.normalize import normalize_for_alignment
    from anki_miner.services.book_sync.pipeline import sync_one

    _patch_pipeline(monkeypatch)
    import anki_miner.services.asr.transcriber as t

    calls: list[str] = []
    real_fake = t.transcribe

    def counting(audio, **kwargs):
        calls.append("transcribe")
        return real_fake(audio, **kwargs)

    monkeypatch.setattr(t, "transcribe", counting)
    config = _make_config(tmp_path)
    media = tmp_path / "book.m4b"
    media.write_bytes(b"audio")
    generate_subtitle_one(config, _FakeExtractor(), media, tmp_path / "book.srt")
    assert calls == ["transcribe"]

    sentences = ("こんにちは世界",)
    book = BookText(title="t", sentences=sentences, keys=tuple(normalize_for_alignment(s) for s in sentences))
    extractor = _FakeExtractor()
    reused: list[str] = []
    sync_one(
        config,
        extractor,
        media,
        book,
        BookCursor(),
        tmp_path / "out" / "book.srt",
        on_transcript_reused=lambda: reused.append("hit"),
    )

    assert calls == ["transcribe"]  # not transcribed again
    assert extractor.calls == []  # not even extracted
    assert reused == ["hit"]


def test_word_timing_sidecar_survives_whisper_cache_reuse(tmp_path, monkeypatch):
    from anki_miner.services.asr import transcriber, transcript_cache
    from anki_miner.services.word_timing import read_word_timings

    _patch_pipeline(monkeypatch)
    monkeypatch.setattr(transcript_cache, "cache_root", lambda: tmp_path / "cache")
    calls = []

    def transcribe(_samples, *, on_word, mask_outcome, **_kwargs):
        calls.append(True)
        mask_outcome.applied = True
        on_word(("Guten", 0.1, 0.4))
        on_word(("Morgen", 0.4, 0.9))
        return [(0.0, 1.0, "Guten Morgen.")]

    monkeypatch.setattr(transcriber, "transcribe", transcribe)
    video = tmp_path / "episode.wav"
    video.write_bytes(b"fixture")
    out = tmp_path / "episode.srt"
    again = tmp_path / "again.srt"
    cfg = _make_config(tmp_path)
    for path in (out, again):
        result = generate_subtitle_one(cfg, _FakeExtractor(), video, path)
        assert result.status is SubtitleGenStatus.SUCCESS
        assert read_word_timings(path, video, track_language="ja") == (("Guten", 0.1, 0.4), ("Morgen", 0.4, 0.9))
    assert calls == [True]


@pytest.mark.parametrize("engine_has_word_times", [True, False])
def test_generate_refreshes_legacy_cache_once(tmp_path, monkeypatch, cache_dir, engine_has_word_times):
    from anki_miner.services.asr import transcriber, transcript_cache
    from anki_miner.services.word_timing import read_word_timings

    _patch_pipeline(monkeypatch)
    cfg = _make_config(tmp_path)
    video = tmp_path / "legacy.wav"
    video.write_bytes(b"fixture")
    key = transcript_cache.cache_key(video, model=cfg.asr_model, language="ja")
    assert key is not None
    # A legacy segment-only record is already mask-valid so word timing,
    # rather than failed speech-mask provenance, is the reason for refresh.
    transcript_cache.store_transcript(key, [(0.0, 1.0, "Previous transcript.")], speech_mask=True)
    assert transcript_cache.load_transcript(key, speech_mask=True) == [(0.0, 1.0, "Previous transcript.")]

    calls = []

    def transcribe(_samples, *, on_word, mask_outcome, **_kwargs):
        calls.append(True)
        mask_outcome.applied = True
        if engine_has_word_times:
            on_word(("Guten", 0.1, 0.4))
            on_word(("Morgen", 0.4, 0.9))
        return [(0.0, 1.0, "Guten Morgen.")]

    monkeypatch.setattr(transcriber, "transcribe", transcribe)
    for name in ("first.srt", "second.srt"):
        srt = tmp_path / name
        assert generate_subtitle_one(cfg, _FakeExtractor(), video, srt).status is SubtitleGenStatus.SUCCESS
        words = read_word_timings(srt, video, track_language="ja")
        assert words == ((("Guten", 0.1, 0.4), ("Morgen", 0.4, 0.9)) if engine_has_word_times else ())
    assert calls == [True]
