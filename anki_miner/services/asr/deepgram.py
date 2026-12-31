"""Opt-in Deepgram prerecorded transcription; no local Whisper runtime needed."""

from __future__ import annotations

import json
import tempfile
from heapq import merge as merge_sorted
from pathlib import Path
from typing import TYPE_CHECKING

from anki_miner.services.asr.deepgram_credentials import CredentialError, resolve_api_key
from anki_miner.services.asr.long_audio import LongAudioResult, LongAudioStatus

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from anki_miner.config.config import AnkiMinerConfig
    from anki_miner.services.media_extractor import MediaExtractorService

_ENDPOINT = "https://api.deepgram.com/v1/listen"
_MAX_AUDIO_BYTES = 2_000_000_000
_REQUEST_DEADLINE_MS = 610_000
_CANCEL_POLL_MS = 50
_MODELS = frozenset({"nova-3", "nova-2"})
# Current Nova-2 monolingual options for Anki Miner's supported language profiles.
_NOVA_2_LANGUAGES = frozenset(
    {
        "ca",
        "da",
        "de",
        "el",
        "en",
        "es",
        "fi",
        "fr",
        "hu",
        "id",
        "it",
        "ja",
        "ko",
        "lt",
        "nl",
        "no",
        "pl",
        "pt",
        "ro",
        "ru",
        "sv",
        "th",
        "tr",
        "uk",
        "vi",
        "zh",
        "zh-HK",
    }
)


class DeepgramError(RuntimeError):
    """Sanitized failure: never expose the authorization header or API response body."""


def api_key_present() -> bool:
    try:
        return bool(resolve_api_key())
    except CredentialError:
        return False


def _wire_language(model: str, language: str) -> str:
    language = "zh-HK" if language == "yue" else language
    if model not in _MODELS:
        raise DeepgramError("Choose a supported Deepgram model in Transcription & Alignment.")
    if model == "nova-2" and language not in _NOVA_2_LANGUAGES:
        raise DeepgramError("Nova-2 does not support this mining language. Select Nova-3 or local Whisper.")
    return language


def _timed_text(record: object, key: str) -> tuple[float, float, str] | None:
    if not isinstance(record, dict):
        return None
    start, end, text = record.get("start"), record.get("end"), record.get(key)
    if (
        not isinstance(start, (int, float))
        or not isinstance(end, (int, float))
        or isinstance(start, bool)
        or isinstance(end, bool)
        or not 0 <= start < end <= 1_000_000
        or not isinstance(text, str)
        or not text.strip()
    ):
        return None
    return float(start), float(end), " ".join(text.split())


def _fallback_segments(timed: list[tuple[float, float, str]], language: str) -> list[tuple[float, float, str]]:
    """Keep fallback cues bounded without fabricating timing when utterances are absent."""
    joiner = "" if language in {"ja", "zh", "zh-HK", "th"} else " "
    cues = []
    pending: list[str] = []
    cue_start = cue_end = 0.0
    for start, end, word in timed:
        if pending and start - cue_end > 1:
            cues.append((cue_start, cue_end, joiner.join(pending)))
            pending.clear()
        if not pending:
            cue_start, cue_end = start, end
        pending.append(word)
        cue_end = max(cue_end, end)
        if end - cue_start >= 6 or len(pending) >= 18 or word.endswith((".", "!", "?", "。", "！", "？")):
            cues.append((cue_start, cue_end, joiner.join(pending)))
            pending.clear()
    if pending:
        cues.append((cue_start, cue_end, joiner.join(pending)))
    return cues


def _recover_uncovered_speech(
    utterances: list[tuple[float, float, str]], timed: list[tuple[float, float, str]], language: str
) -> list[tuple[float, float, str]]:
    """Preserve valid utterances; make fallback cues only from words outside them."""
    if not utterances:
        return _fallback_segments(timed, language)
    recovered: list[tuple[float, float, str]] = []
    pending: list[tuple[float, float, str]] = []
    utterance_index = 0
    for word in timed:
        start, end, _ = word
        before = utterance_index
        while utterance_index < len(utterances) and utterances[utterance_index][1] <= start:
            utterance_index += 1
        overlaps = utterance_index < len(utterances) and utterances[utterance_index][0] < end
        # A word that even partly overlaps an utterance may already be spoken
        # there (including smart-format rewrites). Prefer not to duplicate it.
        # Also flush across utterances that had no independently timed words.
        if pending and (overlaps or utterance_index != before):
            recovered.extend(_fallback_segments(pending, language))
            pending.clear()
        if not overlaps:
            pending.append(word)
    if pending:
        recovered.extend(_fallback_segments(pending, language))
    return list(merge_sorted(utterances, recovered))


def _read_result(payload: object, language: str) -> LongAudioResult:
    if not isinstance(payload, dict):
        raise DeepgramError("Deepgram returned an invalid transcription response.")
    try:
        results = payload["results"]
        alternative = results["channels"][0]["alternatives"][0]
        text = alternative["transcript"]
        raw_words = alternative.get("words", [])
        raw_utterances = results.get("utterances", [])
    except (AttributeError, IndexError, KeyError, TypeError):
        raise DeepgramError("Deepgram returned an incomplete transcription response.") from None
    if not isinstance(text, str) or not isinstance(raw_words, list) or not isinstance(raw_utterances, list):
        raise DeepgramError("Deepgram returned an invalid transcription response.")
    timed = [
        item
        for word in raw_words
        if (item := _timed_text(word, "punctuated_word") or _timed_text(word, "word")) is not None
    ]
    timed.sort()
    segments = [item for utterance in raw_utterances if (item := _timed_text(utterance, "transcript")) is not None]
    segments.sort()
    if timed:
        segments = _recover_uncovered_speech(segments, timed, language)
    if text.strip() and not segments:
        raise DeepgramError("Deepgram returned text without usable subtitle timing.")
    words = tuple((word, start, end) for start, end, word in timed)
    return LongAudioResult(LongAudioStatus.OK, segments, words=words)


def _post_audio(wav: Path, *, key: str, params: dict[str, str], cancel_event: Event | None) -> tuple[int, bytes] | None:
    """Run a bounded request in the existing Qt worker; None means Cancel."""
    from PyQt6.QtCore import QCoreApplication, QEventLoop, QFile, QIODevice, Qt, QTimer, QUrl, QUrlQuery
    from PyQt6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

    size = wav.stat().st_size
    if size > _MAX_AUDIO_BYTES:
        raise DeepgramError("The WAV exceeds Deepgram's 2 GB upload limit. Use local Whisper or a shorter file.")
    if QCoreApplication.instance() is None:
        raise DeepgramError("Deepgram transcription must be started from the Anki Miner desktop app.")

    query = QUrlQuery()
    for name, value in params.items():
        query.addQueryItem(name, value)
    url = QUrl(_ENDPOINT)
    url.setQuery(query)
    request = QNetworkRequest(url)
    request.setRawHeader(b"Authorization", f"Token {key}".encode("ascii"))
    request.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "audio/wav")
    request.setHeader(QNetworkRequest.KnownHeaders.ContentLengthHeader, size)
    request.setAttribute(QNetworkRequest.Attribute.DoNotBufferUploadDataAttribute, True)
    request.setAttribute(
        QNetworkRequest.Attribute.RedirectPolicyAttribute, QNetworkRequest.RedirectPolicy.ManualRedirectPolicy
    )
    audio = QFile(str(wav))
    if not audio.open(QIODevice.OpenModeFlag.ReadOnly):
        raise DeepgramError("Cannot open the local WAV for Deepgram transcription.")

    manager = QNetworkAccessManager()
    loop = QEventLoop()
    reply = manager.post(request, audio)
    if reply is None:
        audio.close()
        raise DeepgramError("Could not start the Deepgram request.")
    reply.finished.connect(loop.quit)
    timed_out = False

    def on_deadline() -> None:
        nonlocal timed_out
        timed_out = True
        reply.abort()

    def poll_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            reply.abort()

    deadline = QTimer()
    deadline.setSingleShot(True)
    deadline.setTimerType(Qt.TimerType.PreciseTimer)
    deadline.timeout.connect(on_deadline)
    poll = QTimer()
    poll.timeout.connect(poll_cancel)
    deadline.start(_REQUEST_DEADLINE_MS)
    if cancel_event is not None:
        poll.start(_CANCEL_POLL_MS)
        poll_cancel()
    try:
        if not reply.isFinished():
            loop.exec()
        if cancel_event is not None and cancel_event.is_set():
            return None
        if timed_out:
            raise DeepgramError("The Deepgram request reached its time limit. Nothing was retried.")
        status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        if isinstance(status, int) and not 200 <= status < 300:
            return status, b""
        if not isinstance(status, int) or reply.error() != QNetworkReply.NetworkError.NoError:
            raise DeepgramError("Could not reach Deepgram. Check your connection and try again.")
        return status, reply.readAll().data()
    finally:
        poll.stop()
        deadline.stop()
        if not reply.isFinished():
            reply.abort()
        audio.close()


def _upload(wav: Path, *, key: str, model: str, language: str, cancel_event: Event | None) -> LongAudioResult:
    response = _post_audio(
        wav,
        key=key,
        params={
            "model": model,
            "language": language,
            "smart_format": "true",
            "utterances": "true",
            "mip_opt_out": "true",
        },
        cancel_event=cancel_event,
    )
    if response is None:
        return LongAudioResult(LongAudioStatus.CANCELLED, [])
    status, body = response
    if status in {401, 403}:
        raise DeepgramError("Deepgram denied the request. Check the API key and project permissions.")
    if status in {402, 429}:
        raise DeepgramError(f"Deepgram refused the request (HTTP {status}). Check quota and rate limits.")
    if not 200 <= status < 300:
        raise DeepgramError(f"Deepgram transcription failed (HTTP {status}). Nothing was retried.")
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise DeepgramError("Deepgram returned unreadable transcription data.") from None
    return _read_result(payload, language)


def transcribe_media(
    config: AnkiMinerConfig,
    extractor: MediaExtractorService,
    media_path: Path,
    *,
    language: str,
    cancel_event: Event | None = None,
    on_extract_start: Callable[[], None] | None = None,
    on_transcribe_start: Callable[[], None] | None = None,
) -> LongAudioResult:
    """Extract the chosen audio track, stream its WAV once, and clean it up."""
    cancelled = cancel_event is not None and cancel_event.is_set
    if cancelled and cancelled():
        return LongAudioResult(LongAudioStatus.CANCELLED, [])
    try:
        key = resolve_api_key()
    except CredentialError as exc:
        raise DeepgramError(str(exc)) from None
    if not key:
        raise DeepgramError("Save a Deepgram API key in Transcription & Alignment or set DEEPGRAM_API_KEY.")
    model = config.deepgram_model
    language = _wire_language(model, language)
    config.media_temp_folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="anki-miner-deepgram-", dir=config.media_temp_folder) as directory:
        wav = Path(directory) / "audio.wav"
        if on_extract_start:
            on_extract_start()
        extracted = extractor.extract_full_audio(media_path, wav, cancel_event=cancel_event)
        if cancelled and cancelled():
            return LongAudioResult(LongAudioStatus.CANCELLED, [])
        if not extracted:
            return LongAudioResult(LongAudioStatus.EXTRACTION_FAILED, [])
        if on_transcribe_start:
            on_transcribe_start()
        if cancelled and cancelled():
            return LongAudioResult(LongAudioStatus.CANCELLED, [])
        result = _upload(wav, key=key, model=model, language=language, cancel_event=cancel_event)
        if cancelled and cancelled():
            return LongAudioResult(LongAudioStatus.CANCELLED, [])
        return result
