"""Opt-in Deepgram prerecorded transcription; no local Whisper runtime needed."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import requests

from anki_miner.services.asr.long_audio import LongAudioResult, LongAudioStatus

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from anki_miner.config.config import AnkiMinerConfig
    from anki_miner.services.media_extractor import MediaExtractorService

_ENDPOINT = "https://api.deepgram.com/v1/listen"
_MAX_AUDIO_BYTES = 2_000_000_000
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
    return bool(os.environ.get("DEEPGRAM_API_KEY", "").strip())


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
        if not pending:
            cue_start = start
        pending.append(word)
        cue_end = end
        if end - cue_start >= 6 or len(pending) >= 18 or word.endswith((".", "!", "?", "。", "！", "？")):
            cues.append((cue_start, cue_end, joiner.join(pending)))
            pending.clear()
    if pending:
        cues.append((cue_start, cue_end, joiner.join(pending)))
    return cues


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
    if (not segments or len(segments) != len(raw_utterances)) and text.strip():
        segments = _fallback_segments(timed, language)
    if text.strip() and not segments:
        raise DeepgramError("Deepgram returned text without usable subtitle timing.")
    words = tuple((word, start, end) for start, end, word in timed)
    return LongAudioResult(LongAudioStatus.OK, segments, words=words)


def _upload(wav: Path, *, key: str, model: str, language: str) -> LongAudioResult:
    if wav.stat().st_size > _MAX_AUDIO_BYTES:
        raise DeepgramError("The WAV exceeds Deepgram's 2 GB upload limit. Use local Whisper or a shorter file.")
    try:
        with (
            wav.open("rb") as audio,
            requests.post(
                _ENDPOINT,
                params={
                    "model": model,
                    "language": language,
                    "smart_format": "true",
                    "utterances": "true",
                    "mip_opt_out": "true",
                },
                headers={"Authorization": f"Token {key}", "Content-Type": "audio/wav"},
                data=audio,
                timeout=(10, 610),
                allow_redirects=False,
            ) as response,
        ):
            status = response.status_code
            if status in {401, 403}:
                raise DeepgramError("Deepgram denied the request. Check the API key and project permissions.")
            if status in {402, 429}:
                raise DeepgramError(f"Deepgram refused the request (HTTP {status}). Check quota and rate limits.")
            if not 200 <= status < 300:
                raise DeepgramError(f"Deepgram transcription failed (HTTP {status}). Nothing was retried.")
            payload = response.json()
    except requests.exceptions.JSONDecodeError:
        raise DeepgramError("Deepgram returned unreadable transcription data.") from None
    except requests.Timeout:
        raise DeepgramError("The Deepgram request timed out. Nothing was retried.") from None
    except requests.RequestException:
        raise DeepgramError("Could not reach Deepgram. Check your connection and try again.") from None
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
    key = os.environ.get("DEEPGRAM_API_KEY", "").strip()
    if not key or not key.isascii() or any(ch.isspace() for ch in key):
        raise DeepgramError("Set a valid DEEPGRAM_API_KEY in Anki Miner's environment before generating subtitles.")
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
        # A request already delivered to Deepgram cannot be undone. Cancel
        # stops subsequent files and discards this reply rather than publishing.
        result = _upload(wav, key=key, model=model, language=language)
        if cancelled and cancelled():
            return LongAudioResult(LongAudioStatus.CANCELLED, [])
        return result
