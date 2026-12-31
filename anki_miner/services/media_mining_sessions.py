"""Persist media parse checkpoints without caching delivery or known-word state."""

from __future__ import annotations

import base64
import binascii
import contextlib
import logging
from collections import Counter
from dataclasses import asdict, dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from anki_miner import __version__
from anki_miner.models.processing import NotMinedReason
from anki_miner.models.word import LineLemmas, TokenizedWord
from anki_miner.models.youtube import FetchedMedia
from anki_miner.services.mining_sessions import (
    MiningSessionError,
    MiningSessionStore,
    decode_session_line,
    decode_session_word,
    encode_session_line,
    encode_session_word,
    file_identity,
    session_key,
)
from anki_miner.services.word_timing import word_timing_path

if TYPE_CHECKING:
    from anki_miner.config import AnkiMinerConfig

logger = logging.getLogger(__name__)
_PARSE_STAGE = "subtitle-parse-v1"
_ONLINE_STAGE = "completed-subtitle-v1"
_MAX_SUBTITLE_BYTES = 16 * 1024 * 1024
_SUBTITLE_SUFFIXES = frozenset({".srt", ".ass", ".ssa", ".vtt"})

_PARSE_SETTINGS = (
    "language",
    "script_variant",
    "allowed_pos",
    "excluded_subtypes",
    "excluded_wordsets",
    "mine_number_counters",
    "mine_grammar_points",
    "german_offline_phrase_suggestions",
    "mine_interjections",
    "mine_person_names",
    "mine_te_auxiliaries",
    "exclude_hiragana_only_words",
    "exclude_katakana_only_words",
    "use_subtitle_regex_filter",
    "subtitle_regex_filter",
    "subtitle_regex_replacement",
    "bold_target_in_sentence",
    "skip_opening_ending",
    "bypass_optional_filters",
)


def _stat_hint(path: Path) -> list[int] | None:
    try:
        info = path.stat()
    except OSError:
        return None
    return [info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino]


def _resource_versions(config: AnkiMinerConfig) -> dict[str, object]:
    from anki_miner.languages.registry import config_language

    language = config_language(config)
    # The app version covers bundled parser code. Model packages can be
    # updated independently, so include the installed tokenizer dependencies.
    packages = ("fugashi", "unidic-lite", "spacy", "kiwipiepy", "jieba", "pysubs2")
    revisions: dict[str, str] = {}
    for package in (
        *packages,
        f"{language}_core_news_sm",
        f"{language}_core_news_md",
        f"{language}_core_web_sm",
        f"{language}_dep_news_trf",
    ):
        with contextlib.suppress(PackageNotFoundError):
            revisions[package] = version(package)
    return {
        "app": __version__,
        "packages": revisions,
        "dictionaries": [
            {
                **asdict(entry),
                "resource": _stat_hint(config.dicts_root / entry.dict_id) if entry.dict_id else None,
            }
            for entry in config.dictionary_chain
        ],
        "jmdict": _stat_hint(config.jmdict_path),
        "whitelist": (
            file_identity(config.whitelist_path)
            if config.use_whitelist and config.whitelist_path and config.whitelist_path.is_file()
            else None
        ),
    }


@dataclass
class MediaParseCheckpoint:
    words: list[TokenizedWord]
    lines: list[LineLemmas] | None
    front_counts: Counter[str]
    rejects: dict[str, NotMinedReason]

    def to_payload(self) -> dict[str, object]:
        return {
            "words": [encode_session_word(word) for word in self.words],
            "lines": [encode_session_line(line) for line in self.lines] if self.lines is not None else None,
            "front_counts": dict(self.front_counts),
            "rejects": {word: reason.name for word, reason in self.rejects.items()},
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> MediaParseCheckpoint:
        return cls(
            [decode_session_word(word) for word in payload["words"]],
            [decode_session_line(line) for line in payload["lines"]] if payload["lines"] is not None else None,
            Counter(payload["front_counts"]),
            {word: NotMinedReason[value] for word, value in payload["rejects"].items()},
        )


class SavedSessionKwargs(TypedDict, total=False):
    saved_session: MediaMiningSession


def saved_session_kwargs(session: MediaMiningSession | None) -> SavedSessionKwargs:
    return {"saved_session": session} if session is not None else {}


class MediaMiningSession:
    """One explicit media job launch; each track/episode has its own checkpoint."""

    def __init__(self, config: AnkiMinerConfig, *, start_fresh: bool = False) -> None:
        self.config = config
        self.store = MiningSessionStore(config.known_words_db_path.parent / "mining_sessions")
        self.start_fresh = start_fresh
        self._reset_keys: set[str] = set()
        self._resources: dict[str, object] | None = None

    def parse_key(
        self,
        subtitle: Path,
        *,
        offset: float,
        ranges: object,
        line_index: bool,
    ) -> str | None:
        try:
            if self._resources is None:
                self._resources = _resource_versions(self.config)
            policy = {name: getattr(self.config, name) for name in _PARSE_SETTINGS}
            policy.update(offset=offset, ranges=ranges, line_index=line_index, resources=self._resources)
            return session_key(
                "media-subtitle-parse",
                {
                    "subtitle": file_identity(subtitle),
                    "format": subtitle.suffix.lower(),
                },
                policy,
            )
        except (OSError, TypeError, ValueError, AttributeError):
            logger.debug("Media input could not be fingerprinted for a saved parse", exc_info=True)
            return None

    def begin_series(
        self,
        video_folder: Path,
        subtitle_folder: Path,
        offset: float,
        secondary_folder: Path | None,
        secondary_offset: float,
    ) -> bool:
        """Record an explicitly launched series and report whether it is being reopened.

        This marker never vouches for successful deliveries. When the source
        folders match, reopening always requires review even if their content
        changed; the individual parse/draft keys decide which data still fits.
        """
        try:
            key = session_key(
                "video-series-launch",
                {
                    "video": str(video_folder.resolve()),
                    "subtitle": str(subtitle_folder.resolve()),
                    "translation": str(secondary_folder.resolve()) if secondary_folder is not None else None,
                },
                {"language": self.config.language, "offset": offset, "translation_offset": secondary_offset},
            )
            reopened = not self.start_fresh and self.store.load(key, "launched") is not None
            self.store.save(key, "launched", {"review_before_delivery": True})
            return reopened
        except (MiningSessionError, OSError, TypeError, ValueError):
            # Session state is optional, but never proceed unattended when a
            # requested resume could not prove whether this is a fresh series.
            logger.warning("Could not check the saved series; requiring review", exc_info=True)
            return not self.start_fresh

    def configure_curator(
        self,
        worker: object,
        media: Path,
        subtitle: Path,
        *,
        kind: str,
        offset: float,
        secondary: Path | None = None,
        secondary_offset: float = 0.0,
        audio_track: int | None = None,
        online_identity: str | None = None,
    ) -> None:
        # Use the stable paths as local draft locators, not provider payloads.
        # The curator also validates the exact offered words against its saved
        # draft; subtitle/translation contents and timing determine the key.
        worker.curation_session_store = self.store  # type: ignore[attr-defined]
        worker.curation_session_key = None  # type: ignore[attr-defined]
        try:
            key = session_key(
                kind,
                {
                    "media": online_identity or str(media.resolve()),
                    "media_revision": None if online_identity is not None else _stat_hint(media),
                    "subtitle": subtitle.suffix.lower() if online_identity is not None else str(subtitle.resolve()),
                    "subtitle_revision": file_identity(subtitle),
                    "translation": file_identity(secondary) if secondary is not None else None,
                },
                {
                    "language": self.config.language,
                    "timing_offset": offset,
                    "translation_offset": secondary_offset,
                    "audio_track": audio_track,
                    "version": 1,
                },
            )
            self.reset_once(key)
            worker.curation_session_key = key  # type: ignore[attr-defined]
            worker.curation_session_item = online_identity or str(media.resolve())  # type: ignore[attr-defined]
            worker.curation_session_resuming = not self.start_fresh  # type: ignore[attr-defined]
        except (MiningSessionError, OSError, TypeError, ValueError):
            logger.debug("Media curation checkpoint is unavailable", exc_info=True)

    def reset_once(self, key: str) -> None:
        if self.start_fresh and key not in self._reset_keys:
            self.store.delete(key)
            self._reset_keys.add(key)

    def _skip_existing(self, key: str) -> bool:
        if self.start_fresh and key not in self._reset_keys:
            self._reset_keys.add(key)
            return True
        return False

    def load_parse(self, key: str) -> MediaParseCheckpoint | None:
        try:
            if self._skip_existing(key):
                return None
            payload = self.store.load(key, _PARSE_STAGE)
            return MediaParseCheckpoint.from_payload(payload) if payload is not None else None
        except (MiningSessionError, AttributeError, KeyError, TypeError, ValueError, RecursionError):
            logger.debug("Ignoring unreadable media parse checkpoint", exc_info=True)
            return None

    def online_subtitle_key(self, fetched: FetchedMedia, *, stage: str, sub_mode: str) -> str | None:
        try:
            policy = {"app": __version__, "mode": sub_mode, "language": self.config.language}
            if stage == "transcribe":
                # This mining route explicitly uses the existing local ASR path.
                policy.update(model=self.config.asr_model, device=self.config.asr_device)
            else:
                policy.update(alass=str(self.config.alass_location), ffmpeg=str(self.config.ffmpeg_location))
            return session_key(
                f"online-subtitle-{stage}",
                {
                    "media": file_identity(fetched.video_file),
                    "subtitle": file_identity(fetched.subtitle_file) if fetched.subtitle_file is not None else None,
                    "subtitle_format": fetched.subtitle_file.suffix.lower() if fetched.subtitle_file else None,
                },
                policy,
            )
        except (OSError, ValueError, TypeError):
            logger.debug("Online subtitle checkpoint is unavailable", exc_info=True)
            return None

    def load_online_subtitle(self, key: str, fetched: FetchedMedia, workspace: Path) -> FetchedMedia | None:
        try:
            if self._skip_existing(key):
                return None
            saved = self.store.load(key, _ONLINE_STAGE)
            if saved is None or saved.get("suffix") not in _SUBTITLE_SUFFIXES:
                return None
            subtitle_data = base64.b64decode(saved["subtitle"], validate=True)
            timings = base64.b64decode(saved["timings"], validate=True) if saved.get("timings") else None
            if (
                not subtitle_data
                or len(subtitle_data) > _MAX_SUBTITLE_BYTES
                or (timings is not None and len(timings) > _MAX_SUBTITLE_BYTES)
            ):
                return None
            subtitle = workspace / f"saved-mining-subtitle{saved['suffix']}"
            subtitle.write_bytes(subtitle_data)
            if timings is not None:
                word_timing_path(subtitle).write_bytes(timings)
            return replace(fetched, subtitle_file=subtitle)
        except (MiningSessionError, OSError, KeyError, TypeError, ValueError, binascii.Error):
            logger.debug("Ignoring unreadable saved online subtitle", exc_info=True)
            return None

    def save_online_subtitle(self, key: str, subtitle: Path) -> None:
        try:
            suffix = subtitle.suffix.lower()
            if suffix not in _SUBTITLE_SUFFIXES or not 0 < subtitle.stat().st_size <= _MAX_SUBTITLE_BYTES:
                return
            timing = word_timing_path(subtitle)
            timing_data = (
                base64.b64encode(timing.read_bytes()).decode("ascii")
                if timing.is_file() and timing.stat().st_size <= _MAX_SUBTITLE_BYTES
                else None
            )
            self.store.save(
                key,
                _ONLINE_STAGE,
                {
                    "suffix": suffix,
                    "subtitle": base64.b64encode(subtitle.read_bytes()).decode("ascii"),
                    "timings": timing_data,
                },
            )
        except (MiningSessionError, OSError, TypeError, ValueError):
            logger.warning("Could not save an online subtitle checkpoint", exc_info=True)

    def save_parse(self, key: str, checkpoint: MediaParseCheckpoint) -> None:
        try:
            self.store.save(key, _PARSE_STAGE, checkpoint.to_payload())
        except (MiningSessionError, TypeError, ValueError, RecursionError):
            logger.warning("Could not save parsed media results", exc_info=True)
