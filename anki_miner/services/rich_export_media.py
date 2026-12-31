"""Generate durable local media for explicitly selected rich export fields."""

from __future__ import annotations

import logging
import math
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from anki_miner.interfaces import ProgressCallback
from anki_miner.models.export import DEFAULT_EXPORT_POLICY, RichExportPolicy
from anki_miner.models.learning_candidate import AudioSourceStamp, LearningCandidate, representative_occurrence
from anki_miner.models.media import MediaData
from anki_miner.models.processing import RichExportAttemptResult
from anki_miner.models.word import TokenizedWord
from anki_miner.services.rich_export import (
    ExportMediaCandidate,
    ExportRecord,
    export_format_label,
    export_rich_candidates,
)
from anki_miner.services.sentence_audio import audio_source_stamp

if TYPE_CHECKING:
    from anki_miner.services.media_extractor import MediaExtractorService

logger = logging.getLogger(__name__)

_MEDIA_FIELDS = ("audio", "screenshot")
_AUDIO_EXTENSIONS = {".mp3", ".ogg", ".opus", ".wav", ".m4a", ".aac", ".flac"}
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
_MediaWindow = tuple[Path, float, float, tuple[float, float] | None]


def usable_media_file(path: Path | None) -> bool:
    """Reject missing files, directories and zero-byte outputs."""
    try:
        return path is not None and path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _valid_window(start: float | None, end: float | None) -> tuple[float, float] | None:
    if start is None or end is None or not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
        return None
    return (start, end)


def _candidate_window(
    candidate: LearningCandidate,
    fallback_video: Path | None,
    *,
    include_audio: bool,
    current_stamp: Callable[[Path], AudioSourceStamp | None] = audio_source_stamp,
) -> _MediaWindow | None:
    if "ai_generated_example" in candidate.review_flags:
        return None
    occurrence = representative_occurrence(candidate)
    candidate_video = candidate.video_file or fallback_video
    occurrence_video = occurrence.video_file if occurrence is not None else None
    video = occurrence_video or candidate_video
    if video is None or not video.is_file():
        return None
    audio = None
    if occurrence is not None:
        if any(current_stamp(stamp[0]) != stamp for stamp in occurrence.sentence_audio_sources):
            # The prepared text may have been projected onto a shorter sentence.
            # Replaying its old cue against changed source files is not safe.
            return None
        if include_audio and occurrence.sentence_audio_window is not None:
            audio = _valid_window(*occurrence.sentence_audio_window)
        timing = _valid_window(occurrence.cue_start, occurrence.cue_end)
        if timing is not None:
            return (video.resolve(), *timing, audio)
        # Untimed legacy occurrences can use the candidate-level cue only
        # when explicit provenance does not identify a different video/cue.
        if (
            occurrence_video is not None
            and candidate_video is not None
            and (occurrence_video.resolve() != candidate_video.resolve())
        ):
            return None
        if any(
            old and current and old != current
            for old, current in (
                (occurrence.source, candidate.source),
                (occurrence.episode, candidate.episode),
                (occurrence.sentence_id, candidate.sentence_id),
                (occurrence.source_sentence, candidate.source_sentence),
            )
        ):
            return None
    candidate_timing = _valid_window(candidate.cue_start, candidate.cue_end)
    return (video.resolve(), *candidate_timing, audio) if candidate_timing is not None else None


def _with_media_refs(
    candidate: LearningCandidate,
    refs: Mapping[str, str],
    window: _MediaWindow | None,
) -> LearningCandidate:
    chosen = representative_occurrence(candidate)
    audio = refs.get("audio")
    image = refs.get("screenshot")
    return replace(
        candidate,
        audio_ref=audio,
        screenshot_ref=image,
        occurrences=[
            (
                replace(
                    occ,
                    audio_ref=audio,
                    screenshot_ref=image,
                    cue_start=window[1] if window is not None else occ.cue_start,
                    cue_end=window[2] if window is not None else occ.cue_end,
                )
                if occ is chosen
                else replace(occ, audio_ref=None, screenshot_ref=None)
            )
            for occ in candidate.occurrences
        ],
    )


def _extract_sidecar(
    candidates: Sequence[LearningCandidate],
    extractor: MediaExtractorService,
    folder: Path,
    fields: tuple[str, ...],
    *,
    fallback_video: Path | None,
    cancelled: Callable[[], bool],
    progress: ProgressCallback | None,
    allow_partial: bool,
    probe_audio_bounds: bool,
    audio_track_override: int | None,
) -> tuple[list[ExportMediaCandidate], int, bool]:
    current_stamp = lru_cache(maxsize=256)(audio_source_stamp)
    windows = [
        _candidate_window(candidate, fallback_video, include_audio="audio" in fields, current_stamp=current_stamp)
        for candidate in candidates
    ]
    by_video: dict[Path, dict[_MediaWindow, TokenizedWord]] = defaultdict(dict)
    for window in dict.fromkeys(windows):
        if window is None:
            continue
        video, start, end, audio = window
        by_video[video][window] = TokenizedWord(
            surface="clip",
            lemma="clip",
            reading="",
            sentence="",
            start_time=start,
            end_time=end,
            duration=end - start,
            video_file=video,
            sentence_audio_window=audio,
        )
    refs_by_window: dict[_MediaWindow, dict[str, str]] = {}
    audio_clips: dict[_MediaWindow, tuple[float, float]] = {}
    next_asset = 1
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=folder) as staging:
        staged = Path(staging).resolve()
        for video, words in by_video.items():
            if cancelled():
                break
            try:
                media_by_id = {
                    id(word): data
                    for word, data in extractor.extract_media_batch(
                        video,
                        list(words.values()),
                        progress,
                        cancelled_check=cancelled,
                        temp_folder=staged,
                        include_audio="audio" in fields,
                        include_screenshot="screenshot" in fields,
                        keep_partial=True,
                        audio_track_override=audio_track_override,
                    )
                }
            except Exception:
                if not allow_partial:
                    raise
                continue
            if cancelled():
                break
            for window, word in words.items():
                data = media_by_id.get(id(word), MediaData())
                refs: dict[str, str] = {}
                local: dict[str, Path] = {}
                for field in fields:
                    path = data.audio_path if field == "audio" else data.screenshot_path
                    allowed = _AUDIO_EXTENSIONS if field == "audio" else _IMAGE_EXTENSIONS
                    if path is None or path.suffix.lower() not in allowed or not usable_media_file(path):
                        continue
                    resolved = path.resolve()
                    if not resolved.is_relative_to(staged):
                        continue
                    local[field] = resolved
                if not allow_partial and len(local) != len(fields):
                    continue
                for field, asset in local.items():
                    target = folder / f"{next_asset:06d}{asset.suffix.lower()}"
                    next_asset += 1
                    asset.replace(target)
                    refs[field] = f"{folder.name}/{target.name}"
                    if field == "audio" and probe_audio_bounds and data.audio_source_range is not None:
                        measured_bounds = _measure_audio_bounds(extractor, target, data.audio_source_range)
                        if measured_bounds is not None:
                            audio_clips[window] = measured_bounds
                refs_by_window[window] = refs
    prepared = []
    missing = 0
    for candidate, window in zip(candidates, windows, strict=True):
        refs = refs_by_window.get(window, {}) if window is not None else {}
        missing += len(refs) != len(fields)
        details: dict[str, Any] = {}
        if allow_partial:
            details.update({f"{field}_status": "available" if field in refs else "missing" for field in fields})
        if window is not None and window in audio_clips:
            details["audio_clip_start"], details["audio_clip_end"] = audio_clips[window]
        if "audio" in refs and candidate.study_sentence:
            occurrence = representative_occurrence(candidate)
            source_sentence = (
                occurrence.source_sentence
                if occurrence is not None and occurrence.source_sentence is not None
                else candidate.source_sentence
            )
            if candidate.study_sentence != source_sentence:
                details["audio_origin"] = "source"
        prepared.append(ExportMediaCandidate(_with_media_refs(candidate, refs, window), details))
    return prepared, missing, next_asset > 1


def _measure_audio_bounds(
    extractor: MediaExtractorService,
    audio: Path,
    source_range: tuple[float, float],
) -> tuple[float, float] | None:
    try:
        start, requested_end = source_range
        duration = extractor.probe_exported_audio_duration(audio)
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (float, int))
            or not math.isfinite(duration)
            or duration <= 0
        ):
            return None
        return _valid_window(start, min(requested_end, start + duration))
    except Exception as exc:  # noqa: BLE001 - unverifiable bounds must not block a verified asset.
        logger.warning("Exported audio duration unavailable (%s)", type(exc).__name__)
        return None


def export_with_selected_media(
    path: Path | None,
    candidates: Sequence[LearningCandidate],
    *,
    format: str,  # noqa: A002 - matches the rich export public contract.
    fields: Sequence[str],
    extractor: MediaExtractorService,
    title: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    fallback_video: Path | None = None,
    cancelled: Callable[[], bool] = lambda: False,
    progress: ProgressCallback | None = None,
    attempt: int = 1,
    is_retry: bool = False,
    policy: RichExportPolicy = DEFAULT_EXPORT_POLICY,
) -> RichExportAttemptResult:
    """Publish all rows with strict or explicitly best-effort media semantics.

    The export file is the last artifact published. Media stays in a sibling
    directory after success; any failed or cancelled attempt removes its own
    directory. Retrying uses saved candidate timings, never another AI call.
    """

    def publish(entries: Sequence[ExportRecord]) -> RichExportAttemptResult:
        return export_rich_candidates(
            path,
            entries,
            format=format,
            fields=fields,
            title=title,
            metadata=metadata,
            cancelled=cancelled,
            attempt=attempt,
            is_retry=is_retry,
            policy=policy,
        )

    requested = tuple(field for field in _MEDIA_FIELDS if field in fields)
    if path is None or not requested or not candidates:
        return publish(candidates)
    label = export_format_label(format)

    def failed(code: str, message: str, count: int) -> RichExportAttemptResult:
        return RichExportAttemptResult(
            format=format,
            status="failed",
            expected_count=len(candidates),
            failed_count=count,
            error_code=code,
            error_message=message,
            attempt=attempt,
            is_retry=is_retry,
        )

    def cancelled_result() -> RichExportAttemptResult:
        return RichExportAttemptResult(
            format=format,
            status="cancelled",
            expected_count=len(candidates),
            failed_count=len(candidates),
            error_code="export_cancelled",
            error_message=f"{label} export was cancelled before publication.",
            attempt=attempt,
            is_retry=is_retry,
        )

    if cancelled():
        return cancelled_result()
    try:
        folder = Path(tempfile.mkdtemp(prefix="anki-media-", dir=path.parent))
    except OSError:
        return failed("export_publish_failed", f"{label} export could not create its media folder.", len(candidates))
    published = False
    try:
        try:
            prepared, missing, has_assets = _extract_sidecar(
                candidates,
                extractor,
                folder,
                requested,
                fallback_video=fallback_video,
                cancelled=cancelled,
                progress=progress,
                allow_partial=policy.media_policy == "available",
                probe_audio_bounds=(
                    (format == "json" and policy.json_scope == "full_provenance")
                    or any(field in fields for field in ("audio_clip_start", "audio_clip_end"))
                ),
                audio_track_override=policy.audio_track_override,
            )
        except Exception:  # noqa: BLE001 - never expose raw paths, content, or encoder errors.
            if cancelled():
                return cancelled_result()
            return failed(
                "export_media_preparation_failed",
                f"{label} export could not prepare the requested media.",
                len(candidates),
            )
        if cancelled():
            return cancelled_result()
        if missing and policy.media_policy != "available":
            return failed(
                "export_required_media_missing",
                f"{label} export was not written: {missing} of {len(candidates)} candidate(s) lack requested "
                "media. Check source video and cue timings, or export without audio and screenshot fields.",
                missing,
            )
        result = publish(prepared)
        published = result.status == "succeeded" and has_assets
        return replace(result, missing_media_count=missing)
    finally:
        if not published:
            shutil.rmtree(folder, ignore_errors=True)
