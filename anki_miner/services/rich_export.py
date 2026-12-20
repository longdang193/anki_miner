"""Deterministic Markdown, CSV, and JSON exports for learning candidates."""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anki_miner.models.export import DEFAULT_EXPORT_POLICY, RichExportPolicy
from anki_miner.models.learning_candidate import (
    LearningCandidate,
    TranslationSource,
    occurrence_identity,
    representative_occurrence,
    representative_occurrence_id,
)
from anki_miner.models.processing import RichExportAttemptResult
from anki_miner.utils.atomic_io import atomic_write_new_path, atomic_write_path

_FORMAT_LABELS: dict[str, str] = {
    "markdown": "Markdown",
    "csv": "CSV",
    "json": "JSON",
}


class RichExportSerializationError(ValueError):
    """One or more export records could not be serialized."""


class RichExportCancelledError(RuntimeError):
    """Export was cancelled before atomic publication."""


def export_format_label(format_name: str) -> str:
    """Return a human-readable format label for Activity/Console reporting."""
    return _FORMAT_LABELS.get(format_name, format_name.upper() if format_name else "Export")

DEFAULT_FIELDS = (
    "expression",
    "definition",
    "study_sentence",
    "source_sentence",
    "sentence_translation",
    "category",
    "grammar_pattern",
    "example",
    "cefr",
    "source",
)
SUPPORTED_FIELDS = (
    *DEFAULT_FIELDS,
    "kind",
    "learning_reason",
    "frequency_rank",
    "pos",
    "start_time",
    "end_time",
    "audio",
    "screenshot",
    "source_spans",
    "extraction_method",
    "audio_clip_start",
    "audio_clip_end",
    "study_sentence_source",
    "audio_origin",
)
_MEDIA_STATUS_FIELDS = ("audio_status", "screenshot_status")
_FIELD_LABELS = {
    "expression": "Expression",
    "definition": "Definition",
    "source_sentence": "Source sentence",
    "study_sentence": "Study sentence",
    "study_sentence_source": "Study sentence origin",
    "category": "Category",
    "grammar_pattern": "Grammar pattern",
    "example": "Example",
    "cefr": "CEFR",
    "source": "Source",
    "kind": "Kind",
    "sentence_translation": "Sentence translation",
    "learning_reason": "Learning reason",
    "frequency_rank": "Frequency rank",
    "pos": "Part of speech",
    "start_time": "Subtitle cue start time",
    "end_time": "Subtitle cue end time",
    "audio": "Audio",
    "audio_origin": "Audio origin",
    "screenshot": "Screenshot",
    "source_spans": "Source token spans",
    "extraction_method": "Extraction method",
    "audio_clip_start": "Exported audio start time",
    "audio_clip_end": "Exported audio end time",
    "audio_status": "Audio status",
    "screenshot_status": "Screenshot status",
}
_JSON_METADATA_FIELDS = (
    "candidate_id",
    "kind",
    "surface",
    "episode",
    "sentence_id",
    "source_spans",
    "cue_start",
    "cue_end",
    "timing_scope",
    "audio_ref",
    "screenshot_ref",
    "sentence_translation_source",
    "source_sentence_translation",
    "source_sentence_translation_source",
    "extraction_method",
    "review_flags",
    "curation_state",
    "representative_occurrence_id",
    "occurrences",
    "study_sentence",
    "study_sentence_source",
    "spans",
    "cue_timing",
    "audio_clip_start",
    "audio_clip_end",
    "audio_origin",
)


def export_field_label(field: str) -> str:
    return _FIELD_LABELS.get(field, field)
_MARKDOWN_SPECIAL = str.maketrans({char: f"\\{char}" for char in r"\`*_{}[]<>()#+-.!|"})
_EXPORT_MEDIA_LINK = re.compile(r"anki-media-[a-z0-9_]+/[0-9]+\.[a-z0-9]+")


@dataclass(frozen=True)
class ExportMediaCandidate:
    candidate: LearningCandidate
    fields: Mapping[str, Any]


ExportRecord = Mapping[str, Any] | LearningCandidate | ExportMediaCandidate


def write_rich_export(
    path: Path,
    candidates: Sequence[ExportRecord],
    format: str,  # noqa: A002 - the public contract names this argument `format`.
    fields: Sequence[str] = DEFAULT_FIELDS,
    title: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    *,
    policy: RichExportPolicy = DEFAULT_EXPORT_POLICY,
) -> int:
    """Atomically serialize candidates and return the number of records written.

    Missing selected fields become empty CSV cells and JSON nulls. CSV values
    whose first non-whitespace character is ``= + - @`` gain a leading
    apostrophe; JSON values remain unchanged.
    """
    data, expected_count, _serialized_count, failed_count = _serialize_rich_export(
        candidates, format=format, fields=fields, title=title, metadata=metadata, policy=policy,
    )
    if failed_count > 0:
        label = export_format_label(format)
        raise RichExportSerializationError(
            f"{label} export serialization failed for {failed_count} of {expected_count} record(s)."
        )

    with atomic_write_path(path) as staged:
        staged.write_bytes(data)
    return expected_count


def _publish_without_overwrite(path: Path, data: bytes, cancelled: Callable[[], bool]) -> Path:
    """Publish atomically to *path* or the next available numbered sibling."""
    suffix = 1
    while True:
        candidate = path if suffix == 1 else path.with_name(f"{path.stem} ({suffix}){path.suffix}")
        try:
            with atomic_write_new_path(candidate) as staged:
                staged.write_bytes(data)
                if cancelled():
                    raise RichExportCancelledError("cancelled before publication")
            return candidate
        except FileExistsError:
            suffix += 1


def export_rich_candidates(
    path: Path | None,
    candidates: Sequence[ExportRecord],
    format: str,  # noqa: A002 - matches write_rich_export contract.
    fields: Sequence[str] = DEFAULT_FIELDS,
    title: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    *,
    cancelled: Callable[[], bool] = lambda: False,
    attempt: int = 1,
    is_retry: bool = False,
    policy: RichExportPolicy = DEFAULT_EXPORT_POLICY,
) -> RichExportAttemptResult:
    """Serialize and atomically publish candidates, returning a reconciled terminal outcome.

    Failure messages use bounded application-controlled templates and never
    include raw exception text, credentials, or source dialogue.
    """
    expected_count = len(candidates)
    label = export_format_label(format)
    if path is None:
        return RichExportAttemptResult(
            format=format,
            status="failed",
            path="",
            expected_count=expected_count,
            serialized_count=0,
            published_count=0,
            failed_count=expected_count,
            error_code="export_destination_missing",
            error_message="Export destination path is required.",
            attempt=attempt,
            is_retry=is_retry,
        )

    if cancelled():
        return RichExportAttemptResult(
            format=format,
            status="cancelled",
            path="",
            expected_count=expected_count,
            serialized_count=0,
            published_count=0,
            failed_count=expected_count,
            error_code="export_cancelled",
            error_message=f"{label} export was cancelled before publication.",
            attempt=attempt,
            is_retry=is_retry,
        )

    try:
        data, expected_count, serialized_count, failed_count = _serialize_rich_export(
            candidates, format=format, fields=fields, title=title, metadata=metadata, policy=policy,
        )
    except ValueError:
        return RichExportAttemptResult(
            format=format,
            status="failed",
            path="",
            expected_count=expected_count,
            serialized_count=0,
            published_count=0,
            failed_count=expected_count,
            error_code="export_configuration_invalid",
            error_message="Export format, field selection, or metadata is invalid.",
            attempt=attempt,
            is_retry=is_retry,
        )
    except Exception:  # noqa: BLE001 - safe template prevents leaking record/dialogue/exception text
        return RichExportAttemptResult(
            format=format,
            status="failed",
            path="",
            expected_count=expected_count,
            serialized_count=0,
            published_count=0,
            failed_count=expected_count,
            error_code="export_serialization_failed",
            error_message=f"{label} export serialization failed for {expected_count} of {expected_count} record(s).",
            attempt=attempt,
            is_retry=is_retry,
        )

    if failed_count > 0:
        return RichExportAttemptResult(
            format=format,
            status="failed",
            path="",
            expected_count=expected_count,
            serialized_count=serialized_count,
            published_count=0,
            failed_count=expected_count,
            error_code="export_serialization_failed",
            error_message=f"{label} export serialization failed for {failed_count} of {expected_count} record(s).",
            attempt=attempt,
            is_retry=is_retry,
        )

    if cancelled():
        return RichExportAttemptResult(
            format=format,
            status="cancelled",
            path="",
            expected_count=expected_count,
            serialized_count=serialized_count,
            published_count=0,
            failed_count=expected_count,
            error_code="export_cancelled",
            error_message=f"{label} export was cancelled before publication.",
            attempt=attempt,
            is_retry=is_retry,
        )

    try:
        published_path = _publish_without_overwrite(path, data, cancelled)
    except RichExportCancelledError:
        return RichExportAttemptResult(
            format=format,
            status="cancelled",
            path="",
            expected_count=expected_count,
            serialized_count=serialized_count,
            published_count=0,
            failed_count=expected_count,
            error_code="export_cancelled",
            error_message=f"{label} export was cancelled before publication.",
            attempt=attempt,
            is_retry=is_retry,
        )
    except OSError:
        return RichExportAttemptResult(
            format=format,
            status="failed",
            path="",
            expected_count=expected_count,
            serialized_count=serialized_count,
            published_count=0,
            failed_count=expected_count,
            error_code="export_publish_failed",
            error_message=f"{label} export could not be written to the destination file.",
            attempt=attempt,
            is_retry=is_retry,
        )

    return RichExportAttemptResult(
        format=format,
        status="succeeded",
        path=str(published_path),
        expected_count=expected_count,
        serialized_count=serialized_count,
        published_count=expected_count,
        failed_count=0,
        error_code=None,
        error_message="",
        attempt=attempt,
        is_retry=is_retry,
    )


def _serialize_rich_export(
    candidates: Sequence[ExportRecord],
    *,
    format: str,  # noqa: A002 - matches public contract
    fields: Sequence[str],
    title: str | None,
    metadata: Mapping[str, Any] | None,
    policy: RichExportPolicy,
) -> tuple[bytes, int, int, int]:
    columns = tuple(field for field in SUPPORTED_FIELDS if field in fields)
    unknown = set(fields).difference(SUPPORTED_FIELDS)
    if unknown:
        raise ValueError(f"Unsupported rich export fields: {', '.join(sorted(unknown))}")
    if format not in ("markdown", "csv", "json"):
        raise ValueError(f"Unsupported rich export format: {format}")
    if policy.json_scope not in {"selected_fields", "full_provenance"} or policy.media_policy not in {
        "require_all", "available",
    }:
        raise ValueError("Unsupported rich export policy")
    if policy.media_policy == "available":
        columns += tuple(field for field in _MEDIA_STATUS_FIELDS if field.removesuffix("_status") in fields)

    expected_count = len(candidates)
    serialized_count = 0
    failed_count = 0

    if format == "csv":
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(columns)
        for candidate in candidates:
            try:
                record = _record(candidate)
                row = [_csv_value(record.get(field)) for field in columns]
                row_buf = io.StringIO(newline="")
                csv.writer(row_buf).writerow(row)
                row_buf.getvalue().encode("utf-8")
                writer.writerow(row)
                serialized_count += 1
            except Exception:  # noqa: BLE001 - isolate per-record serialization failure
                failed_count += 1
        if failed_count > 0:
            return b"", expected_count, serialized_count, failed_count
        return buffer.getvalue().encode("utf-8-sig"), expected_count, serialized_count, 0

    if format == "json":
        json_records: list[dict[str, Any]] = []
        for candidate in candidates:
            try:
                record = _record(candidate)
                json_record = {field: record.get(field) for field in columns}
                if policy.json_scope == "full_provenance":
                    json_record.update({field: record[field] for field in _JSON_METADATA_FIELDS if field in record})
                json.dumps(json_record, ensure_ascii=False, allow_nan=False)
                json_records.append(json_record)
                serialized_count += 1
            except Exception:  # noqa: BLE001 - isolate per-record serialization failure
                failed_count += 1
        if failed_count > 0:
            return b"", expected_count, serialized_count, failed_count
        document: dict[str, Any] = {"schema_version": 2}
        if metadata and policy.json_scope == "selected_fields":
            discovery_id = metadata.get("discovery_id")
            if isinstance(discovery_id, str):
                document["discovery_id"] = discovery_id
        elif metadata:
            for key, value in metadata.items():
                if key not in {"schema_version", "records"}:
                    document[key] = value
        document["records"] = json_records
        data = (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        return data, expected_count, serialized_count, 0

    sections: list[str] = [f"# {_markdown_value(title)}", ""] if title else []
    for index, candidate in enumerate(candidates, start=1):
        try:
            record = _record(candidate)
            section_lines = _markdown_record_lines(index, record, columns)
            "\n".join(section_lines).encode("utf-8")
            sections.extend(section_lines)
            serialized_count += 1
        except Exception:  # noqa: BLE001 - isolate per-record serialization failure
            failed_count += 1
    if failed_count > 0:
        return b"", expected_count, serialized_count, failed_count
    text = "\n".join(sections).rstrip() + ("\n" if sections else "")
    return text.encode("utf-8"), expected_count, serialized_count, 0


def _csv_value(value: Any) -> str:
    text = "" if value is None else str(value)
    if text.lstrip(" \t\r\n").startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def _record(candidate: ExportRecord) -> Mapping[str, Any]:
    if isinstance(candidate, ExportMediaCandidate):
        return {**_record(candidate.candidate), **candidate.fields}
    if isinstance(candidate, LearningCandidate):
        rep_occ = representative_occurrence(candidate)
        rep_source_sentence = (
            rep_occ.source_sentence
            if rep_occ is not None and rep_occ.source_sentence is not None
            else candidate.source_sentence
        )
        rep_source_spans = (rep_occ.source_spans if rep_occ is not None else ()) or candidate.source_spans
        rep_source = rep_occ.source if rep_occ is not None and rep_occ.source is not None else candidate.source
        rep_episode = rep_occ.episode if rep_occ is not None and rep_occ.episode is not None else candidate.episode
        rep_sentence_id = (
            rep_occ.sentence_id if rep_occ is not None and rep_occ.sentence_id is not None else candidate.sentence_id
        )
        rep_cue_start = (
            rep_occ.cue_start if rep_occ is not None and rep_occ.cue_start is not None else candidate.cue_start
        )
        rep_cue_end = rep_occ.cue_end if rep_occ is not None and rep_occ.cue_end is not None else candidate.cue_end
        rep_audio = rep_occ.audio_ref if rep_occ is not None and rep_occ.audio_ref is not None else candidate.audio_ref
        rep_screenshot = (
            rep_occ.screenshot_ref
            if rep_occ is not None and rep_occ.screenshot_ref is not None
            else candidate.screenshot_ref
        )
        rep_sentence_translation: str | None
        rep_sentence_translation_source: TranslationSource | None
        if rep_occ is not None:
            if (
                rep_occ.sentence_translation is None
                and len(candidate.occurrences) == 1
                and candidate.sentence_translation is not None
                and (rep_occ.source_sentence is None or rep_occ.source_sentence == candidate.source_sentence)
            ):
                rep_sentence_translation = candidate.sentence_translation
                rep_sentence_translation_source = candidate.sentence_translation_source
            else:
                rep_sentence_translation = rep_occ.sentence_translation
                rep_sentence_translation_source = rep_occ.sentence_translation_source
        else:
            rep_sentence_translation = candidate.sentence_translation
            rep_sentence_translation_source = candidate.sentence_translation_source
        source_translation = source_translation_origin = None
        if candidate.study_sentence and candidate.study_sentence != rep_source_sentence:
            # Preserve the translation as source evidence in provenance, never
            # as a translation of the dissimilar displayed study example.
            source_translation, source_translation_origin = rep_sentence_translation, rep_sentence_translation_source
            rep_sentence_translation = candidate.study_translation
            rep_sentence_translation_source = "ai" if rep_sentence_translation is not None else None
        record: dict[str, Any] = {
            "candidate_id": candidate.candidate_id,
            "kind": candidate.kind,
            "expression": candidate.canonical_expression,
            "surface": candidate.surface,
            "definition": candidate.definition,
            "source_sentence": rep_source_sentence,
            "sentence_translation": rep_sentence_translation,
            "sentence_translation_source": rep_sentence_translation_source,
            "category": candidate.category,
            "grammar_pattern": candidate.grammar_pattern,
            "example": candidate.example,
            "cefr": candidate.cefr,
            "learning_reason": candidate.reason,
            "source": rep_source,
            "episode": rep_episode,
            "sentence_id": rep_sentence_id,
            "source_spans": rep_source_spans,
            "frequency_rank": candidate.frequency_rank,
            "pos": candidate.pos,
            "start_time": rep_cue_start,
            "end_time": rep_cue_end,
            "cue_start": rep_cue_start,
            "cue_end": rep_cue_end,
            "audio": rep_audio,
            "screenshot": rep_screenshot,
            "audio_ref": rep_audio,
            "screenshot_ref": rep_screenshot,
            "extraction_method": candidate.extraction_method,
            "review_flags": sorted(candidate.review_flags),
            "curation_state": candidate.curation_state,
            "representative_occurrence_id": representative_occurrence_id(candidate),
            "occurrences": [
                {
                    "occurrence_id": occurrence_identity(item),
                    "source": item.source,
                    "episode": item.episode,
                    "sentence_id": item.sentence_id,
                    "source_sentence": item.source_sentence,
                    "source_spans": item.source_spans,
                    "cue_start": item.cue_start,
                    "cue_end": item.cue_end,
                    "audio_ref": item.audio_ref,
                    "screenshot_ref": item.screenshot_ref,
                    "sentence_translation": item.sentence_translation,
                    "sentence_translation_source": item.sentence_translation_source,
                }
                for item in candidate.occurrences
            ],
        }
        if source_translation is not None:
            record["source_sentence_translation"] = source_translation
            record["source_sentence_translation_source"] = source_translation_origin
        if rep_cue_start is not None or rep_cue_end is not None:
            record["timing_scope"] = "subtitle_cue"
        if candidate.study_sentence:
            record["study_sentence"] = candidate.study_sentence
        if candidate.study_sentence_source:
            record["study_sentence_source"] = candidate.study_sentence_source
        return record
    if "occurrences" in candidate and isinstance(candidate["occurrences"], list):
        normalized = dict(candidate)
        normalized["occurrences"] = [
            {
                **occ,
                "sentence_translation": occ.get("sentence_translation"),
                "sentence_translation_source": occ.get("sentence_translation_source"),
            }
            if isinstance(occ, Mapping)
            else occ
            for occ in candidate["occurrences"]
        ]
        return normalized
    return candidate


def _markdown_record_lines(index: int, candidate: Mapping[str, Any], fields: Sequence[str]) -> list[str]:
    expression = candidate.get("expression") if "expression" in fields else None
    heading = expression if expression is not None else f"Candidate {index}"
    lines = [f"## {_markdown_value(heading)}", ""]
    for field in fields:
        value = candidate.get(field)
        if value is not None:
            label = _FIELD_LABELS[field]
            if field == "audio" and candidate.get("audio_origin") == "source":
                label = "Source audio"
            if field in {"audio", "screenshot"} and isinstance(value, str) and _EXPORT_MEDIA_LINK.fullmatch(value):
                formatted = f"![{label}]({value})" if field == "screenshot" else f"[{label}]({value})"
            else:
                formatted = _markdown_value(value)
            lines.append(f"- **{label}:** {formatted}")
    lines.append("")
    return lines


def _markdown(candidates: Sequence[Mapping[str, Any]], fields: Sequence[str], title: str | None) -> str:
    lines = [f"# {_markdown_value(title)}", ""] if title else []
    for index, candidate in enumerate(candidates, start=1):
        lines.extend(_markdown_record_lines(index, candidate, fields))
    return "\n".join(lines).rstrip() + ("\n" if lines else "")


def _markdown_value(value: Any) -> str:
    return str(value).translate(_MARKDOWN_SPECIAL)
