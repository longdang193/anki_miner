"""Deterministic Markdown, CSV, and JSON exports for learning candidates."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from anki_miner.models.learning_candidate import LearningCandidate
from anki_miner.utils.atomic_io import atomic_write_path

DEFAULT_FIELDS = (
    "expression",
    "definition",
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
)
_FIELD_LABELS = {
    "expression": "Expression",
    "definition": "Definition",
    "source_sentence": "Source sentence",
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
    "start_time": "Start time",
    "end_time": "End time",
    "audio": "Audio",
    "screenshot": "Screenshot",
    "source_spans": "Source token spans",
    "extraction_method": "Extraction method",
}
_JSON_METADATA_FIELDS = (
    "candidate_id",
    "kind",
    "kind",
    "surface",
    "episode",
    "sentence_id",
    "source_spans",
    "cue_start",
    "cue_end",
    "audio_ref",
    "screenshot_ref",
    "extraction_method",
    "review_flags",
    "curation_state",
    "occurrences",
    "spans",
    "cue_timing",
)
_MARKDOWN_SPECIAL = str.maketrans({char: f"\\{char}" for char in r"\`*_{}[]<>()#+-.!|"})


def write_rich_export(
    path: Path,
    candidates: Sequence[Mapping[str, Any] | LearningCandidate],
    format: str,  # noqa: A002 - the public contract names this argument `format`.
    fields: Sequence[str] = DEFAULT_FIELDS,
    title: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> int:
    """Atomically serialize candidates and return the number of records written.

    Missing selected fields become empty CSV cells and JSON nulls. CSV values
    whose first non-whitespace character is ``= + - @`` gain a leading
    apostrophe; JSON values remain unchanged.
    """
    records = tuple(_record(candidate) for candidate in candidates)
    columns = tuple(field for field in SUPPORTED_FIELDS if field in fields)
    unknown = set(fields).difference(SUPPORTED_FIELDS)
    if unknown:
        raise ValueError(f"Unsupported rich export fields: {', '.join(sorted(unknown))}")
    if format not in ("markdown", "csv", "json"):
        raise ValueError(f"Unsupported rich export format: {format}")

    if format == "csv":
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(columns)
        writer.writerows([_csv_value(candidate.get(field)) for field in columns] for candidate in records)
        data = buffer.getvalue().encode("utf-8-sig")
    elif format == "json":
        json_records = [
            {
                **{field: candidate.get(field) for field in columns},
                **{field: candidate[field] for field in _JSON_METADATA_FIELDS if field in candidate},
            }
            for candidate in records
        ]
        document: dict[str, Any] = {"schema_version": 1}
        if metadata:
            for key, value in metadata.items():
                if key not in {"schema_version", "records"}:
                    document[key] = value
        document["records"] = json_records
        data = (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode(
            "utf-8"
        )
    else:
        data = _markdown(records, columns, title).encode("utf-8")

    with atomic_write_path(path) as staged:
        staged.write_bytes(data)
    return len(candidates)


def _csv_value(value: Any) -> str:
    text = "" if value is None else str(value)
    if text.lstrip(" \t\r\n").startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def _record(candidate: Mapping[str, Any] | LearningCandidate) -> Mapping[str, Any]:
    if isinstance(candidate, LearningCandidate):
        return {
            "candidate_id": candidate.candidate_id,
            "kind": candidate.kind,
            "expression": candidate.canonical_expression,
            "surface": candidate.surface,
            "definition": candidate.definition,
            "source_sentence": candidate.source_sentence,
            "sentence_translation": candidate.sentence_translation,
            "category": candidate.category,
            "grammar_pattern": candidate.grammar_pattern,
            "example": candidate.example,
            "cefr": candidate.cefr,
            "learning_reason": candidate.reason,
            "source": candidate.source,
            "episode": candidate.episode,
            "sentence_id": candidate.sentence_id,
            "source_spans": candidate.source_spans,
            "frequency_rank": candidate.frequency_rank,
            "pos": candidate.pos,
            "start_time": candidate.cue_start,
            "end_time": candidate.cue_end,
            "cue_start": candidate.cue_start,
            "cue_end": candidate.cue_end,
            "audio": candidate.audio_ref,
            "screenshot": candidate.screenshot_ref,
            "audio_ref": candidate.audio_ref,
            "screenshot_ref": candidate.screenshot_ref,
            "extraction_method": candidate.extraction_method,
            "review_flags": sorted(candidate.review_flags),
            "curation_state": candidate.curation_state,
            "occurrences": [
                {
                    "source": item.source,
                    "episode": item.episode,
                    "sentence_id": item.sentence_id,
                    "source_sentence": item.source_sentence,
                    "source_spans": item.source_spans,
                    "cue_start": item.cue_start,
                    "cue_end": item.cue_end,
                    "audio_ref": item.audio_ref,
                    "screenshot_ref": item.screenshot_ref,
                }
                for item in candidate.occurrences
            ],
        }
    return candidate


def _markdown(candidates: Sequence[Mapping[str, Any]], fields: Sequence[str], title: str | None) -> str:
    lines = [f"# {_markdown_value(title)}", ""] if title else []
    for index, candidate in enumerate(candidates, start=1):
        expression = candidate.get("expression") if "expression" in fields else None
        heading = expression if expression is not None else f"Candidate {index}"
        lines.extend((f"## {_markdown_value(heading)}", ""))
        for field in fields:
            value = candidate.get(field)
            if value is not None:
                lines.append(f"- **{_FIELD_LABELS[field]}:** {_markdown_value(value)}")
        lines.append("")
    return "\n".join(lines).rstrip() + ("\n" if lines else "")


def _markdown_value(value: Any) -> str:
    return str(value).translate(_MARKDOWN_SPECIAL)
