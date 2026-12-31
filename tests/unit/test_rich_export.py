import csv
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pytest

import anki_miner.services.rich_export as rich_export
from anki_miner.models.curation import resolve_candidate
from anki_miner.models.learning_candidate import CandidateOccurrence, LearningCandidate, from_tokenized_word
from anki_miner.models.word import TokenizedWord
from anki_miner.services.rich_export import DEFAULT_FIELDS, export_rich_candidates, write_rich_export
from anki_miner.utils.atomic_io import atomic_write_path


def test_csv_is_bom_encoded_quoted_ordered_and_formula_protected(tmp_path: Path) -> None:
    path = tmp_path / "candidates.csv"
    fields = ("source", "expression", "source_sentence", "definition")
    candidates = [
        {
            "expression": '=SUM("x")',
            "definition": 'Straße, "Wort"',
            "source_sentence": "第一行\n第二行",
            "source": "字幕,来源",
        },
        {"expression": "Hallo"},
    ]

    assert write_rich_export(path, candidates, "csv", fields) == 2
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    rows = list(csv.reader(path.open(encoding="utf-8-sig", newline="")))
    assert rows == [
        ["expression", "definition", "source_sentence", "source"],
        ['\'=SUM("x")', 'Straße, "Wort"', "第一行\n第二行", "字幕,来源"],
        ["Hallo", "", "", ""],
    ]
    assert DEFAULT_FIELDS == (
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


def test_json_is_deterministic_exact_and_keeps_source_separate(tmp_path: Path) -> None:
    path = tmp_path / "candidates.json"
    candidate = {
        "expression": "Wort",
        "source_sentence": "Er sagt: =ja.",
        "example": "Generated example",
        "spans": [{"start": 1, "end": 3}],
        "cue_timing": {"start": 1.25, "end": 2.5},
    }
    assert write_rich_export(path, [candidate], "json") == 1
    first = path.read_bytes()
    assert write_rich_export(path, [candidate], "json") == 1
    assert path.read_bytes() == first
    document = json.loads(first)
    assert document["schema_version"] == 2
    record = document["records"][0]
    assert record["expression"] == "Wort"
    assert record["source_sentence"] == "Er sagt: =ja."
    assert record["example"] == "Generated example"
    assert record["definition"] is None
    assert record["spans"] == candidate["spans"]
    assert record["cue_timing"] == candidate["cue_timing"]


def test_original_study_choice_exports_provenance_without_duplicate_sentence(tmp_path: Path) -> None:
    candidate = LearningCandidate(
        kind="phrase",
        canonical_expression="gut planen",
        category="collocation",
        surface="gut planen",
        source_sentence="Das kann man gut planen.",
        extraction_method="ai",
        study_sentence="Wir koennen das gut planen.",
        study_sentence_source="ai",
    )
    selected = resolve_candidate(candidate, study_choice="original")
    assert selected.study_sentence is None
    assert selected.study_sentence_source == "original"

    path = tmp_path / "original.json"
    assert write_rich_export(path, [selected], "json") == 1
    record = json.loads(path.read_text(encoding="utf-8"))["records"][0]
    assert record["source_sentence"] == candidate.source_sentence
    assert record["study_sentence"] is None
    assert record["study_sentence_source"] == "original"


def test_learning_candidate_exports_logical_fields_and_occurrence_provenance(tmp_path: Path) -> None:
    candidate = LearningCandidate(
        kind="phrase",
        canonical_expression="mit etwas prahlen",
        surface="damit geprahlt",
        category="verb_preposition",
        definition="to boast about something",
        source_sentence="Er hat damit geprahlt.",
        grammar_pattern="prahlen + mit + Dativ",
        example="Er prahlt mit seinem Auto.",
        cefr="B2",
        reason="Reusable verb and preposition",
        source="episode.srt",
        episode="episode",
        sentence_id="episode:42",
        source_spans=((2, 3),),
        cue_start=10.5,
        cue_end=12.0,
        extraction_method="ai",
        occurrences=[
            CandidateOccurrence(
                source="episode.srt",
                episode="episode",
                sentence_id="episode:42",
                source_sentence="Er hat damit geprahlt.",
                source_spans=((2, 3),),
                cue_start=10.5,
                cue_end=12.0,
            )
        ],
    )
    path = tmp_path / "candidate.json"

    assert write_rich_export(path, [candidate], "json") == 1
    record = json.loads(path.read_text(encoding="utf-8"))["records"][0]
    assert record["expression"] == "mit etwas prahlen"
    assert record["source_sentence"] == "Er hat damit geprahlt."
    assert record["source_spans"] == [[2, 3]]
    assert record["occurrences"][0]["sentence_id"] == "episode:42"
    assert record["kind"] == "phrase"


def test_markdown_is_readable_and_escapes_source_markup(tmp_path: Path) -> None:
    path = tmp_path / "candidates.md"
    candidates = [{"expression": "[Wort]", "source_sentence": "*source* | <tag>", "example": "Beispiel"}]

    assert write_rich_export(path, candidates, "markdown", title="# Notes") == 1
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# \\# Notes\n\n## \\[Wort\\]")
    assert "- **Source sentence:** \\*source\\* \\| \\<tag\\>" in text
    assert "- **Example:** Beispiel" in text

    selected_path = tmp_path / "selected.md"
    assert write_rich_export(selected_path, candidates, "markdown", ("source_sentence",)) == 1
    assert "[Wort]" not in selected_path.read_text(encoding="utf-8")


def test_atomic_write_failure_keeps_existing_destination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "candidates.json"
    path.write_text("previous", encoding="utf-8")

    @contextmanager
    def fail_before_replace(destination: Path) -> Iterator[Path]:
        with atomic_write_path(destination) as staged:
            yield staged
            raise OSError("simulated publish failure")

    monkeypatch.setattr(rich_export, "atomic_write_path", fail_before_replace)
    with pytest.raises(OSError, match="simulated publish failure"):
        write_rich_export(path, [{"expression": "new"}], "json")

    assert path.read_text(encoding="utf-8") == "previous"
    assert not list(tmp_path.glob(".anki-miner-*.json"))


def test_empty_selection_writes_only_record_count(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    assert write_rich_export(path, [], "csv") == 0
    assert list(csv.reader(path.open(encoding="utf-8-sig", newline=""))) == [list(DEFAULT_FIELDS)]


def test_multi_occurrence_candidate_exports_representative_and_lossless_json(tmp_path: Path) -> None:
    occ1 = CandidateOccurrence(
        source="ep01.srt",
        episode="ep01",
        sentence_id="s1",
        source_sentence="First cue with idiom.",
        source_spans=((3, 3),),
        cue_start=12.5,
        cue_end=15.0,
        audio_ref="audio_1.mp3",
    )
    occ2 = CandidateOccurrence(
        source="ep02.srt",
        episode="ep02",
        sentence_id="s9",
        source_sentence="Second cue with idiom.",
        source_spans=((3, 3),),
        cue_start=84.0,
        cue_end=86.5,
        screenshot_ref="frame_9.webp",
    )
    candidate = LearningCandidate(
        kind="idiom",
        canonical_expression="idiom",
        surface="idiom",
        category="idiom",
        definition="fixed expression",
        occurrences=[occ1, occ2],
        extraction_method="ai",
    )

    md_path = tmp_path / "out.md"
    csv_path = tmp_path / "out.csv"
    json_path = tmp_path / "out.json"
    fields = ("expression", "source_sentence", "source", "start_time", "end_time")

    assert write_rich_export(md_path, [candidate], "markdown", fields) == 1
    assert write_rich_export(csv_path, [candidate], "csv", fields) == 1
    assert write_rich_export(json_path, [candidate], "json", fields) == 1

    md_text = md_path.read_text(encoding="utf-8")
    assert "- **Subtitle cue start time:** 12\\.5" in md_text
    assert "- **Subtitle cue end time:** 15\\.0" in md_text
    assert "- **Source:** ep01\\.srt" in md_text
    assert "Second cue with idiom" not in md_text

    csv_rows = list(csv.reader(csv_path.open(encoding="utf-8-sig", newline="")))
    assert csv_rows == [
        list(fields),
        ["idiom", "First cue with idiom.", "ep01.srt", "12.5", "15.0"],
    ]

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    [record] = payload["records"]
    assert record["timing_scope"] == "subtitle_cue"
    assert record["representative_occurrence_id"]
    assert len(record["occurrences"]) == 2
    assert record["occurrences"][0]["occurrence_id"] == record["representative_occurrence_id"]
    assert record["occurrences"][0]["audio_ref"] == "audio_1.mp3"
    assert record["occurrences"][1]["episode"] == "ep02"
    assert record["occurrences"][1]["screenshot_ref"] == "frame_9.webp"
    assert record["occurrences"][1]["occurrence_id"] != record["occurrences"][0]["occurrence_id"]


@pytest.mark.parametrize("fmt,ext", [("markdown", "md"), ("csv", "csv"), ("json", "json")])
def test_export_rich_candidates_success_failure_cancellation_and_safe_templates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str, ext: str
) -> None:
    good = [
        {"expression": "alpha", "source_sentence": "Geheimer Satz 1"},
        {"expression": "beta", "source_sentence": "Geheimer Satz 2"},
    ]
    dest = tmp_path / f"ok.{ext}"
    ok = export_rich_candidates(dest, good, fmt)
    assert ok.status == "succeeded"
    assert ok.path == str(dest)
    assert (ok.expected_count, ok.serialized_count, ok.published_count, ok.failed_count) == (2, 2, 2, 0)
    assert dest.is_file()

    # 1 of 3 records fails serialization -> prevents atomic publication & reconciles counts.
    class _BrokenValue:
        def __str__(self) -> str:
            raise RuntimeError("RAW_DIALOGUE sk-secret-body")

    broken = [
        {"expression": "one"},
        {"expression": _BrokenValue()} if fmt != "json" else {"expression": "bad", "definition": float("nan")},
        {"expression": "three"},
    ]
    ser_dest = tmp_path / f"ser_fail.{ext}"
    ser_dest.write_text("existing-content", encoding="utf-8")
    ser_res = export_rich_candidates(ser_dest, broken, fmt)
    assert ser_res.status == "failed"
    assert ser_res.path == ""
    assert (ser_res.expected_count, ser_res.serialized_count, ser_res.published_count, ser_res.failed_count) == (
        3,
        2,
        0,
        3,
    )
    assert ser_dest.read_text(encoding="utf-8") == "existing-content"
    assert "RAW_DIALOGUE" not in ser_res.error_message
    assert "sk-secret-body" not in ser_res.error_message

    # Publication failure -> zero published, safe message, destination untouched.
    def fail_publish(staged, destination, cancelled):
        raise OSError("disk error /secret/path")

    monkeypatch.setattr(rich_export, "_publish_without_overwrite", fail_publish)
    pub_dest = tmp_path / f"pub_fail.{ext}"
    pub_res = export_rich_candidates(pub_dest, good, fmt)
    assert pub_res.status == "failed"
    assert (pub_res.expected_count, pub_res.serialized_count, pub_res.published_count, pub_res.failed_count) == (
        2,
        2,
        0,
        2,
    )
    assert "/secret/path" not in pub_res.error_message
    assert not pub_dest.exists()

    # Cancellation before atomic publication -> cancelled status, zero published, file not written.
    monkeypatch.undo()
    cancel_dest = tmp_path / f"cancelled.{ext}"
    cancel_res = export_rich_candidates(cancel_dest, good, fmt, cancelled=lambda: True)
    assert cancel_res.status == "cancelled"
    assert (
        cancel_res.expected_count,
        cancel_res.serialized_count,
        cancel_res.published_count,
        cancel_res.failed_count,
    ) == (2, 0, 0, 2)
    assert not cancel_dest.exists()


def test_rich_export_does_not_overwrite_destination_created_during_publication(tmp_path, monkeypatch) -> None:
    destination = tmp_path / "racing.json"
    original = rich_export.os.link
    staged_paths = []

    def create_destination_then_link(staged: Path, path: Path) -> None:
        if not staged_paths:
            destination.write_text("concurrent owner", encoding="utf-8")
        staged_paths.append(staged)
        original(staged, path)

    monkeypatch.setattr(rich_export.os, "link", create_destination_then_link)
    result = export_rich_candidates(destination, [{"expression": "phrase"}], "json")

    assert result.status == "succeeded"
    assert Path(result.path) == tmp_path / "racing (2).json"
    assert destination.read_text(encoding="utf-8") == "concurrent owner"
    assert Path(result.path).is_file()
    assert len(staged_paths) == 2 and staged_paths[0] == staged_paths[1]
    assert not staged_paths[0].exists()


def test_json_v2_preserves_v1_fields_and_occurrence_translation_provenance_independent_of_fields(
    tmp_path: Path,
) -> None:
    occ1 = CandidateOccurrence(
        source="ep01.srt",
        episode="ep01",
        sentence_id="ep01:s1",
        source_sentence="Er gibt sich Mühe.",
        source_spans=((1, 4),),
        cue_start=1.0,
        cue_end=3.0,
        audio_ref="a1.mp3",
        sentence_translation="He makes an effort.",
        sentence_translation_source="subtitle",
    )
    occ2 = CandidateOccurrence(
        source="ep02.srt",
        episode="ep02",
        sentence_id="ep02:s5",
        source_sentence="Gib dir Mühe!",
        source_spans=((0, 2),),
        cue_start=12.0,
        cue_end=14.0,
        screenshot_ref="s5.webp",
        sentence_translation="Make an effort!",
        sentence_translation_source="ai",
    )
    candidate = LearningCandidate(
        kind="phrase",
        canonical_expression="sich Mühe geben",
        surface="gibt sich Mühe",
        category="collocation",
        definition="to make an effort",
        example="Er gibt sich immer Mühe.",
        cefr="B1",
        extraction_method="ai",
        occurrences=[occ1, occ2],
    )

    full_path = tmp_path / "full.json"
    narrow_path = tmp_path / "narrow.json"
    assert write_rich_export(full_path, [candidate], "json", DEFAULT_FIELDS) == 1
    assert write_rich_export(narrow_path, [candidate], "json", ("expression",)) == 1

    full_doc = json.loads(full_path.read_text(encoding="utf-8"))
    narrow_doc = json.loads(narrow_path.read_text(encoding="utf-8"))
    assert full_doc["schema_version"] == 2
    assert narrow_doc["schema_version"] == 2

    full_rec = full_doc["records"][0]
    narrow_rec = narrow_doc["records"][0]

    # Schema-v1 metadata fields preserved in both exports.
    for key in (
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
        "extraction_method",
        "review_flags",
        "curation_state",
        "representative_occurrence_id",
        "occurrences",
    ):
        assert key in full_rec
        assert key in narrow_rec

    assert full_rec["sentence_translation"] == "He makes an effort."
    assert full_rec["sentence_translation_source"] == "subtitle"

    # Flat display fields omitted when not selected, while per-occurrence provenance stays intact.
    assert "sentence_translation" not in narrow_rec
    assert "source_sentence" not in narrow_rec
    assert narrow_rec["expression"] == "sich Mühe geben"
    assert narrow_rec["sentence_translation_source"] == "subtitle"
    assert narrow_rec["occurrences"] == [
        {
            "occurrence_id": full_rec["occurrences"][0]["occurrence_id"],
            "source": "ep01.srt",
            "episode": "ep01",
            "sentence_id": "ep01:s1",
            "source_sentence": "Er gibt sich Mühe.",
            "source_spans": [[1, 4]],
            "cue_start": 1.0,
            "cue_end": 3.0,
            "audio_ref": "a1.mp3",
            "screenshot_ref": None,
            "sentence_translation": "He makes an effort.",
            "sentence_translation_source": "subtitle",
        },
        {
            "occurrence_id": full_rec["occurrences"][1]["occurrence_id"],
            "source": "ep02.srt",
            "episode": "ep02",
            "sentence_id": "ep02:s5",
            "source_sentence": "Gib dir Mühe!",
            "source_spans": [[0, 2]],
            "cue_start": 12.0,
            "cue_end": 14.0,
            "audio_ref": None,
            "screenshot_ref": "s5.webp",
            "sentence_translation": "Make an effort!",
            "sentence_translation_source": "ai",
        },
    ]


def test_representative_occurrence_selection_pairs_sentence_and_translation_across_formats(tmp_path: Path) -> None:
    occ1 = CandidateOccurrence(
        source="ep01.srt",
        episode="ep01",
        sentence_id="s1",
        source_sentence="Satz eins.",
        source_spans=((0, 1),),
        cue_start=1.0,
        cue_end=2.0,
        sentence_translation="Subtitle translation one.",
        sentence_translation_source="subtitle",
    )
    occ2 = CandidateOccurrence(
        source="ep02.srt",
        episode="ep02",
        sentence_id="s2",
        source_sentence="Satz zwei.",
        source_spans=((0, 1),),
        cue_start=5.0,
        cue_end=6.0,
        sentence_translation="AI translation two.",
        sentence_translation_source="ai",
    )
    candidate = LearningCandidate(
        kind="phrase",
        canonical_expression="Satz",
        surface="Satz",
        category="collocation",
        extraction_method="ai",
        occurrences=[occ1, occ2],
    )
    selected = resolve_candidate(candidate, occurrence_index=1)
    fields = ("expression", "source_sentence", "sentence_translation", "source")

    md_path = tmp_path / "rep.md"
    csv_path = tmp_path / "rep.csv"
    json_path = tmp_path / "rep.json"
    assert write_rich_export(md_path, [selected], "markdown", fields) == 1
    assert write_rich_export(csv_path, [selected], "csv", fields) == 1
    assert write_rich_export(json_path, [selected], "json", fields) == 1

    md_text = md_path.read_text(encoding="utf-8")
    assert "- **Source sentence:** Satz zwei\\." in md_text
    assert "- **Sentence translation:** AI translation two\\." in md_text
    assert "Satz eins" not in md_text
    assert "Subtitle translation one" not in md_text

    csv_rows = list(csv.reader(csv_path.open(encoding="utf-8-sig", newline="")))
    assert csv_rows == [
        list(fields),
        ["Satz", "Satz zwei.", "AI translation two.", "ep02.srt"],
    ]

    doc = json.loads(json_path.read_text(encoding="utf-8"))
    [record] = doc["records"]
    assert doc["schema_version"] == 2
    assert record["representative_occurrence_id"] == record["occurrences"][1]["occurrence_id"]
    assert record["source_sentence"] == "Satz zwei."
    assert record["sentence_translation"] == "AI translation two."
    assert record["sentence_translation_source"] == "ai"
    assert [occ["sentence_translation_source"] for occ in record["occurrences"]] == ["subtitle", "ai"]


def test_missing_translation_and_mixed_occurrences_never_leak_and_preserve_native_words(tmp_path: Path) -> None:
    occ_missing = CandidateOccurrence(
        source="ep01.srt",
        episode="ep01",
        sentence_id="s1",
        source_sentence="Ohne Übersetzung.",
        source_spans=((0, 1),),
        cue_start=1.0,
        cue_end=2.0,
        sentence_translation=None,
        sentence_translation_source=None,
    )
    occ_present = CandidateOccurrence(
        source="ep02.srt",
        episode="ep02",
        sentence_id="s2",
        source_sentence="Mit Übersetzung.",
        source_spans=((0, 1),),
        cue_start=3.0,
        cue_end=4.0,
        sentence_translation="With translation.",
        sentence_translation_source="ai",
    )
    mixed = LearningCandidate(
        kind="phrase",
        canonical_expression="gemischt",
        surface="gemischt",
        category="collocation",
        extraction_method="ai",
        occurrences=[occ_missing, occ_present],
    )
    native_word = TokenizedWord(
        surface="Haus",
        lemma="Haus",
        reading="Haus",
        sentence="Das ist ein Haus.",
        start_time=10.0,
        end_time=12.0,
        duration=2.0,
        sentence_translation="That is a house.",
        sentence_translation_source="ai",
    )
    native_cand = from_tokenized_word(native_word)

    fields = ("expression", "source_sentence", "sentence_translation")
    md_path = tmp_path / "missing.md"
    csv_path = tmp_path / "missing.csv"
    json_path = tmp_path / "missing.json"

    assert write_rich_export(md_path, [mixed, native_cand], "markdown", fields) == 2
    assert write_rich_export(csv_path, [mixed, native_cand], "csv", fields) == 2
    assert write_rich_export(json_path, [mixed, native_cand], "json", fields) == 2

    md_text = md_path.read_text(encoding="utf-8")
    assert "With translation" not in md_text
    assert "- **Source sentence:** Ohne Übersetzung\\." in md_text
    assert "- **Sentence translation:** That is a house\\." in md_text

    csv_rows = list(csv.reader(csv_path.open(encoding="utf-8-sig", newline="")))
    assert csv_rows == [
        list(fields),
        ["gemischt", "Ohne Übersetzung.", ""],
        ["Haus", "Das ist ein Haus.", "That is a house."],
    ]

    doc = json.loads(json_path.read_text(encoding="utf-8"))
    assert doc["schema_version"] == 2
    mixed_rec, native_rec = doc["records"]
    assert mixed_rec["sentence_translation"] is None
    assert mixed_rec["sentence_translation_source"] is None
    assert mixed_rec["occurrences"][0]["sentence_translation"] is None
    assert mixed_rec["occurrences"][0]["sentence_translation_source"] is None
    assert mixed_rec["occurrences"][1]["sentence_translation"] == "With translation."
    assert mixed_rec["occurrences"][1]["sentence_translation_source"] == "ai"

    assert native_rec["sentence_translation"] == "That is a house."
    assert native_rec["sentence_translation_source"] == "ai"
    assert native_rec["occurrences"][0]["sentence_translation"] == "That is a house."
    assert native_rec["occurrences"][0]["sentence_translation_source"] == "ai"


@pytest.mark.parametrize("fmt", ["markdown", "csv", "json"])
def test_large_export_cancels_between_records_without_publishing(tmp_path, monkeypatch, fmt):
    original_record = rich_export._record
    seen = 0

    def observe(record, **kwargs):
        nonlocal seen
        seen += 1
        return original_record(record, **kwargs)

    monkeypatch.setattr(rich_export, "_record", observe)
    destination = tmp_path / "existing"
    destination.write_text("leave intact", encoding="utf-8")
    result = export_rich_candidates(
        destination,
        [{"expression": "example"}] * 5_480,
        fmt,
        cancelled=lambda: seen >= 7,
    )
    assert result.status == "cancelled"
    assert (seen, result.serialized_count, result.published_count) == (7, 7, 0)
    assert destination.read_text(encoding="utf-8") == "leave intact"
    assert list(tmp_path.iterdir()) == [destination]


def test_unicode_encoding_failure_is_counted_on_the_json_record(tmp_path):
    result = export_rich_candidates(
        tmp_path / "out.json",
        [{"expression": "good"}, {"expression": chr(0xD800)}],
        "json",
    )
    assert result.error_code == "export_serialization_failed"
    assert (result.serialized_count, result.published_count) == (1, 0)
    assert not list(tmp_path.iterdir())


def test_json_stream_preserves_unicode_line_separator_inside_a_field(tmp_path):
    value = "before" + chr(0x2028) + "after"
    path = tmp_path / "out.json"
    assert write_rich_export(path, [{"expression": value}], "json") == 1
    assert json.loads(path.read_bytes())["records"][0]["expression"] == value
