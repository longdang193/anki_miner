from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

import pytest
from markdown_it.parser_block import ParserBlock
from markdown_it.parser_inline import ParserInline

from anki_miner.exceptions import OperationCancelled, SetupError
from anki_miner.languages.registry import get_profile
from anki_miner.models.reading import ReadingSourceRef
from anki_miner.services.reading import detector, markdown_source


def _ref(path: Path) -> ReadingSourceRef:
    return ReadingSourceRef(kind="markdown", path=path, title=path.stem)


def _load(tmp_path: Path, text: str, **kwargs):
    path = tmp_path / "novel.md"
    path.write_text(text, encoding="utf-8")
    return markdown_source.load(_ref(path), **kwargs)


_DEUROPA_TITLE = "# Deuropa B2 - Combined materials"
_DEUROPA_SUMMARY = (
    "Merged 278 unique Markdown documents from the full crawls. Excluded 1 index file(s), "
    "4 pilot sample copies, and 1 duplicate document(s). Original and completed versions are kept as separate entries."
)


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_deuropa_export_summary_is_not_mined_and_source_labels_are_preserved(tmp_path, newline):
    text = newline.join(
        [
            _DEUROPA_TITLE.replace(" - ", " \u2014 ") if newline == "\r\n" else _DEUROPA_TITLE,
            "",
            _DEUROPA_SUMMARY,
            "",
            "## Lesen Teil 1",
            "",
            "Der Pilot kommt.",
            "",
            "This English quotation is genuine.",
            "",
            _DEUROPA_SUMMARY,
            "",
        ]
    )
    path = tmp_path / "export.md"
    path.write_bytes(text.encode("utf-8"))
    doc = markdown_source.load(_ref(path))
    assert [row.text for row in doc.units[:2]] == ["Der Pilot kommt.", "This English quotation is genuine."]
    assert any("pilot sample copies" in row.text for row in doc.units[2:])
    assert doc.units[0].index == 0
    expected_heading = _DEUROPA_TITLE[2:].replace(" - ", " \u2014 ") if newline == "\r\n" else _DEUROPA_TITLE[2:]
    assert doc.units[0].location_label == f"{expected_heading} > Lesen Teil 1 \u00b7 \u00b62"
    assert doc.units[0].study_body_start == 0


@pytest.mark.parametrize(
    "first, blank, next_heading",
    [
        ("# Journalist's research", "\n\n", "## Chapter 1"),
        (_DEUROPA_TITLE, "\n", "## Lesen Teil 1"),
        (_DEUROPA_TITLE, "\n\n", "Not a heading."),
    ],
)
def test_machine_summary_shape_requires_exact_export_prefix(tmp_path, first, blank, next_heading):
    doc = _load(tmp_path, first + blank + _DEUROPA_SUMMARY + "\n\n" + next_heading + "\n\nDer Pilot kommt.")
    assert any("pilot sample copies" in row.text for row in doc.units)
    assert doc.units[-1].text == "Der Pilot kommt."


_SESSION_CONTROLS = "Abschicken  Zur\u00fccksetzen  [ Startseite ](https://deuropa.app/index2.html)"
_SESSION_TIMEOUT = "\u26a0\ufe0f Ila ma t7rktich ghadi tkhrej mn Session b3d 30s!"


@pytest.mark.parametrize("join", ["\n", "\n\n"])
def test_deuropa_session_chrome_does_not_replace_genuine_prose(tmp_path, join):
    prefix = f"{_DEUROPA_TITLE}\n\n{_DEUROPA_SUMMARY}\n\n## Lesen Teil 1\n\n"
    body = (
        "Sie suchen ein Kinderbuch. Er m\u00f6chte mehr erfahren."
        + join
        + _SESSION_CONTROLS
        + "\n"
        + _SESSION_TIMEOUT
        + "\n\nDie n\u00e4chste Session kommt.\n\nThis English quotation is genuine."
    )
    doc = _load(tmp_path, prefix + body, rules=get_profile("de").sentence_rules)
    assert [unit.text for unit in doc.units] == [
        "Sie suchen ein Kinderbuch.",
        "Er m\u00f6chte mehr erfahren.",
        "Die n\u00e4chste Session kommt.",
        "This English quotation is genuine.",
    ]
    assert [unit.index for unit in doc.units] == list(range(4))
    assert doc.units[2].location_label.endswith("\u00b64" if join == "\n\n" else "\u00b63")


@pytest.mark.parametrize(
    "deuropa_export, controls, continuation",
    [
        (False, _SESSION_CONTROLS, ""),
        (True, _SESSION_CONTROLS.replace("deuropa.app", "example.invalid"), ""),
        (True, "", ""),
        (True, _SESSION_CONTROLS, "\nDer griechische Ausdruck steht hier."),
    ],
)
def test_deuropa_session_footer_requires_the_exact_trailing_pair(tmp_path, deuropa_export, controls, continuation):
    prefix = f"{_DEUROPA_TITLE}\n\n{_DEUROPA_SUMMARY}\n\n## Lesen Teil 1\n\n" if deuropa_export else ""
    doc = _load(tmp_path, prefix + controls + "\n" + _SESSION_TIMEOUT + continuation)
    assert any("t7rktich" in unit.text for unit in doc.units)


def test_markdown_retains_visible_inline_text_and_omits_block_code(tmp_path):
    document = _load(
        tmp_path,
        """# Chapter One

This is **bold**, *emphasized*, ~~struck~~, and `inline code`. See [the link](https://invalid.test).

![cover text](https://invalid.test/image.png)

```python
hidden_code = True
```

    indented_code = True
""",
    )

    texts = [unit.text for unit in document.units]
    assert any("bold" in text and "emphasized" in text and "struck" in text for text in texts)
    assert any("inline code" in text and "the link" in text for text in texts)
    assert any("cover text" in text for text in texts)
    joined = " ".join(texts)
    assert "hidden_code" not in joined
    assert "indented_code" not in joined
    assert "https://invalid.test" not in joined
    assert "~~" not in joined and "**" not in joined and "`" not in joined
    assert all("Chapter One" not in text for text in texts)
    assert all(unit.location_label.startswith("Chapter One · ¶") for unit in document.units)


def test_markdown_table_cells_and_blocks_remain_separate(tmp_path):
    document = _load(
        tmp_path,
        """First paragraph.

- First item.
- Second item.

> Quoted prose.

| left | right |
| --- | --- |
| north | south |
""",
    )

    texts = [unit.text for unit in document.units]
    assert texts[:4] == ["First paragraph.", "First item.", "Second item.", "Quoted prose."]
    assert texts[-4:] == ["left", "right", "north", "south"]
    assert all("|" not in text for text in texts)
    assert len({unit.location_label for unit in document.units[-4:]}) == 4


def test_hard_wraps_join_only_within_their_markdown_block(tmp_path):
    rules = get_profile("en").sentence_rules
    document = _load(
        tmp_path,
        "A wrapped\nparagraph.\n\nSecond paragraph.\n\n- First\n  wrapped item.\n- Second item.",
        rules=rules,
    )

    assert [unit.text for unit in document.units] == [
        "A wrapped paragraph.",
        "Second paragraph.",
        "First wrapped item.",
        "Second item.",
    ]


def test_markdown_html_is_inert_and_hidden_contents_are_omitted(tmp_path):
    document = _load(
        tmp_path,
        "Visible <span>inline</span> text.\n\n"
        "<div>Block prose<script>secret()</script><!-- comment -->"
        "<style>.hidden{}</style>end.</div>\n",
    )

    joined = " ".join(unit.text for unit in document.units)
    assert "Visible inline text." in joined
    assert "Block prose" in joined and "end." in joined
    assert "secret" not in joined
    assert "comment" not in joined
    assert ".hidden" not in joined
    assert "<span>" not in joined


def test_markdown_frontmatter_title_and_invalid_metadata_fallback(tmp_path):
    valid = _load(tmp_path, "---\ntitle: My Book\nauthor: Someone\n---\n\nBody text.")
    assert valid.title == "My Book"
    assert [unit.text for unit in valid.units] == ["Body text."]

    invalid = _load(tmp_path, "---\ntitle: [\n---\n\nBody still parses.")
    assert invalid.title == "novel"
    assert [unit.text for unit in invalid.units] == ["Body still parses."]


def test_imperfect_markdown_is_recovered_without_failing(tmp_path):
    document = _load(tmp_path, "An unmatched *emphasis marker and **unfinished strong text.")

    assert len(document.units) == 1
    assert "unmatched" in document.units[0].text
    assert "unfinished strong text" in document.units[0].text


def test_markdown_prefers_utf8_then_uses_configured_fallback(tmp_path):
    utf8_path = tmp_path / "utf8.md"
    utf8_path.write_bytes(b"\xef\xbb\xbf" + "café.".encode())
    assert markdown_source.load(_ref(utf8_path), encodings=("cp1252",)).units[0].text == "café."

    legacy_path = tmp_path / "legacy.md"
    legacy_path.write_bytes("café.".encode("cp1252"))
    assert markdown_source.load(_ref(legacy_path), encodings=("cp1252",)).units[0].text == "café."


def test_markdown_source_enforces_whole_file_limit(tmp_path, monkeypatch):
    path = tmp_path / "large.md"
    path.write_bytes(b"12345")
    monkeypatch.setattr(markdown_source, "_MAX_MARKDOWN_BYTES", 4)

    with pytest.raises(SetupError, match="too large to mine as Markdown"):
        markdown_source.load(_ref(path))


def test_markdown_cancels_between_bounded_file_reads(tmp_path, monkeypatch):
    path = tmp_path / "book.md"
    path.write_bytes(b"Small paragraph. " * 128)
    monkeypatch.setattr(markdown_source, "_MARKDOWN_READ_CHUNK_BYTES", 32)
    open_file = Path.open
    reads = []

    class TrackedStream(BytesIO):
        def read(self, size=-1):
            reads.append(size)
            return super().read(size)

    with open_file(path, "rb") as source:
        original = source.read()

    def tracked_open(file, *args, **kwargs):
        return TrackedStream(original) if file == path else open_file(file, *args, **kwargs)

    class UnreservedBuffer(BytesIO):
        def seek(self, offset, whence=0):
            pytest.fail("must not reserve memory after cancellation during the first read")

    monkeypatch.setattr(Path, "open", tracked_open)
    monkeypatch.setattr(markdown_source, "BytesIO", UnreservedBuffer)
    with pytest.raises(OperationCancelled, match=markdown_source.READING_CANCELLED):
        markdown_source.load(_ref(path), cancel_check=lambda: bool(reads))
    # Cancellation was first visible after I/O began. Do not fetch a second
    # chunk, decode the file, or return a partial document.
    assert reads == [32]


def test_markdown_chunked_read_still_caps_file_that_grows_after_stat(tmp_path, monkeypatch):
    path = tmp_path / "book.md"
    path.write_bytes(b"1234")
    monkeypatch.setattr(markdown_source, "_MAX_MARKDOWN_BYTES", 8)
    monkeypatch.setattr(markdown_source, "_MARKDOWN_READ_CHUNK_BYTES", 4)
    seen = []
    open_file = Path.open

    class GrownStream(BytesIO):
        def read(self, size=-1):
            seen.append(size)
            return super().read(size)

    def grown_open(file, *args, **kwargs):
        return GrownStream(b"0123456789") if file == path else open_file(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", grown_open)
    with pytest.raises(SetupError, match="too large to mine as Markdown"):
        markdown_source.load(_ref(path), cancel_check=lambda: False)
    assert seen == [4, 4, 1]


def test_markdown_checks_cancellation_before_allocating_file_buffer(monkeypatch):
    monkeypatch.setattr(markdown_source, "BytesIO", lambda: pytest.fail("must not reserve memory after cancellation"))
    with pytest.raises(OperationCancelled, match=markdown_source.READING_CANCELLED):
        markdown_source._read_markdown(BytesIO(b"text"), lambda: True, size_hint=32 * 1024 * 1024)


def test_markdown_presizing_does_not_inject_padding_if_file_shrinks(tmp_path, monkeypatch):
    path = tmp_path / "book.md"
    path.write_bytes(b"Old long source " * 25)
    open_file = Path.open

    def shrunk_open(file, *args, **kwargs):
        return BytesIO(b"Short new text.") if file == path else open_file(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", shrunk_open)
    doc = markdown_source.load(_ref(path), cancel_check=lambda: False)
    assert [unit.text for unit in doc.units] == ["Short new text."]


@pytest.mark.parametrize(
    ("data", "encodings"),
    [
        (b"\xef\xbb\xbfCaf\xc3\xa9. Noch ein Satz.", ("cp1252",)),
        (b"Preis: 20 \x80. Fr\xfches Caf\xe9.", ("cp1252", "latin1")),
        (b"\xef\xbb", ("cp1252",)),
    ],
)
def test_markdown_chunked_input_retains_decode_priority_and_exact_bytes(tmp_path, monkeypatch, data, encodings):
    path = tmp_path / "book.md"
    path.write_bytes(data)
    monkeypatch.setattr(markdown_source, "_MARKDOWN_READ_CHUNK_BYTES", 1)
    ref = _ref(path)
    expected = markdown_source.load(ref, encodings=encodings)
    assert markdown_source.load(ref, encodings=encodings, cancel_check=lambda: False) == expected
    assert expected.units


def test_markdown_stops_before_parse_if_cancelled_during_fallback_decode(tmp_path, monkeypatch):
    path = tmp_path / "legacy.md"
    original = b"Original bytes; Caf\xe9."
    path.write_bytes(original)
    decoded = False

    def decode(raw, *, encodings, script_check):
        nonlocal decoded
        assert raw == original and encodings == ("cp1252",)
        decoded = True
        return raw.decode("cp1252")

    monkeypatch.setattr(markdown_source, "_decode", decode)
    monkeypatch.setattr(markdown_source, "_frontmatter", lambda *_: pytest.fail("must not start parsing"))
    with pytest.raises(OperationCancelled, match=markdown_source.READING_CANCELLED):
        markdown_source.load(_ref(path), encodings=("cp1252",), cancel_check=lambda: decoded)


def test_markdown_source_observes_cancellation_before_read(tmp_path):
    path = tmp_path / "book.md"
    path.write_text("Body.", encoding="utf-8")

    with pytest.raises(OperationCancelled):
        markdown_source.load(_ref(path), cancel_check=lambda: True)


@pytest.mark.parametrize(
    ("parser_type", "text"),
    [
        (ParserBlock, "Ordinary wrapped prose without a paragraph break.\n" * 250),
        (ParserInline, "Inline text with **bold** and *emphasis*. " * 250),
    ],
)
def test_markdown_source_observes_cancellation_inside_parser_rule_loops(tmp_path, monkeypatch, parser_type, text):
    path = tmp_path / "book.md"
    path.write_text(text, encoding="utf-8")
    inside_parse = False
    parse = parser_type.parse

    def observed_parse(*args, **kwargs):
        nonlocal inside_parse
        inside_parse = True
        try:
            return parse(*args, **kwargs)
        finally:
            inside_parse = False

    monkeypatch.setattr(parser_type, "parse", observed_parse)
    # This can fire only during the actual block/inline parse, not at a
    # before/after checkpoint or when converting already parsed tokens.
    with pytest.raises(OperationCancelled, match=markdown_source.READING_CANCELLED):
        markdown_source.load(_ref(path), cancel_check=lambda: inside_parse)


def test_markdown_can_cancel_inside_a_single_long_sentence_split(tmp_path, monkeypatch):
    split = markdown_source.split_sentences
    splitting = False
    checks = 0

    def observed_split(*args, **kwargs):
        nonlocal splitting
        splitting = True
        try:
            return split(*args, **kwargs)
        finally:
            splitting = False

    def cancel_after_split_starts():
        nonlocal checks
        if not splitting:
            return False
        checks += 1
        return checks == 2

    monkeypatch.setattr(markdown_source, "split_sentences", observed_split)
    with pytest.raises(OperationCancelled, match=markdown_source.READING_CANCELLED):
        _load(
            tmp_path,
            "Large paragraph " * 3000 + "ends here.",
            rules=get_profile("en").sentence_rules,
            cancel_check=cancel_after_split_starts,
        )
    assert checks == 2


def test_markdown_source_observes_cancellation_while_converting_tokens(tmp_path, monkeypatch):
    inline_markup = markdown_source._inline_markup
    converting = False

    def observed_inline_markup(*args, **kwargs):
        nonlocal converting
        converting = True
        return inline_markup(*args, **kwargs)

    monkeypatch.setattr(markdown_source, "_inline_markup", observed_inline_markup)
    with pytest.raises(OperationCancelled):
        _load(tmp_path, "A paragraph with several inline tokens.", cancel_check=lambda: converting)


def test_markdown_cancellation_hooks_preserve_whole_document_semantics(tmp_path):
    text = """# Chapter

An earlier [visible reference][later].

1. An outer list item.
   - A nested list item with **emphasis**.
   - Another inner item.

   ```text
   Hidden fence text.
   ```

| First | Second |
| ----- | ------ |
| Visible | Content |

Another paragraph with a [second reference][later].

[later]: https://example.invalid/hidden-target
"""
    # Repeat prose after these constructs so the regular batched rule hook
    # executes many times in addition to the phase checkpoints.
    text += "More **included** prose.\n\n" * 100
    without = _load(tmp_path, text, rules=get_profile("en").sentence_rules)
    checks = 0

    def keep_parsing():
        nonlocal checks
        checks += 1
        return False

    with_hooks = _load(tmp_path, text, rules=get_profile("en").sentence_rules, cancel_check=keep_parsing)
    assert with_hooks == without
    joined = " ".join(unit.text for unit in with_hooks.units)
    assert "visible reference" in joined and "nested list item with emphasis" in joined
    assert "hidden-target" not in joined and "Hidden fence text" not in joined
    assert checks > 100


def test_unexpected_markdown_parser_failure_is_a_readable_source_error(tmp_path, monkeypatch):
    path = tmp_path / "book.md"
    path.write_text("Body.", encoding="utf-8")

    def fail_parse(_self, _text):
        raise RuntimeError("unexpected parser failure")

    monkeypatch.setattr(markdown_source.MarkdownIt, "parse", fail_parse)
    with pytest.raises(SetupError, match="Markdown parser could not process"):
        markdown_source.load(_ref(path))


def test_detector_dispatches_markdown_loader(tmp_path):
    path = tmp_path / "book.md"
    path.write_text("A paragraph.", encoding="utf-8")
    [ref] = detector.detect(path)

    document = detector.load(ref)

    assert document.title == "book"
    assert [unit.text for unit in document.units] == ["A paragraph."]


def test_frozen_build_collects_markdown_parser_submodules():
    project_root = Path(__file__).resolve().parents[3]
    spec = (project_root / "anki_miner.spec").read_text(encoding="utf-8")

    assert 'collect_submodules("markdown_it")' in spec


def test_markdown_detector_accepts_case_insensitive_extensions_and_folder(tmp_path):
    expected = {".md": "markdown", ".markdown": "markdown"}
    refs = []
    for extension, kind in expected.items():
        path = tmp_path / f"Book{extension.upper()}"
        path.write_text("Body.", encoding="utf-8")
        [ref] = detector.detect(path)
        assert ref.kind == kind
        refs.append(ref)

    folder_refs = detector.detect_book_folder(tmp_path)
    assert [ref.path.name for ref in folder_refs] == ["Book.MARKDOWN", "Book.MD"]
    assert [ref.kind for ref in folder_refs] == ["markdown", "markdown"]


def test_thematic_breaks_do_not_remove_opening_prose(tmp_path):
    document = _load(
        tmp_path,
        "---\n\n# First chapter\n\nOpening prose with a colon: an example.\n\n---\n\nLast part.",
    )
    assert document.title == "novel"
    assert [unit.text for unit in document.units] == ["Opening prose with a colon: an example.", "Last part."]


def test_over_nested_yaml_title_does_not_prevent_body_parsing(tmp_path):
    nested = "[" * 1500 + "title" + "]" * 1500
    document = _load(tmp_path, f"---\ntitle: {nested}\n---\n\nBody survives.")
    assert document.title == "novel"
    assert [unit.text for unit in document.units] == ["Body survives."]


def test_oversized_frontmatter_is_skipped_without_running_yaml(tmp_path, monkeypatch):
    def should_not_parse(_text):
        pytest.fail("oversized YAML frontmatter should not be parsed")

    monkeypatch.setattr(markdown_source.yaml, "safe_load", should_not_parse)
    metadata = "title: " + "x" * markdown_source._MAX_FRONTMATTER_CHARS
    document = _load(tmp_path, f"---\n{metadata}\n---\n\nBody survives.")
    assert document.title == "novel"
    assert [unit.text for unit in document.units] == ["Body survives."]


def test_html_blocks_stay_separate_but_markdown_line_break_reflows(tmp_path):
    document = _load(
        tmp_path,
        "<div><p>First paragraph</p><p>Second paragraph</p><ul><li>One item</li><li>Two items</li></ul></div>\n\n"
        "First verse  \nSecond verse",
        rules=get_profile("en").sentence_rules,
    )
    assert [unit.text for unit in document.units] == [
        "First paragraph",
        "Second paragraph",
        "One item",
        "Two items",
        "First verse Second verse",
    ]
    assert len({unit.location_label for unit in document.units}) == 5


@pytest.mark.parametrize("separator", ["  \n", "\\\n", "<br>", "<br />"])
def test_hard_breaks_do_not_change_mining_paragraph(tmp_path, separator):
    path = tmp_path / "chapter.md"
    path.write_text(
        f"# Chapter\n\nThe first{separator}sentence.{separator}Another sentence.\n\nNew paragraph.",
        encoding="utf-8",
    )
    [ref] = detector.detect(path)
    document = detector.load(ref, rules=get_profile("en").sentence_rules)

    assert [(unit.text, unit.location_label) for unit in document.units] == [
        ("The first sentence.", "Chapter · ¶1"),
        ("Another sentence.", "Chapter · ¶1"),
        ("New paragraph.", "Chapter · ¶2"),
    ]


def test_hard_breaks_keep_japanese_sentences_in_one_paragraph(tmp_path):
    document = _load(
        tmp_path,
        "これは  \n続きです。  \n次です。\n\n最後です。",
        rules=get_profile("ja").sentence_rules,
    )
    assert [(unit.text, unit.location_label) for unit in document.units] == [
        ("これは\n続きです。", "¶1"),
        ("次です。", "¶1"),
        ("最後です。", "¶2"),
    ]


def test_html_break_in_heading_yields_one_line_location(tmp_path):
    document = _load(tmp_path, "# Chapter<br/>One\n\nStory.")
    assert document.units[0].location_label == "Chapter One · ¶1"


def test_html_hidden_state_crosses_markdown_tokens_and_recovers_after_close(tmp_path):
    document = _load(
        tmp_path,
        "Opening.\n\n<template>\n\nNot book text.\n\n</template>\n\n"
        '<div hidden><p>Also hidden.</p><img src="local.jpg"></div>\n\n'
        '<div style="color:red; display: none !important">Not visible.</div>\n\n'
        "Closing.",
    )
    assert [unit.text for unit in document.units] == ["Opening.", "Closing."]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX named pipes")
def test_named_pipe_is_rejected_without_opening_it(tmp_path):
    path = tmp_path / "book.md"
    os.mkfifo(path)
    with pytest.raises(SetupError, match="not a regular Markdown file"):
        markdown_source.load(_ref(path))


def test_cli_reading_entry_opens_relative_markdown_path(tmp_path, monkeypatch):
    from anki_miner.cli.api.sources import open_reading
    from anki_miner.config.config import AnkiMinerConfig

    path = tmp_path / "Überblick.MARKDOWN"
    path.write_text("# Kapitel\n\nLesbarer Text.", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    document = open_reading(
        AnkiMinerConfig(),
        None,
        Path(path.name),
        cancel_check=lambda: False,
    )
    assert [unit.text for unit in document.units] == ["Lesbarer Text."]
    assert document.units[0].location_label == "Kapitel · ¶1"


def test_thematic_breaks_do_not_remove_a_markdown_heading(tmp_path):
    document = _load(tmp_path, "---\n# First chapter\n---\n\nOpening prose.")
    assert document.units[0].location_label == "First chapter · ¶1"


@pytest.mark.parametrize("separator", ["  \n", "\\\n", "<br>"])
def test_structured_markdown_fields_keep_separate_units_in_one_paragraph(tmp_path, separator):
    lines = ["**Date:** Saturday", "**Price:** 99 euros", "**Meeting:** City Hall"]
    document = _load(tmp_path, "# Event\n\n" + separator.join(lines), rules=get_profile("en").sentence_rules)
    assert [unit.text for unit in document.units] == [
        "Date: Saturday",
        "Price: 99 euros",
        "Meeting: City Hall",
    ]
    assert len({unit.location_label for unit in document.units}) == 1


@pytest.mark.parametrize("ellipsis", ["...", "\u2026"])
def test_markdown_uses_line_ending_ellipsis_only_before_a_clear_restart(tmp_path, ellipsis):
    document = _load(
        tmp_path,
        f"Perhaps the fox will{ellipsis}\nThen a bird sang.\n\nShe paused{ellipsis}\nand waited.",
        rules=get_profile("en").sentence_rules,
    )
    assert [unit.text for unit in document.units] == [
        f"Perhaps the fox will{ellipsis}",
        "Then a bird sang.",
        f"She paused{ellipsis} and waited.",
    ]
    assert document.units[0].location_label == document.units[1].location_label
    assert document.units[2].location_label != document.units[1].location_label


def test_standalone_contact_and_literal_bullet_lines_dont_join_adjacent_prose(tmp_path):
    document = _load(
        tmp_path,
        "Contact the organizers\nhelp@example.org\n+49 123 456 789\n"
        "https://example.org\n\u2022Bring water\ncontinued on a wrapped line\n\u25cf Pack a coat",
        rules=get_profile("en").sentence_rules,
    )
    assert [unit.text for unit in document.units] == [
        "Contact the organizers",
        "help@example.org",
        "+49 123 456 789",
        "https://example.org",
        "\u2022Bring water continued on a wrapped line",
        "\u25cf Pack a coat",
    ]
    assert len({unit.location_label for unit in document.units}) == 1


def test_german_markdown_ellipsis_distinguishes_noun_wrap_from_sentence_restart(tmp_path):
    document = _load(
        tmp_path,
        "Ich suche noch ...\nB\u00fccher und Stifte.\n\n"
        "Ich suchte weiter ...  \nDieses Mal fand ich etwas.\n\n"
        "Wir warteten ....\nAlex kam zu sp\u00e4t.",
        rules=get_profile("de").sentence_rules,
    )
    assert [unit.text for unit in document.units] == [
        "Ich suche noch ... B\u00fccher und Stifte.",
        "Ich suchte weiter ...",
        "Dieses Mal fand ich etwas.",
        "Wir warteten ....",
        "Alex kam zu sp\u00e4t.",
    ]
    assert document.units[1].location_label == document.units[2].location_label
    assert document.units[3].location_label == document.units[4].location_label


@pytest.mark.parametrize("separator", ["\n", "  \n", "<br>"])
@pytest.mark.parametrize("ellipsis", ["...", "\u2026"])
def test_german_markdown_ellipsis_restarts_with_an_inverted_clause(tmp_path, separator, ellipsis):
    document = _load(
        tmp_path,
        f"Wir warteten {ellipsis}{separator}Morgen kam Alex.",
        rules=get_profile("de").sentence_rules,
    )
    assert [unit.text for unit in document.units] == [f"Wir warteten {ellipsis}", "Morgen kam Alex."]
    assert len({unit.location_label for unit in document.units}) == 1


@pytest.mark.parametrize("separator", ["\n", "  \n"])
@pytest.mark.parametrize("field", ["Date: Saturday", "**Doors open:** Saturday", "__Doors open__: Saturday"])
@pytest.mark.parametrize("lead", ["Join us at the venue.", "Join us at the venue"])
def test_markdown_isolates_first_and_last_field_from_neighboring_prose(tmp_path, separator, field, lead):
    document = _load(
        tmp_path,
        separator.join((lead, field, "We meet at ten.")),
        rules=get_profile("en").sentence_rules,
    )
    assert [unit.text for unit in document.units] == [
        lead,
        field.replace("**", "").replace("__", ""),
        "We meet at ten.",
    ]
    assert len({unit.location_label for unit in document.units}) == 1


def test_markdown_does_not_treat_an_ordinary_colon_wrap_as_a_field(tmp_path):
    document = _load(
        tmp_path,
        "Look at this:\nSnow: it covered the road.\n\nMeeting: City Hall,\nnear the bus stop.",
        rules=get_profile("en").sentence_rules,
    )
    assert [unit.text for unit in document.units] == [
        "Look at this: Snow: it covered the road.",
        "Meeting: City Hall, near the bus stop.",
    ]
