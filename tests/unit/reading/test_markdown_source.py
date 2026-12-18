from __future__ import annotations

from pathlib import Path

import pytest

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


def test_markdown_source_observes_cancellation_before_read(tmp_path):
    path = tmp_path / "book.md"
    path.write_text("Body.", encoding="utf-8")

    with pytest.raises(OperationCancelled):
        markdown_source.load(_ref(path), cancel_check=lambda: True)


def test_markdown_source_observes_cancellation_while_converting_tokens(tmp_path):
    path = tmp_path / "book.md"
    path.write_text("A paragraph with several inline tokens.", encoding="utf-8")
    calls = 0

    def cancel_during_conversion() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 6

    with pytest.raises(OperationCancelled):
        markdown_source.load(_ref(path), cancel_check=cancel_during_conversion)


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
