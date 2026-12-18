"""Load a Markdown novel into semantic text blocks for Reading."""

from __future__ import annotations

import logging
from collections.abc import Callable
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from markdown_it import MarkdownIt

from anki_miner.exceptions import SetupError, raise_if_cancelled
from anki_miner.models.reading import ReadingDocument, ReadingSourceRef, ReadingUnit
from anki_miner.services.reading._util import READING_CANCELLED, _decode, join_hard_wraps
from anki_miner.services.reading.sentence_splitter import split_sentences
from anki_miner.utils.logging_ext import log_summary

if TYPE_CHECKING:
    from anki_miner.languages.profile import SentenceRules

logger = logging.getLogger(__name__)

_MAX_MARKDOWN_BYTES = 32 * 1024 * 1024
_HTML_BLOCK_TAGS = frozenset({"address", "article", "blockquote", "br", "div", "li", "ol", "p", "pre", "section", "ul"})


class _VisibleHtml(HTMLParser):
    """Extract visible HTML text without exposing tags or executable content."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipped_tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skipped_tags:
            if tag in {"script", "style"}:
                self._skipped_tags.append(tag)
            return
        if tag in {"script", "style"}:
            self._skipped_tags.append(tag)
        elif tag in _HTML_BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self._skipped_tags and tag in _HTML_BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skipped_tags:
            if tag == self._skipped_tags[-1]:
                self._skipped_tags.pop()
            return
        if tag in _HTML_BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skipped_tags:
            self.parts.append(data)

    def handle_comment(self, data: str) -> None:
        return


def _visible_text(markup: str) -> str:
    parser = _VisibleHtml()
    parser.feed(markup)
    parser.close()
    return "".join(parser.parts)


def _inline_markup(children: list, cancel_check: Callable[[], bool] | None) -> str:
    """Keep visible inline text, while omitting links' targets and wrappers."""
    parts: list[str] = []
    for token in children:
        raise_if_cancelled(cancel_check, READING_CANCELLED)
        if token.type in {"text", "code_inline"}:
            parts.append(escape(token.content, quote=False))
        elif token.type == "image":
            parts.append(_inline_markup(token.children or [], cancel_check))
        elif token.type == "html_inline":
            parts.append(token.content)
        elif token.type in {"softbreak", "hardbreak"}:
            parts.append("\n")
    return "".join(parts)


def _text_block(markup: str, rules: SentenceRules | None) -> str:
    visible = _visible_text(markup)
    lines = visible.splitlines() or [visible]
    joined = join_hard_wraps(lines, rules)
    return "\n".join(joined).strip()


def _frontmatter(text: str, fallback_title: str) -> tuple[str, str]:
    """Strip a closed leading YAML block and read a safe scalar title if valid."""
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return text, fallback_title
    closing = next((i for i in range(1, len(lines)) if lines[i].strip() in {"---", "..."}), None)
    if closing is None:
        return text, fallback_title

    title = fallback_title
    try:
        metadata = yaml.safe_load("".join(lines[1:closing]))
    except yaml.YAMLError:
        metadata = None
    if isinstance(metadata, dict):
        candidate = metadata.get("title")
        if isinstance(candidate, str | int | float | bool) and str(candidate).strip():
            title = str(candidate).strip()
    return "".join(lines[closing + 1 :]), title


def _parse_blocks(
    text: str,
    *,
    rules: SentenceRules | None,
    cancel_check: Callable[[], bool] | None,
) -> tuple[list[tuple[str, str]], int]:
    try:
        parser = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])
        tokens = parser.parse(text)
    except Exception as exc:
        raise SetupError("The Markdown parser could not process this book.") from exc

    blocks: list[tuple[str, str]] = []
    headings: list[str] = []
    heading_level: int | None = None
    paragraph_number = 0
    for token in tokens:
        raise_if_cancelled(cancel_check, READING_CANCELLED)
        if token.type == "heading_open":
            heading_level = int(token.tag[1:])
            continue
        if token.type == "heading_close":
            heading_level = None
            continue
        if token.type == "inline":
            content = _text_block(_inline_markup(token.children or [], cancel_check), rules)
        elif token.type == "html_block":
            content = _text_block(token.content, rules)
        else:
            # Fenced and indented code tokens intentionally do not become prose.
            continue

        if not content:
            continue
        if heading_level is not None:
            while len(headings) < heading_level:
                headings.append("")
            headings[heading_level - 1] = content
            del headings[heading_level:]
            continue

        paragraph_number += 1
        active_headings = [heading for heading in headings if heading]
        location = " > ".join(active_headings)
        location = f"{location} · ¶{paragraph_number}" if location else f"¶{paragraph_number}"
        blocks.append((content, location))
    return blocks, paragraph_number


def load(
    ref: ReadingSourceRef,
    *,
    cancel_check: Callable[[], bool] | None = None,
    encodings: tuple[str, ...] | None = None,
    rules: SentenceRules | None = None,
    script_check: Callable[[str], bool] | None = None,
) -> ReadingDocument:
    """Read and parse one bounded Markdown book without splitting its structure."""
    raise_if_cancelled(cancel_check, READING_CANCELLED)
    assert ref.path is not None
    path: Path = ref.path
    try:
        if path.stat().st_size > _MAX_MARKDOWN_BYTES:
            raise SetupError(f"'{path.name}' is too large to mine as Markdown (over 32 MiB).")
        with path.open("rb") as stream:
            raw = stream.read(_MAX_MARKDOWN_BYTES + 1)
    except OSError as exc:
        raise SetupError(f"Cannot read Markdown book '{path.name}': {exc}") from exc
    if len(raw) > _MAX_MARKDOWN_BYTES:
        raise SetupError(f"'{path.name}' is too large to mine as Markdown (over 32 MiB).")
    raise_if_cancelled(cancel_check, READING_CANCELLED)

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = _decode(raw, encodings=encodings, script_check=script_check)
        except SetupError as exc:
            raise SetupError(f"Cannot decode Markdown book '{path.name}'.") from exc

    text, title = _frontmatter(text, path.stem)
    # Parsing is synchronous. Cancellation is observed immediately before and
    # after the parser call, then while converting its tokens into blocks.
    raise_if_cancelled(cancel_check, READING_CANCELLED)
    blocks, paragraph_count = _parse_blocks(text, rules=rules, cancel_check=cancel_check)
    raise_if_cancelled(cancel_check, READING_CANCELLED)

    units: list[ReadingUnit] = []
    for block, location in blocks:
        raise_if_cancelled(cancel_check, READING_CANCELLED)
        for sentence in split_sentences(block, rules=rules):
            raise_if_cancelled(cancel_check, READING_CANCELLED)
            units.append(ReadingUnit(text=sentence, index=len(units), location_label=location))

    document = ReadingDocument(title=title, kind="book", series="Books", episode=title, units=units)
    log_summary(
        logger,
        "Markdown parse",
        file=path,
        paragraphs=paragraph_count,
        units=len(units),
        chars=sum(len(unit.text) for unit in units),
    )
    return document
