"""Load a Markdown novel into semantic text blocks for Reading."""

from __future__ import annotations

import logging
import re
import stat
from collections import deque
from collections.abc import Callable, Iterator
from html import escape
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from markdown_it import MarkdownIt

from anki_miner.exceptions import OperationCancelled, SetupError, raise_if_cancelled
from anki_miner.models.reading import ReadingDocument, ReadingSourceRef, ReadingUnit
from anki_miner.services.reading._util import READING_CANCELLED, _decode, join_hard_wraps
from anki_miner.services.reading.sentence_splitter import looks_like_german_clause_restart, split_sentences
from anki_miner.utils.logging_ext import log_summary

if TYPE_CHECKING:
    from typing import BinaryIO

    from markdown_it.rules_block import StateBlock
    from markdown_it.rules_core import StateCore
    from markdown_it.rules_inline import StateInline

    from anki_miner.languages.profile import SentenceRules

logger = logging.getLogger(__name__)

_MAX_MARKDOWN_BYTES = 32 * 1024 * 1024
_MARKDOWN_READ_CHUNK_BYTES = 512 * 1024
_PARSE_CANCEL_CHECK_INTERVAL = 64
_MAX_FRONTMATTER_CHARS = 64 * 1024
DEUROPA_PREAMBLE_PROBE_BYTES = 512
# crawl4ai/merge_markdown.py emits this preamble; the Anki-ready copy uses an em dash.
# Require the exporter title, entire standalone summary, and following heading;
# never treat arbitrary English or a matching paragraph elsewhere as metadata.
_DEUROPA_MERGE_PREAMBLE = re.compile(
    rb"\A(?:\xef\xbb\xbf)?# Deuropa B2 (?:-|\xe2\x80\x94) Combined materials(?:\r\n\r\n|\n\n|\r\r)"
    rb"Merged [0-9]{1,9} unique Markdown documents from the full crawls\. "
    rb"Excluded [0-9]{1,9} index file\(s\), [0-9]{1,9} pilot sample copies, and "
    rb"[0-9]{1,9} duplicate document\(s\)\. Original and completed versions are kept as separate entries\."
    rb"(?:\r\n\r\n|\n\n|\r\r)## [^\s]"
)
_DEUROPA_SESSION_FOOTER = (
    "Abschicken  Zur\u00fccksetzen  [ Startseite ](https://deuropa.app/index2.html)\n"
    "\u26a0\ufe0f Ila ma t7rktich ghadi tkhrej mn Session b3d 30s!"
)
_FRONTMATTER_OPEN = re.compile(r"\A---[ \t]*(?:\r\n|\r|\n)")
_FRONTMATTER_END = re.compile(r"(?<![^\r\n])(?:---|\.\.\.)[ \t]*(?:\r\n|\r|\n|$)")
_FRONTMATTER_KEY = re.compile(r"^[^\W\d][\w.-]{0,80}$")
_HTML_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "header",
        "hr",
        "li",
        "main",
        "ol",
        "p",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }
)
_HTML_HIDDEN_TAGS = frozenset({"head", "script", "style", "template"})
_HTML_VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
_HTML_HIDDEN_STYLE = re.compile(
    r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\s*(?:!important\s*)?(?:;|$)",
    re.IGNORECASE,
)


# CommonMark already isolates real list items. These patterns recognize only
# visible record lines and copied bullet glyphs left in prose-shaped blocks.
_FIELD_LABEL = r"[^\W\d_]+(?:[ /-][^\W\d_]+){0,3}"
_FIELD_LINE = re.compile(rf"^(?P<label>{_FIELD_LABEL})\s*:\s+(?P<value>\S.*)$")
_FORMATTED_FIELD = re.compile(
    rf"(?:^|<br\s*/?>)[ \t]*(?P<marker>\*\*|__)(?P<label>{_FIELD_LABEL})" r"(?::(?P=marker)|(?P=marker):)[ \t]+\S",
    re.MULTILINE,
)
_KNOWN_FIELDS = frozenset(
    {
        "address",
        "contact",
        "cost",
        "date",
        "email",
        "e-mail",
        "fee",
        "location",
        "meeting",
        "phone",
        "price",
        "registration",
        "time",
        "venue",
        "adresse",
        "anmeldung",
        "datum",
        "eintritt",
        "kontakt",
        "kosten",
        "ort",
        "preis",
        "telefon",
        "termin",
        "treffpunkt",
        "uhrzeit",
        "veranstaltungsort",
        "zeit",
    }
)
_LITERAL_BULLET = re.compile(r"^[\u2022\u2023\u25aa\u25ab\u25cf\u25e6]\s*\S")
_CONTACT_LINE = re.compile(
    r"(?:[^\s@<>]+@[^\s@<>]+\.[^\s@<>]+|(?:https?://|www\.)\S+)",
    re.IGNORECASE,
)
_PHONE_LINE = re.compile(r"\+?[\d ().-]+")
_ELLIPSIS_END = re.compile(r"(?:\.{3}|\u2026)[\u2019\u201d\u00bb\u203a\x22')\]]*$")
_ELLIPSIS_STRONG_END = re.compile(r"\.{4,}[\u2019\u201d\u00bb\u203a\x22')\]]*$")
_SENTENCE_RESTART = re.compile(
    r"^(?:I|He|She|It|We|They|You|The|This|That|Then|But|Now|However|"
    r"Ich|Du|Er|Sie|Es|Wir|Ihr|Der|Die|Das|Dieser|Diese|Dieses|"
    r"Dann|Danach|Doch|Aber|Jetzt|Deshalb|Anschlie\u00dfend)\b"
)


class _VisibleHtml(HTMLParser):
    """Extract visible HTML blocks. Tags and embedded resources remain inert."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str | None] = []
        self._skipped_tags: list[str] = []
        self._skipped_counts: dict[str, int] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        hidden = tag in _HTML_HIDDEN_TAGS or any(
            key == "hidden" or (key == "style" and _HTML_HIDDEN_STYLE.search(value or "")) for key, value in attrs
        )
        if self._skipped_tags or hidden:
            if tag not in _HTML_VOID_TAGS:
                self._skipped_tags.append(tag)
                self._skipped_counts[tag] = self._skipped_counts.get(tag, 0) + 1
        elif tag == "br":
            # A hard line break is still inside the current prose block.
            self.parts.append("\n")
        elif tag in _HTML_BLOCK_TAGS:
            self.parts.append(None)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "br":
            self.handle_starttag(tag, attrs)
        elif not self._skipped_tags and tag in _HTML_BLOCK_TAGS:
            self.parts.append(None)

    def handle_endtag(self, tag: str) -> None:
        if self._skipped_tags:
            if tag not in self._skipped_counts:
                return
            while self._skipped_tags:
                skipped = self._skipped_tags.pop()
                self._skipped_counts[skipped] -= 1
                if not self._skipped_counts[skipped]:
                    del self._skipped_counts[skipped]
                if skipped == tag:
                    break
        elif tag in _HTML_BLOCK_TAGS:
            self.parts.append(None)

    def handle_data(self, data: str) -> None:
        if not self._skipped_tags:
            self.parts.append(data)

    def take_blocks(self) -> Iterator[str]:
        parts, self.parts = self.parts, []
        group: list[str] = []
        for part in parts:
            if part is None:
                if group:
                    yield "".join(group)
                    group.clear()
            else:
                group.append(part)
        if group:
            yield "".join(group)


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
        elif token.type == "softbreak":
            parts.append("\n")
        elif token.type == "hardbreak":
            parts.append("<br>")
    return "".join(parts)


def _is_contact_line(line: str) -> bool:
    return bool(_CONTACT_LINE.fullmatch(line)) or (
        bool(_PHONE_LINE.fullmatch(line)) and sum(char.isdecimal() for char in line) >= 7
    )


def _joined_run(lines: list[str], rules: SentenceRules | None) -> tuple[str, int]:
    text = "\n".join(join_hard_wraps(lines, rules)).strip()
    if len(lines) < 2:
        return text, 0
    title, following = lines[0].strip(), lines[1].strip()
    # OCR/copy-paste often leaves a styled title on its own physical line
    # without Markdown heading syntax. Keep original text/token order intact.
    # Require a multiword display line with a title divider and a mixed-case restart;
    # neither inline acronyms nor a lowercase wrap constitute layout evidence.
    if (
        2 <= len(title.split()) <= 14
        and len(title) <= 120
        and title.isupper()
        and re.search(r"\w [\-\u2013\u2014] \w", title)
        and not re.search(r"[.!?,;:]", title)
        and following[:1].isupper()
        and any(ch.islower() for ch in following)
        and text.startswith(title + " ")
    ):
        return text, len(title) + 1
    return text, 0


def _prose_runs(
    visible: str,
    rules: SentenceRules | None,
    explicit_fields: frozenset[str],
) -> Iterator[tuple[str, int]]:
    """Keep structural line boundaries without turning ordinary wraps into cards."""
    lines = visible.splitlines()
    field_labels = _KNOWN_FIELDS | explicit_fields
    run: list[str] = []
    previous = ""
    previous_field = False
    previous_contact = False
    for raw in lines:
        line = raw.strip()
        label = _FIELD_LINE.match(line)
        field = bool(label and label["label"].casefold() in field_labels)
        contact = _is_contact_line(label["value"] if label else line)
        opening = line.lstrip("\u201c\u2018\u00ab\u2039\x22'(")
        if run and (
            field
            or (previous_field and opening[:1].isupper() and line.endswith((".", "!", "?")))
            or contact
            or previous_contact
            or _LITERAL_BULLET.match(line)
            or (
                opening
                and opening[0].isupper()
                and _ELLIPSIS_END.search(previous)
                and (
                    _SENTENCE_RESTART.match(opening)
                    or looks_like_german_clause_restart(opening)
                    or _ELLIPSIS_STRONG_END.search(previous)
                )
            )
        ):
            yield _joined_run(run, rules)
            run = []
        run.append(raw)
        previous, previous_field, previous_contact = line, field, contact
    if run:
        yield _joined_run(run, rules)


def _text_blocks(
    markup: str,
    rules: SentenceRules | None,
    parser: _VisibleHtml,
    explicit_fields: frozenset[str],
) -> Iterator[tuple[tuple[str, int], ...]]:
    parser.feed(markup)
    for visible in parser.take_blocks():
        runs = tuple(run for run in _prose_runs(visible, rules, explicit_fields) if run[0])
        if runs:
            yield runs


def _frontmatter(text: str, fallback_title: str) -> tuple[str, str]:
    """Strip recognized leading YAML without scanning or copying an ordinary book."""
    opening = _FRONTMATTER_OPEN.match(text)
    if opening is None:
        return text, fallback_title
    closing = _FRONTMATTER_END.search(text, opening.end())
    if closing is None:
        return text, fallback_title

    length = closing.start() - opening.end()
    sample = text[opening.end() : opening.end() + min(length, _MAX_FRONTMATTER_CHARS)]
    first_field = next(
        (line.strip() for line in sample.splitlines() if line.strip() and not line.lstrip().startswith("#")),
        "",
    )
    first_key, delimiter, _ = first_field.partition(":")
    looks_like_metadata = not sample.strip() or bool(delimiter and _FRONTMATTER_KEY.fullmatch(first_key.strip()))
    metadata = None
    if length <= _MAX_FRONTMATTER_CHARS:
        try:
            metadata = yaml.safe_load(sample)
        except (yaml.YAMLError, RecursionError, ValueError):
            if not looks_like_metadata:
                return text, fallback_title
        else:
            recognized_keys = isinstance(metadata, dict) and any(
                isinstance(key, str) and _FRONTMATTER_KEY.fullmatch(key) for key in metadata
            )
            if not recognized_keys and (metadata is not None or not looks_like_metadata):
                # PyYAML can read prose with a colon as a mapping, and Markdown
                # headings as YAML comments. Require metadata-shaped keys.
                return text, fallback_title
    elif not looks_like_metadata:
        return text, fallback_title

    title = fallback_title
    if isinstance(metadata, dict):
        candidate = metadata.get("title")
        if isinstance(candidate, str | int | float | bool) and str(candidate).strip():
            title = str(candidate).strip()
    return text[closing.end() :], title


def _install_parse_cancellation(parser: MarkdownIt, cancel_check: Callable[[], bool]) -> None:
    """Observe cancellation at parser rule boundaries without changing tokenization."""
    remaining = _PARSE_CANCEL_CHECK_INTERVAL

    def checkpoint() -> None:
        nonlocal remaining
        remaining -= 1
        if not remaining:
            raise_if_cancelled(cancel_check, READING_CANCELLED)
            remaining = _PARSE_CANCEL_CHECK_INTERVAL

    def phase(_state: StateCore) -> None:
        raise_if_cancelled(cancel_check, READING_CANCELLED)

    def block(_state: StateBlock, _start_line: int, _end_line: int, _silent: bool) -> bool:
        checkpoint()
        return False

    def inline(_state: StateInline, _silent: bool) -> bool:
        checkpoint()
        return False

    parser.core.ruler.before("block", "reading_cancel_before_blocks", phase)
    parser.core.ruler.before("inline", "reading_cancel_before_inlines", phase)
    # A nonmatching rule is transparent. Include lookahead chains, especially
    # paragraph, so ordinary wrapped prose can cancel before its block finishes.
    parser.block.ruler.before(
        "table",
        "reading_cancel_block",
        block,
        {"alt": ["paragraph", "reference", "blockquote", "list"]},
    )
    parser.inline.ruler.before("text", "reading_cancel_inline", inline)


def has_deuropa_merge_preamble(prefix: bytes) -> bool:
    """Identify the exact crawl export shape from a small file prefix."""
    return _DEUROPA_MERGE_PREAMBLE.match(prefix) is not None


def _without_trailing_footer_children(children: list) -> list:
    """Drop the last two physical lines, only after matching the source footer."""
    breaks = 0
    for index in range(len(children) - 1, -1, -1):
        if children[index].type in {"softbreak", "hardbreak"}:
            breaks += 1
            if breaks == 2:
                return children[:index]
    # If Markdown tokenization is unusual, do not remove any genuine content.
    return children


def _parse_blocks(
    text: str,
    *,
    rules: SentenceRules | None,
    cancel_check: Callable[[], bool] | None,
    is_deuropa_export: bool,
) -> Iterator[tuple[tuple[tuple[str, int], ...], str]]:
    try:
        parser = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])
        if cancel_check is not None:
            _install_parse_cancellation(parser, cancel_check)
        # Parse the document as a whole, then release tokens during conversion
        # rather than retaining both the full token tree and all emitted units.
        tokens = deque(parser.parse(text))
    except OperationCancelled:
        raise
    except Exception as exc:
        raise SetupError("The Markdown parser could not process this book.") from exc

    visible_html = _VisibleHtml()
    headings: list[str] = []
    heading_level: int | None = None
    paragraph_number = 0
    while tokens:
        raise_if_cancelled(cancel_check, READING_CANCELLED)
        token = tokens.popleft()
        if token.type == "heading_open":
            heading_level = int(token.tag[1:])
            continue
        if token.type == "heading_close":
            heading_level = None
            continue
        if token.type == "inline":
            if is_deuropa_export and token.map == [2, 3]:
                # Preserve the source paragraph labels of the remaining blocks.
                paragraph_number += 1
                continue
            children = token.children or []
            if is_deuropa_export and heading_level is None and token.level == 1:
                if token.content == _DEUROPA_SESSION_FOOTER:
                    paragraph_number += 1
                    continue
                if token.content.endswith("\n" + _DEUROPA_SESSION_FOOTER):
                    # No global text or language filter. These are exact adjacent
                    # site controls at the end of one exported paragraph.
                    children = _without_trailing_footer_children(children)
            markup = _inline_markup(children, cancel_check)
            explicit_fields = frozenset(match["label"].casefold() for match in _FORMATTED_FIELD.finditer(token.content))
        elif token.type == "html_block":
            markup = token.content
            explicit_fields = frozenset()
        else:
            # Fenced and indented code tokens intentionally do not become prose.
            continue

        content_blocks = _text_blocks(markup, rules, visible_html, explicit_fields)
        if heading_level is not None:
            content = " ".join(
                line.strip() for runs in content_blocks for run, _ in runs for line in run.splitlines() if line.strip()
            )
            if content:
                while len(headings) < heading_level:
                    headings.append("")
                headings[heading_level - 1] = content
                del headings[heading_level:]
            continue

        for runs in content_blocks:
            paragraph_number += 1
            location = " > ".join(heading for heading in headings if heading)
            location = f"{location} · ¶{paragraph_number}" if location else f"¶{paragraph_number}"
            yield runs, location


def _read_markdown(
    stream: BinaryIO,
    cancel_check: Callable[[], bool] | None,
    *,
    size_hint: int,
) -> bytes:
    """Read at most the size cap plus one byte, with cancellation between chunks."""
    remaining = _MAX_MARKDOWN_BYTES + 1
    if cancel_check is None:
        return stream.read(remaining)
    raise_if_cancelled(cancel_check, READING_CANCELLED)
    with BytesIO() as raw:
        while remaining:
            raise_if_cancelled(cancel_check, READING_CANCELLED)
            chunk = stream.read(min(_MARKDOWN_READ_CHUNK_BYTES, remaining))
            if not chunk:
                break
            if len(chunk) < size_hint and raw.tell() == 0:
                # Reserve from the bounded stat hint only after the first
                # read and cancellation check. The hint is not EOF.
                raise_if_cancelled(cancel_check, READING_CANCELLED)
                raw.seek(min(size_hint, _MAX_MARKDOWN_BYTES) - 1)
                raw.write(b"\0")
                raw.seek(0)
            raw.write(chunk)
            remaining -= len(chunk)
        # Observe cancellation after the final read as well, even at the limit.
        raise_if_cancelled(cancel_check, READING_CANCELLED)
        raw.truncate(raw.tell())  # A file truncated after stat must not return padding.
        return raw.getvalue()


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
        file_info = path.stat()
        if not stat.S_ISREG(file_info.st_mode):
            raise SetupError(f"'{path.name}' is not a regular Markdown file.")
        if file_info.st_size > _MAX_MARKDOWN_BYTES:
            raise SetupError(f"'{path.name}' is too large to mine as Markdown (over 32 MiB).")
        with path.open("rb") as stream:
            raw = _read_markdown(stream, cancel_check, size_hint=file_info.st_size)
    except OSError as exc:
        raise SetupError(f"Cannot read Markdown book '{path.name}': {exc}") from exc
    if len(raw) > _MAX_MARKDOWN_BYTES:
        raise SetupError(f"'{path.name}' is too large to mine as Markdown (over 32 MiB).")
    raise_if_cancelled(cancel_check, READING_CANCELLED)

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise_if_cancelled(cancel_check, READING_CANCELLED)
        try:
            text = _decode(raw, encodings=encodings, script_check=script_check)
        except SetupError as exc:
            raise SetupError(f"Cannot decode Markdown book '{path.name}'.") from exc

    is_deuropa_export = has_deuropa_merge_preamble(raw[:DEUROPA_PREAMBLE_PROBE_BYTES])
    del raw
    raise_if_cancelled(cancel_check, READING_CANCELLED)
    text, title = _frontmatter(text, path.stem)
    # Parsing stays synchronous and whole-document. The rule hooks observe
    # cancellation between parser steps, not inside a single third-party rule.
    raise_if_cancelled(cancel_check, READING_CANCELLED)
    units: list[ReadingUnit] = []
    paragraph_count = 0
    for runs, location in _parse_blocks(
        text,
        rules=rules,
        cancel_check=cancel_check,
        is_deuropa_export=is_deuropa_export,
    ):
        paragraph_count += 1
        raise_if_cancelled(cancel_check, READING_CANCELLED)
        for run, body_start in runs:
            for index, sentence in enumerate(split_sentences(run, rules=rules, cancel_check=cancel_check)):
                raise_if_cancelled(cancel_check, READING_CANCELLED)
                offset = body_start if index == 0 and body_start < len(sentence) and run.startswith(sentence) else 0
                units.append(
                    ReadingUnit(
                        text=sentence,
                        index=len(units),
                        location_label=location,
                        study_body_start=offset,
                    )
                )

    raise_if_cancelled(cancel_check, READING_CANCELLED)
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
