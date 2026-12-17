# Design: Markdown Novel Sources

## Context and current evidence

- Reading → Novels currently recognizes `.epub`, `.txt`, and `.pdf` in the detector, folder scanner, file filter, and drop handler. Extension checks are case-insensitive.
- The `.txt` loader decodes a bounded file using the configured reading-language encoding ladder, preserves paragraph boundaries, applies hard-wrap joining where appropriate, and delegates sentence splitting to the existing language rules.
- The shared `ReadingDocument`/`ReadingUnit` model already carries book title, unit text, order, and a human-readable location label. No Markdown-specific document model is needed.
- `text_source.py` processes pasted text literally; it does not interpret Markdown syntax.
- README currently describes novels as EPUB/TXT, while the implementation also supports PDF. Documentation should be reconciled as part of this change.
- The committed dependency lock contains `markdown-it-py`, but the project does not declare it as a direct runtime dependency and Reading code does not currently use it. A feature-specific parser dependency must be declared and included in the packaged application.
- Supported book extensions are currently represented in more than one place: the detector owns extension/kind data, while the Novels UI repeats extension constants and a file-filter glob. Markdown support must not leave these surfaces inconsistent.
- TXT oversize handling uses byte-range parts. That is safe for its line-oriented loader, but arbitrary byte ranges do not preserve Markdown parser state.

## Goals

- Let users mine Markdown books through the existing Novels single-file and folder workflows.
- Preserve readable prose, semantic block boundaries, and useful source locations while excluding syntax or code that should not enter natural-language mining.
- Reuse existing decoding, cancellation, sentence-splitting, queue, and per-source failure behavior without adding a parallel mining pipeline.

## Non-goals

- Importing Markdown as a new Anki note type or changing card fields.
- Rendering Markdown to HTML for cards.
- Mining fenced or indented programming/code blocks as natural-language content.
- Supporting Obsidian extensions such as `[[wiki links]]`, transclusions, or embedded files in the initial scope.
- Changing the folder scanner's existing non-recursive behavior.

## Decisions

### D1. Treat Markdown as a novel source kind

Recognize `.md` and `.markdown` case-insensitively in the detector, source model, loader dispatch, Novels file filter, drop handling, folder enumeration, and supported-format messages. Folder discovery remains top-level and naturally sorted, matching current novel behavior.

Keep one authoritative extension-to-kind mapping and derive or validate detector, folder, and UI filters from it. This is a small shared contract, not a source registry or plugin system.

### D2. Parse into semantic text before sentence splitting

Use `markdown-it-py` with a deterministic CommonMark-based dialect and the table/strikethrough extensions required by this contract. Declare it as a direct runtime dependency, keep the dependency lock current, and ensure the packaged application contains it. Do not use a regex-only parser or a Markdown-to-intermediate-file stage.

Parse to semantic blocks and inline text, then pass each block's text to the existing language-aware segmentation path. The parser produces plain text blocks for the existing Reading pipeline:

- Paragraphs, list items, block quotes, and table cells retain independent block boundaries. Do not flatten adjacent list items or table cells into a fabricated paragraph; apply hard-wrap joining only within an eligible text block.
- Emphasis, strong emphasis, strikethrough, inline-code delimiters, and HTML wrappers are removed while their visible text is retained.
- Fenced and indented code blocks are omitted from mining input. Inline code content is retained.
- Link labels and image alt text are retained; link destinations and image URLs are omitted.
- Table header/separator syntax and pipe characters are omitted; non-empty cell contents become individual text blocks in document order.
- A recognized leading YAML frontmatter block is excluded from mining text. Read an optional scalar `title` with safe YAML parsing; invalid metadata falls back to the filename stem and MUST NOT prevent body parsing.
- Raw HTML is processed as inert content: retain visible text, omit comments and script/style contents, and never execute code or fetch external resources.
- Markdown headings are not emitted as sentence units. The current heading hierarchy is carried into each following unit's `location_label`, together with that unit's paragraph position.

Minor syntax errors and unsupported Markdown extensions do not make a file invalid. Use best-effort parsing and preserve readable text where practical. Unreadable files, unrecoverable decoding failures, or an unexpected parser failure may fail that source item with a useful message. Markdown syntax must not be sent to word mining as literal prose.

### D3. Keep heading text as source context for novels

The requested feature is scoped to Reading → Novels. Treat headings as chapter/section metadata, not standalone mining units. Preserve the active heading hierarchy in location labels for following body blocks. This avoids creating chapter-title sentence units and does not add a separate classifier for “sentence-like” headings.

### D4. Bound Markdown parsing as one document

Decode and parse each Markdown file as a whole within a 32 MiB raw-file limit. Do not reuse TXT's byte-range splitting for Markdown. An oversized file fails only its own source item with a clear size-limit message; other files in a folder run continue. UTF-8/UTF-8 BOM is tried first, with the existing configured text-file decoding fallback for legacy encodings.

Check cancellation before decoding/parsing, after parsing, and while converting semantic blocks. The selected parser is synchronous; cancellation need not interrupt the parser mid-call, but must be observed at the next safe checkpoint.

### D5. Keep Markdown extensions explicit

Initial support covers standard Markdown structures needed by prose books. Obsidian-specific links, embeds, and callouts are deferred until representative files establish their desired text and location behavior.

## Compatibility and risks

- Existing EPUB, TXT, PDF, manga, subtitle, and pasted-text selection behavior stays unchanged.
- Heading-based locations add context to mined units but do not change the unit's sentence text or note-field contract.
- Markdown sources can contain imperfect syntax, code, tables, HTML, and metadata. Fixtures must confirm tolerant parsing, code exclusion, safe HTML treatment, independent block boundaries, and frontmatter fallback.
- A synchronous parser cannot provide immediate cancellation during its own parse call; the implementation must keep file size bounded and observe cancellation before and after that call.
