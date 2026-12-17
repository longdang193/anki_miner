# Design: Markdown Novel Sources

## Context and current evidence

- Reading → Novels currently recognizes `.epub`, `.txt`, and `.pdf` in the detector, folder scanner, file filter, and drop handler. Extension checks are case-insensitive.
- The `.txt` loader decodes a bounded file using the configured reading-language encoding ladder, preserves paragraph boundaries, applies hard-wrap joining where appropriate, and delegates sentence splitting to the existing language rules.
- The shared `ReadingDocument`/`ReadingUnit` model already carries book title, unit text, order, and a human-readable location label. No Markdown-specific document model is needed.
- `text_source.py` processes pasted text literally; it does not interpret Markdown syntax.
- README currently describes novels as EPUB/TXT, while the implementation also supports PDF. Documentation should be reconciled as part of this change.

## Goals

- Let users mine Markdown books through the existing Novels single-file and folder workflows.
- Preserve readable prose and source locations while removing syntax that should not appear in sentence cards.
- Reuse existing decoding, cancellation, sentence-splitting, queue, and per-source failure behavior.

## Non-goals

- Importing Markdown as a new Anki note type or changing card fields.
- Rendering Markdown to HTML for cards.
- Supporting Obsidian extensions such as `[[wiki links]]`, transclusions, or embedded files in the initial scope.
- Changing the folder scanner's existing non-recursive behavior.

## Decisions

### D1. Treat Markdown as a novel source kind

Recognize `.md` and `.markdown` case-insensitively in the detector, source model, loader dispatch, Novels file filter, drop handling, folder enumeration, and supported-format messages. Folder discovery remains top-level and naturally sorted, matching current novel behavior.

### D2. Parse into semantic text before sentence splitting

Use a Markdown parser rather than stripping syntax with regular expressions. The parser produces plain text blocks for the existing Reading pipeline:

- Paragraphs, list items, and block quotes retain their text and block boundaries.
- Emphasis, strong emphasis, strikethrough, code delimiters, and HTML wrappers are removed while their visible text is retained.
- Link labels and image alt text are retained; link destinations and image URLs are omitted.
- Fenced and inline code retain their visible text with Markdown delimiters removed.
- A leading YAML frontmatter block is excluded from mining text. A scalar `title`, when present, supplies the document title; otherwise the filename stem is used.
- Markdown headings are not emitted as sentence units. The current heading hierarchy is carried into each following unit's `location_label`, together with that unit's paragraph position.

The normalized blocks continue through the existing language-specific hard-wrap joining and sentence splitter. Markdown syntax must not be sent to word mining as literal prose.

### D3. Preserve bounded and recoverable Reading behavior

The Markdown loader uses the existing text-file decoding policy and cancellation checks. It must stay within the Reading pipeline's bounded-input guarantees. If a large source is internally split, frontmatter and heading context must remain correct across part boundaries. A malformed Markdown file fails its own source item with a readable error; it does not prevent other books in the same folder run from completing.

### D4. Keep Markdown extensions explicit

Initial support covers standard Markdown structures needed by prose books. Obsidian-specific links, embeds, and callouts are deferred until representative files establish their desired text and location behavior.

## Compatibility and risks

- Existing EPUB, TXT, PDF, manga, subtitle, and pasted-text selection behavior stays unchanged.
- Heading-based locations add context to mined units but do not change the unit's sentence text or note-field contract.
- Markdown parsers can disagree on extensions; the implementation must select and document a deterministic dialect and cover its supported syntax with fixtures.
- Markdown sources can contain long code blocks or metadata. Their visible prose rules must be verified so markup and frontmatter do not become accidental mining input.
