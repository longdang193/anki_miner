# Markdown Novel Sources

## Why

Reading → Novels accepts EPUB, plain-text, and PDF books, but does not recognize Markdown files. Learners who keep novels or reading excerpts in `.md` files cannot select them, drop them on the Novels tab, or include them in a folder run. Pasting Markdown into Reading → Text is not equivalent: that path treats the markup as ordinary text.

## What Changes

- Accept `.md` and `.markdown` files as novel sources in the Novels subsection, including top-level folder runs.
- Parse Markdown permissively into semantic text blocks before sentence splitting: preserve prose, inline code, table cells, and block boundaries; omit fenced/indented code and markup syntax; use headings as source locations.
- Keep each Markdown file within a bounded whole-file parse rather than splitting it at arbitrary byte offsets.
- Reuse the existing Reading pipeline for language-aware sentence splitting, mining, queue outcomes, and Anki output.
- Update the relevant help text and Reading/API documentation to include Markdown.

## Capabilities

### New capabilities

- `reading-novels`: Markdown file detection, parsing, and mining behavior for Reading → Novels, including tolerant parsing, semantic block boundaries, and source locations.

### Modified capabilities

- Existing Reading source selection and folder mining gain `.md` and `.markdown` support while retaining current EPUB, TXT, PDF, subtitle, and manga behavior.

## Impact

- Affected owners include the Reading detector/source model/loader dispatch, Reading Novels UI, parser runtime dependency and packaged application, plus existing documentation and checks.
- No settings migration or Anki note schema change is expected; Markdown is normalized into the existing reading document and sentence-unit contract.
- Obsidian-specific syntax is outside the initial scope unless representative files establish it as required.
