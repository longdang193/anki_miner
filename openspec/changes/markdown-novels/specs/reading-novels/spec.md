# Reading Novels Specification

## ADDED Requirements

### Requirement: Novels accepts Markdown files

Reading → Novels MUST accept `.md` and `.markdown` files, matched case-insensitively, anywhere it accepts a single novel file. Top-level folder mining MUST include those extensions in its existing natural-sorted order. Markdown files MUST use the same per-source queue and outcome handling as other novels.

#### Scenario: Select a Markdown novel

- **WHEN** a user selects a readable `.md` or `.markdown` file in Reading → Novels
- **THEN** the application detects and loads it as one book source
- **AND** it proceeds through the existing language-aware reading and mining pipeline

#### Scenario: Markdown extension casing

- **WHEN** a selected file uses an uppercase or mixed-case Markdown extension
- **THEN** the Novels subsection recognizes it using the same case-insensitive extension rules as other book files

#### Scenario: Mine a folder containing Markdown novels

- **WHEN** a user selects a folder containing `.md`, `.markdown`, and currently supported book files
- **THEN** top-level supported files are included in natural-sorted order
- **AND** nested folders remain excluded, matching current folder behavior

#### Scenario: Unreadable Markdown input

- **WHEN** a file cannot be read or decoded, exceeds the Markdown size limit, or encounters an unexpected parser failure
- **THEN** its source item reports a readable failure
- **AND** other books in the same folder run continue independently

### Requirement: Markdown syntax errors are recovered best-effort

Minor syntax errors or unsupported Markdown syntax MUST NOT, by themselves, fail a source. The parser MUST preserve readable text where practical. An unexpected parser failure may fail the affected source item.

#### Scenario: Imperfect Markdown remains processable

- **WHEN** a Markdown file has incomplete emphasis, unmatched delimiters, or unsupported Markdown syntax
- **THEN** the application best-effort extracts its readable text
- **AND** syntax imperfections alone do not fail the source

### Requirement: Markdown formatting becomes readable prose

Before sentence splitting, the application MUST convert Markdown inline formatting into readable text without exposing delimiters, link destinations, or image URLs as mined prose. Visible prose, link labels, and image alt text MUST be retained. Raw HTML MUST be processed inertly: retain visible text while omitting tags, comments, and script/style contents; do not execute scripts or fetch external resources.

#### Scenario: Inline Markdown formatting

- **WHEN** a paragraph contains emphasis, strong emphasis, strikethrough, inline code, or inline HTML wrappers
- **THEN** the visible text remains readable in the normalized paragraph
- **AND** formatting delimiters and HTML tags do not appear in the sentence units

#### Scenario: Links and images

- **WHEN** prose contains links or images
- **THEN** link labels and image alt text are retained as visible text
- **AND** destinations and image URLs are not mined as prose

#### Scenario: Raw HTML is inert

- **WHEN** a Markdown document contains raw HTML, comments, or script/style elements
- **THEN** visible prose text is retained and tags/comments are omitted
- **AND** scripts are not executed and external resources are not fetched

### Requirement: Code blocks are excluded from natural-language mining

Fenced and indented code blocks MUST be excluded from mining input. Inline code content MUST be retained with its delimiters removed.

#### Scenario: Inline and block code

- **WHEN** a Markdown book contains inline code and fenced or indented code blocks
- **THEN** inline code text is retained without backticks
- **AND** block code text and fence/indent markers are excluded

### Requirement: Markdown block boundaries are preserved

Paragraphs, list items, block quotes, and table cells MUST remain separate semantic text blocks for Reading segmentation. The application MUST NOT merge adjacent list items or table cells. Language-specific hard-wrap joining MAY join lines within one eligible text block, but MUST NOT cross block boundaries.

#### Scenario: Lists, quotes, and paragraphs

- **WHEN** a Markdown book contains multiple paragraphs, list items, or block quotes
- **THEN** each block's visible text is preserved independently and in source order
- **AND** list markers and quote markers do not appear in sentence text

#### Scenario: Table cells remain independent

- **WHEN** a Markdown book contains a supported table
- **THEN** non-empty cell text is preserved in document order as independent text blocks
- **AND** pipes and header separator rows are excluded
- **AND** cells are not concatenated into a fabricated paragraph

### Requirement: Markdown frontmatter is metadata

A recognized leading YAML frontmatter block MUST be excluded from mined text. The application MUST read an optional scalar `title` with safe YAML parsing. Invalid metadata MUST fall back to the filename stem and MUST NOT prevent body parsing.

#### Scenario: Frontmatter does not become card content

- **WHEN** a file begins with a YAML frontmatter block
- **THEN** frontmatter keys and values are excluded from mined text
- **AND** a safely parsed scalar `title` supplies the book title when present
- **AND** invalid or absent title metadata falls back to the filename stem without preventing body parsing

#### Scenario: Packaged app reads Markdown frontmatter

- **WHEN** the packaged desktop app loads a Markdown novel with YAML frontmatter
- **THEN** its bundled YAML support parses the metadata safely
- **AND** the user does not need to install the optional ASR engine pack

### Requirement: Markdown headings provide source locations

Markdown headings MUST provide location context for following sentence units and MUST NOT become standalone sentence units. Each unit's text MUST remain the body prose produced by the existing segmentation rules.

#### Scenario: Chapter heading labels following prose

- **WHEN** a Markdown chapter contains nested headings followed by paragraphs
- **THEN** the active heading hierarchy appears in the units' location labels with paragraph position
- **AND** heading syntax and heading text are not prepended to the sentence text

#### Scenario: Prose before the first heading

- **WHEN** a Markdown file has prose before any heading
- **THEN** those units receive the normal paragraph location without an invented chapter title

### Requirement: Markdown novels preserve Reading resource boundaries

Markdown loading MUST prefer UTF-8/UTF-8 BOM and then use the existing configured text-file decoding fallback. It MUST parse one whole file with a 32 MiB raw-file limit and MUST NOT split it at arbitrary byte ranges. Existing EPUB, TXT, PDF, subtitle, manga, and pasted-text behavior MUST remain unchanged.

#### Scenario: Cancel a Markdown load

- **WHEN** a Reading run is cancelled before decoding/parsing or while semantic blocks are being converted
- **THEN** the loader observes cancellation through the existing Reading cancellation path
- **AND** it does not report the source as successfully loaded

#### Scenario: Large Markdown source

- **WHEN** a Markdown source is at or below 32 MiB
- **THEN** the parser reads it as one bounded document without byte-range parts
- **AND** cancellation is checked before and after the synchronous parse and during block conversion

#### Scenario: Oversized Markdown source

- **WHEN** a Markdown source exceeds 32 MiB
- **THEN** its source item reports a clear size-limit failure
- **AND** other books in a folder run continue
