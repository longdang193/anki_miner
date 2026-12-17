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

#### Scenario: Unsupported or unreadable Markdown input

- **WHEN** a file is malformed, cannot be decoded, or cannot be read
- **THEN** its source item reports a readable failure
- **AND** other books in the same folder run continue independently

### Requirement: Markdown syntax is normalized to readable novel text

Before sentence splitting, the application MUST convert Markdown blocks into plain text without exposing Markdown delimiters, link destinations, image URLs, frontmatter, or raw HTML wrappers as mined prose. It MUST retain visible prose, link labels, image alt text, inline/fenced code content, list items, and blockquote text. Paragraph, list-item, and blockquote boundaries MUST remain available to the existing Reading segmentation rules.

#### Scenario: Inline Markdown formatting

- **WHEN** a paragraph contains emphasis, strong emphasis, strikethrough, inline code, or inline HTML wrappers
- **THEN** the visible text remains readable in the normalized paragraph
- **AND** formatting delimiters and HTML tags do not appear in the sentence units

#### Scenario: Links and images

- **WHEN** prose contains links or images
- **THEN** link labels and image alt text are retained as visible text
- **AND** destinations and image URLs are not mined as prose

#### Scenario: Lists, quotes, and code blocks

- **WHEN** a Markdown book contains list items, block quotes, or fenced code
- **THEN** each item's visible text is preserved with block boundaries
- **AND** Markdown markers and code fences are removed before sentence splitting

#### Scenario: Frontmatter does not become card content

- **WHEN** a file begins with a YAML frontmatter block
- **THEN** frontmatter keys and values are excluded from mined text
- **AND** a scalar `title` supplies the book title when present, with the filename stem as fallback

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

Markdown loading MUST use the existing Reading decoding policy, cancellation behavior, and bounded-input safeguards. Any internal splitting MUST preserve the active frontmatter and heading context across parts. Existing EPUB, TXT, PDF, subtitle, manga, and pasted-text behavior MUST remain unchanged.

#### Scenario: Cancel a Markdown load

- **WHEN** a Reading run is cancelled while a Markdown source is being read or parsed
- **THEN** the loader observes cancellation through the existing Reading cancellation path
- **AND** it does not report the source as successfully loaded

#### Scenario: Large Markdown source

- **WHEN** a Markdown source reaches the existing large-source handling path
- **THEN** it remains within configured memory/read bounds
- **AND** any resulting parts retain correct heading context and source order
