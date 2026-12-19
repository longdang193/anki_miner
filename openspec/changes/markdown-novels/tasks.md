# Tasks: Markdown Novel Sources

- [x] 1. Declare `markdown-it-py` as a direct runtime dependency and confirm lockfile and packaged-app inclusion; use a deterministic CommonMark-based parser configuration with tables and strikethrough.
- [x] 2. Add a Markdown source kind and whole-file loader with UTF-8-first decoding, safe optional frontmatter title parsing, tolerant Markdown handling, and a 32 MiB raw-file limit; omit fenced/indented code and preserve semantic block boundaries.
- [x] 3. Carry heading hierarchy and paragraph position into `ReadingUnit.location_label`; retain table cells as independent blocks and apply hard-wrap joining only within eligible text blocks.
- [x] 4. Use one authoritative book-extension-to-kind mapping for detector, folder scan, and derived UI filters; wire `.md` and `.markdown` through selection, drag-and-drop, folder enumeration, and refusal/help messages.
- [x] 5. Add parser, detector, folder, UI, and Reading integration coverage for formatting, tolerant syntax, tables, HTML safety, locations, decoding, size limits, cancellation checkpoints, mixed folders, and existing-format regressions.
- [x] 6. Update README and API/CLI Reading source documentation, including the already-supported PDF format.
- [x] 7. Run focused Reading checks, CLI/API checks, and a packaged-app smoke check including YAML frontmatter; confirm one failed Markdown source does not stop sibling books.
