# Rich Export

## Purpose

Define selected-candidate output to Anki, Markdown, CSV, and JSON with explicit side-effect boundaries.

## ADDED Requirements

### Requirement: Output destination is selected before side effects

Anki-only MUST remain the default. Users MUST be able to choose export-only or Anki-plus-export before Anki card creation. File-only mode MUST NOT add, update, or delete Anki notes, upload media, or change mined/known state. Optional Anki reads for duplicate detection are allowed. Rich export MUST work without Anki note-type validation or Anki availability when no Anki output is requested, except for optional duplicate checking.

#### Scenario: Export-only without Anki

- **WHEN** the user exports selected candidates to a file with Anki unavailable
- **THEN** file output proceeds and duplicate-check incompleteness is shown
- **AND** no Anki mutation or media upload is called

#### Scenario: Combined output partially fails

- **WHEN** one destination succeeds and the other fails
- **THEN** the successful destination remains successful and results are reported independently

#### Scenario: Anki note creation is interrupted before its result is recorded

- **WHEN** an Anki add may have succeeded but the run did not record its acknowledgment
- **THEN** the run compares current matching note IDs with the per-candidate pre-add ID snapshot persisted before the request
- **AND** one newly appeared match resolves success, no new match permits retry, and an unavailable or ambiguous comparison remains unresolved without another add

### Requirement: Rich formats are deterministic and preserve source data

The application MUST export selected logical candidate fields to Markdown, CSV, and versioned JSON. Defaults include expression, definition, source sentence, category, grammar, example, CEFR, and source. CSV MUST use UTF-8 with BOM, stable columns, correct quoting, and formula protection. Markdown MUST escape source markup. JSON MUST preserve exact values, spans, numeric cue timing, and distinguish source from generated text. Missing-field representation MUST be documented.

#### Scenario: German text and multiline sentence

- **WHEN** candidates contain German characters, commas, quotes, or multiline source dialogue
- **THEN** CSV and JSON preserve parseable data and Markdown remains readable

#### Scenario: Spreadsheet formula-like value

- **WHEN** a selected value could be interpreted as a spreadsheet formula
- **THEN** CSV applies a documented safe representation and JSON retains the exact value

### Requirement: Export writes are atomic and retryable

File writes MUST be atomic, use safe filenames, and avoid silently overwriting an existing destination. The application MUST report destination path and exported/failed counts. Prepared candidate/run data MUST remain available to retry a failed destination without rerunning enrichment or creating duplicate Anki notes. Media MUST only be generated for selected output fields or Anki mappings; export-only media MUST NOT be uploaded to Anki. Missing media MUST NOT discard text records.

#### Scenario: Write fails

- **WHEN** an export write fails
- **THEN** no partial destination file is presented as complete and prepared data remains available for retry

#### Scenario: Text-only export

- **WHEN** no media field is selected
- **THEN** no unnecessary media generation or upload occurs

### Requirement: All candidate kinds reuse existing Anki field mappings

All candidate kinds MUST use the existing selected note type and common `anki_fields`. `word` carries the canonical target; `definition` carries available meaning and optional pattern/example; `sentence` preserves original dialogue. Reuse existing optional mappings when values are available. Kind, category, CEFR, and extraction method MAY be tags. Do not require per-kind mappings, separate note types, or additional fields. Native word rendering MUST remain compatible.

#### Scenario: Phrase and grammar candidates use the common field mapping

- **WHEN** accepted phrase and grammar candidates are selected for Anki
- **THEN** their canonical learning targets use the existing logical `word` mapping, their available explanations use `definition`, and their original dialogue uses `sentence`
- **AND** native word candidates retain their existing rendering behavior

### Requirement: AI candidates use the guarded Anki output path

The adapter MUST project structured candidates only at output, reuse existing field resolution, safe rendering, note validation, duplicate protection, transport, and write settlement. Native words retain their existing `TokenizedWord`/`CardPayload` path. Phrases and grammar MUST NOT pass through single-word eligibility rules.

#### Scenario: AI candidates are the only candidates

- **WHEN** an episode has accepted AI candidates and no native unknown words
- **THEN** the candidates continue through shared curation and selected output paths

#### Scenario: Optional linguistic content is absent

- **WHEN** an accepted candidate lacks an optional meaning, grammar pattern, example, CEFR, or media value
- **THEN** the candidate remains eligible for note creation and no missing value is invented

#### Scenario: Same normalized target appears under different kinds

- **WHEN** two internal candidates with different kinds normalize to the same target in the selected Anki note type
- **THEN** the final Anki target duplicate policy resolves their note outcomes without deleting either structured candidate from curation or rich export

### Requirement: Existing exports remain compatible

The current diagnostic run-word CSV and known-word export MUST retain their existing schemas and behavior. Rich export MUST use logical candidate fields independent of Anki note-type fields.

#### Scenario: Existing diagnostic export

- **WHEN** a user invokes the existing run-word export
- **THEN** its current fixed columns, encoding, and atomic-write behavior remain unchanged

### Requirement: Timing represents subtitle cues only

Exported timing MUST come from original subtitle cue or merged-unit boundaries. The application MUST NOT label cue timing as exact word-level alignment or invent sub-cue timestamps.

#### Scenario: Cue-level timing is selected

- **WHEN** timing is included in an export
- **THEN** it is identified as subtitle cue or merged-unit timing
