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

#### Scenario: One candidate has no compatible Anki mapping

- **WHEN** a selected candidate's kind has no valid mapping to the selected note type
- **THEN** only that candidate's Anki outcome is reported as unmapped
- **AND** other candidates and file export proceed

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

### Requirement: Anki output maps candidate kinds explicitly

Selected word, phrase, and grammar candidates MUST use the selected Anki note type and an explicit mapping from logical candidate fields to note fields. Existing word mappings remain compatible. Missing or incompatible fields MUST be reported per candidate and MUST NOT silently discard candidate data. Anki presence is a duplicate signal, not a mastery claim; file serialization and Anki note creation MUST report their outcomes independently.

#### Scenario: Phrase and grammar candidates are sent to Anki

- **WHEN** selected phrase and grammar candidates have valid field mappings
- **THEN** each is prepared using its mapped logical fields and added using the selected note type
- **AND** native word candidates retain their existing mapping behavior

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
