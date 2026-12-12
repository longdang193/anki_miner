# Rich Export

## Purpose

Define selected-candidate output to Anki, Markdown, CSV, and JSON with explicit side-effect boundaries.

## ADDED Requirements

### Requirement: Output destination is selected after enrichment and review

Anki-only MUST remain the default. Users MUST choose Anki-only, export-only, or Anki-plus-export after final candidate review. If AI is declined or unavailable, this choice follows native curation. For file output, format and destination MUST be chosen before any write.

#### Scenario: User chooses export after final review

- **WHEN** the user finishes native and optional AI candidate review and chooses export-only
- **THEN** the user can choose Markdown, CSV, or JSON and a destination before writing
- **AND** no Anki write or media upload occurs

#### Scenario: User chooses output after AI enrichment

- **WHEN** an AI pass completes and its candidates have been reviewed
- **THEN** the user is prompted to choose the final output mode and any file format/destination
- **AND** the chosen mode applies to the final accepted native and AI candidates
- **AND** no destination side effect occurs before this choice

### Requirement: Export-only preserves Anki state

File-only mode MUST NOT mutate Anki, upload media, or change mined/known state. It MUST remain usable without Anki, with duplicate-check status shown as incomplete when necessary.

#### Scenario: Export-only without Anki

- **WHEN** the user exports reviewed candidates to a file while Anki is unavailable
- **THEN** file output proceeds and duplicate-check incompleteness is shown
- **AND** no Anki write or media upload occurs

### Requirement: AI enrichment is an optional post-selection pass

After the user confirms native candidate selection, the application MUST offer an explicit AI-enrichment action before final candidate review and output. AI candidates MUST join shared review, and the output mode MUST be selected after that review and apply to the final accepted set. Native selection MUST remain available when enrichment returns empty results or fails.

#### Scenario: AI enrichment is selected at the handoff

- **WHEN** the user confirms native candidates and starts AI enrichment
- **THEN** AI candidates are added to shared review before the selected output mode runs
- **AND** native selection remains available if enrichment returns empty results or fails

#### Scenario: AI enrichment is declined

- **WHEN** the user confirms native candidates and continues without AI
- **THEN** no AI request is sent and the native output path continues

#### Scenario: No native candidates remain

- **WHEN** native mining returns no candidates or the user rejects all native candidates
- **THEN** the user can still select AI enrichment and an output destination
- **AND** AI-only candidates can proceed through review and the selected destination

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

The application MUST export selected logical candidate fields to Markdown, CSV, and versioned JSON. Defaults include expression, definition, source sentence, sentence translation, category, grammar, example, CEFR, and source. CSV MUST use UTF-8 with BOM, stable columns, correct quoting, and formula protection. Markdown MUST escape source markup. JSON MUST preserve exact values and distinguish source from generated text. Missing-field representation MUST be documented.

#### Scenario: German text and multiline sentence

- **WHEN** candidates contain German characters, commas, quotes, or multiline source dialogue
- **THEN** CSV and JSON preserve parseable data and Markdown remains readable

#### Scenario: Spreadsheet formula-like value

- **WHEN** a selected value could be interpreted as a spreadsheet formula
- **THEN** CSV applies a documented safe representation and JSON retains the exact value

### Requirement: Candidate occurrences remain traceable in exports

Markdown and CSV MUST use one selected representative occurrence per candidate. JSON MUST retain the representative occurrence ID and an `occurrences` array. Each occurrence MUST retain source/episode, sentence ID, original sentence, source spans, cue timing, available media, translation, and translation provenance. Sentence and translation in Anki or representative exports MUST come from the same occurrence.

#### Scenario: Candidate has repeated source occurrences

- **WHEN** a selected candidate has multiple occurrences
- **THEN** Markdown and CSV show the chosen representative occurrence
- **AND** JSON preserves every occurrence with its own source evidence and timing
- **AND** each occurrence's translation and provenance remain paired with its own source sentence

#### Scenario: Candidate has one occurrence

- **WHEN** a selected candidate has one source occurrence
- **THEN** each format identifies that occurrence and its original evidence

### Requirement: JSON preserves sentence translation provenance

JSON schema version 2 MUST preserve version 1 fields and include nullable sentence translation and source (`subtitle` or `ai`) for every occurrence, independent of selected flat display fields. Representative translation values MUST come from the representative occurrence. This addition MUST NOT alter legacy diagnostic or known-word CSV.

#### Scenario: JSON translation schema is versioned

- **WHEN** a selected candidate has one or more translated occurrences
- **THEN** JSON uses schema version 2 and preserves each occurrence's translation and provenance
- **AND** representative translation values match the representative occurrence
- **AND** missing translations use the documented null representation

#### Scenario: Translation is exported without Anki field mapping

- **WHEN** sentence translation is available and selected for file export while the Anki `sentence_translation` field is unmapped
- **THEN** Markdown and CSV use the selected representative occurrence's translation
- **AND** JSON preserves translation and provenance per occurrence
- **AND** file output does not depend on Anki field configuration

### Requirement: Export writes are atomic and retryable

Writes MUST be atomic, use safe filenames, and avoid silent overwrite. Each attempt reports a terminal outcome; `expected_count` MUST equal `published_count + failed_count`, where failed records are selected records absent from the published artifact. `serialized_count` reports the intermediate serialization count. Prepared data remains available for retry.

#### Scenario: Write fails

- **WHEN** an export write fails
- **THEN** no partial destination file is presented as complete and prepared data remains available for retry
- **AND** the attempt is reported as failed with zero published records and a safe failure reason
- **AND** failure messages use application-controlled templates and exclude exception bodies, credentials, and source dialogue

#### Scenario: A selected record cannot be serialized

- **WHEN** one selected record fails serialization among the expected records
- **THEN** the export is not reported as complete and no partial destination is presented as published
- **AND** expected, serialized, published, and failed counts reconcile
- **AND** serialization failure prevents publication, while publication failure reports zero published records for that attempt
- **AND** every selected record absent from the artifact contributes to `failed_count`, including when the whole atomic publication fails or is cancelled

#### Scenario: Export is cancelled or retried

- **WHEN** an export is cancelled before atomic publication or a prior failed export is retried
- **THEN** cancellation is not reported as success, and retry success is reported only after atomic publication
- **AND** the retry reuses prepared candidates without rerunning enrichment

#### Scenario: Media is absent or not selected

- **WHEN** no media field is selected or optional media is missing
- **THEN** no unnecessary media is generated/uploaded and missing media does not discard text records

### Requirement: Destination outcomes are reported independently

Activity/Console MUST report Markdown, CSV, and JSON outcomes separately from AI and Anki status. Each attempt has one terminal outcome; retries are distinguishable. Success includes the published path and count; failure includes a safe reason and reconciled counts; cancellation is not success. Combined-mode destinations remain independent.

#### Scenario: JSON export succeeds after partial AI enrichment

- **WHEN** JSON serialization and atomic file publication succeed after AI enrichment has partial sentence results
- **THEN** the Activity/Console reports the JSON path and exported record count as successful
- **AND** the AI partial warning remains separately visible

#### Scenario: JSON export fails after partial AI enrichment

- **WHEN** JSON serialization or atomic publication fails after AI enrichment has partial sentence results
- **THEN** the Activity/Console reports the export failure separately from the AI validation warning
- **AND** prepared candidates remain available for retry

#### Scenario: Markdown and CSV report terminal outcomes

- **WHEN** Markdown or CSV export succeeds, fails, is cancelled, or succeeds on retry
- **THEN** Activity/Console reports the corresponding terminal outcome, actual path and published count on success, and safe reconciled failure details otherwise
- **AND** AI enrichment status remains separately visible

#### Scenario: Text-only export

- **WHEN** no media field is selected
- **THEN** no unnecessary media generation or upload occurs

### Requirement: All candidate kinds reuse existing Anki field mappings

All candidate kinds MUST reuse the selected note type and common `anki_fields`: `word` stores the canonical target; `definition` stores available meaning, pattern, and example; `sentence` stores source dialogue; `sentence_translation` stores subtitle or AI-fallback translation when available. Settings labels this mapping `Sentence Translation Field`. Reuse optional mappings when values exist. Do not require per-kind mappings, new fields, or note types. Native rendering MUST remain compatible.

#### Scenario: Phrase and grammar candidates use the common field mapping

- **WHEN** accepted phrase and grammar candidates are selected for Anki
- **THEN** their canonical learning targets use the existing logical `word` mapping, their available explanations use `definition`, and their original dialogue uses `sentence`
- **AND** native word candidates retain their existing rendering behavior

#### Scenario: Sentence translation uses the existing mapped field

- **WHEN** a selected native word or accepted AI candidate has a subtitle or AI-generated sentence translation
- **THEN** the value is written to the configured existing `sentence_translation` Anki field
- **AND** no new per-kind translation mapping or mandatory note field is required

### Requirement: AI candidates use the guarded Anki output path

The adapter MUST project structured candidates only at output, reuse existing field resolution, safe rendering, note validation, duplicate protection, transport, and write settlement. Native words retain their existing `TokenizedWord`/`CardPayload` path. Phrases and grammar MUST NOT pass through single-word eligibility rules.

#### Scenario: AI candidates are the only candidates

- **WHEN** an episode has accepted AI candidates and no native unknown words
- **THEN** the candidates continue through shared curation and selected output paths

### Requirement: AI candidate media uses its representative source occurrence

For accepted AI candidates selected for Anki, requested sentence audio and screenshots MUST use the associated source video and the candidate's representative occurrence cue interval through the existing batched media extraction and Anki storage path. Related card content and media MUST refer to that same occurrence.

#### Scenario: Accepted AI candidates use media from their source occurrence

- **WHEN** accepted AI candidates selected for Anki have a source video and representative occurrence cue timing
- **THEN** available sentence audio and screenshots are prepared through the existing batched media extraction and storage path
- **AND** their media is rendered only after Anki confirms the media files were stored
- **AND** the audio, screenshot, sentence, translation, and source position refer to the same representative occurrence
- **AND** candidates sharing an equivalent extraction window do not cause repeated encodes for that window

#### Scenario: AI candidate media is unavailable or extraction partially fails

- **WHEN** an accepted AI candidate has no source video or usable cue timing, or requested media extraction fails or produces only some requested media
- **THEN** the candidate remains eligible for Anki with any successfully prepared media and without references to missing files
- **AND** media unavailability does not discard an otherwise valid text candidate

#### Scenario: AI media respects destination and curation selection

- **WHEN** an AI candidate is rejected, skipped by Anki duplicate/collision handling, or only selected for export-only output
- **THEN** it causes no Anki media extraction or upload
- **AND** export-only output does not gain temporary media paths through the Anki media preparation path

#### Scenario: Optional linguistic content is absent

- **WHEN** an accepted candidate lacks an optional meaning, grammar pattern, example, CEFR, or media value
- **THEN** the candidate remains eligible for note creation and no missing value is invented

#### Scenario: Same normalized target appears under different kinds

- **WHEN** two internal candidates with different kinds normalize to the same target in the selected Anki note type
- **THEN** the Anki output automatically skips that colliding target without a manual category or conflict-resolution step
- **AND** no arbitrary winner is chosen
- **AND** all distinct candidates remain available for rich export

### Requirement: Output handoff controls remain visible

The post-curation output handoff MUST keep the selected output mode, export format, and destination controls visible and usable at supported window sizes and themes. Switching from Anki-only to an export mode MUST resize or scroll the content so controls are not clipped.

#### Scenario: User changes output mode to export

- **WHEN** a user selects export-only or Anki-plus-export
- **THEN** the format and destination fields remain fully visible and usable before any destination side effects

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
