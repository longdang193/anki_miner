# Unified Learning Candidates

## Purpose

Define shared identity, filtering, provenance, and human curation for native words and AI expressions.

## ADDED Requirements

### Requirement: Word and AI results share a candidate boundary

The application MUST represent native words and AI phrase/grammar results as candidates usable by shared filtering, curation, and output. Each candidate MUST retain stable identity, kind, expression, source evidence and occurrence, extraction method, and curation status. Optional learning metadata MUST retain provenance. Phrase and grammar candidates MUST NOT be subject to single-word viability rules.

#### Scenario: Native behavior with AI disabled

- **WHEN** AI is disabled
- **THEN** existing native word candidates and curation behavior remain compatible

#### Scenario: Phrase has no dictionary entry

- **WHEN** a grounded phrase has no single-word dictionary result
- **THEN** it remains eligible for review and output

### Requirement: Native word matching is preserved

Word matching MUST continue to use existing AnkiConnect and known-word storage behavior.

#### Scenario: Native word candidate is checked

- **WHEN** a native word candidate is filtered against known vocabulary
- **THEN** the existing AnkiConnect and known-word database behavior is used

### Requirement: Expression matching uses complete kind-aware forms

Phrase and grammar matching MUST compare normalized complete expressions against configured Anki vocabulary fields and within-run candidates. Match identity MUST include candidate kind. Knowing component words MUST NOT imply knowing an expression.

#### Scenario: Components are known but phrase is not

- **WHEN** individual words in an AI phrase exist in known vocabulary but the complete phrase does not
- **THEN** the phrase remains a candidate

#### Scenario: Complete expression already exists in Anki

- **WHEN** a configured Anki vocabulary field contains the normalized complete phrase or grammar expression
- **THEN** the candidate is identified as present regardless of whether its component words are separately known
- **AND** the user can reveal or intentionally override the match

### Requirement: Anki target collisions preserve candidate records

Because all kinds share an Anki note target, final duplicate protection MUST compare normalized complete targets across kinds. Resolving a collision MUST preserve distinct candidate records and occurrences for curation and rich export.

#### Scenario: Anki target collides across candidate kinds

- **WHEN** a word, phrase, or grammar candidate collides with another candidate's normalized target in the same Anki note target
- **THEN** the application automatically skips the colliding target for Anki without asking the user to assign categories or resolve routine conflicts
- **AND** no arbitrary candidate is selected as the Anki winner
- **AND** every candidate record remains available for file export

### Requirement: Presence and file export do not imply mastery

An Anki match means the learning unit is present, not mastered. File export MUST NOT alter mined, known, or mastery state. Anki-unavailable checks MUST be reported incomplete; ambiguous matches MUST remain reviewable and overridable.

#### Scenario: Anki unavailable for duplicate check

- **WHEN** Anki cannot be read during file-only export
- **THEN** export remains possible and duplicate-check status is reported incomplete

#### Scenario: File export does not update learning state

- **WHEN** a user exports a candidate to a file, alone or alongside an Anki destination
- **THEN** the file-export operation itself does not add the candidate to known-word storage or mark it mastered
- **AND** subsequent expression matching can use the Anki note created by the Anki destination

### Requirement: Curation is shared across destinations

The existing Word Curator MUST support word, phrase, and grammar candidates with source evidence, normalized expression, available meaning/pattern, source, and extraction method. Users MUST be able to accept, reject, edit learning fields, select candidates, and choose a representative occurrence where supported. Editing learning fields MUST NOT change source evidence. Rejection MUST NOT mark an item as known. The same curation decisions MUST apply to Anki and file outputs.

#### Scenario: Candidate is edited

- **WHEN** a user edits an expression or meaning
- **THEN** the original sentence and evidence spans remain unchanged

#### Scenario: Candidate is rejected

- **WHEN** a user rejects a candidate
- **THEN** it is excluded from selected outputs without changing known-vocabulary state

### Requirement: Curation keeps candidate review simple

Candidate kind/category MUST remain internal metadata and MAY be shown read-only; users MUST NOT need to assign categories. The candidate list MUST allow resizing its data columns. Meaning and source evidence MUST be available in one clear selected-item view without a separate Candidate Details editor or panel.

#### Scenario: User reviews candidates

- **WHEN** the curation dialog displays a candidate
- **THEN** the user can resize list columns and read its useful meaning and source evidence without navigating a duplicate details panel
- **AND** no category assignment is required

### Requirement: Unreviewed candidates follow the existing automatic selection behavior

When no candidate-aware curator is configured, pending candidates MUST follow the existing non-curated mining path. Rejected candidates MUST remain excluded.

#### Scenario: No candidate-aware curator is configured

- **WHEN** AI candidates are processed through an existing non-curated mining path
- **THEN** pending candidates follow that path's automatic selection behavior
- **AND** candidates already rejected remain excluded

#### Scenario: Curation edits apply to both destinations

- **WHEN** an accepted candidate is edited before Anki-plus-export output
- **THEN** both destinations use the edited learning fields
- **AND** the stored source sentence and evidence remain unchanged

### Requirement: AI review contains only AI-enriched candidates

After native words have been confirmed, the AI-enrichment review list MUST contain only AI-generated candidates. Confirmed native selections MUST remain stored separately and be combined with accepted AI candidates for final output; they MUST NOT be duplicated in the AI review list or discarded when AI candidates are rejected.

#### Scenario: Native selection is preserved without appearing in AI review

- **WHEN** the user selects native words and then reviews AI enrichment results
- **THEN** the AI review list displays only AI-generated candidates
- **AND** the confirmed native words remain selected for final output
- **AND** final output contains the confirmed native words plus accepted AI candidates
