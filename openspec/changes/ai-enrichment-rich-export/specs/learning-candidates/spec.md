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

### Requirement: Duplicate matching preserves learning-unit identity

Known-word matching MUST continue to use existing AnkiConnect and known-word storage behavior for words. Phrase and grammar duplicates MUST compare normalized complete learning units conservatively; knowing component words MUST NOT imply knowing a phrase. Repeated candidates MUST retain their source occurrences where feasible, and ambiguous matches MUST be reviewable rather than silently dropped. Exported items MUST NOT be marked mined, known, or mastered.

#### Scenario: Components are known but phrase is not

- **WHEN** individual words in an AI phrase exist in known vocabulary but the complete phrase does not
- **THEN** the phrase remains a candidate

#### Scenario: Anki unavailable for duplicate check

- **WHEN** Anki cannot be read during file-only export
- **THEN** export remains possible and duplicate-check status is reported incomplete

### Requirement: Curation is shared across destinations

The existing Word Curator MUST support word, phrase, and grammar candidates with source evidence, normalized expression, available meaning/pattern, source, and extraction method. Users MUST be able to accept, reject, edit learning fields, select candidates, and choose a representative occurrence where supported. Editing learning fields MUST NOT change source evidence. Rejection MUST NOT mark an item as known. The same curation decisions MUST apply to Anki and file outputs.

#### Scenario: Candidate is edited

- **WHEN** a user edits an expression or meaning
- **THEN** the original sentence and evidence spans remain unchanged

#### Scenario: Candidate is rejected

- **WHEN** a user rejects a candidate
- **THEN** it is excluded from selected outputs without changing known-vocabulary state
