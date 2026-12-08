# Subtitle Sentence Enrichment

## Purpose

Define resumable, source-grounded extraction of reusable expressions and grammar from subtitle dialogue.

## ADDED Requirements

### Requirement: Enrichment is independent of native word results

When enabled, enrichment MUST analyze eligible meaningful source dialogue independently of unknown-word results. Short conversational sentences remain eligible; no fixed minimum word count applies. Existing subtitle parsing, cleaning, merging, and media association remain authoritative.

#### Scenario: Sentence contains only known words

- **WHEN** native filtering finds no unknown words in an eligible sentence
- **THEN** AI enrichment still evaluates that sentence

#### Scenario: Short conversational sentence

- **WHEN** an eligible source unit is a short utterance such as “Keine Ahnung.”
- **THEN** it remains eligible for extraction

### Requirement: Extraction is source-grounded

Each response MUST identify a supplied stable sentence ID and zero or more items. Each item MUST include a nonempty normalized expression, an allowed category, and one or more valid zero-based inclusive token ranges. The application MUST derive literal surface and source metadata from original source spans, not model-supplied metadata. A zero-item result is valid success.

#### Scenario: Separable verb evidence

- **WHEN** an expression is supported by separated tokens such as “Streu … ein”
- **THEN** its evidence may contain multiple ranges and its learning expression may be normalized

#### Scenario: Full conversational chunk

- **WHEN** the useful reusable item spans the full source sentence
- **THEN** full-sentence evidence is permitted

#### Scenario: Unknown ID or invalid span

- **WHEN** a response references an unknown sentence ID or out-of-bounds range
- **THEN** invalid items are rejected or flagged without shifting or discarding unrelated valid sentence results

### Requirement: Partial responses are isolated

Response validation MUST match by sentence ID, detect duplicate and unknown IDs, validate evidence bounds/order and required fields, retain valid items from partially invalid results, and mark incomplete sentences as retryable or reviewable. Incomplete data MUST NOT be cached as definitive empty success.

#### Scenario: Mixed valid and invalid items

- **WHEN** one response contains valid and invalid candidates
- **THEN** valid candidates are retained and affected sentences are marked partial

### Requirement: Processing is resumable

Enrichment MUST support bounded batching/concurrency, cancellation, size guards, incremental persistence, and resume of missing or retryable work. Sentence state MUST distinguish pending, running, succeeded (including empty), partial, failed, and cancelled. Cache keys MUST include all material input and extraction settings, but exclude credentials. Cache failures MUST warn and fall back to uncached execution.

#### Scenario: Empty result is cached

- **WHEN** the model successfully returns no items for a sentence
- **THEN** that sentence is stored as succeeded-empty and is not needlessly requested again

#### Scenario: Configuration changes

- **WHEN** a material prompt, model, language, tokenizer, or extraction setting changes
- **THEN** affected cache entries are not reused

#### Scenario: Interrupted run

- **WHEN** processing is cancelled or interrupted
- **THEN** completed sentence results remain durable and the next run can resume missing or retryable sentences

### Requirement: Learning content is configurable and conservative

The initial behavior MUST support configurable source language, target CEFR, explanation language, categories, and maximum items per sentence (default three). Extraction MUST allow zero items, prioritize transferable natural constructions, and avoid unsupported fragments and trivial isolated words. Model CEFR values MUST be identified as estimates. Linguistic uncertainty MUST be reviewable and MUST NOT block unrelated results.

#### Scenario: No suitable item

- **WHEN** a sentence has no suitable reusable learning item
- **THEN** the model result may contain an empty items array and the application records success
