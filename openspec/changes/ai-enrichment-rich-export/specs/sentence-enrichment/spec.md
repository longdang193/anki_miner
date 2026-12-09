# Subtitle Sentence Enrichment

## Purpose

Define resumable, source-grounded extraction of reusable expressions and grammar from subtitle dialogue.

## ADDED Requirements

### Requirement: Enrichment is independent of native word results

When the user explicitly starts AI enrichment from the confirmed native-curation handoff, enrichment MUST analyze eligible meaningful source dialogue independently of unknown-word results. Short conversational sentences remain eligible; no fixed minimum word count applies. Existing subtitle parsing, cleaning, merging, and media association remain authoritative. Enrichment MUST NOT start implicitly before the user reaches and confirms that handoff.

#### Scenario: Sentence contains only known words

- **WHEN** native filtering finds no unknown words in an eligible sentence
- **THEN** AI enrichment still evaluates that sentence

#### Scenario: Short conversational sentence

- **WHEN** an eligible source unit is a short utterance such as “Keine Ahnung.”
- **THEN** it remains eligible for extraction

#### Scenario: User starts enrichment after confirming native selection

- **WHEN** the user confirms native candidate selection and chooses AI enrichment
- **THEN** a resumable enrichment pass starts against the run's eligible source subtitle units
- **AND** its candidates join shared review before output
- **AND** declining AI leaves native processing and output available without an AI request

### Requirement: AI run activity is observable

AI enrichment MUST expose distinguishable progress and outcomes through the existing Activity/Console surface. It MUST report queued/in-progress/completed/partial/failed/cancelled state, sentence or batch progress when available, and actionable secret-safe errors. Cancellation and resume MUST preserve successful sentence results. The application MUST NOT add a top-level navigation section solely for AI activity.

#### Scenario: AI pass is running

- **WHEN** the enrichment pass schedules or completes sentence batches
- **THEN** Activity/Console identifies the AI task separately from native mining and reports current progress

#### Scenario: AI pass fails or is cancelled

- **WHEN** provider work fails or the user cancels enrichment
- **THEN** Activity/Console reports partial/failure/cancelled state and retained work
- **AND** native candidates and independently selected output remain available

### Requirement: Extraction is source-grounded

Each response MUST identify a supplied stable sentence ID and zero or more items. Each item MUST include a nonempty normalized expression, an allowed category, and one or more valid zero-based inclusive token ranges. The application MUST bind ranges to the exact analyzed text and maintain a mapping to original cue text, cue identity, and cue timing; model-supplied source metadata is ignored. A zero-item result is valid success.

#### Scenario: Separable verb evidence

- **WHEN** an expression is supported by separated tokens such as “Streu … ein”
- **THEN** its evidence may contain multiple ranges and its learning expression may be normalized

#### Scenario: Full conversational chunk

- **WHEN** the useful reusable item spans the full source sentence
- **THEN** full-sentence evidence is permitted

#### Scenario: Unknown ID or invalid span

- **WHEN** a response references an unknown sentence ID or out-of-bounds range
- **THEN** invalid items are rejected or flagged without shifting or discarding unrelated valid sentence results

#### Scenario: Cleaning or merging changes the analyzed text

- **WHEN** subtitle cleanup or cue merging changes the text sent for analysis
- **THEN** accepted token ranges still resolve to the original cue text and cue boundaries used as evidence
- **AND** no source text or timing is inferred from model output

### Requirement: Partial responses are isolated

Response validation MUST match by sentence ID, detect duplicate and unknown IDs, validate evidence bounds/order and required fields, retain valid items from partially invalid results, and mark incomplete sentences as retryable or reviewable. Incomplete data MUST NOT be cached as definitive empty success.

#### Scenario: Mixed valid and invalid items

- **WHEN** one response contains valid and invalid candidates
- **THEN** valid candidates are retained and affected sentences are marked partial

### Requirement: Sentence work has resumable states

Enrichment MUST support bounded batching/concurrency, cancellation, size guards, incremental persistence, and resume of missing or retryable work. Sentence state MUST distinguish pending, running, succeeded (including empty), partial, failed, and cancelled. A stale running state from an inactive prior run MUST become retryable.

#### Scenario: Interrupted run

- **WHEN** processing is cancelled or interrupted
- **THEN** completed sentence results remain durable and the next run can resume missing or retryable sentences

#### Scenario: Prior process left work running

- **WHEN** a new run finds a running sentence owned by an inactive prior run
- **THEN** it marks the sentence retryable and resumes it without duplicating already persisted candidates

### Requirement: Cache reuse preserves occurrence evidence

Cache keys MUST include all material input and extraction settings, but exclude credentials. Reused spans MUST have an equivalent token sequence and be rebound to the current occurrence; otherwise analysis is repeated. Cache failures MUST warn and fall back to uncached execution.

#### Scenario: Empty result is cached

- **WHEN** the model successfully returns no items for a sentence
- **THEN** that sentence is stored as succeeded-empty and is not needlessly requested again

#### Scenario: Configuration changes

- **WHEN** a material prompt, model, language, tokenizer, or extraction setting changes
- **THEN** affected cache entries are not reused

#### Scenario: Cache hit has different token boundaries

- **WHEN** normalized cache input matches but the current occurrence's token sequence differs
- **THEN** cached evidence spans are not reused and that occurrence is reanalyzed

### Requirement: Partial retries merge without duplication

When a partial result is retried, saved valid items MUST merge idempotently by sentence, normalized candidate, and evidence identity.

#### Scenario: Partial result is retried

- **WHEN** a partial sentence is retried and returns previously saved valid items
- **THEN** matching sentence/candidate/evidence identities are merged without duplicate candidates or occurrences

### Requirement: Extraction settings and item limits are configurable

The initial behavior MUST support configurable source language, target CEFR, explanation language, categories, and maximum items per sentence (default three). Extraction MUST allow zero items and prioritize transferable natural constructions over unsupported fragments or trivial isolated words.

#### Scenario: No suitable item

- **WHEN** a sentence has no suitable reusable learning item
- **THEN** the model result may contain an empty items array and the application records success

### Requirement: Optional learning content stays reviewable

Meaning, grammar pattern, example, CEFR, and learning reason remain optional for every candidate kind. Missing optional content MUST be flagged for review and remain editable. Model CEFR values MUST be identified as estimates. Linguistic uncertainty MUST NOT block unrelated results.

#### Scenario: Grammar candidate lacks optional explanation

- **WHEN** a valid grammar candidate has evidence, expression, and category but no meaning or pattern
- **THEN** it remains a candidate with a review flag
- **AND** the user can add the missing learning content during curation
