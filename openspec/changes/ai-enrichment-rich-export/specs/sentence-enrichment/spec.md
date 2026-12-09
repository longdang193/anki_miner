# Subtitle Sentence Enrichment

## Purpose

Define resumable, source-grounded extraction of reusable expressions and grammar from subtitle dialogue.

## ADDED Requirements

### Requirement: Selected native words scope the optional AI pass by default

At the confirmed native-curation handoff, selected native word occurrences MUST define the default AI sentence scope. Only eligible dialogue units overlapping selected occurrence windows may be sent. The full selected sentence may be analyzed. Users MAY explicitly choose all eligible sentences for a broad or AI-only pass. Enrichment remains explicit and uses the existing subtitle parsing, cleaning, merging, and media association.

#### Scenario: User selects a limited set of native words

- **WHEN** the user confirms a selection of native words and starts the optional AI pass with the default scope
- **THEN** only dialogue units whose cue windows overlap those selected word occurrences are sent for enrichment
- **AND** other subtitle units are not processed even when they contain unknown words
- **AND** each selected dialogue unit is analyzed as a sentence, not as an isolated word prompt

#### Scenario: User explicitly chooses all eligible sentences

- **WHEN** the user selects the all-sentences scope
- **THEN** enrichment evaluates all eligible meaningful dialogue units, including sentences with only known words
- **AND** this scope can be used for an AI-only pass with no native word selection

#### Scenario: Short conversational sentence

- **WHEN** an eligible source unit is a short utterance such as “Keine Ahnung.”
- **THEN** it remains eligible for extraction

#### Scenario: User starts enrichment after confirming native selection

- **WHEN** the user confirms native candidate selection and chooses AI enrichment
- **THEN** a resumable enrichment pass starts against the selected-word-scoped dialogue units by default
- **AND** its candidates join shared review before output
- **AND** declining AI leaves native processing and output available without an AI request

#### Scenario: No native candidates are available

- **WHEN** native mining produces zero candidates or the user rejects every native candidate
- **THEN** the confirmed run still exposes the optional AI-enrichment action
- **AND** the user can explicitly choose all eligible sentences to run AI-only enrichment
- **AND** users can continue with AI-only curation and output
- **AND** declining AI ends the run without an output side effect

### Requirement: AI run activity is observable

AI enrichment MUST expose distinguishable progress and outcomes through the existing Activity/Console surface. It MUST report queued/in-progress/completed/partial/failed/cancelled state, sentence or batch progress when available, and actionable secret-safe errors. Cancellation and resume MUST preserve successful sentence results. The application MUST NOT add a top-level navigation section solely for AI activity.

#### Scenario: AI pass is running

- **WHEN** the enrichment pass schedules or completes sentence batches
- **THEN** Activity/Console identifies the AI task separately from native mining and reports current progress

#### Scenario: AI pass fails or is cancelled

- **WHEN** provider work fails or the user cancels enrichment
- **THEN** Activity/Console reports partial/failure/cancelled state and retained work
- **AND** native candidates and independently selected output remain available

#### Scenario: Resume retained AI work

- **WHEN** a prior AI pass has resumable sentence results
- **THEN** Activity/Console shows retained progress and the number of pending or retryable units
- **AND** starting resume continues the same enrichment run without repeating successful work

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

### Requirement: Validation diagnostics are actionable and safe

Validation diagnostics MUST retain the affected sentence ID, item index when known, stable validation code, and concise explanation through run reporting and resume state. They MUST NOT include credentials, raw provider responses, or copied subtitle text.

#### Scenario: An item fails schema or evidence validation

- **WHEN** an item has an invalid shape, required field, category, or evidence range
- **THEN** the user can identify the sentence, item position, and validation reason from the AI activity details
- **AND** the diagnostic does not expose raw provider output, subtitle text, or credentials

#### Scenario: An existing cache entry has no structured diagnostic

- **WHEN** the application resumes a partial cache entry created before structured validation diagnostics were stored
- **THEN** it preserves valid cached items and retries the sentence using the existing generic code where necessary
- **AND** the cache entry remains readable and resumable

### Requirement: Malformed items receive one bounded correction attempt

When schema or evidence validation rejects an item, the application MUST attempt one correction request for the affected sentence during the current run, unless cancelled. It MUST NOT make a second correction request for that sentence in the same run. Valid items MUST remain retained and merge idempotently; unresolved sentences remain partial and retryable.

#### Scenario: A malformed item is corrected within the run

- **WHEN** a sentence response contains one or more invalid items
- **THEN** the application MUST attempt one bounded correction request for that sentence using the safe validation reasons, unless the run is cancelled
- **AND** it MUST NOT make a second correction request for that sentence in the same run
- **AND** it does not re-request unrelated or already successful sentences for this correction
- **AND** it retains valid earlier items and merges corrected items without duplication
- **AND** if the correction remains invalid, the sentence stays partial/retryable with its diagnostic available for resume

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

#### Scenario: Resume after schema validation failure

- **WHEN** a partial sentence is resumed after an invalid item
- **THEN** only pending or retryable sentence work is requested
- **AND** successful cached sentence results are not requested again
- **AND** previously retained valid items and the safe validation diagnostic remain available until the sentence succeeds

### Requirement: Extraction settings and item limits are configurable

The initial behavior MUST support configurable source language, target CEFR, explanation language, categories, and maximum items per sentence (default three). A cleared CEFR selection means any level. Extraction MUST allow zero items.

#### Scenario: No suitable item

- **WHEN** a sentence has no suitable reusable learning item
- **THEN** the model result may contain an empty items array and the application records success

### Requirement: Enrichment prioritizes reusable expressions

AI enrichment MUST prioritize transferable natural expressions and grammar over unsupported fragments or trivial isolated words. For whitespace-delimited languages, isolated lexical items remain the responsibility of native word mining. Languages without whitespace-delimited words MAY return grounded lexical units when required by their tokenizer.

#### Scenario: Only a standalone word is suitable

- **WHEN** a whitespace-delimited sentence contains no reusable expression or grammar construction
- **THEN** enrichment returns no isolated lexical candidate
- **AND** native word mining remains unchanged

#### Scenario: Language has no whitespace-delimited words

- **WHEN** the configured tokenizer identifies a grounded lexical unit in a language without whitespace-delimited words
- **THEN** enrichment may return that unit

### Requirement: Optional learning content stays reviewable

Meaning, grammar pattern, example, CEFR, and learning reason remain optional for every candidate kind. Missing optional content MUST be flagged for review and remain editable. Model CEFR values MUST be identified as estimates. Linguistic uncertainty MUST NOT block unrelated results.

#### Scenario: Grammar candidate lacks optional explanation

- **WHEN** a valid grammar candidate has evidence, expression, and category but no meaning or pattern
- **THEN** it remains a candidate with a review flag
- **AND** the user can add the missing learning content during curation
