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

Validation MUST isolate failures by known sentence ID, retain valid results, and keep incomplete results retryable. Unknown IDs MUST NOT create cache entries or correction targets; incomplete data MUST NOT become empty success.

#### Scenario: Mixed valid and invalid items

- **WHEN** one response contains valid and invalid candidates
- **THEN** valid candidates are retained and affected sentences are marked partial
- **AND** each expected sentence requires exactly one well-formed result with an `items` array and valid required fields/evidence

#### Scenario: Malformed response is isolated by sentence

- **WHEN** a response is unparseable, top-level-invalid, omits an expected sentence, duplicates a known ID, or includes an unknown ID
- **THEN** only implicated known requested sentences become partial/retryable; missing results affect only their expected sentence and duplicate results affect that known sentence
- **AND** unrelated valid results remain intact, while unknown IDs create neither cache entries nor correction targets

### Requirement: Validation diagnostics are actionable and safe

Diagnostics MUST retain the application-owned sentence ID, item index when known, stable code, and concise reason in run and resume state. Build messages only from bounded application-controlled templates; never interpolate provider values, exception text, dialogue, or credentials. Unknown IDs use only a generic batch-level code.

Bound diagnostic count and message length per sentence so repeated resumes cannot grow persisted diagnostics without limit.

#### Scenario: An item fails schema or evidence validation

- **WHEN** an item has an invalid shape, required field, category, or evidence range
- **THEN** the user can identify the sentence, item position, and validation reason from the AI activity details
- **AND** the diagnostic does not expose raw provider output, subtitle text, or credentials

#### Scenario: An existing cache entry has no structured diagnostic

- **WHEN** the application resumes a partial cache entry created before structured validation diagnostics were stored
- **THEN** it preserves valid cached items and retries the sentence using the existing generic code where necessary
- **AND** the cache entry remains readable and resumable

### Requirement: Malformed items receive one bounded correction attempt

For malformed known sentence output, the application MUST attempt one durable correction operation per logical run unless cancellation or provider-wide stop prevents scheduling. Use bounded transport retries. Correction is a complete result; unresolved sentences remain retryable.

#### Scenario: A malformed item is corrected within the run

- **WHEN** a sentence response contains one or more invalid items
- **THEN** the application MUST attempt one bounded correction request for that sentence using the safe validation reasons, unless the run is cancelled
- **AND** it MUST NOT make a second correction request for that sentence in the same run
- **AND** it does not re-request unrelated or already successful sentences for this correction
- **AND** it retains valid earlier items and merges corrected items without duplication
- **AND** it persists valid items before dispatch and consumes the per-sentence budget before dispatch; resume does not reset that budget
- **AND** the correction response is a complete regenerated result, not a patch; exactly one well-formed result with all structurally/evidentially valid items resolves validation
- **AND** a valid empty `items` array resolves validation while preserving previously retained items; no fixed candidate count or linguistic validator is required
- **AND** if the correction remains invalid, the sentence stays partial/retryable with its diagnostic available for resume
- **AND** cancellation or provider-wide stop may prevent scheduling, and transport retries use the existing bounded policy

#### Scenario: Correction is interrupted and resumed

- **WHEN** the process stops after the correction budget is persisted and correction dispatch begins
- **THEN** resume preserves prior valid items and the consumed budget for that logical run
- **AND** resume does not dispatch a second correction operation for that sentence
- **AND** ordinary retryable analysis may continue under the shared run policy

#### Scenario: Correction budget cannot be persisted

- **WHEN** the cache cannot durably consume a sentence's correction budget
- **THEN** the application does not dispatch the correction, retains the partial sentence, and reports the cache warning

### Requirement: Sentence work has resumable states

Enrichment MUST support bounded batching/concurrency, cancellation, size guards, incremental persistence, and resume of missing or retryable work. Sentence state MUST distinguish pending, running, succeeded (including empty), partial, failed, and cancelled. A stale running state from an inactive prior run MUST become retryable.

Resume eligibility MUST follow sentence state and failure code. The logical run ID and consumed correction budget MUST survive resume.

#### Scenario: Interrupted run

- **WHEN** processing is cancelled or interrupted
- **THEN** completed sentence results remain durable and the next run can resume missing or retryable sentences

#### Scenario: Prior process left work running

- **WHEN** a new run finds a running sentence owned by an inactive prior run
- **THEN** it marks the sentence retryable and resumes it without duplicating already persisted candidates

#### Scenario: Resume state determines retry eligibility

- **WHEN** resume evaluates pending, stale-running, succeeded, partial, failed, and cancelled sentence records
- **THEN** it schedules pending, stale-running, unresolved partial, retryable failed, and user-resumed cancelled work
- **AND** it does not schedule active running or succeeded (including empty) results
- **AND** nonretryable configuration/authentication failures remain failed until configuration changes or explicit retry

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

#### Scenario: Retry results exceed the accumulated item limit

- **WHEN** valid correction or retry items would exceed the sentence's remaining configured capacity
- **THEN** existing retained items remain unchanged and new items are accepted only up to the remaining capacity
- **AND** the accumulated result never exceeds the configured maximum
- **AND** additional valid items are omitted in deterministic response order without invalidating the sentence

### Requirement: Extraction settings and item limits are configurable

The initial behavior MUST support configurable source language, target CEFR, explanation language, categories, and maximum items per sentence (default three). A cleared CEFR selection means any level. Extraction MUST allow zero items.

#### Scenario: No suitable item

- **WHEN** a sentence has no suitable reusable learning item
- **THEN** the model result may contain an empty items array and the application records success

### Requirement: Sentence translations are optional and sentence-scoped

Settings → AI MUST offer an AI translation toggle, disabled by default, using Explanation Language as its target; label it `Explanation and Translation Language` without changing the saved key. Translation MUST be sentence-level, use the existing `sentence_translation` mapping, and retain provenance internally.

#### Scenario: Existing profiles keep translation disabled

- **WHEN** a saved profile has no AI sentence-translation setting
- **THEN** the setting defaults to disabled and existing native/AI behavior continues without a translation request

#### Scenario: Translation language is configurable

- **WHEN** AI sentence translation is enabled
- **THEN** the configured Explanation Language is the target language for each generated translation

### Requirement: AI fallback translation is requested once per sentence

When translation is enabled and the current source occurrence has no matched subtitle translation, the enrichment request MUST request one translation for that analyzed sentence. It MUST use the same request as extraction and MUST NOT issue a separate request per candidate.

#### Scenario: Missing subtitle translation is generated with extraction

- **WHEN** the current occurrence has no matched secondary-subtitle translation and AI translation is enabled
- **THEN** the same enrichment response contains one sentence translation in the configured explanation language
- **AND** that translation is shared by associated native words and AI candidates from that sentence
- **AND** zero extracted AI items do not suppress a requested sentence translation

### Requirement: Secondary subtitle matching is occurrence-specific

The application MUST resolve secondary-subtitle text for each source occurrence using the existing `match_secondary_line` contract: offset-adjusted cue overlaps meeting its minimum-overlap threshold are joined chronologically. For a merged analyzed sentence, resolve its mapped original cue windows and join distinct nonempty results in source order. Any nonempty composed result counts as a subtitle match and suppresses AI fallback.

#### Scenario: Matched subtitle translation takes precedence

- **WHEN** the existing matcher returns translation text for the current source occurrence
- **THEN** the application uses that subtitle translation and does not request or apply AI translation for that occurrence

#### Scenario: A merged sentence spans multiple translated cues

- **WHEN** an analyzed sentence maps to multiple original cue windows with overlapping secondary-subtitle cues
- **THEN** qualifying subtitle translations are composed in source order using the existing matcher semantics
- **AND** the composed value is associated only with that analyzed sentence occurrence

### Requirement: Translation failures do not change extraction recovery

A missing or malformed AI translation MUST be reported as a non-blocking translation warning. It MUST NOT change the extraction sentence state, consume the malformed-item correction budget, or schedule automatic correction/resume solely because of translation failure. Persist valid translations independently, including when `items` is empty; a later response that omits or invalidates a prior valid translation MUST retain the prior value for the same cache identity.

#### Scenario: Translation is omitted or malformed

- **WHEN** extraction items are valid but the requested translation is missing or malformed
- **THEN** extraction retains its normal succeeded state and candidates
- **AND** the translation is reported unavailable without consuming an item-correction attempt or automatically retrying the sentence

#### Scenario: Correction preserves a valid translation

- **WHEN** an initial response provides a valid translation but has invalid extraction items, and the correction omits or invalidates the translation
- **THEN** the valid translation remains persisted with the retained sentence result
- **AND** a later valid translation does not replace the first valid translation for that cache identity

### Requirement: Translation cache reuse respects the current occurrence

Evaluate subtitle availability for each current occurrence before reusing cached analysis. Cache AI translations by exact analyzed text/context and target language, and include the translation toggle and whether the current occurrence requires AI fallback in cache identity or an equivalent reuse check. Subtitle-derived text MUST NOT be stored as reusable AI translation. A cache entry without an AI translation MUST NOT satisfy an occurrence that requires one.

#### Scenario: Equivalent sentences have different subtitle availability

- **WHEN** identical analyzed text occurs once with a matched subtitle translation and once without one
- **THEN** each occurrence uses its own subtitle result
- **AND** the occurrence without a subtitle match obtains the required AI fallback even if extraction analysis can be reused

#### Scenario: Translation settings change

- **WHEN** the translation toggle or target language changes
- **THEN** cached results are reused only when their translation requirements and target language match the current run

### Requirement: Translation follows selected sentence scope

AI translation MUST run only for analyzed dialogue units selected by the configured sentence scope. Resolved translations MUST attach to AI candidates and selected native words by stable sentence/cue occurrence identity. Native words remain in the native selection and final combined output, not in the AI-only list.

#### Scenario: Selected-word scope limits translation work

- **WHEN** the default AI scope is limited by the user's confirmed native word selection
- **THEN** only analyzed units overlapping that selection can receive an AI translation
- **AND** unselected subtitle units are not translated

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
