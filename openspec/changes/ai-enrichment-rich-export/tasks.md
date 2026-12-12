# Implementation Tasks

Core AI transport, enrichment, candidate, curation, Anki output, rich-export,
CLI, structured validation recovery, safe diagnostics, terminal export
reporting, and optional AI sentence translation are implemented. Translation
integration passed the focused suite (776 tests). The full repository suite
was attempted but stopped below 5% after unrelated failures. With the locked
development/language extras in the project environment, the recorded-failure
subset reported 7 failed and 16 passed, including the existing silent-exception
budget violation and subtitle-parser temp-path/log-format assertions. Those
failures are outside the translation change. Other unchecked work covers Phase
0 baseline and license evidence; full-suite regression; exact live request
count; manual layout inspection; human review; and deferred P1/P2 work.

## Phase 0 — Baseline and integration boundaries

- [ ] Record the upstream baseline commit and establish/confirm fork and upstream remotes before implementation.
- [ ] Run and record the existing regression suite baseline.
- [ ] Trace config persistence/migrations, credential options, subtitle source identity, worker cancellation, known-word filtering, curation records, media preparation, and Anki mutation boundaries.
- [ ] Confirm the existing common `anki_fields` contract, configured vocabulary-field lookup, candidate-to-note integration seam, and stable reconciliation key for uncertain Anki add outcomes; do not add per-kind mapping configuration.
- [ ] Define how cleaned/merged analyzed spans map back to original subtitle cue text and timing.
- [ ] Review AGPL/GPL implications; keep LinguaClip as reference unless code reuse is separately approved.

## Phase 1 — AI connection foundation

- [x] Add opt-in settings through existing config/UI persistence and status handling.
- [x] Add secret-reference resolution without plaintext profile export or diagnostic leakage.
- [x] Implement shared model discovery, real completion test, completion transport, bounded retries/timeouts/cancellation, redaction, and model routing.
- [x] Verify current provider contracts and custom gateway behavior with deterministic provider tests.

## Phase 2 — Candidate and export boundary

- [x] Extend the existing prepared/curated record boundary for word, phrase, and grammar candidates with occurrence provenance.
- [x] Add conservative whole-expression duplicate matching without changing native word matching.
- [x] Check complete normalized expressions in the configured Anki expression field; keep word and expression identity separate and expose matches or incomplete checks for review.
- [x] Add an AI candidate-to-Anki adapter that projects the canonical expression, available explanation/pattern/example, and original sentence through the existing `anki_fields` mapping; reuse optional mappings and existing safe rendering without changing native word rendering.
- [x] Route accepted AI candidates through existing note validation, duplicate protection, guarded transport, write confirmation/reconciliation, and per-item settlement; keep phrase/grammar candidates out of single-word eligibility and word-only known storage.
- [x] Ensure confirmed AI note IDs participate in existing history, counts, sync, and Undo receipts.
- [x] Resolve cross-kind normalized target collisions at the Anki destination while retaining distinct internal candidates and rich-export records.
- [x] Continue phrase-only and grammar-only runs through curation and output when native unknown-word results are empty.
- [x] Extend the existing curator for candidate kinds and shared decisions.
- [x] Add deterministic atomic Markdown, CSV, and JSON serializers; preserve legacy diagnostic and known-word CSV contracts.
- [x] Add export-only and combined modes with independent destination results and prove file-only has no Anki mutations.
- [x] Allow export-only to complete when Anki is unavailable, including known-word checks and entry-point preflight; report duplicate-check status as incomplete.
- [x] Verify Anki-plus-export reports each destination independently and reconciles uncertain Anki adds before retry, without duplicate notes.

## Phase 3 — Sentence enrichment and recovery

- [x] Add stable source-sentence input, deterministic token spans, structured prompt, response validation, and partial-result isolation.
- [x] Add bounded batching/concurrency, cancellation, incremental cache, and resumable sentence states.
- [x] Rebind cached token ranges only for equivalent token sequences; recover stale running entries and idempotently merge partial retries.
- [x] Ensure enrichment runs even when native mining returns zero unknown words.
- [x] Add deterministic mock-provider coverage for short sentences, discontinuous spans, empty success, malformed/partial responses, invalidation, and resume.
- [x] Cover source token-span binding, repeated normalized sentences with changed token boundaries, stale running recovery, and duplicate-free partial-result merge.
- [x] Verify cleaned or merged analyzed text maps validated spans back to original subtitle cue text and cue timing.
- [x] Add an opt-in sentence-translation setting, disabled by default, using the configured explanation language and including translation behavior in prompt/schema/cache identity.
- [x] Extend sentence-level AI response handling to return at most one translation per analyzed sentence, without a separate provider call per candidate.
- [x] Prefer matched secondary-subtitle translations and use AI translation only as a fallback; retain translation provenance internally.
- [x] Attach the resolved sentence translation to associated AI candidates and selected native words without duplicating native words in the AI-only list.
- [x] Require one translation in the combined enrichment response when enabled and no subtitle match exists; keep a translation-only omission/malformed response non-blocking and outside item-correction/resume scheduling.
- [x] Resolve subtitle text with existing `match_secondary_line` semantics per original cue window; compose merged-unit results in source order and bind them by stable occurrence identity.
- [x] Separate reusable AI-translation cache data from occurrence-specific subtitle translations; a cache hit must satisfy the current occurrence's fallback requirement, toggle, and target language.
- [x] Persist valid translations with sentence results, including empty-item results, and preserve them through correction and resume without allowing later omission to clear them.

## Phase 4 — End-to-end integration

- [x] Prepare requested AI candidate sentence audio/screenshots from the representative source occurrence through the existing batched media extractor and Anki storage path; keep missing media non-fatal and skip extraction for rejected, duplicate-skipped, and export-only candidates.
- [x] Cover AI-only, mixed, resumed, missing-source, partial-media, cancellation, occurrence-consistency, and shared-window deduplication behavior for candidate media.
- [x] Integrate subtitle discovery, unified filtering, curation, selected media preparation, and output modes without changing AI-disabled defaults.
- [x] Cover complete-expression matches versus component-word matches, editable/rejected candidates across destinations, and missing optional grammar content remaining reviewable.
- [x] Cover shared Anki field projection for words/phrases/grammar, missing optional linguistic values, AI-only and mixed runs, cross-kind target collisions, ambiguous add acknowledgment, and retry after each destination's partial success.
- [x] Verify export-only performs no Anki add/update/delete or media upload and does not mark exported candidates known; verify combined mode preserves independent destination outcomes.
- [x] Verify confirmed AI note IDs are included in history, counts, sync, and Undo, without inserting AI expressions into the native word-only known-word database.
- [x] Exercise applicable single-episode, batch, season, Reading output, YouTube, and CLI entry points; subtitle AI enrichment remains unsupported for Reading sources.
- [x] Preserve AI candidates through batch-season/deck curation and fixed selection, including AI-only episodes; rejected candidates must not reach destinations.
- [x] Verify batch output retains per-item candidate outcomes and confirmed note IDs in the applicable run history/Undo surfaces.
- [x] Move the explicit AI-enrichment action to the confirmed native-curation handoff; start a resumable source-sentence pass and join its results into shared review before output.
- [x] Default the handoff AI pass to dialogue units overlapping the confirmed native word selection; keep all-sentence/AI-only enrichment as an explicit scope choice.
- [x] Add regression coverage proving unselected subtitle units are not sent in selected-word scope and all-sentence scope remains available.
- [x] Move output-mode, export-format, and destination selection after optional AI enrichment and final candidate review; keep the no-AI path available and choose destinations before writes.
- [x] Keep confirmed native words out of the AI-only review list while retaining them in the final accepted output set.
- [x] Add regression tests proving output selection follows AI review and the final output combines confirmed native words with accepted AI candidates.
- [x] Expose Anki-only, export-only, and Anki-plus-export controls with format/destination selection before destination side effects.
- [x] Give AI work a distinguishable Activity/Console task with live progress, partial/failure/cancelled reporting, secret-safe errors, and retained resumable results; keep top-level navigation unchanged.
- [x] Fix the AI settings layout so Explanation Language remains readable/selectable at supported widths; permit real connection tests while enrichment is disabled without toggling it on.
- [x] Keep the AI handoff reachable when native mining has zero candidates or users reject all native candidates; verify AI-only curation/output and no-output behavior when AI is declined.
- [x] Define and test rich-export occurrence records and representative occurrence selection for Markdown/CSV versus lossless JSON occurrence arrays.
- [x] Retain cross-kind duplicate protection while automatically skipping colliding Anki targets and preserving all candidates for file export, without routine user conflict resolution.
- [x] Verify Activity/Console retained progress and resume behavior without re-requesting successful sentence results.
- [x] Preserve bounded diagnostics built only from application-controlled IDs/codes/templates; isolate response-, sentence-, and item-level failures, and retain valid sibling results without leaking provider values, exception text, dialogue, or credentials.
- [x] Add the opt-in toggle and clarify Settings labels as `Explanation and Translation Language` and `Sentence Translation Field`, preserving the existing language/mapping keys and saved profile compatibility.
- [x] Verify sentence translations reach the configured Anki field for both selected native words and accepted AI candidates, with subtitle precedence and non-blocking AI translation failure.
- [x] Ensure Anki and representative Markdown/CSV outputs pair sentence and translation from the same occurrence; JSON schema version 2 retains nullable translation provenance per occurrence independently of Anki mapping.
- [x] Test legacy profiles/default-off behavior, subtitle precedence and partial/merged matching, selected/all-sentence scope, shared sentence translations for multiple candidates and zero AI items, occurrence-sensitive cache reuse, correction/resume preservation, translation-only failure, unmapped Anki fields, JSON v2, and saved-profile CLI propagation.
- [x] Persist valid partial items and diagnostics before correction; durably consume at most one correction operation per known sentence and logical run, use bounded transport retries, and define complete/empty/malformed correction outcomes.
- [x] Define and verify resumable state-to-retryability behavior, correction-budget survival across interruption, and aggregate item limits across retries.
- [x] Report terminal success/failure/cancellation and reconciled expected/serialized/published/failed counts for Markdown, CSV, and JSON independently from AI and Anki outcomes; serialization or publication failure MUST NOT report complete success.
- [x] Add focused regression coverage for response isolation, diagnostic redaction/bounds, correction recovery/resume and item limits, plus success/failure/cancellation/retry reporting for each rich-export format.
- [x] Publish rich exports atomically without overwriting a file created concurrently, and remove preflight path probes that could interrupt independent Anki output.
- [x] Persist one correction budget per sentence and logical enrichment run across process restarts; keep explicit retries on a fresh logical budget.
- [x] Bind retained in-memory sentence results to source text, reuse uncached successes, and retain uncached partial items across resume.
- [x] Resolve corrected responses containing only excess-item flags without leaving a complete capped result retryable.
- [x] Deduplicate Activity/Console terminal reports by live outcome identity and keep form-field width caps stable across font and theme changes.
- [x] Exercise export publication failure at the no-overwrite atomic-write boundary and verify independent destination outcomes.
- [x] Align proposal/design output handoff wording with the requirement that output mode is selected after enrichment and final candidate review.
- [x] Add GUI regression checks for Explanation Language minimum-width/theme usability and for disabled connection testing, toggle preservation, and stale-result handling.
- [x] Add regression coverage for native-only, AI-selected, and export-only handoff paths, including enrichment failure/cancellation and independent destination outcomes.
- [x] Ensure handoff export-only defers all Anki note-type/field preflight until an Anki destination is selected; prove it still exports with invalid Anki target configuration.
- [x] Bound the Explanation Language popup, provide independent CEFR level selection, and preserve legacy and multi-level settings through config and CLI validation.
- [x] Preserve an unrestricted CEFR selection as "any level" through prompt construction.
- [x] Suppress standalone low-value AI lexical candidates for whitespace-delimited languages without changing native word mining.
- [x] Make curation columns resizable, remove the separate Candidate Details and routine collision panels, and retain conservative Anki collision skipping plus rich-export records.
- [x] Keep handoff export format and destination controls visible when output modes change.
- [x] Mark recoverable Anki vocabulary scan failures as incomplete instead of treating degraded empty results as a complete duplicate check.
- [x] Preserve native mining when a recoverable Anki duplicate scan fails, using available known-word database/user-known entries and reporting the incomplete check.
- [x] Run focused regression tests for the UI, CEFR persistence/prompt behavior, low-value AI candidate suppression, and incomplete Anki scan handling.
- [ ] Manually inspect the settings, curation, and output handoff layouts at supported sizes and themes.
- [x] Verify credential redaction, atomic-write behavior, spreadsheet-safe CSV, Unicode, Markdown escaping, and JSON provenance.
- [ ] Run upstream regression suite with AI disabled and representative GUI/API integration checks.
- [x] Perform the opt-in local custom-provider workflow on the supplied German subtitle using at most ten source cues; record 21 discovered candidates (13 AI), select at most ten, and verify independent export plus Anki writes to `German_Vocab::TEST`.
- [ ] Record the exact provider HTTP request count for the live run; the CLI did not expose or capture this metric.
- [ ] Human-review a small B2–C1 extraction sample for usefulness; automated schema validation and a model-generated result do not count as human review.

## Deferred after MVP

- [ ] P1 usage dashboard/daily AI limits, prompt editing, and feature-specific model overrides.
- [x] Add an opt-in CLI command for automatic subtitle discovery, optional AI enrichment, and rich export by reusing the shared pipeline.
- [x] Resolve AI provider/model settings from the selected saved profile and credentials through the existing OS credential store, without accepting API secrets in command arguments or run files.
- [x] Use the selected profile as the authority for AI enablement, provider, and model; test profile-disabled behavior and prevent command extraction settings from overriding connection settings.
- [x] Default the new CLI command to export-only; export eligible candidates with review status and require explicit candidate-ID acceptance or explicit accept-all for Anki writes.
- [x] Reject unknown/stale candidate IDs and missing acceptance before any destination write; test that unaccepted candidates never reach Anki.
- [x] Emit machine-readable progress and one terminal result with per-item status, AI status, duplicate-check status, independent destination outcomes, artifact paths, established status values, and exit codes while preserving existing CLI contracts.
- [x] Define and test mode-specific arguments, including file options only when export is selected and video requirements only for selected video-derived media.
- [x] Test unavailable OS credential storage and incomplete Anki duplicate checks: AI sends no request without a credential, export-only remains available with incomplete duplicate status, and Anki output never bypasses duplicate protection.
- [x] Add CLI tests for native-only fallback, AI enrichment, expression filtering, export-only zero Anki mutations, explicit accepted Anki output, partial destination failure, cancellation, secret redaction, invalid acceptance decisions, terminal statuses/exit codes, and existing `mine`/`--api` compatibility.
- [x] Update CLI/API documentation with the new command input schema, output modes, and acceptance behavior.
- [ ] P2 independent linguistic validator only if human review shows a quality need.
- [ ] Separate word-level timestamp enhancement.
