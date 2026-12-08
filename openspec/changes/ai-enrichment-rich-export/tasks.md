# Implementation Tasks

Core AI transport, candidate, enrichment, and serializer modules are integrated
with the episode pipeline, shared curator, whole-expression duplicate review,
and initial rich output modes. Unchecked tasks below remain incomplete.

## Phase 0 — Baseline and integration boundaries

- [ ] Record the upstream baseline commit and establish/confirm fork and upstream remotes before implementation.
- [ ] Run and record the existing regression suite baseline.
- [ ] Trace config persistence/migrations, credential options, subtitle source identity, worker cancellation, known-word filtering, curation records, media preparation, and Anki mutation boundaries.
- [ ] Confirm configured Anki vocabulary-field lookup, candidate-kind field mappings, and a stable reconciliation key for uncertain Anki add outcomes.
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
- [ ] Define explicit word/phrase/grammar mappings to selected Anki note fields; report unmapped items independently without blocking other candidates or file output.
- [x] Extend the existing curator for candidate kinds and shared decisions.
- [x] Add deterministic atomic Markdown, CSV, and JSON serializers; preserve legacy diagnostic and known-word CSV contracts.
- [x] Add export-only and combined modes with independent destination results and prove file-only has no Anki mutations.
- [ ] Verify Anki-plus-export reports each destination independently and reconciles uncertain Anki adds before retry, without duplicate notes.

## Phase 3 — Sentence enrichment and recovery

- [x] Add stable source-sentence input, deterministic token spans, structured prompt, response validation, and partial-result isolation.
- [x] Add bounded batching/concurrency, cancellation, incremental cache, and resumable sentence states.
- [x] Rebind cached token ranges only for equivalent token sequences; recover stale running entries and idempotently merge partial retries.
- [x] Ensure enrichment runs even when native mining returns zero unknown words.
- [x] Add deterministic mock-provider coverage for short sentences, discontinuous spans, empty success, malformed/partial responses, invalidation, and resume.
- [x] Cover source spans, repeated normalized sentences with changed token boundaries, stale running recovery, and duplicate-free partial-result merge.

## Phase 4 — End-to-end integration

- [ ] Integrate subtitle discovery, unified filtering, curation, selected media preparation, and output modes without changing AI-disabled defaults.
- [ ] Cover complete-expression matches versus component-word matches, editable/rejected candidates across destinations, and missing optional grammar content remaining reviewable.
- [ ] Cover phrase/grammar Anki mappings, unsupported per-item mappings, ambiguous add acknowledgment, and retry after each destination's partial success.
- [x] Verify credential redaction, atomic-write behavior, spreadsheet-safe CSV, Unicode, Markdown escaping, and JSON provenance.
- [ ] Run upstream regression suite with AI disabled and representative GUI/API integration checks.
- [ ] Perform opt-in local provider smoke test and representative lawful German subtitle workflow; record counts, errors, request counts, and review sample without unsupported quality claims.

## Deferred after MVP

- [ ] P1 usage dashboard/daily AI limits, prompt editing, feature-specific overrides, and CLI extension.
- [ ] P2 independent linguistic validator only if human review shows a quality need.
- [ ] Separate word-level timestamp enhancement.
