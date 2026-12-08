# Implementation Tasks

## Phase 0 — Baseline and integration boundaries

- [ ] Record the upstream baseline commit and establish/confirm fork and upstream remotes before implementation.
- [ ] Run and record the existing regression suite baseline.
- [ ] Trace config persistence/migrations, credential options, subtitle source identity, worker cancellation, known-word filtering, curation records, media preparation, and Anki mutation boundaries.
- [ ] Review AGPL/GPL implications; keep LinguaClip as reference unless code reuse is separately approved.

## Phase 1 — AI connection foundation

- [ ] Add opt-in settings through existing config/UI persistence and status handling.
- [ ] Add secret-reference resolution without plaintext profile export or diagnostic leakage.
- [ ] Implement shared model discovery, real completion test, completion transport, bounded retries/timeouts/cancellation, redaction, and model routing.
- [ ] Verify current provider contracts and custom gateway behavior with deterministic provider tests.

## Phase 2 — Candidate and export boundary

- [ ] Extend the existing prepared/curated record boundary for word, phrase, and grammar candidates with occurrence provenance.
- [ ] Add conservative whole-expression duplicate matching without changing native word matching.
- [ ] Extend the existing curator for candidate kinds and shared decisions.
- [ ] Add deterministic atomic Markdown, CSV, and JSON serializers; preserve legacy diagnostic and known-word CSV contracts.
- [ ] Add export-only and combined modes with independent destination results and prove file-only has no Anki mutations.

## Phase 3 — Sentence enrichment and recovery

- [ ] Add stable source-sentence input, deterministic token spans, structured prompt, response validation, and partial-result isolation.
- [ ] Add bounded batching/concurrency, cancellation, incremental cache, and resumable sentence states.
- [ ] Ensure enrichment runs even when native mining returns zero unknown words.
- [ ] Add deterministic mock-provider coverage for short sentences, discontinuous spans, empty success, malformed/partial responses, invalidation, and resume.

## Phase 4 — End-to-end integration

- [ ] Integrate subtitle discovery, unified filtering, curation, selected media preparation, and output modes without changing AI-disabled defaults.
- [ ] Verify credential redaction, atomic-write behavior, spreadsheet-safe CSV, Unicode, Markdown escaping, and JSON provenance.
- [ ] Run upstream regression suite with AI disabled and representative GUI/API integration checks.
- [ ] Perform opt-in local provider smoke test and representative lawful German subtitle workflow; record counts, errors, request counts, and review sample without unsupported quality claims.

## Deferred after MVP

- [ ] P1 usage dashboard/daily AI limits, prompt editing, feature-specific overrides, and CLI extension.
- [ ] P2 independent linguistic validator only if human review shows a quality need.
- [ ] Separate word-level timestamp enhancement.
