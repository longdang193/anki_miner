# Design: AI Enrichment and Rich Export

## Context and current evidence

- In the supplied 2026-12-09 run, the selected JSON file was present, parsed as JSON schema version 1, and contained 534 records. The Activity Log reported 274/281 sentence results retained as succeeded, 7 pending/retryable with `invalid_item`, and then `Writing export file`; the AI validation warning and successful JSON output are separate outcomes.
- The validator creates a specific `ValidationFlag` code/message and item index, but enrichment reporting reduces those flags to warning codes. The SQLite enrichment cache stores validated items and a generic state/error code, not the rejected raw item or validation message. The run can therefore identify `invalid_item` but cannot currently recover the exact failure reason after completion.
- The output path records an export-start progress stage. Export success/failure is carried by the processing result, but the Activity Log path needs an explicit terminal outcome to make the destination result clear alongside AI status.

- The checkout is clean on `main` at `a7ba86b60f6b9cb0161e19a9705be999d094cb60`; `origin` is `https://github.com/longdang193/anki_miner`.
- Read-only remote checks found that the fork and `0xzerolight/anki_miner` currently resolve to that same commit. This is the implementation baseline candidate, not a recorded upstream merge relationship.
- `AnkiMinerConfig` is a frozen dataclass in `anki_miner/config/config.py`.
- `anki_miner/services/word_export.py` already writes fixed-column UTF-8-BOM CSV and stages writes atomically. Keep those legacy exports compatible and reuse the atomic-write pattern.
- `anki_miner/gui/widgets/dialogs/results_dialog.py` owns the existing run word export entry point. Subtitle parsing/cleaning, worker infrastructure, known-word storage, and curation paths exist and are integration points to inspect during implementation.
- No OpenSpec artifacts or OpenSpec configuration were present at repository root when this proposal was prepared. No baseline test suite was run.
- A later source review at `a070cc8489acda3aaf2d05d534e798de9f7d40ce` found that AI candidates are retained in the episode context but the final note-creation path still processes only native unknown words. That review proposes reusing the existing `anki_fields` contract for all candidate kinds; implementation and runtime verification remain pending.
- Two read-only reviews of the translation specification at `b7516a5dc710d1137bd6936bd8c6292f1590dd16` identified ambiguities in occurrence-sensitive cache reuse, required fallback requests, translation-only failure recovery, subtitle matching, source/translation pairing, and rich-export provenance. The reviewers did not inspect implementation; these are specification gaps, not confirmed runtime defects. The decisions below and corresponding scenarios/tasks resolve those gaps.

## Goals

- Deliver an optional, opt-in AI branch over subtitle dialogue, independent of native unknown-word results.
- Preserve source evidence and occurrence metadata from subtitle parsing through curation and output.
- Make file-only export safe when Anki is unavailable and guarantee it performs no Anki mutations.
- Preserve native behavior, existing persisted settings, and legacy exports when AI is disabled.
- Keep provider transport, enrichment logic, candidate policy, and serializers as separate concerns without prescribing a module per small function.

## Non-goals

- Replacing tokenization, lemmatization, dictionaries, frequency filtering, media processing, or Anki integration.
- Usage dashboards/daily caps, prompt editor, second-pass AI validation, embeddings, or precise word timestamps.
- Copying LinguaClip implementation code or adding a framework, vector database, or NLP service.

## Decisions

### D1. Extend existing owners

Use the immutable application configuration and its existing persistence/migration path for non-secret settings; integrate with the current subtitle, worker, known-word, curator, and results flows. Confirm exact ownership and serialization boundaries before implementation. Do not introduce a parallel settings store.

### D2. Keep credentials outside profiles and artifacts

Persist only a credential reference in application configuration. Resolve the secret at the transport boundary through OS credential storage where supported; if no secure store is available, expose an explicit secure/manual option and never silently persist plaintext. Profile export/import, diagnostics, logs, cache keys, and run artifacts must not contain secret values.

### D3. Use a common compatible chat transport

Support OpenAI-compatible `/models` and `/chat/completions` where available, with small provider-specific handling only for verified contract differences. Model discovery is optional; manual IDs remain usable. Connection readiness requires a real completion. Do not silently fail over provider or model.

### D4. Run optional enrichment from the confirmed curation handoff

Keep native word mining and its current review step intact. After users confirm native candidate selection, offer an explicit AI-enrichment action before final curation/output. That action starts a resumable second pass over eligible source subtitle units using the run's source and configured sentence scope; it must not require unknown words in a sentence. Reuse parsed/cleaned subtitle units and stable IDs/timing. Preserve the exact analyzed text plus a mapping from token/character positions to original cue text and cue boundaries, including after cleanup or merging. Represent native words and AI phrase/grammar items as a shared candidate shape for duplicate checks, curator, and output. Do not pass phrase candidates through single-word dictionary/frequency rules. When AI sentence translation is enabled, translate only the analyzed sentence units; attach each translation to associated AI candidates and selected native words without adding native words to the AI-only candidate list.

### D5. Ground model output in token ranges

The application tokenizes each analyzed sentence deterministically and sends indexed tokens with stable sentence and occurrence IDs. The model returns IDs and one or more zero-based inclusive ranges. Map validated ranges through the preserved source map to original cue text and timing; derive literal surface and source metadata from application-owned text and spans. Meaning, grammar pattern, example, CEFR, and learning reason remain optional; missing values are review flags, not invalid items. Retain valid independent items from partial results and flag questionable linguistic claims for human review.

### D6. Cache per sentence and separate analysis from occurrence

Persist successful results incrementally, including valid empty results and validated AI translations. Cache AI translation only for the exact analyzed text/context and target language; do not cache subtitle-derived translation as reusable sentence analysis. On each occurrence, resolve subtitle availability before cache reuse. Include whether an AI fallback is required, the translation toggle, and target language in cache identity or an equivalent reuse check, so a no-translation hit cannot satisfy an occurrence that needs AI fallback. Reuse linguistic analysis only when token sequences are equivalent; rebind spans and translation to the current source occurrence. Merge partial retries idempotently, preserve valid translations when later responses omit them, and recover stale running entries as retryable. Cache failures warn and fall back to uncached work.

### D7. Reuse the existing Anki field mapping for every candidate kind

Keep the internal learning candidate structured and kind-aware. At the Anki boundary, project every candidate into the existing common `anki_fields` mapping: `word` carries the canonical learning target, `definition` carries available meaning plus optional pattern/example, and `sentence` carries the original source sentence. The `sentence_translation` mapping, labeled `Sentence Translation Field` in Settings, carries the resolved translation for that same occurrence. Prefer a matched subtitle translation; otherwise use the optional AI fallback in the configured explanation language. Reuse existing source, audio, and picture mappings only when values are available and confirmed. Do not require per-kind mappings, extra note fields, or separate note types. Keep native word rendering unchanged.

For AI candidates selected for Anki, use the associated source video and the cue interval of the same representative occurrence used for the rendered sentence and translation. Subtitle/video provenance and cue timing locate the source; by themselves, they are not extracted media-file references that Anki can store. Prepare requested sentence audio and screenshots through the existing media extractor and Anki media-storage path; adapt AI candidates to its timed-input contract rather than creating a parallel encoder or invoking extraction once per candidate. Batch candidates with equivalent source windows so the existing window deduplication can apply. Attach only successfully prepared media, and preserve the accepted text candidate when video, timing, or optional media extraction is unavailable. Do not extract media for rejected or duplicate-skipped candidates. Export-only remains free of Anki media extraction and upload; temporary Anki media paths do not become a rich-export contract. Resumed Anki delivery may use this path only when the original video is still available; otherwise it remains text-only.

### D8. Treat outputs as independent destinations

At the confirmed native-curation handoff, offer optional AI enrichment. After enrichment and final shared candidate review, expose output mode/format/destination choices and begin destination side effects. The selected output mode applies to the final accepted native and AI candidate set. AI progress belongs in the existing Activity/Console surface as a distinguishable run task; do not add a top-level navigation section.

Prepare curated candidates before destination side effects. Anki-only remains the default. File export itself must not add/update/delete notes, upload media, or mark items mined/known. AI candidates must reach Anki through an adapter that reuses the existing logical field mapping, guarded transport, duplicate protection, and write settlement. Keep `TokenizedWord` and `CardPayload` on the native path; do not force phrase or grammar candidates through single-word eligibility. Compare complete normalized expressions at the final note target, including cross-kind collisions; resolve a target collision without deleting distinct internal candidates or rich-export records. Anki presence is a duplicate signal, not mastery. Combined mode reports Anki and file outcomes separately and preserves prepared data for retry. Reconcile uncertain adds against the pre-add matching note IDs before retry; never blindly repeat an unresolved add. Confirmed AI note IDs participate in existing history, counts, sync, and Undo receipts, but AI expressions do not enter the native word-only known-word database. Use atomic writes and deterministic serializers; retain original values losslessly in JSON and protect CSV spreadsheet users from formula execution.

### D9. Deliver the CLI as a post-core P1 extension

The CLI extension follows the stable GUI/core workflow and does not gate its delivery. It reuses existing discovery, subtitle enrichment, known-expression filtering, rich serializers, and result reporting rather than creating a parallel mining pipeline. Preserve existing `mine` and `--api` contracts.

### D10. Make command-line file export safe by default

The `discover` command accepts subtitle input, an optional associated video, a saved Anki Miner profile, extraction settings, output mode, and mode-appropriate output options. The profile owns AI enabled state, provider, model, and provider settings. Command-level extraction settings do not override those connection settings. AI runs only when enabled in the selected profile.

The default destination is export-only and includes all eligible candidates with pending/review status. It may read Anki for duplicate checks, but must not mutate Anki, upload media, or mark candidates known. Anki-only and combined output require an explicit mode and either an acceptance manifest bound to candidate IDs from the current discovery result or an explicit accept-all decision. Unknown or stale IDs fail before any destination write; there is no implicit acceptance. Export options are required only for modes that include a file destination, and video is required only when selected media output needs it.

The command emits the established JSON Lines progress events and one terminal result using existing CLI status and exit-code meanings. The result carries AI availability, duplicate-check status, per-item outcomes, independent destination results, and output artifact paths. If OS credential storage cannot resolve the provider key, the AI branch sends no request and reports unavailability; native discovery/export continue. If an Anki read is unavailable, export-only continues with duplicate checking marked incomplete, while Anki output reports the destination failure and never bypasses duplicate protection. Credential values do not appear in argv, run files, logs, or artifacts. Cancellation and per-destination failures follow the shared run semantics.

### D11. Preserve actionable validation diagnostics and bound correction

Diagnostics use only application-owned IDs, codes, and bounded message templates; provider-controlled values and exception text are never interpolated. Persist valid items and partial diagnostics before correction. Malformed known sentence results get at most one logical correction operation per logical run, tracked durably before dispatch and using shared bounded transport retries. Cancellation or provider-wide stop may prevent scheduling it. A complete valid correction (including an empty result) resolves validation while preserving prior valid items; incomplete correction leaves the sentence partial/retryable. Response-level failures are attributed only to known requested sentence IDs, and unknown IDs never create records. The configured item limit applies to the accumulated sentence result across retries.

### D12. Report destination outcomes independently

Activity/Console reports a terminal success, failure, or cancellation for each Markdown, CSV, or JSON attempt independently of AI and Anki. Success is recorded only after atomic publication and reports the actual path and published count. Serialization failure prevents complete-success reporting; publication failure reports zero published records. Expected, serialized, published, and failed counts reconcile. Failure messages use application-controlled templates, and prepared data remains available for retry.

### D13. Generate optional sentence translations as part of enrichment

The existing AI Explanation Language is the target for optional sentence translation; relabel it `Explanation and Translation Language` without changing the saved key. When enabled and the current occurrence has no matched subtitle translation, the same enrichment response MUST return one translation per analyzed sentence. Do not issue a separate request per candidate. Subtitle-derived translations are resolved per occurrence using the existing `anki_miner.services.secondary_subtitles.match_secondary_line` contract: qualifying offset-adjusted cue overlaps are joined chronologically. For a merged analyzed sentence, resolve each mapped original cue window, join nonempty results in source order, and treat any nonempty result as available. Prefer this subtitle result over AI fallback.

Attach the resolved translation to AI candidates and selected native words associated with that source occurrence; native words remain separate from the AI-only list. Source sentence and translation MUST come from the same occurrence when selecting an Anki or representative export record. Temporal overlap may select which sentence to enrich but stable sentence/cue occurrence identity binds the translation. Preserve translation source (`subtitle` or `ai`) per occurrence. Markdown/CSV use the representative occurrence translation; JSON schema version 2 always carries translation and provenance per occurrence, independently of flat display-field selection. Rich export is independent of Anki mapping. Use the existing `sentence_translation` config key, relabel its Settings mapping `Sentence Translation Field`, and add no competing mapping. Missing or invalid AI translation is a non-blocking warning and does not invalidate extraction or block native output.

## Failure and privacy boundaries

- AI disabled/unconfigured or failed: native mining and its outputs remain available; successful AI records are retained.
- Retry only transient transport failures under a bounded shared attempt policy; authentication/configuration errors are actionable and non-transient. Cancellation stops scheduling and preserves completed results.
- Repeated provider-wide failures stop new AI scheduling for the run, not native processing.
- Subtitle text and model responses are untrusted data. Prompts must not grant tools or secrets; only required sentence/context is sent. Explain remote-provider disclosure and possible forwarding by local gateways.
- Export-only can continue without Anki, but duplicate-check status must be reported as incomplete when Anki cannot be read.

## Open implementation questions

- Use the source-unit identity and occurrence representation exposed by the current mining/curation pipeline for all CLI candidates.
- Confirm the current config persistence/migration and OS credential-storage capabilities before choosing the concrete credential backend.
- Confirm the candidate-to-note integration seam, how the existing common `anki_fields` mapping and native card contracts are preserved, and how the existing guarded write lifecycle records confirmed AI note IDs in history, counts, sync, and Undo.
- Verify expression duplicate lookup against the configured Anki field and final note target, including cross-kind collisions, without treating component-word knowledge as expression knowledge.
- Preserve existing CLI JSON Lines and `--api` file contracts while adding the opt-in automatic discovery/enrichment command; serialize failures and output paths with the established machine-readable status conventions.
- Verify provider request parameters and response shapes against current provider documentation during implementation; do not assume all OpenAI-compatible endpoints accept identical parameters.
- Determine safe CSV formula escaping and document the exact transformation while preserving original values in JSON.

## Risks

- The proposal is cross-cutting and the baseline test suite has not been run; actual integration seams may require adjusting implementation tasks without weakening behavioral requirements.
- AI linguistic quality is uncertain. Traceability checks prove evidence location, not correctness; human review remains required.
- OS credential storage availability differs by platform. Plaintext fallback is prohibited unless the user explicitly selects a clearly disclosed alternative.
- A local gateway may forward subtitle content remotely; “local endpoint” alone does not guarantee local processing.
- AGPL reference code reuse may impose additional obligations; implementation must remain independent unless reviewed separately.
