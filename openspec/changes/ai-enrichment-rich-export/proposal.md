# AI Enrichment and Rich Export

## Why

Anki Miner currently centers its learning pipeline on mined words and Anki output. Learners also need reusable expressions and grammar grounded in subtitle dialogue, a review workflow for those candidates, and file exports that do not require Anki writes. The repository already has immutable configuration, subtitle processing, known-word storage, curator/results UI, and atomic CSV writing that this change should extend.

The earlier specification reported a 404 for `longdang193/anki_miner`. That finding is stale: at proposal creation, both `origin` (`longdang193/anki_miner`) and `https://github.com/0xzerolight/anki_miner.git` are accessible and resolve to `a7ba86b60f6b9cb0161e19a9705be999d094cb60`. The checkout's `origin` is the fork; no `upstream` remote or feature branch has been created. This proposal does not change Git remotes or branch state.

## What Changes

- Add opt-in AI connection settings and a shared text completion client with provider/model selection, real connection checks, bounded execution, and secret-safe handling.
- Enrich eligible subtitle sentences independently of native unknown-word mining with source-grounded phrase and grammar candidates, validated response data, persistent resumable results, and cache invalidation.
- Optionally generate a sentence translation in the configured explanation language during the same AI enrichment request, using a matched secondary subtitle translation when available, applying it to associated native and AI candidates, and including it in rich exports.
- Unify native words and AI expressions at filtering, curation, and output boundaries while preserving occurrence provenance and existing word behavior.
- Add Markdown, CSV, and JSON rich export, including export-only and combined output modes with atomic file writes and independent destination results.
- Offer optional AI enrichment at the confirmed native-curation handoff; after AI enrichment and final shared candidate review, users choose Anki, file export, or both for the accepted native and AI candidates.
- Show AI progress, outcomes, errors, cancellation, and resume status in the existing Activity/Console surface without adding a top-level navigation section.
- Preserve bounded, application-controlled sentence/item diagnostics in resumable partial runs; allow at most one durably tracked correction operation per malformed known sentence in a logical run; and report export terminal outcomes independently from AI status.
- After the GUI workflow is stable, extend the CLI with automatic discovery, optional AI enrichment, and rich export as a P1 follow-up. Usage dashboards, prompt editing, and independent linguistic validation remain outside this MVP.

## Capabilities

### New capabilities

- `ai-connections`: Optional provider configuration, model routing, credentials, completion, and connection lifecycle.
- `sentence-enrichment`: Source-grounded extraction, validation, batching, caching, resumption, and failure isolation.
- `learning-candidates`: Shared word/phrase/grammar candidate identity, known-expression filtering, provenance, and curation.
- `rich-export`: Loss-aware Markdown/CSV/JSON output and Anki/export destination modes.
- `cli-enrichment`: Opt-in command-line discovery, enrichment, and rich export that reuses the GUI pipeline.

### Modified capabilities

- Existing subtitle mining, Anki integration, settings, and Word Curator behavior gain optional AI and rich-output paths while retaining their AI-disabled defaults.

## Impact

- Existing integration areas observed in this checkout: `anki_miner/config/config.py`, `anki_miner/services/word_export.py`, `anki_miner/gui/widgets/dialogs/results_dialog.py`, subtitle parsing/cleaning services, GUI worker infrastructure, known-word services, and existing curation/run flows.
- No production code, tests, dependencies, Git remotes, or branches are changed by this proposal artifact.
- LinguaClip is a behavioral reference only. Its AGPL-3.0 source must not be copied into this GPL-3.0 project without a separate licensing decision.
