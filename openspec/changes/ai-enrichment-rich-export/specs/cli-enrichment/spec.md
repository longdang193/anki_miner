# CLI Enrichment

## Purpose

Define the post-core CLI path for automatic candidate discovery, optional subtitle enrichment, and rich export.

## ADDED Requirements

### Requirement: CLI discovery reuses the shared learning pipeline

The `discover` CLI command MUST accept subtitle input and an optional associated video, a saved Anki Miner profile reference, enrichment settings, rich-export format/fields, and an output path. It MUST reuse the shared native discovery, optional sentence enrichment, known-word/expression filtering, candidate preparation, and serializers. It MUST preserve existing `mine` and `--api` contracts.

#### Scenario: Subtitle discovery with AI enabled

- **WHEN** a caller supplies a subtitle and an AI-enabled profile
- **THEN** native discovery and AI sentence enrichment run independently over eligible subtitle dialogue
- **AND** candidates retain source sentence, episode, cue timing, and evidence provenance

#### Scenario: AI is disabled or unavailable

- **WHEN** the selected profile has AI disabled or enrichment fails
- **THEN** native discovery and export remain available and the machine-readable result reports AI status without discarding successful native candidates

### Requirement: CLI file export is the safe default

The new automatic discovery/enrichment command MUST default to export-only. It MAY read Anki for duplicate checks, but MUST NOT add/update/delete notes, upload Anki media, or mark exported candidates known. Anki-only and Anki-plus-export modes require an explicit output-mode selection and explicit non-interactive acceptance of candidates. Export and Anki outcomes MUST be reported independently.

#### Scenario: Default command execution

- **WHEN** a caller runs automatic discovery without an Anki output-mode selection
- **THEN** the CLI writes the selected rich file and performs no Anki mutations or media uploads

#### Scenario: Explicit Anki output

- **WHEN** a caller explicitly selects Anki output and supplies explicit candidate acceptance
- **THEN** only accepted candidates are sent through existing Anki validation, duplicate protection, guarded writes, and settlement
- **AND** an Anki failure does not discard a successful file export

### Requirement: CLI status and credentials are safe for automation

The command MUST emit machine-readable progress, per-item status, failures, and artifact paths. It MUST support cancellation and report partial results. Credential values MUST NOT appear in command arguments, input files, logs, or artifacts. The command uses AI provider/model settings from the selected profile and resolves the provider credential through the existing OS credential store. It MUST NOT accept a raw credential in command arguments or run files.

#### Scenario: Partial run or cancellation

- **WHEN** an item fails or the caller cancels an active run
- **THEN** completed candidate work and written artifacts remain available, and the result identifies completed, failed, and cancelled work

#### Scenario: Secret resolution

- **WHEN** the selected profile enables an AI provider
- **THEN** the transport resolves the secret without copying its value into CLI arguments, run files, logs, or outputs
