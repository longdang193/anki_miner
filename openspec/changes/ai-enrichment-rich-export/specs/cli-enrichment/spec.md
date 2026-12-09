# CLI Enrichment

## Purpose

Define the post-core CLI path for automatic candidate discovery, optional subtitle enrichment, and rich export.

## ADDED Requirements

### Requirement: CLI discovery reuses the shared learning pipeline

The `discover` CLI command MUST accept subtitle input, a saved profile, and extraction settings. It MUST reuse shared native discovery, optional sentence enrichment, known-word/expression filtering, candidate preparation, and serializers. It MUST preserve existing `mine` and `--api` contracts.

#### Scenario: Existing CLI commands remain compatible

- **WHEN** a caller uses existing `mine` or `--api` commands
- **THEN** their existing input and output contracts remain unchanged

### Requirement: CLI AI routing follows the selected profile

The selected profile MUST be authoritative for AI enabled state, provider, model, and provider settings. AI MUST run only when enabled in that profile. Command-level extraction settings MAY override extraction settings for the run, but MUST NOT override provider, model, or credential settings.

#### Scenario: AI routing uses profile configuration

- **WHEN** discovery is run with an AI-enabled profile and command-level extraction settings
- **THEN** the selected profile supplies provider and model while the command may apply extraction settings

#### Scenario: Subtitle discovery with AI enabled

- **WHEN** a caller supplies a subtitle and an AI-enabled profile
- **THEN** native discovery and AI sentence enrichment run independently over eligible subtitle dialogue
- **AND** candidates retain source sentence, episode, cue timing, and evidence provenance
- **AND** the command uses the selected profile's AI provider/model without changing saved profile settings

#### Scenario: AI is disabled or unavailable

- **WHEN** the selected profile has AI disabled or enrichment fails
- **THEN** native discovery and export remain available and the machine-readable result reports AI status without discarding successful native candidates
- **AND** no AI request is sent when AI is disabled in the profile

### Requirement: CLI file export is the safe default

The new automatic discovery/enrichment command MUST default to export-only. It MAY read Anki for duplicate checks, but MUST NOT add/update/delete notes, upload Anki media, or mark exported candidates known. Export and Anki outcomes MUST be reported independently.

#### Scenario: File-only mode does not mutate Anki

- **WHEN** a caller selects export-only
- **THEN** no notes or Anki media are written and candidates are not marked known

### Requirement: CLI export arguments follow the selected mode

Output path, format, and fields MUST be required only when the selected mode includes file export. Anki-only mode MUST NOT require file-export options. An associated video MUST be required only when selected output fields or Anki mappings need video-derived media.

#### Scenario: Anki-only needs no file options

- **WHEN** a caller selects Anki-only mode
- **THEN** file-export arguments are not required

### Requirement: CLI export-only preserves review status

Export-only MUST include all eligible candidates in its rich output with pending/review status.

#### Scenario: Export includes pending candidates

- **WHEN** discovery returns eligible candidates without curation decisions
- **THEN** export includes them with pending/review status

### Requirement: CLI Anki writes require explicit acceptance

Anki-only and Anki-plus-export modes MUST require an explicit output-mode selection and non-interactive acceptance. Anki output MUST include only candidates named in an acceptance manifest bound to candidate IDs from the current discovery result, or all candidates when the caller explicitly selects accept-all. Unknown candidate IDs or a manifest for another discovery result MUST be rejected before any destination write.

#### Scenario: Explicit Anki output

- **WHEN** a caller explicitly selects Anki output and supplies valid candidate acceptance
- **THEN** only accepted candidates are sent through existing Anki validation, duplicate protection, guarded writes, and settlement
- **AND** an Anki failure does not discard a successful file export

#### Scenario: Anki mode has no valid acceptance decision

- **WHEN** Anki output is requested without a valid explicit acceptance decision
- **THEN** the command rejects the request before any destination write
- **AND** unknown or stale candidate IDs are reported as a usage error

#### Scenario: Default command execution

- **WHEN** a caller runs automatic discovery without an Anki output-mode selection
- **THEN** the CLI writes all eligible candidates to the selected rich file with their review state and performs no Anki mutations or media uploads

#### Scenario: Duplicate checking is unavailable

- **WHEN** Anki cannot be read during export-only duplicate checking
- **THEN** file export proceeds, duplicate-check status is reported as incomplete, and candidates are not represented as confirmed new
- **AND** when Anki output is requested, the Anki destination reports failure or unavailability without suppressing a successful file destination or blindly writing around the failed duplicate check

### Requirement: CLI status and credentials are safe for automation

The command MUST emit machine-readable progress, per-item status, AI and duplicate-check status, independent destination results, failures, and artifact paths, then one terminal result event. It MUST support cancellation and report partial results. The command uses AI provider/model settings from the selected profile and resolves provider credentials through the existing OS credential store.

#### Scenario: Machine-readable run results

- **WHEN** an automatic discovery run completes or is cancelled
- **THEN** it emits progress and per-item outcomes followed by exactly one terminal result containing destination status and artifact paths
- **AND** cancellation retains completed artifacts and notes and reports them

### Requirement: CLI status and exit codes preserve existing meanings

The new command MUST use existing status and exit-code meanings: success (0), partial/failed/error (1), usage error (2), busy (3), setup error (4), and cancelled (130). A requested destination failure with another successful destination MUST be reported as partial.

#### Scenario: One destination fails

- **WHEN** one requested destination fails and another succeeds
- **THEN** the terminal result reports partial status with both destination outcomes

### Requirement: CLI credentials stay out of artifacts

Credential values MUST NOT appear in command arguments, input files, logs, or artifacts. The command MUST NOT accept a raw credential in command arguments or run files.

#### Scenario: Partial run or cancellation

- **WHEN** an item fails or the caller cancels an active run
- **THEN** completed candidate work and written artifacts remain available, and the result identifies completed, failed, and cancelled work
- **AND** the process emits exactly one terminal result with the established status and exit-code contract

#### Scenario: Secret resolution

- **WHEN** the selected profile enables an AI provider
- **THEN** the transport resolves the secret without copying its value into CLI arguments, run files, logs, or outputs

#### Scenario: Raw credential is supplied as an argument

- **WHEN** a caller attempts to supply a credential in command arguments or a run file
- **THEN** the command rejects that input without logging or persisting the value

#### Scenario: Secure credential storage is unavailable

- **WHEN** the selected profile enables AI but the provider credential cannot be resolved from the OS credential store
- **THEN** the AI branch reports an actionable unavailable status and sends no request
- **AND** native discovery and export continue when requested, without accepting a plaintext credential fallback
