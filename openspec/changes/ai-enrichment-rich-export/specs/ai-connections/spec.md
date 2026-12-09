# AI Connections

## Purpose

Define the optional provider configuration and shared completion behavior used by subtitle enrichment.

## ADDED Requirements

### Requirement: AI remains optional

AI MUST be disabled on fresh installations and MUST NOT require credentials for native mining. When disabled or unconfigured, native mining and existing output defaults MUST remain unchanged.

#### Scenario: Fresh installation

- **WHEN** a user starts Anki Miner with default settings
- **THEN** AI enrichment is disabled and no usable credential is assumed
- **AND** native mining remains available

#### Scenario: AI request fails

- **WHEN** an AI provider request fails during a mining run
- **THEN** the failure is reported for AI work
- **AND** native mining, curation, and successful records remain usable

### Requirement: Provider settings are isolated

The application MUST support OpenAI, Claude, Gemini, and custom OpenAI-compatible connections. Each provider configuration MUST retain its own endpoint, model choices, and credential reference. Switching providers MUST NOT send the previous provider's secret or model. Manual model IDs MUST work when discovery is unavailable.

#### Scenario: Discovery unavailable

- **WHEN** the models endpoint is denied, empty, unsupported, or malformed
- **THEN** the user can enter a model ID manually and test it with a real completion

#### Scenario: Provider is changed

- **WHEN** the user selects another provider
- **THEN** requests use that provider's own saved configuration and secret reference

### Requirement: Readiness verifies a completion

Connection status MUST distinguish disabled, unconfigured, untested, testing, ready, and error states. Nonempty fields alone MUST NOT mark a connection ready. Model discovery and connection checks MUST run outside the GUI thread, and stale results MUST be ignored after relevant settings change. A configured connection MUST be testable regardless of whether AI enrichment is enabled; testing MUST NOT enable enrichment or send subtitle content.

#### Scenario: Test succeeds

- **WHEN** a test completion succeeds using the selected model
- **THEN** that configuration may be marked ready

#### Scenario: Enrichment is disabled

- **WHEN** a user tests a configured provider while AI enrichment is disabled
- **THEN** the selected model receives the normal test completion
- **AND** the enrichment toggle remains disabled

#### Scenario: Disabled test completes after settings change

- **WHEN** a connection test is in flight while enrichment is disabled and the provider, endpoint, or model changes
- **THEN** the stale result does not replace the current connection status
- **AND** the enrichment toggle remains disabled

### Requirement: AI settings controls remain usable

The explanation-language selector MUST retain a usable readable width in supported window sizes and themes. Its popup MUST expose selectable options without clipping labels or reducing the control to an icon-sized field.
The popup MUST be bounded to the available screen height and remain scrollable. Target CEFR MUST allow independent selection of A1, A2, B1, B2, C1, and C2. No selected level means unrestricted level; existing single-level and legacy `B2-C1` settings MUST remain readable.

#### Scenario: Settings panel is resized

- **WHEN** the AI settings panel is displayed at its supported minimum width
- **THEN** the explanation-language value remains readable and the popup options remain selectable

#### Scenario: Minimum width and supported themes

- **WHEN** the AI settings panel is displayed at its supported minimum width in each supported theme
- **THEN** the explanation-language value remains readable, and opening and selecting a popup option works without clipping

#### Scenario: CEFR levels are selected independently

- **WHEN** a user selects any combination of individual CEFR levels or clears all selections
- **THEN** the chosen levels persist and are used by enrichment, with no selection meaning any level
- **AND** existing single-level and `B2-C1` settings remain compatible

#### Scenario: Test result becomes stale

- **WHEN** provider, endpoint, or model changes while a request is running
- **THEN** the old request result MUST NOT update the current connection status

### Requirement: Requests are bounded and explicit

The shared client MUST expose model listing, completion testing, and text completion behavior; use timeouts, cancellation, bounded concurrency, and bounded retries for transient network failures, HTTP 429, and HTTP 5xx. Authentication, invalid configuration, and unsupported operations MUST be actionable and non-transient. The effective non-secret configuration and model routing MUST be frozen for each run. The client MUST NOT silently change provider or model.

#### Scenario: Transient provider failure

- **WHEN** a request encounters a retryable failure
- **THEN** it retries within the configured attempt budget and run limits
- **AND** reports a typed failure after the budget is exhausted

#### Scenario: Usage metadata is missing

- **WHEN** a successful provider response contains no usage data
- **THEN** usage is reported as unavailable rather than fabricated

### Requirement: Secrets and subtitle data are protected

Secret values MUST be resolved only at the transport boundary and MUST NOT appear in profiles, logs, exceptions, cache keys, or run artifacts. The UI MUST mask secrets by default. AI is opt-in and MUST explain that sent subtitle text may be received or forwarded by a remote provider. Requests MUST include only the sentence/context needed for enrichment.

#### Scenario: Secret storage is unavailable

- **WHEN** the platform has no supported secure credential store
- **THEN** the application discloses the alternative and MUST NOT silently save plaintext credentials

#### Scenario: Custom endpoint uses HTTP

- **WHEN** an unencrypted endpoint is configured
- **THEN** HTTP is allowed for local gateways
- **AND** hosted remote HTTP requires a clear warning before use
