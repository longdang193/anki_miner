"""Automatic subtitle discovery, optional AI enrichment, and rich export for the CLI."""

from __future__ import annotations

import argparse
import logging
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from anki_miner.cli.events import EventPresenter, EventProgress, EventSink
from anki_miner.cli.runner import SetupFailure, check_card_target, check_environment
from anki_miner.config import AnkiMinerConfig
from anki_miner.config.config import (
    AI_CATEGORIES,
    AI_SENTENCE_SCOPES,
    OUTPUT_MODES,
    RICH_EXPORT_FORMATS,
    normalize_ai_target_cefr,
)
from anki_miner.exceptions import AnkiBusyError, AnkiConnectionError
from anki_miner.gui.utils.config_manager import GUIConfigManager
from anki_miner.gui.utils.profile_store import ProfileStore
from anki_miner.gui.utils.service_factory import (
    create_episode_processor,
    create_shared_lookup_services,
)
from anki_miner.languages import AVAILABLE_LANGUAGES
from anki_miner.languages.switching import switch_language
from anki_miner.models import CANCELLED_ERROR
from anki_miner.models.export import RichExportPolicy
from anki_miner.orchestration.episode_processor import (
    DiscoveryAcceptanceError,
    DiscoveryOutcome,
)
from anki_miner.services.anki_service import AnkiService
from anki_miner.services.rich_export import DEFAULT_FIELDS, SUPPORTED_FIELDS, RichExportAttemptResult
from anki_miner.services.stats_service import StatsService
from anki_miner.utils.bounded_reader import read_json_bounded
from anki_miner.utils.logging_ext import log_summary

logger = logging.getLogger(__name__)

_MAX_INPUT_JSON_BYTES = 2 * 1024 * 1024
_UNREADABLE = object()

_FORMAT_BY_SUFFIX = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".csv": "csv",
    ".json": "json",
}

_CREDENTIAL_TOKENS = (
    "api_key",
    "apikey",
    "credential",
    "secret",
    "token",
    "password",
    "bearer",
    "auth",
)

_FORBIDDEN_CREDENTIAL_FLAGS = frozenset(
    {
        "--api-key",
        "--api_key",
        "--apikey",
        "--credential",
        "--credentials",
        "--secret",
        "--token",
        "--password",
        "--auth",
        "--authorization",
        "--bearer",
    }
)

_FORBIDDEN_PROFILE_AUTHORITY_FLAGS = frozenset(
    {
        "--provider",
        "--ai-provider",
        "--ai_provider",
        "--model",
        "--ai-model",
        "--ai_model",
        "--default-model",
        "--batch-model",
        "--base-url",
        "--ai-base-url",
        "--ai_base_url",
        "--ai-enabled",
        "--ai_enabled",
    }
)

_PROFILE_AUTHORITY_KEYS = frozenset(
    {
        "ai_enabled",
        "ai_provider",
        "ai_provider_base_urls",
        "ai_provider_models",
        "ai_default_model",
        "ai_batch_model",
        "ai_timeout_seconds",
        "ai_max_retries",
        "ai_concurrency",
        "ai_batch_size",
        "ai_cache_enabled",
        "provider",
        "model",
        "base_url",
        "enabled",
    }
)

_ALLOWED_EXTRACTION_KEYS = frozenset(
    {
        "ai_target_cefr",
        "ai_explanation_language",
        "ai_sentence_translation_enabled",
        "ai_sentence_scope",
        "ai_categories",
        "ai_max_items_per_sentence",
        "merge_incomplete_cues",
        "include_known_words",
        "use_blacklist",
        "use_whitelist",
        "min_frequency_rank",
        "max_frequency_rank",
        "max_sentence_duration_seconds",
        "max_sentence_chars",
        "subtitle_offset",
        "allow_duplicate_cards",
        "anki_deck_name",
    }
)

_CREDENTIAL_KEY_RE = re.compile(
    r"(?:^|_|-)(?:api_?key|credential|credentials|secret|token|password|authorization|bearer|auth)(?:$|_|-)",
    re.IGNORECASE,
)


class DiscoverUsageError(ValueError):
    """Invalid ``discover`` arguments, mode constraints, manifest, or forbidden secrets (exit 2)."""


class DiscoverSetupError(Exception):
    """Missing/unreadable profile or run-level environment setup failure (exit 4)."""


@dataclass(frozen=True)
class AcceptanceDecision:
    """Validated non-interactive acceptance decision for Anki-targeting modes."""

    accept_all: bool
    accepted_ids: tuple[str, ...] = ()
    expected_discovery_id: str | None = None


@dataclass(frozen=True)
class DiscoverSpec:
    """Validated inputs and resolved config for one ``discover`` run."""

    subtitle: Path
    video: Path | None
    secondary_subtitle: Path | None
    secondary_subtitle_offset: float
    profile_id: str | None
    config: AnkiMinerConfig
    output_mode: str
    export_path: Path | None
    export_format: str | None
    export_fields: tuple[str, ...]
    acceptance: AcceptanceDecision
    export_policy: RichExportPolicy = RichExportPolicy()


def _is_credential_name(name: str) -> bool:
    normalized = name.strip().lower().replace("-", "_")
    return normalized in _CREDENTIAL_TOKENS or bool(_CREDENTIAL_KEY_RE.search(normalized))


def reject_forbidden_cli_flags(args_list: Sequence[str]) -> None:
    """Reject raw credentials or profile-authority overrides before argparse echoes values."""
    for token in args_list:
        if token == "--":
            break
        if not token.startswith("--"):
            continue
        flag = token.split("=", 1)[0].lower()
        if flag in _FORBIDDEN_CREDENTIAL_FLAGS or _is_credential_name(flag.lstrip("-")):
            raise DiscoverUsageError(
                "Credentials must not be supplied in command arguments; configure them in OS credential storage."
            )
        if flag in _FORBIDDEN_PROFILE_AUTHORITY_FLAGS:
            raise DiscoverUsageError(
                "AI enablement, provider, model, and provider settings are controlled by the selected profile "
                "and cannot be overridden on the command line."
            )


def _scan_object_for_credentials(obj: object) -> None:
    """Reject any JSON structure carrying credential-like keys without echoing values."""
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if isinstance(key, str) and _is_credential_name(key):
                raise DiscoverUsageError(
                    "Credentials must not appear in input or extraction settings files; "
                    "configure them in OS credential storage."
                )
            _scan_object_for_credentials(value)
    elif isinstance(obj, list):
        for item in obj:
            _scan_object_for_credentials(item)


def _existing_file(path: Path, label: str = "File") -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise DiscoverUsageError(f"{label} not found: {path}")
    return resolved


def _read_json_file(path: Path, kind: str) -> object:
    resolved = _existing_file(path, label=kind.capitalize())
    data = read_json_bounded(resolved, _MAX_INPUT_JSON_BYTES, _UNREADABLE, kind)
    if data is _UNREADABLE:
        raise DiscoverUsageError(f"Could not read {kind}: {path}")
    _scan_object_for_credentials(data)
    return data


def _load_extraction_overrides(path: Path) -> dict[str, Any]:
    raw = _read_json_file(path, "extraction settings file")
    if not isinstance(raw, dict):
        raise DiscoverUsageError("Extraction settings file must contain a JSON object.")

    overrides: dict[str, Any] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise DiscoverUsageError("Extraction settings keys must be strings.")
        if key in _PROFILE_AUTHORITY_KEYS:
            raise DiscoverUsageError(
                f"Extraction setting {key!r} cannot override profile AI enablement, provider, or model settings."
            )
        if key not in _ALLOWED_EXTRACTION_KEYS:
            raise DiscoverUsageError(f"Unsupported extraction setting key: {key!r}")
        overrides[key] = _validate_extraction_value(key, value)
    return overrides


def _validate_extraction_value(key: str, value: Any) -> Any:
    if key == "ai_target_cefr":
        try:
            return normalize_ai_target_cefr(value)
        except ValueError as exc:
            raise DiscoverUsageError(f"Invalid ai_target_cefr value: {value!r}") from exc
    if key == "ai_explanation_language":
        if not isinstance(value, str) or not value.strip():
            raise DiscoverUsageError("ai_explanation_language must be a non-empty string.")
        return value.strip()
    if key == "ai_sentence_translation_enabled":
        if not isinstance(value, bool):
            raise DiscoverUsageError("ai_sentence_translation_enabled must be a boolean.")
        return value
    if key == "ai_sentence_scope":
        if not isinstance(value, str) or value not in AI_SENTENCE_SCOPES:
            raise DiscoverUsageError(f"Invalid ai_sentence_scope value: {value!r}")
        return value
    if key == "ai_categories":
        if not isinstance(value, list | tuple) or any(not isinstance(c, str) for c in value):
            raise DiscoverUsageError("ai_categories must be a list of category names.")
        unknown = [c for c in value if c not in AI_CATEGORIES]
        if unknown:
            raise DiscoverUsageError(f"Unsupported AI categories: {', '.join(unknown)}")
        return tuple(dict.fromkeys(value))
    if key == "ai_max_items_per_sentence":
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 10:
            raise DiscoverUsageError("ai_max_items_per_sentence must be an integer between 1 and 10.")
        return value
    if key in {
        "merge_incomplete_cues",
        "include_known_words",
        "use_blacklist",
        "use_whitelist",
        "allow_duplicate_cards",
    }:
        if not isinstance(value, bool):
            raise DiscoverUsageError(f"{key} must be a boolean.")
        return value
    if key in {"min_frequency_rank", "max_frequency_rank", "max_sentence_chars"}:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise DiscoverUsageError(f"{key} must be a non-negative integer.")
        return value
    if key == "max_sentence_duration_seconds":
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            raise DiscoverUsageError("max_sentence_duration_seconds must be a non-negative number.")
        return float(value)
    if key == "subtitle_offset":
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise DiscoverUsageError("subtitle_offset must be a number.")
        return float(value)
    if key == "anki_deck_name":
        if not isinstance(value, str) or not value.strip():
            raise DiscoverUsageError("anki_deck_name must be a non-empty string.")
        return value.strip()
    raise DiscoverUsageError(f"Unsupported extraction setting key: {key!r}")


def _parse_fields_arg(raw_fields: Sequence[str] | None) -> tuple[str, ...]:
    if not raw_fields:
        return DEFAULT_FIELDS
    parsed: list[str] = []
    for item in raw_fields:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned:
                parsed.append(cleaned)
    if not parsed:
        raise DiscoverUsageError("--fields must specify at least one supported field.")
    unknown = [f for f in parsed if f not in SUPPORTED_FIELDS]
    if unknown:
        raise DiscoverUsageError(f"Unsupported rich export fields: {', '.join(unknown)}")
    return tuple(dict.fromkeys(parsed))


def _parse_accept_ids_arg(raw_ids: Sequence[str] | None) -> tuple[str, ...]:
    if not raw_ids:
        return ()
    parsed: list[str] = []
    for item in raw_ids:
        for part in item.split(","):
            cleaned = part.strip()
            if not cleaned:
                raise DiscoverUsageError("--accept-id values must be non-empty candidate IDs.")
            parsed.append(cleaned)
    return tuple(dict.fromkeys(parsed))


def _load_acceptance_manifest(path: Path, subtitle: Path) -> AcceptanceDecision:
    raw = _read_json_file(path, "acceptance manifest")
    expected_discovery_id: str | None = None
    if isinstance(raw, list):
        raw_ids = raw
    elif isinstance(raw, dict):
        if "records" in raw and not any(
            k in raw for k in ("accepted_ids", "candidate_ids", "accepted_candidate_ids")
        ):
            raise DiscoverUsageError(
                "Acceptance manifest must explicitly declare accepted_ids; "
                "an unedited export file cannot implicitly accept candidates."
            )
        raw_ids = None
        for key in ("accepted_ids", "candidate_ids", "accepted_candidate_ids"):
            if key in raw:
                raw_ids = raw[key]
                break
        if raw_ids is None:
            raise DiscoverUsageError("Acceptance manifest must contain an 'accepted_ids' list.")
        if "discovery_id" in raw and raw["discovery_id"] is not None:
            disc_id = raw["discovery_id"]
            if not isinstance(disc_id, str) or not disc_id.strip():
                raise DiscoverUsageError("Acceptance manifest 'discovery_id' must be a non-empty string.")
            expected_discovery_id = disc_id.strip()
        if "subtitle" in raw and raw["subtitle"] is not None:
            manifest_sub = raw["subtitle"]
            if not isinstance(manifest_sub, str) or not manifest_sub.strip():
                raise DiscoverUsageError("Acceptance manifest 'subtitle' must be a non-empty string.")
            if Path(manifest_sub).expanduser().resolve() != subtitle:
                raise DiscoverUsageError("Acceptance manifest is bound to a different subtitle input.")
    else:
        raise DiscoverUsageError("Acceptance manifest must be a JSON object or an array of candidate IDs.")

    if not isinstance(raw_ids, list) or any(not isinstance(cid, str) or not cid.strip() for cid in raw_ids):
        raise DiscoverUsageError("Acceptance manifest IDs must be a list of non-empty strings.")
    return AcceptanceDecision(
        accept_all=False,
        accepted_ids=tuple(dict.fromkeys(cid.strip() for cid in raw_ids)),
        expected_discovery_id=expected_discovery_id,
    )


def resolve_profile_config(
    profile_id: str | None,
    *,
    settings_exist: Callable[[], bool],
    load_live: Callable[[], AnkiMinerConfig] = GUIConfigManager.load_config,
) -> AnkiMinerConfig:
    """Resolve the authoritative profile config without silently falling back on missing named profiles."""
    if profile_id is not None:
        try:
            ProfileStore._validate_id(profile_id)
        except ValueError as exc:
            raise DiscoverUsageError(f"Invalid profile id: {profile_id!r}") from exc
    from anki_miner.cli.api import settings as api_settings

    active_id = api_settings.active_profile_id()
    if profile_id is None or profile_id == active_id:
        if not settings_exist():
            raise DiscoverSetupError(
                "Anki Miner has no saved settings yet. Open Anki Miner once and finish setup, then try again."
            )
        return load_live()
    try:
        return ProfileStore.read_profile(profile_id)
    except (FileNotFoundError, OSError, ValueError, TypeError) as exc:
        raise DiscoverSetupError(f"Profile {profile_id!r} cannot be read: {exc}") from exc


def validate_discover_inputs(args: argparse.Namespace) -> dict[str, Any]:
    """Validate file paths, output mode, export options, and acceptance inputs before acquiring locks."""
    subtitle = _existing_file(args.subtitle, label="Subtitle file")
    video = _existing_file(args.video, label="Video file") if args.video is not None else None
    secondary_subtitle = (
        _existing_file(args.secondary_subtitle, label="Secondary subtitle file")
        if args.secondary_subtitle is not None
        else None
    )

    output_mode = args.output_mode
    if output_mode not in OUTPUT_MODES:
        raise DiscoverUsageError(f"Unsupported output mode: {output_mode}")

    if output_mode == "anki_only":
        if args.output is not None:
            raise DiscoverUsageError("--output cannot be used when --output-mode is anki_only.")
        export_path = None
        export_format = args.format
        if export_format is not None and export_format not in RICH_EXPORT_FORMATS:
            raise DiscoverUsageError(f"Unsupported rich export format: {export_format}")
        export_fields = _parse_fields_arg(args.fields) if args.fields else ()
    else:
        if args.output is None:
            raise DiscoverUsageError("--output is required when output mode includes file export.")
        export_path = args.output.expanduser().resolve()
        export_format = args.format
        if export_format is not None and export_format not in RICH_EXPORT_FORMATS:
            raise DiscoverUsageError(f"Unsupported rich export format: {export_format}")
        export_fields = _parse_fields_arg(args.fields)

    accept_ids = _parse_accept_ids_arg(args.accept_id)
    has_manifest = args.accept_manifest is not None
    has_accept_all = bool(args.accept_all)
    has_accept_ids = bool(accept_ids)
    acceptance_count = sum((has_accept_all, has_manifest, has_accept_ids))

    if output_mode == "export_only":
        if acceptance_count > 0:
            raise DiscoverUsageError(
                "Acceptance decisions (--accept-all, --accept-manifest, --accept-id) apply only to Anki output modes."
            )
        acceptance = AcceptanceDecision(accept_all=False)
    else:
        if acceptance_count == 0:
            raise DiscoverUsageError(
                "Anki output requires an explicit non-interactive acceptance decision "
                "(--accept-all, --accept-manifest, or --accept-id)."
            )
        if acceptance_count > 1:
            raise DiscoverUsageError(
                "Specify only one acceptance decision: --accept-all, --accept-manifest, or --accept-id."
            )
        if has_accept_all:
            acceptance = AcceptanceDecision(accept_all=True)
        elif has_manifest:
            acceptance = _load_acceptance_manifest(args.accept_manifest, subtitle)
        else:
            acceptance = AcceptanceDecision(accept_all=False, accepted_ids=accept_ids)

    overrides: dict[str, Any] = {}
    if args.extraction_settings is not None:
        overrides.update(_load_extraction_overrides(args.extraction_settings))
    if args.target_cefr is not None:
        overrides["ai_target_cefr"] = _validate_extraction_value("ai_target_cefr", args.target_cefr)
    if args.explanation_language is not None:
        overrides["ai_explanation_language"] = _validate_extraction_value(
            "ai_explanation_language", args.explanation_language
        )
    if args.sentence_translation is not None:
        overrides["ai_sentence_translation_enabled"] = _validate_extraction_value(
            "ai_sentence_translation_enabled", args.sentence_translation
        )
    if args.sentence_scope is not None:
        overrides["ai_sentence_scope"] = _validate_extraction_value("ai_sentence_scope", args.sentence_scope)
    if args.categories is not None:
        cats: list[str] = []
        for item in args.categories:
            cats.extend(part.strip() for part in item.split(",") if part.strip())
        overrides["ai_categories"] = _validate_extraction_value("ai_categories", cats)
    if args.max_items_per_sentence is not None:
        overrides["ai_max_items_per_sentence"] = _validate_extraction_value(
            "ai_max_items_per_sentence", args.max_items_per_sentence
        )
    if args.subtitle_offset is not None:
        overrides["subtitle_offset"] = _validate_extraction_value("subtitle_offset", args.subtitle_offset)
    if args.merge_incomplete_cues is not None:
        overrides["merge_incomplete_cues"] = bool(args.merge_incomplete_cues)
    if args.include_known_words is not None:
        overrides["include_known_words"] = bool(args.include_known_words)
    if args.min_frequency_rank is not None:
        overrides["min_frequency_rank"] = _validate_extraction_value(
            "min_frequency_rank", args.min_frequency_rank
        )
    if args.max_frequency_rank is not None:
        overrides["max_frequency_rank"] = _validate_extraction_value(
            "max_frequency_rank", args.max_frequency_rank
        )
    if args.deck:
        overrides["anki_deck_name"] = _validate_extraction_value("anki_deck_name", args.deck)

    if args.language is not None and args.language not in AVAILABLE_LANGUAGES:
        raise DiscoverUsageError(f"Unknown mining language: {args.language!r}")

    return {
        "subtitle": subtitle,
        "video": video,
        "secondary_subtitle": secondary_subtitle,
        "secondary_subtitle_offset": float(args.secondary_subtitle_offset),
        "profile_id": args.profile,
        "language": args.language,
        "output_mode": output_mode,
        "export_path": export_path,
        "export_format": export_format,
        "export_fields": export_fields,
        "export_policy": RichExportPolicy(
            json_scope=getattr(args, "json_scope", "full_provenance"),
            media_policy=getattr(args, "media_policy", "require_all"),
        ),
        "acceptance": acceptance,
        "overrides": overrides,
    }


def build_discover_spec(
    validated: Mapping[str, Any],
    profile_config: AnkiMinerConfig,
) -> DiscoverSpec:
    """Combine the authoritative profile config with validated extraction overrides and video checks."""
    config = profile_config
    if validated["language"] is not None:
        config = switch_language(config, validated["language"])

    output_mode: str = validated["output_mode"]
    export_path: Path | None = validated["export_path"]
    export_format: str | None = validated["export_format"]
    export_fields: tuple[str, ...] = validated["export_fields"]
    export_policy: RichExportPolicy = validated.get("export_policy", RichExportPolicy())

    if output_mode in {"export_only", "anki_and_export"}:
        assert export_path is not None
        if export_format is None:
            export_format = _FORMAT_BY_SUFFIX.get(export_path.suffix.lower(), config.rich_export_format)
        if export_policy.json_scope == "selected_fields" and export_format != "json":
            raise DiscoverUsageError("--json-scope selected_fields requires JSON output.")
        config = replace(
            config,
            output_mode=output_mode,
            rich_export_path=export_path,
            rich_export_format=export_format,
            **validated["overrides"],
        )
    else:
        config = replace(
            config,
            output_mode=output_mode,
            rich_export_path=None,
            **validated["overrides"],
        )

    needs_video_export = (
        export_policy.media_policy == "require_all"
        and output_mode in {"export_only", "anki_and_export"}
        and any(field in {"audio", "screenshot"} for field in export_fields)
    )
    needs_video_anki = output_mode in {"anki_only", "anki_and_export"} and (
        bool(config.anki_fields.get("audio", "").strip()) or bool(config.anki_fields.get("picture", "").strip())
    )
    if (needs_video_export or needs_video_anki) and validated["video"] is None:
        raise DiscoverUsageError(
            "--video is required because selected output fields or Anki mappings need video-derived media."
        )

    return DiscoverSpec(
        subtitle=validated["subtitle"],
        video=validated["video"],
        secondary_subtitle=validated["secondary_subtitle"],
        secondary_subtitle_offset=validated["secondary_subtitle_offset"],
        profile_id=validated["profile_id"],
        config=config,
        output_mode=output_mode,
        export_path=export_path,
        export_format=export_format,
        export_fields=export_fields,
        acceptance=validated["acceptance"],
        export_policy=export_policy,
    )


def _ai_status_payload(config: AnkiMinerConfig, outcome: DiscoveryOutcome, *, cancelled: bool) -> dict[str, object]:
    if not config.ai_enabled:
        return {
            "enabled": False,
            "status": "disabled",
            "provider": None,
            "model": None,
            "warning_codes": [],
            "sentence_counts": {},
            "message": "AI enrichment is disabled in the selected profile.",
        }

    provider = config.ai_provider
    model = config.ai_batch_model or config.ai_default_model or config.ai_provider_models.get(provider, "") or None
    warnings = list(outcome.result.ai_warning_codes)
    counts = dict(outcome.result.ai_sentence_counts)

    if "ai_credential_unavailable" in warnings:
        status = "unavailable"
        message = (
            "AI provider credential is unavailable in OS credential storage; "
            "configure it in Anki Miner Settings -> AI."
        )
    elif "ai_not_configured" in warnings:
        status = "unavailable"
        message = "AI provider model or base URL is not configured in the selected profile."
    elif "ai_enrichment_failed" in warnings:
        status = "failed"
        message = "AI enrichment failed; native discovery remains available."
    elif cancelled and not counts:
        status = "cancelled"
        message = "AI enrichment was cancelled."
    elif counts.get("failed", 0) > 0 and counts.get("succeeded", 0) == 0 and counts.get("partial", 0) == 0:
        status = "failed"
        message = "AI enrichment requests failed; native discovery remains available."
    elif (
        counts.get("partial", 0) > 0
        or counts.get("failed", 0) > 0
        or any(code != "anki_check_incomplete" for code in warnings)
    ):
        status = "partial"
        message = "AI enrichment completed with partial results or warnings."
    else:
        status = "succeeded"
        message = None

    return {
        "enabled": True,
        "status": status,
        "provider": provider,
        "model": model,
        "warning_codes": warnings,
        "sentence_counts": counts,
        "message": message,
    }


def _duplicate_check_payload(outcome: DiscoveryOutcome) -> dict[str, object]:
    incomplete = bool(outcome.anki_check_incomplete)
    return {
        "status": "incomplete" if incomplete else "complete",
        "incomplete": incomplete,
        "anki_available": not incomplete,
    }


def _destinations_payload(spec: DiscoverSpec, outcome: DiscoveryOutcome, *, cancelled: bool) -> dict[str, dict[str, object]]:
    export_requested = spec.output_mode in {"export_only", "anki_and_export"}
    anki_requested = spec.output_mode in {"anki_only", "anki_and_export"}
    result = outcome.result

    export_outcome = getattr(result, "export_outcome", None)
    if not export_requested:
        export_dest: dict[str, object] = {
            "requested": False,
            "status": "not_requested",
            "path": None,
            "format": None,
            "fields": [],
            "exported_count": 0,
            "error": None,
        }
    elif isinstance(export_outcome, RichExportAttemptResult):
        export_dest = {
            "requested": True,
            "status": export_outcome.status,
            "path": export_outcome.path or None,
            "format": export_outcome.format or spec.export_format,
            "fields": list(spec.export_fields),
            "exported_count": int(export_outcome.published_count),
            "expected_count": int(export_outcome.expected_count),
            "serialized_count": int(export_outcome.serialized_count),
            "published_count": int(export_outcome.published_count),
            "failed_count": int(export_outcome.failed_count),
            "attempt": int(export_outcome.attempt),
            "is_retry": bool(export_outcome.is_retry),
            "error_code": export_outcome.error_code,
            "error": (export_outcome.error_message or outcome.export_error) if export_outcome.status != "succeeded" else None,
        }
    elif result.export_path:
        export_dest = {
            "requested": True,
            "status": "succeeded",
            "path": result.export_path,
            "format": spec.export_format,
            "fields": list(spec.export_fields),
            "exported_count": int(result.exported_count),
            "error": None,
        }
    elif outcome.export_error is not None:
        export_dest = {
            "requested": True,
            "status": "failed",
            "path": None,
            "format": spec.export_format,
            "fields": list(spec.export_fields),
            "exported_count": 0,
            "error": outcome.export_error,
        }
    elif cancelled:
        export_dest = {
            "requested": True,
            "status": "cancelled",
            "path": None,
            "format": spec.export_format,
            "fields": list(spec.export_fields),
            "exported_count": 0,
            "error": CANCELLED_ERROR,
        }
    else:
        export_dest = {
            "requested": True,
            "status": "failed",
            "path": None,
            "format": spec.export_format,
            "fields": list(spec.export_fields),
            "exported_count": 0,
            "error": "Candidate export did not complete.",
        }
    if export_requested:
        export_dest["json_scope"] = spec.export_policy.json_scope if spec.export_format == "json" else None
        export_dest["media_policy"] = spec.export_policy.media_policy
        if isinstance(export_outcome, RichExportAttemptResult):
            export_dest["missing_media_count"] = export_outcome.missing_media_count

    if not anki_requested:
        anki_dest: dict[str, object] = {
            "requested": False,
            "status": "not_requested",
            "cards_created": 0,
            "note_ids": [],
            "error": None,
        }
    elif cancelled and not outcome.anki_error:
        anki_dest = {
            "requested": True,
            "status": "cancelled",
            "cards_created": int(result.cards_created),
            "note_ids": list(result.card_ids),
            "error": CANCELLED_ERROR,
        }
    elif outcome.anki_error is not None:
        anki_dest = {
            "requested": True,
            "status": "failed",
            "cards_created": int(result.cards_created),
            "note_ids": list(result.card_ids),
            "error": outcome.anki_error,
        }
    else:
        anki_dest = {
            "requested": True,
            "status": "succeeded",
            "cards_created": int(result.cards_created),
            "note_ids": list(result.card_ids),
            "error": None,
        }

    return {"export": export_dest, "anki": anki_dest}


@dataclass
class DiscoverResultSummary:
    """Normalized terminal report produced by :class:`DiscoverRun`."""

    status: str
    error: str | None
    cards_created: int
    discovery_id: str
    output_mode: str
    ai_status: dict[str, object]
    duplicate_check: dict[str, object]
    destinations: dict[str, dict[str, object]]
    artifacts: dict[str, str]
    item_report: dict[str, object]


class DiscoverRun:
    """Execute one subtitle discovery/enrichment/export command over the shared pipeline."""

    def __init__(self, spec: DiscoverSpec, sink: EventSink, cancel: threading.Event) -> None:
        self._spec = spec
        self._sink = sink
        self._cancel = cancel
        self._presenter = EventPresenter(sink)
        self._progress = EventProgress(sink)

    def run(self) -> DiscoverResultSummary:
        """Run preflight, shared discovery, optional enrichment, and requested destinations."""
        config = self._spec.config
        check_environment(config, youtube=False)
        anki_service = AnkiService(config)
        shared = create_shared_lookup_services(config)
        try:
            for message in shared.load_result.info:
                self._presenter.show_info(message)
            for message in shared.load_result.warnings:
                self._presenter.show_warning(message)
            try:
                check_card_target(config, anki_service, shared.definition_service)
            except AnkiBusyError:
                raise
            except AnkiConnectionError as exc:
                raise SetupFailure(str(exc)) from exc

            stats_service = (
                StatsService(config.stats_db_path, language=config.language)
                if self._spec.output_mode != "export_only"
                else None
            )
            processor = create_episode_processor(
                config,
                self._presenter,
                stats_service,
                anki_service=anki_service,
                shared_lookup=shared,
                with_known_words_db=True,
            )
            input_desc: dict[str, str] = {"subtitle": str(self._spec.subtitle)}
            if self._spec.video is not None:
                input_desc["video"] = str(self._spec.video)
            self._sink.current_item = 0
            self._sink.emit("item_start", item=0, kind="discover", input=input_desc)
            log_summary(logger, "CLI discover start", mode=self._spec.output_mode, subtitle=self._spec.subtitle)
            try:
                outcome = processor.discover_subtitles(
                    self._spec.subtitle,
                    video_file=self._spec.video,
                    progress_callback=self._progress,
                    cancel_event=self._cancel,
                    secondary_subtitle_file=self._spec.secondary_subtitle,
                    secondary_subtitle_offset=self._spec.secondary_subtitle_offset,
                    export_fields=self._spec.export_fields or DEFAULT_FIELDS,
                    export_policy=self._spec.export_policy,
                    accept_all=self._spec.acceptance.accept_all,
                    accept_ids=self._spec.acceptance.accepted_ids,
                    expected_discovery_id=self._spec.acceptance.expected_discovery_id,
                    record_stats=self._spec.output_mode != "export_only",
                )
            except DiscoveryAcceptanceError as exc:
                raise DiscoverUsageError(str(exc)) from exc
            finally:
                processor.close()
        finally:
            shared.close()

        cancelled = self._cancel.is_set() or CANCELLED_ERROR in outcome.result.errors
        ai_status = _ai_status_payload(config, outcome, cancelled=cancelled)
        duplicate_check = _duplicate_check_payload(outcome)
        destinations = _destinations_payload(self._spec, outcome, cancelled=cancelled)
        artifacts = {"export": outcome.result.export_path} if outcome.result.export_path else {}

        export_requested = bool(destinations["export"]["requested"])
        anki_requested = bool(destinations["anki"]["requested"])
        export_ok = (not export_requested) or (destinations["export"]["status"] == "succeeded")
        anki_ok = (not anki_requested) or (destinations["anki"]["status"] == "succeeded")

        if cancelled:
            run_status = "cancelled"
            item_status = "cancelled"
        elif export_ok and anki_ok:
            run_status = "success"
            item_status = "success"
        elif (export_requested and destinations["export"]["status"] == "succeeded") or (
            anki_requested and destinations["anki"]["status"] == "succeeded"
        ):
            run_status = "partial"
            item_status = "partial"
        else:
            run_status = "failed"
            item_status = "failed"

        dest_errors = [
            str(dest["error"])
            for dest in destinations.values()
            if dest["requested"] and dest["status"] == "failed" and dest["error"]
        ]
        summary_error = "; ".join(dest_errors) if dest_errors else None

        candidate_summaries = [
            {
                "candidate_id": candidate.candidate_id,
                "kind": candidate.kind,
                "expression": candidate.canonical_expression,
                "extraction_method": candidate.extraction_method,
                "curation_state": candidate.curation_state,
                "review_flags": sorted(candidate.review_flags),
            }
            for candidate in outcome.candidates
        ]

        item_report: dict[str, object] = {
            "item": 0,
            "kind": "discover",
            "input": input_desc,
            "status": item_status,
            "discovery_id": outcome.discovery_id,
            "output_mode": self._spec.output_mode,
            "cards_created": int(outcome.result.cards_created),
            "new_words_found": int(outcome.result.new_words_found),
            "total_words_found": int(outcome.result.total_words_found),
            "note_ids": list(outcome.result.card_ids),
            "candidate_count": len(candidate_summaries),
            "candidates": candidate_summaries,
            "ai_status": ai_status,
            "duplicate_check": duplicate_check,
            "destinations": destinations,
            "artifacts": artifacts,
            "errors": list(outcome.result.errors) if item_status in {"failed", "partial"} else [],
            "retryable": outcome.result.auto_retry_eligible is True,
        }
        self._sink.emit("item_done", **item_report)
        self._sink.current_item = None
        log_summary(
            logger,
            "CLI discover end",
            status=run_status,
            cards=outcome.result.cards_created,
            exported=outcome.result.exported_count,
        )
        return DiscoverResultSummary(
            status=run_status,
            error=summary_error,
            cards_created=int(outcome.result.cards_created),
            discovery_id=outcome.discovery_id,
            output_mode=self._spec.output_mode,
            ai_status=ai_status,
            duplicate_check=duplicate_check,
            destinations=destinations,
            artifacts=artifacts,
            item_report=item_report,
        )
