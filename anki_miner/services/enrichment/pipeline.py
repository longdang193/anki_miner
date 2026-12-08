"""Configure and run one episode's independent subtitle-enrichment branch."""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from anki_miner.models.learning_candidate import LearningCandidate
from anki_miner.services.ai.client import ConnectionData, Provider
from anki_miner.services.ai.integration import OSKeyringCredentialBackend
from anki_miner.services.candidate_matching import merge_occurrences
from anki_miner.services.enrichment.cache import EnrichmentCache, EnrichmentCacheError
from anki_miner.services.enrichment.candidates import learning_candidates
from anki_miner.services.enrichment.schemas import make_sentence
from anki_miner.services.enrichment.service import EnrichmentRunOptions, enrich_sentences

if TYPE_CHECKING:
    from anki_miner.config.config import AnkiMinerConfig

logger = logging.getLogger(__name__)
SubtitleEntry = tuple[float, float, str]


@dataclass
class EpisodeEnrichment:
    candidates: list[LearningCandidate] = field(default_factory=list)
    warning_codes: list[str] = field(default_factory=list)
    sentence_counts: dict[str, int] = field(default_factory=dict)


def enrich_subtitle_entries(
    config: AnkiMinerConfig,
    *,
    subtitle_file: Path,
    episode: str,
    source_language: str,
    entries: Sequence[SubtitleEntry],
    cancelled: Callable[[], bool] = lambda: False,
    credential_backend: OSKeyringCredentialBackend | None = None,
) -> EpisodeEnrichment:
    """Enrich cleaned subtitle cues while preserving source identity and timing."""
    result = EpisodeEnrichment()
    provider_name = config.ai_provider
    model = config.ai_batch_model or config.ai_default_model or config.ai_provider_models.get(provider_name, "")
    base_url = config.ai_provider_base_urls.get(provider_name, "").strip()
    if not model or not base_url:
        result.warning_codes.append("ai_not_configured")
        return result
    try:
        provider = Provider(provider_name)
        backend = credential_backend or OSKeyringCredentialBackend()
        api_key = backend.get_api_key(provider_name) or ""
        if not api_key and (provider is not Provider.CUSTOM or not _is_local_gateway(base_url)):
            result.warning_codes.append("ai_credential_unavailable")
            return result
        source_hash = hashlib.sha256(str(subtitle_file.resolve()).casefold().encode("utf-8")).hexdigest()[:16]
        sentences = []
        timings: dict[str, tuple[float | None, float | None]] = {}
        for index, (start, end, text) in enumerate(entries):
            if not any(char.isalnum() for char in text):
                continue
            sentence_id = f"{episode}:{source_hash}:{index}"
            sentences.append(make_sentence(sentence_id, text))
            timings[sentence_id] = (start, end)
        if not sentences:
            return result
        cache: EnrichmentCache | None = None
        if config.ai_cache_enabled:
            try:
                cache = EnrichmentCache(config.known_words_db_path.with_name("enrichment_cache.sqlite3"))
            except EnrichmentCacheError:
                result.warning_codes.append("cache_unavailable")
        options = EnrichmentRunOptions(
            connection=ConnectionData(provider, base_url, model, api_key),
            source_language=source_language,
            target_cefr=config.ai_target_cefr or "B2-C1",
            explanation_language=config.ai_explanation_language or "en",
            categories=tuple(config.ai_categories),
            max_items=config.ai_max_items_per_sentence,
            batch_size=config.ai_batch_size,
            concurrency=config.ai_concurrency,
            timeout_seconds=config.ai_timeout_seconds,
            max_retries=config.ai_max_retries,
            cache_enabled=config.ai_cache_enabled,
            run_id=str(uuid.uuid4()),
        )
        run = enrich_sentences(sentences, options, cache, cancelled=cancelled)
        additions = learning_candidates(
            sentences,
            [item.result for item in run.sentences],
            source=str(subtitle_file),
            episode=episode,
            timings=timings,
        )
        by_id: dict[str, LearningCandidate] = {}
        for candidate in additions:
            existing = by_id.get(candidate.candidate_id)
            if existing is not None:
                by_id[candidate.candidate_id] = merge_occurrences(existing, candidate)
            else:
                by_id[candidate.candidate_id] = candidate
        result.candidates = list(by_id.values())
        for item in run.sentences:
            result.sentence_counts[item.cache_state] = result.sentence_counts.get(item.cache_state, 0) + 1
            if item.error_code:
                result.warning_codes.append(item.error_code)
            result.warning_codes.extend(item.warning_codes)
        result.warning_codes.extend(run.warning_codes)
    except Exception as exc:
        # Exception messages may contain request details; only retain a safe code.
        logger.warning("AI sentence enrichment failed: error_type=%s", type(exc).__name__)
        result.warning_codes.append("ai_enrichment_failed")
    result.warning_codes = sorted(set(result.warning_codes))
    return result


def _is_local_gateway(base_url: str) -> bool:
    hostname = (urlsplit(base_url).hostname or "").casefold()
    if hostname == "localhost" or hostname.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def select_sentence_entries(
    entries: Sequence[SubtitleEntry],
    unknown_windows: Sequence[tuple[float, float]],
    scope: str,
) -> list[SubtitleEntry]:
    """Apply the configured subtitle scope using cue windows of unknown words."""
    if scope == "all":
        return list(entries)
    if scope not in {"with_unknown", "without_unknown"}:
        raise ValueError(f"Unsupported AI sentence scope: {scope}")
    selected = []
    for entry in entries:
        start, end, _text = entry
        has_unknown = any(word_start <= end and word_end >= start for word_start, word_end in unknown_windows)
        if has_unknown == (scope == "with_unknown"):
            selected.append(entry)
    return selected
