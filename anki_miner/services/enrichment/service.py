"""Concurrent sentence enrichment orchestration."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from importlib.resources import files
from typing import Literal

from anki_miner.services.ai.client import AIClient, AIError, CancelledError, ConnectionData, normalize_base_url
from anki_miner.services.enrichment.cache import EnrichmentCache, EnrichmentCacheError, enrichment_cache_key
from anki_miner.services.enrichment.schemas import (
    ALLOWED_CATEGORIES,
    EnrichmentItem,
    EnrichmentResult,
    SentenceInput,
    SentenceResult,
    ValidationFlag,
    validate_enrichment_response,
)

PROMPT_VERSION = "sentence-enrichment/v1"
SCHEMA_VERSION = "sentence-enrichment-schema/v1"
TOKENIZER_VERSION = "whitespace/v1"
_MAX_BATCH_CHARS = 24_000


@dataclass(frozen=True)
class EnrichmentRunOptions:
    connection: ConnectionData
    source_language: str
    target_cefr: str
    explanation_language: str
    categories: tuple[str, ...] = ALLOWED_CATEGORIES
    max_items: int = 3
    batch_size: int = 10
    concurrency: int = 4
    timeout_seconds: float = 120.0
    max_retries: int = 2
    cache_enabled: bool = True
    run_id: str = "sentence-enrichment"

    def __post_init__(self) -> None:
        if not self.source_language or not self.target_cefr or not self.explanation_language or not self.run_id:
            raise ValueError("Language, target CEFR, explanation language, and run ID are required")
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 1
            for value in (self.batch_size, self.concurrency)
        ):
            raise ValueError("batch_size and concurrency must be positive integers")
        if not isinstance(self.max_items, int) or isinstance(self.max_items, bool) or self.max_items < 0:
            raise ValueError("max_items must be a non-negative integer")
        if any(category not in ALLOWED_CATEGORIES for category in self.categories):
            raise ValueError("categories must be selected from the supported categories")
        if not math.isfinite(self.timeout_seconds) or not 5 <= self.timeout_seconds <= 300:
            raise ValueError("timeout_seconds must be between 5 and 300 seconds")
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or not 0 <= self.max_retries <= 5
        ):
            raise ValueError("max_retries must be an integer from 0 to 5")


@dataclass(frozen=True)
class SentenceEnrichment:
    sentence_id: str
    result: SentenceResult
    cache_state: Literal["pending", "succeeded", "partial", "failed", "cancelled", "uncached", "in_progress"]
    warning_codes: tuple[str, ...] = ()
    error_code: str | None = None


@dataclass(frozen=True)
class EnrichmentRunResult:
    sentences: tuple[SentenceEnrichment, ...]
    warning_codes: tuple[str, ...] = ()


def enrich_sentences(
    sentences: Sequence[SentenceInput],
    options: EnrichmentRunOptions,
    cache: EnrichmentCache | None,
    *,
    cancelled: Callable[[], bool] = lambda: False,
) -> EnrichmentRunResult:
    """Enrich sentences, retaining valid results independently per sentence."""
    inputs = tuple(sentences)
    if len({sentence.sentence_id for sentence in inputs}) != len(inputs):
        raise ValueError("sentence input IDs must be unique")
    if not inputs:
        return EnrichmentRunResult(())

    endpoint = normalize_base_url(options.connection.provider, options.connection.base_url)
    keys = {sentence.sentence_id: _cache_key(sentence, options, endpoint) for sentence in inputs}
    outcomes: dict[str, SentenceEnrichment] = {}
    pending: list[SentenceInput] = []
    warnings: set[str] = set()
    use_cache = options.cache_enabled and cache is not None
    if options.cache_enabled and cache is None:
        warnings.add("cache_unavailable")

    if not options.categories:
        if not use_cache:
            return EnrichmentRunResult(
                tuple(
                    SentenceEnrichment(
                        sentence.sentence_id,
                        SentenceResult(sentence.sentence_id, "success", (), ()),
                        "uncached",
                        warning_codes=("cache_unavailable",) if options.cache_enabled else (),
                    )
                    for sentence in inputs
                )
            )
        assert cache is not None
        for sentence in inputs:
            empty_result_state: Literal["succeeded", "in_progress", "uncached"] = "succeeded"
            hit = None
            try:
                hit = cache.get_success(keys[sentence.sentence_id], sentence.sentence_id, _token_texts(sentence))
                if hit is None:
                    if cache.claim(
                        keys[sentence.sentence_id],
                        sentence.sentence_id,
                        _token_texts(sentence),
                        owner_id=options.run_id,
                    ):
                        cache.finish(
                            keys[sentence.sentence_id], sentence.sentence_id, owner_id=options.run_id, state="succeeded"
                        )
                    else:
                        empty_result_state = "in_progress"
            except EnrichmentCacheError:
                warnings.add("cache_unavailable")
                empty_result_state = "uncached"
            if hit is not None:
                result = _cached_result(sentence, hit.items)
            elif empty_result_state == "in_progress":
                result = _failure(sentence, "in_progress", "sentence_in_progress").result
            else:
                result = SentenceResult(sentence.sentence_id, "success", (), ())
            outcomes[sentence.sentence_id] = SentenceEnrichment(
                sentence.sentence_id,
                result,
                empty_result_state,
                warning_codes=("cache_unavailable",) if empty_result_state == "uncached" else (),
                error_code="sentence_in_progress" if empty_result_state == "in_progress" else None,
            )
        return EnrichmentRunResult(tuple(outcomes[s.sentence_id] for s in inputs), tuple(sorted(warnings)))

    prompt = (
        files("anki_miner.services.enrichment.prompts").joinpath("sentence_enrichment.md").read_text(encoding="utf-8")
    )
    system_prompt = prompt
    for key, value in {
        "target_cefr": options.target_cefr,
        "explanation_language": options.explanation_language,
        "max_items_per_sentence": str(options.max_items),
        "allowed_categories": ", ".join(options.categories),
    }.items():
        system_prompt = system_prompt.replace("{" + key + "}", value)

    for sentence in inputs:
        if not use_cache:
            pending.append(sentence)
            continue
        assert cache is not None
        try:
            hit = cache.get_success(keys[sentence.sentence_id], sentence.sentence_id, _token_texts(sentence))
        except EnrichmentCacheError:
            warnings.add("cache_unavailable")
            hit = None
        if hit is not None:
            outcomes[sentence.sentence_id] = SentenceEnrichment(
                sentence.sentence_id,
                _cached_result(sentence, hit.items),
                "succeeded",
            )
            continue
        pending.append(sentence)

    batches = _batches(pending, options.batch_size)
    client = AIClient(
        cancelled=cancelled,
        timeout=options.timeout_seconds,
        max_retries=options.max_retries,
    )
    results_by_id: dict[str, SentenceResult] = {}
    errors: dict[str, str | None] = {}
    claimed_ids: set[str] = set()
    uncached_ids: set[str] = set()
    prior_items: dict[str, tuple[EnrichmentItem, ...]] = {}
    warning_by_id: dict[str, set[str]] = {sentence.sentence_id: set() for sentence in pending}
    next_batch = 0
    stop_code: str | None = None

    def request(batch: tuple[SentenceInput, ...]):
        payload = {
            "sentences": [
                {
                    "sentence_id": sentence.sentence_id,
                    "text": sentence.text,
                    "tokens": [
                        {"text": token.text, "start": token.start, "end": token.end} for token in sentence.tokens
                    ],
                }
                for sentence in batch
            ]
        }
        return client.complete(
            options.connection,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
            ],
        ).text

    with ThreadPoolExecutor(max_workers=options.concurrency) as executor:
        active: dict[Future[str], tuple[SentenceInput, ...]] = {}
        while next_batch < len(batches) or active:
            while (
                stop_code is None
                and not cancelled()
                and next_batch < len(batches)
                and len(active) < options.concurrency
            ):
                batch = batches[next_batch]
                next_batch += 1
                ready: list[SentenceInput] = []
                for sentence in batch:
                    sentence_id = sentence.sentence_id
                    if not use_cache:
                        uncached_ids.add(sentence_id)
                        ready.append(sentence)
                        continue
                    assert cache is not None
                    try:
                        claimed = cache.claim(
                            keys[sentence_id], sentence_id, _token_texts(sentence), owner_id=options.run_id
                        )
                    except EnrichmentCacheError:
                        warnings.add("cache_unavailable")
                        uncached_ids.add(sentence.sentence_id)
                        ready.append(sentence)
                        continue
                    if not claimed:
                        try:
                            hit = cache.get_success(keys[sentence_id], sentence_id, _token_texts(sentence))
                        except EnrichmentCacheError:
                            warnings.add("cache_unavailable")
                            uncached_ids.add(sentence_id)
                            ready.append(sentence)
                            continue
                        if hit is not None:
                            outcomes[sentence_id] = SentenceEnrichment(
                                sentence_id, _cached_result(sentence, hit.items), "succeeded"
                            )
                        else:
                            outcomes[sentence_id] = _failure(sentence, "in_progress", "sentence_in_progress")
                        continue
                    claimed_ids.add(sentence_id)
                    try:
                        prior = cache.get_entry(keys[sentence_id], sentence_id)
                        if prior is not None and prior.token_texts == _token_texts(sentence):
                            prior_items[sentence_id] = _cached_result(sentence, prior.items).items
                    except EnrichmentCacheError:
                        warnings.add("cache_unavailable")
                    ready.append(sentence)
                if ready:
                    active[executor.submit(request, tuple(ready))] = tuple(ready)
            if not active:
                break
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                batch = active.pop(future)
                try:
                    response = future.result()
                    validated = validate_enrichment_response(response, batch, max_items=options.max_items)
                    validated = _restrict_categories(validated, options.categories)
                    results_by_id.update({item.sentence_id: item for item in validated.sentences})
                    for item in validated.sentences:
                        warning_by_id[item.sentence_id].update(flag.code for flag in item.flags)
                    if validated.flags:
                        for sentence in batch:
                            warning_by_id[sentence.sentence_id].update(flag.code for flag in validated.flags)
                except CancelledError:
                    stop_code = "cancelled"
                    for sentence in batch:
                        errors[sentence.sentence_id] = "cancelled"
                except AIError as exc:
                    code = _ai_error_code(exc)
                    for sentence in batch:
                        errors[sentence.sentence_id] = code
                    if code == "connection_error":
                        stop_code = code
                except ValueError:
                    stop_code = "connection_error"
                    for sentence in batch:
                        errors[sentence.sentence_id] = stop_code
                except Exception:
                    for sentence in batch:
                        errors[sentence.sentence_id] = "invalid_response"
        if cancelled() and stop_code is None:
            stop_code = "cancelled"

    for sentence in pending:
        sentence_id = sentence.sentence_id
        if sentence_id in outcomes:
            continue
        enriched_result: SentenceResult | None = results_by_id.get(sentence_id)
        error = errors.get(sentence_id)
        if stop_code and sentence_id not in results_by_id and error is None:
            error = stop_code
        if enriched_result is None:
            enriched_result = _failure(sentence, "failed", error or "missing_response").result
        old_items = prior_items.get(sentence_id, ())
        if old_items:
            items = {_item_id(item): item for item in (*old_items, *enriched_result.items)}
            enriched_result = SentenceResult(
                sentence_id,
                "partial" if enriched_result.state != "success" else "success",
                tuple(items.values()),
                enriched_result.flags,
            )
        if enriched_result.state == "missing" and error is None:
            error = "missing_response"
        if sentence_id in uncached_ids:
            outcomes[sentence_id] = SentenceEnrichment(
                sentence_id,
                enriched_result,
                "uncached",
                tuple(sorted(warning_by_id[sentence_id] | ({"cache_unavailable"} if options.cache_enabled else set()))),
                error,
            )
            continue
        if sentence_id not in claimed_ids:
            outcomes[sentence_id] = SentenceEnrichment(
                sentence_id,
                enriched_result,
                "pending" if error in {"cancelled", "connection_error"} else "in_progress",
                tuple(sorted(warning_by_id[sentence_id])),
                error,
            )
            continue
        cache_state: Literal["succeeded", "partial", "failed", "cancelled", "uncached"] = "uncached"
        assert cache is not None
        if error is None and enriched_result.state == "success":
            try:
                cache.merge_items(
                    keys[sentence_id],
                    sentence_id,
                    owner_id=options.run_id,
                    items={_item_id(item): _item_payload(item) for item in enriched_result.items},
                )
                cache.finish(keys[sentence_id], sentence_id, owner_id=options.run_id, state="succeeded")
                cache_state = "succeeded"
            except EnrichmentCacheError:
                warnings.add("cache_unavailable")
                warning_by_id[sentence_id].add("cache_unavailable")
        else:
            finish_state: Literal["cancelled", "partial", "failed"] = (
                "cancelled" if error == "cancelled" else "partial" if enriched_result.items else "failed"
            )
            try:
                (
                    cache.merge_items(
                        keys[sentence_id],
                        sentence_id,
                        owner_id=options.run_id,
                        items={_item_id(item): _item_payload(item) for item in enriched_result.items},
                    )
                    if enriched_result.items
                    else None
                )
                cache.finish(
                    keys[sentence_id], sentence_id, owner_id=options.run_id, state=finish_state, error_code=error
                )
                cache_state = finish_state
            except EnrichmentCacheError:
                warnings.add("cache_unavailable")
                warning_by_id[sentence_id].add("cache_unavailable")
        outcomes[sentence_id] = SentenceEnrichment(
            sentence_id, enriched_result, cache_state, tuple(sorted(warning_by_id[sentence_id])), error
        )

    return EnrichmentRunResult(tuple(outcomes[s.sentence_id] for s in inputs), tuple(sorted(warnings)))


def _batches(sentences: Sequence[SentenceInput], batch_size: int) -> list[tuple[SentenceInput, ...]]:
    batches: list[tuple[SentenceInput, ...]] = []
    current: list[SentenceInput] = []
    size = 0
    for sentence in sentences:
        encoded_size = len(
            json.dumps(
                {
                    "sentence_id": sentence.sentence_id,
                    "text": sentence.text,
                    "tokens": [{"text": t.text, "start": t.start, "end": t.end} for t in sentence.tokens],
                },
                ensure_ascii=False,
            )
        )
        if current and (len(current) >= batch_size or size + encoded_size > _MAX_BATCH_CHARS):
            batches.append(tuple(current))
            current, size = [], 0
        current.append(sentence)
        size += encoded_size
    if current:
        batches.append(tuple(current))
    return batches


def _cache_key(sentence: SentenceInput, options: EnrichmentRunOptions, endpoint: str) -> str:
    return enrichment_cache_key(
        source=sentence.text,
        context="",
        source_language=options.source_language,
        provider_endpoint=endpoint,
        model=options.connection.model,
        tokenizer_version=TOKENIZER_VERSION,
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
        extraction_settings={
            "target_cefr": options.target_cefr,
            "explanation_language": options.explanation_language,
            "categories": list(options.categories),
            "max_items": options.max_items,
        },
    )


def _token_texts(sentence: SentenceInput) -> tuple[str, ...]:
    return tuple(token.text for token in sentence.tokens)


def _restrict_categories(result: EnrichmentResult, categories: tuple[str, ...]) -> EnrichmentResult:
    allowed = set(categories)
    sentences = []
    for sentence in result.sentences:
        excluded = tuple(item for item in sentence.items if item.category not in allowed)
        if excluded:
            flag = ValidationFlag("disallowed_category", "Response used a category outside this run's selection")
            sentences.append(
                SentenceResult(
                    sentence.sentence_id,
                    "partial",
                    tuple(item for item in sentence.items if item.category in allowed),
                    (*sentence.flags, flag),
                )
            )
        else:
            sentences.append(sentence)
    return EnrichmentResult(tuple(sentences), result.flags)


def _item_payload(item: EnrichmentItem) -> dict[str, object]:
    return {
        "expression": item.expression,
        "category": item.category,
        "evidence": [
            {
                "start": e.start,
                "end": e.end,
                "char_start": e.char_start,
                "char_end": e.char_end,
                "surface_text": e.surface_text,
            }
            for e in item.evidence
        ],
        "meaning": item.meaning,
        "grammar_pattern": item.grammar_pattern,
        "example_sentence": item.example_sentence,
        "cefr": item.cefr,
        "learning_reason": item.learning_reason,
    }


def _item_id(item: EnrichmentItem) -> str:
    return json.dumps(
        [item.expression, item.category, [[e.start, e.end] for e in item.evidence]],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _cached_result(sentence: SentenceInput, payloads: Mapping[str, object]) -> SentenceResult:
    # Cache values originate from the validator; revalidation binds them to current exact source tokens.
    raw_items = []
    for payload in payloads.values():
        if isinstance(payload, dict):
            raw_items.append(
                {
                    "expression": payload.get("expression"),
                    "category": payload.get("category"),
                    "evidence_ranges": payload.get("evidence"),
                    **{
                        name: payload.get(name)
                        for name in ("meaning", "grammar_pattern", "example_sentence", "cefr", "learning_reason")
                    },
                }
            )
    validated = validate_enrichment_response(
        {"sentences": [{"sentence_id": sentence.sentence_id, "items": raw_items}]}, [sentence]
    ).sentences[0]
    return validated


def _failure(
    sentence: SentenceInput,
    state: Literal["failed", "cancelled", "in_progress", "uncached"],
    code: str,
) -> SentenceEnrichment:
    return SentenceEnrichment(
        sentence.sentence_id,
        SentenceResult(sentence.sentence_id, "missing", (), (ValidationFlag(code, code),)),
        state,
        error_code=code,
    )


def _ai_error_code(error: AIError) -> str:
    message = str(error)
    if "HTTP " in message:
        try:
            status = int(message.split("HTTP ", 1)[1].split()[0].rstrip(";."))
        except ValueError:
            return "provider_error"
        return "connection_error" if status in {400, 401, 403, 404, 405, 422} else "provider_error"
    return "provider_error"
