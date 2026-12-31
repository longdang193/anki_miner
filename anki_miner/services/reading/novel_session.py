"""Versioned JSON codec for local, side-effect-free Novel checkpoints."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any

from anki_miner import __version__
from anki_miner.languages.registry import config_language
from anki_miner.models import LineLemmas, NotMinedReason, TokenizedWord
from anki_miner.models.reading import ImageRef, ReadingDocument, ReadingUnit
from anki_miner.services._sqlite_index import resolve_managed_slot
from anki_miner.services.language_pack_installer import load_pack
from anki_miner.services.mining_sessions import (
    MiningSessionError,
    MiningSessionStore,
    decode_session_line,
    decode_session_word,
    encode_session_line,
    encode_session_word,
    file_identity,
    session_key,
)
from anki_miner.services.reading.markdown_source import DEUROPA_PREAMBLE_PROBE_BYTES, has_deuropa_merge_preamble

if TYPE_CHECKING:
    from collections.abc import Mapping

    from anki_miner.config import AnkiMinerConfig
    from anki_miner.models.reading import ReadingSourceRef

logger = logging.getLogger(__name__)
_NOVEL_SCHEMA = 1
_PARSE_OPTIONS = (
    "allowed_pos",
    "excluded_subtypes",
    "excluded_wordsets",
    "bypass_optional_filters",
    "exclude_hiragana_only_words",
    "exclude_katakana_only_words",
    "mine_number_counters",
    "mine_grammar_points",
    "german_offline_phrase_suggestions",
    "mine_interjections",
    "mine_person_names",
    "mine_te_auxiliaries",
    "script_variant",
    "bold_target_in_sentence",
    "use_whitelist",
)
NovelParse = tuple[list[TokenizedWord], list[LineLemmas] | None, Counter[str]]
ParseDiagnostics = tuple[dict[str, NotMinedReason], int]


def _signature(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _resource_revision(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        return _signature(path)
    except FileNotFoundError:
        return None


def _tokenizer_revisions(language: str) -> dict[str, object]:
    pack = load_pack(language)
    if pack is None:
        names = {"fugashi", "unidic_lite"}
    else:
        packs = [pack, *(related for code in pack.requires if (related := load_pack(code)) is not None)]
        names = {component.import_name for installed in packs for component in installed.components}
    result: dict[str, object] = {}
    for name in sorted(names):
        try:
            revision = version(name)
        except PackageNotFoundError:
            revision = None
        # Downloaded packs may have no dist-info. The package entry point
        # changes on managed pack replacement; app version covers bundled code.
        module = find_spec(name)
        origin = None if module is None else module.origin
        result[name] = (
            revision,
            _resource_revision(Path(origin)) if origin is not None and origin not in ("built-in", "frozen") else None,
        )
    return result


def novel_parse_policy(config: AnkiMinerConfig, language: str) -> dict[str, object]:
    indexed = []
    for entry in config.dictionary_chain:
        if entry.enabled and entry.kind == "indexed" and entry.dict_id is not None:
            slot = resolve_managed_slot(config.dicts_root, entry.dict_id)
            indexed.append((entry.dict_id, _resource_revision(slot / "index.sqlite")))
    whitelist = None
    if config.use_whitelist and config.whitelist_path and config.whitelist_path.is_file():
        whitelist = file_identity(config.whitelist_path)
    return {
        "options": {name: getattr(config, name) for name in _PARSE_OPTIONS},
        "tokenizer": _tokenizer_revisions(language),
        "dictionary_slots": indexed,
        "whitelist": whitelist,
    }


def _document_payload(document: ReadingDocument) -> dict[str, object]:
    units = []
    for unit in document.units:
        raw = asdict(unit)
        if unit.image_ref is not None:
            raw["image_ref"]["source"] = str(unit.image_ref.source)
        if unit.audio_ref is not None:
            raw["audio_ref"] = str(unit.audio_ref)
        units.append(raw)
    return {
        "title": document.title,
        "kind": document.kind,
        "series": document.series,
        "episode": document.episode,
        "warnings": document.warnings,
        "units": units,
    }


def _decode_unit(raw: dict[str, Any]) -> ReadingUnit:
    values = dict(raw)
    image = values["image_ref"]
    values["image_ref"] = None if image is None else ImageRef(Path(image["source"]), image["entry"])
    if values["audio_ref"] is not None:
        values["audio_ref"] = Path(values["audio_ref"])
    if values["block_box"] is not None:
        values["block_box"] = tuple(values["block_box"])
    values["ruby"] = tuple(tuple(pair) for pair in values["ruby"])
    return ReadingUnit(**values)


class NovelSession:
    """One local source/part checkpoint; filtering and delivery are never replayed."""

    def __init__(
        self,
        config: AnkiMinerConfig,
        ref: ReadingSourceRef,
        identities: dict[Path, tuple[tuple[int, int, int, int, int], dict[str, object]]],
        parse_policy: dict[str, object] | None = None,
    ) -> None:
        if ref.path is None:
            raise ValueError("A saved novel needs a file")
        path = ref.path.resolve(strict=True)
        signature = _signature(path)
        identity = identities.get(path)
        if identity is None or identity[0] != signature:
            identity = signature, file_identity(path)
            if _signature(path) != signature:
                raise OSError("Novel changed during fingerprinting")
            identities[path] = identity
        self.path = path
        self.signature = signature
        self.store = MiningSessionStore(config.known_words_db_path.parent / "mining_sessions")
        self.warning = False
        language = config_language(config)
        base = {
            "app": __version__,
            "schema": _NOVEL_SCHEMA,
            "language": language,
            "script": config.script_variant,
        }
        inputs = {
            "source": str(path),
            "title": ref.title,
            "kind": ref.kind,
            "content": identity[1],
            "part": ref.byte_range,
        }
        if ref.kind == "markdown":
            with path.open("rb") as stream:
                if has_deuropa_merge_preamble(stream.read(DEUROPA_PREAMBLE_PROBE_BYTES)):
                    # Changed text invalidates both checkpoints for this export only.
                    base["deuropa_merge_preamble"] = 2
            if _signature(path) != signature:
                raise OSError("Novel changed during fingerprinting")
        # Only the loaded Markdown document needs the older layout revision;
        # that revision did not change tokenized text.
        document_policy = {**base, "markdown_layout": 1} if ref.kind == "markdown" else base
        self.document_key = session_key("novel-source", inputs, document_policy)
        self.key = session_key(
            "novel",
            inputs,
            {**base, **(parse_policy if parse_policy is not None else novel_parse_policy(config, language))},
        )

    def start_fresh(self) -> None:
        for key in (self.document_key, self.key):
            try:
                self.store.delete(key)
            except MiningSessionError:
                self.warning = True
                logger.warning("Could not clear a saved novel checkpoint")

    def _load(self, key: str, stage: str) -> dict[str, Any] | None:
        try:
            if _signature(self.path) == self.signature:
                return self.store.load(key, stage)
        except (MiningSessionError, OSError):
            self.warning = True
            logger.warning("Could not read a saved novel checkpoint")
        return None

    def _save(self, key: str, stage: str, payload: Mapping[str, object]) -> None:
        try:
            if _signature(self.path) == self.signature:
                self.store.save(key, stage, payload)
        except (MiningSessionError, OSError, TypeError, ValueError):
            self.warning = True
            logger.warning("Could not save a novel checkpoint")

    def load_document(self) -> ReadingDocument | None:
        raw = self._load(self.document_key, "document")
        if raw is not None:
            try:
                raw["units"] = [_decode_unit(unit) for unit in raw["units"]]
                if raw["kind"] == "book":
                    return ReadingDocument(**raw)
            except (TypeError, KeyError, ValueError, RecursionError):
                logger.warning("Ignoring an invalid saved novel document")
        return None

    def save_document(self, document: ReadingDocument) -> None:
        self._save(self.document_key, "document", _document_payload(document))

    def load_parse(self, want_index: bool) -> tuple[NovelParse, ParseDiagnostics] | None:
        raw = self._load(self.key, "parse-index" if want_index else "parse")
        if raw is not None:
            try:
                lines = None if raw["lines"] is None else [decode_session_line(line) for line in raw["lines"]]
                if want_index and lines is None:
                    return None
                parse = ([decode_session_word(word) for word in raw["words"]], lines, Counter(raw["counts"]))
                diagnostics = (
                    {word: NotMinedReason(reason) for word, reason in raw["rejects"].items()},
                    raw["ambiguous"],
                )
                return parse, diagnostics
            except (AttributeError, TypeError, KeyError, ValueError, RecursionError):
                logger.warning("Ignoring an invalid saved novel parse")
        return None

    def save_parse(self, want_index: bool, result: NovelParse, diagnostics: ParseDiagnostics) -> None:
        words, lines, counts = result
        rejects, ambiguous = diagnostics
        self._save(
            self.key,
            "parse-index" if want_index else "parse",
            {
                "words": [encode_session_word(word) for word in words],
                "lines": None if lines is None else [encode_session_line(line) for line in lines],
                "counts": dict(counts),
                "rejects": {word: reason.value for word, reason in rejects.items()},
                "ambiguous": ambiguous if type(ambiguous) is int else 0,
            },
        )
