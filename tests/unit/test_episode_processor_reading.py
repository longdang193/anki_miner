"""Tests for EpisodeProcessor.process_reading (reading-tab orchestration).

Mirrors the process_episode phase skeleton over ReadingDocuments: text-unit
parse (phase 1') → filter → image materialization + expression audio (phase 3')
→ definitions (phase 4) → cards (phase 5). External services are mocked; the
WordFilterService is real so filter_unknown / filter_by_episode_count /
attach_occurrence_counts run their production logic.
"""

from __future__ import annotations

import collections
import json
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests
from PIL import Image, UnidentifiedImageError

from anki_miner.exceptions import AnkiConnectionError, AnkiMinerException, SetupError
from anki_miner.models import AnkiWriteState, LineLemmas, NotMinedReason, SentenceEdit, TokenizedWord, ZeroCardsReason
from anki_miner.models.curation import PostCurationHandoffDecision
from anki_miner.models.reading import ImageRef, ReadingDocument, ReadingUnit
from anki_miner.orchestration.episode_processor import EpisodeProcessor, _EpisodeContext, _format_timestamp
from anki_miner.presenters import NullPresenter
from anki_miner.services.anki_media_store import AnkiMediaStore
from anki_miner.services.enrichment import pipeline as enrichment_pipeline
from anki_miner.services.enrichment.schemas import validate_enrichment_response
from anki_miner.services.enrichment.service import EnrichmentRunResult, SentenceEnrichment
from anki_miner.services.word_filter import WordFilterService
from anki_miner.services.word_list_service import WordListService

_IMG = "anki_miner.orchestration.episode_processor.prepare_card_image"


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def _word(lemma: str, index: int, *, pos: str = "名詞", surface: str | None = None) -> TokenizedWord:
    """A tokenized word whose dummy start_time is the unit index (parse contract)."""
    surface = surface if surface is not None else lemma
    return TokenizedWord(
        surface=surface,
        lemma=lemma,
        reading="カナ",
        sentence=f"{surface}の文",
        start_time=float(index),
        end_time=float(index),
        duration=0.0,
        pos=pos,
    )


def _unit(index: int, *, label: str | None = None, image_ref: ImageRef | None = None) -> ReadingUnit:
    return ReadingUnit(
        text=f"unit{index}",
        index=index,
        location_label=label if label is not None else f"p.{index}",
        image_ref=image_ref,
    )


def _document(
    units: list[ReadingUnit],
    *,
    kind: str = "manga",
    series: str = "My Manga",
    episode: str = "vol01",
    title: str = "My Manga",
    warnings: list[str] | None = None,
) -> ReadingDocument:
    return ReadingDocument(
        title=title,
        kind=kind,  # type: ignore[arg-type]
        series=series,
        episode=episode,
        units=units,
        warnings=warnings if warnings is not None else [],
    )


def _make_anki_service() -> MagicMock:
    svc = MagicMock(name="AnkiService")
    svc.get_existing_vocabulary.return_value = set()
    svc.last_created_note_ids = []
    svc.last_media_store_failures = 0
    svc.last_skipped_duplicates = 0

    def _create(card_data, pc=None):
        if pc is not None:
            pc.on_start(len(card_data), "cards")
            for i in range(len(card_data)):
                pc.on_progress(i + 1, "c")
            pc.on_complete()
        svc.last_created_note_ids = list(range(1, len(card_data) + 1))
        svc.last_card_data = list(card_data)
        return list(svc.last_created_note_ids)

    svc.create_cards_batch.side_effect = _create
    svc.last_card_data = []
    return svc


def _make_processor(
    config,
    *,
    subtitle_parser=None,
    anki_service=None,
    definition_service=None,
    presenter=None,
    stats_service=None,
    expression_audio_fetcher=None,
    sentence_audio_fetcher=None,
    word_list_service=None,
) -> EpisodeProcessor:
    subtitle_parser = subtitle_parser or MagicMock(name="SubtitleParser")
    definition_service = definition_service or MagicMock(name="DefinitionService")
    definition_service.has_offline_definitions.side_effect = lambda lemmas: dict.fromkeys(lemmas, True)

    def _defs(pairs, pc=None, fb=None, *, is_cancelled, lemma_context=None, pos_context=None):
        assert is_cancelled() is False
        if pc is not None:
            pc.on_start(len(pairs), "definitions")
            for i in range(len(pairs)):
                pc.on_progress(i + 1, "d")
            pc.on_complete()
        return ["<def>"] * len(pairs)

    def _gloss(pairs, pc=None, fb=None, *, is_cancelled, lemma_context=None, pos_context=None):
        assert is_cancelled() is False
        if pc is not None:
            pc.on_start(len(pairs), "glossaries")
            for i in range(len(pairs)):
                pc.on_progress(i + 1, "g")
            pc.on_complete()
        return ["<gloss>"] * len(pairs)

    definition_service.get_definitions_batch.side_effect = _defs
    definition_service.get_glossaries_batch.side_effect = _gloss

    return EpisodeProcessor(
        config=config,
        subtitle_parser=subtitle_parser,
        word_filter=WordFilterService(config),
        media_extractor=MagicMock(name="MediaExtractor"),
        definition_service=definition_service,
        anki_service=anki_service or _make_anki_service(),
        presenter=presenter or NullPresenter(),
        stats_service=stats_service,
        expression_audio_fetcher=expression_audio_fetcher,
        sentence_audio_fetcher=sentence_audio_fetcher,
        word_list_service=word_list_service,
    )


class _RecordingProgress:
    """Captures exactly what the pipeline claims to know about its position.

    There is no whole-run percentage to record any more: the pipeline reports
    its stage (1..5) and, inside a stage, a true local count against a declared
    total. ``counts`` therefore holds per-stage item numbers, not a global sweep.
    """

    def __init__(self) -> None:
        self.stages: list[tuple[int, int, str]] = []
        self.starts: list[tuple[int, str]] = []
        self.start_descs: list[str] = []
        self.counts: list[int] = []
        self.progress_descs: list[str] = []

    def on_stage(self, index: int, total: int, name: str) -> None:
        self.stages.append((index, total, name))

    def on_start(self, total: int, description: str) -> None:  # noqa: D401
        self.starts.append((total, description))
        self.start_descs.append(description)

    def on_progress(self, current: int, item_description: str) -> None:
        self.counts.append(current)
        self.progress_descs.append(item_description)

    def on_complete(self) -> None:
        pass

    def on_error(self, item_description: str, error_message: str) -> None:
        pass


#: The reading pipeline's five stages, in the order they must be announced.
READING_STAGES = [
    (1, 5, "Parsing text"),
    (2, 5, "Filtering against known vocabulary"),
    (3, 5, "Preparing page images"),
    (4, 5, "Fetching definitions"),
    (5, 5, "Creating Anki cards"),
]


def _parse_returning(words, line_index, counts):
    """A parse_text_units side_effect recording the want_line_index +
    subtitle_cleanup args."""
    calls: list[bool] = []
    cleanup_calls: list[bool] = []

    def _parse(units, want_line_index, *, subtitle_cleanup=False, on_progress=None, cancel_check=None):
        calls.append(want_line_index)
        cleanup_calls.append(subtitle_cleanup)
        return (list(words), line_index, counts)

    _parse.calls = calls  # type: ignore[attr-defined]
    _parse.cleanup_calls = cleanup_calls  # type: ignore[attr-defined]
    return _parse


def test_missing_offline_dictionary_raises_before_reading_parse(test_config):
    subtitle_parser = MagicMock(name="SubtitleParser")
    definition_service = MagicMock(name="DefinitionService")
    definition_service.has_usable_offline_provider.return_value = False
    proc = _make_processor(
        test_config,
        subtitle_parser=subtitle_parser,
        definition_service=definition_service,
    )

    with pytest.raises(SetupError) as exc_info:
        proc.process_reading(_document([_unit(0)]))

    assert "Tools → Download Recommended Resources" in str(exc_info.value)
    subtitle_parser.parse_text_units.assert_not_called()


def _sources(anki_service) -> list[str]:
    return [p.extra_fields["source"] for p in anki_service.last_card_data if p.extra_fields]


@pytest.mark.parametrize(
    "method_name",
    ["get_definitions_batch", "get_glossaries_batch"],
)
def test_definition_doubles_require_live_cancel_predicate(test_config, method_name):
    fields = dict(test_config.anki_fields)
    fields["glossary"] = "Glossary"
    config = replace(test_config, anki_fields=fields)
    word = _word("犬", 0)
    parser = MagicMock(name="SubtitleParser")
    parser.parse_text_units.side_effect = _parse_returning(
        [word],
        None,
        collections.Counter({"犬": 1}),
    )
    processor = _make_processor(config, subtitle_parser=parser)

    result = processor.process_reading(_document([_unit(0)]))

    assert result.cards_created == 1
    method = getattr(processor.definition_service, method_name)
    lookup_call = method.call_args
    is_cancelled = lookup_call.kwargs["is_cancelled"]
    assert is_cancelled() is False
    with pytest.raises(TypeError, match="is_cancelled"):
        method.side_effect(*lookup_call.args)
    processor.cancel()
    assert is_cancelled() is True


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_phases_in_order_cards_created(test_config):
    """1. Phases invoked in order; cards created end-to-end, no ffmpeg touched."""
    words = [_word("犬", 0), _word("猫", 1)]
    counts = collections.Counter({"犬": 1, "猫": 1})
    sp = MagicMock(name="SubtitleParser")
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki)

    manager = MagicMock()
    manager.attach_mock(sp.parse_text_units, "parse")
    manager.attach_mock(proc.definition_service.get_definitions_batch, "defs")
    manager.attach_mock(anki.create_cards_batch, "cards")

    doc = _document([_unit(0), _unit(1)])
    result = proc.process_reading(doc)

    assert result.cards_created == 2
    # media_extractor is video-only and must never run on the reading path.
    proc.media_extractor.extract_media_batch.assert_not_called()
    ordered = [name for name, _, _ in manager.mock_calls]
    assert ordered == ["parse", "defs", "cards"]


def test_ambiguous_reading_count_is_reported(test_config):
    sp = MagicMock(name="SubtitleParser")
    sp.parse_text_units.return_value = ([], None, collections.Counter())
    sp.ambiguous_reading_count = 3
    presenter = MagicMock(spec=NullPresenter())
    proc = _make_processor(test_config, subtitle_parser=sp, presenter=presenter)

    proc.process_reading(_document([_unit(0)]))

    warnings = [str(c.args[0]) for c in presenter.show_warning.call_args_list]
    assert any("3" in warning and "more than one reading" in warning for warning in warnings)


def test_d4_line_index_fused_for_iplus_one(test_config):
    """2. D4: i+1 on + curation None → line index built, cards created."""
    cfg = replace(test_config, use_i_plus_one_filter=True)
    words = [_word("犬", 0), _word("猫", 1)]
    # Each lemma is the sole unknown on its own line → both are i+1.
    from anki_miner.models import LineLemmas

    line_index = [
        LineLemmas(line_text="犬の文", lemmas=frozenset({"犬"}), start_time=0.0, end_time=0.0, duration=0.0),
        LineLemmas(line_text="猫の文", lemmas=frozenset({"猫"}), start_time=1.0, end_time=1.0, duration=0.0),
    ]
    counts = collections.Counter({"犬": 1, "猫": 1})
    sp = MagicMock(name="SubtitleParser")
    parse = _parse_returning(words, line_index, counts)
    sp.parse_text_units.side_effect = parse
    proc = _make_processor(cfg, subtitle_parser=sp)

    result = proc.process_reading(_document([_unit(0), _unit(1)]))

    assert parse.calls == [True]  # want_line_index fused True from i+1 alone
    assert result.cards_created > 0


@pytest.mark.parametrize("kind,expected", [("subtitle", True), ("deck", True), ("manga", False), ("book", False)])
def test_subtitle_kind_enables_cleanup(test_config, kind, expected):
    """Only the per-cue subtitle kind passes subtitle_cleanup=True into
    parse_text_units; manga/OCR and book documents pass False (U7 wiring)."""
    words = [_word("犬", 0)]
    counts = collections.Counter({"犬": 1})
    sp = MagicMock()
    parse = _parse_returning(words, None, counts)
    sp.parse_text_units.side_effect = parse
    proc = _make_processor(test_config, subtitle_parser=sp)

    with patch(_IMG):
        proc.process_reading(_document([_unit(0)], kind=kind, series="S", episode="E", title="E"))

    assert parse.cleanup_calls == [expected]


def test_min_occurrence_filters_singletons(test_config):
    """3. reading_min_occurrence=2 drops hapax; default 1 keeps everything."""
    words = [_word("頻", 0), _word("稀", 1)]
    counts = collections.Counter({"頻": 3, "稀": 1})

    # Default (=1): no filtering.
    sp1 = MagicMock()
    sp1.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki1 = _make_anki_service()
    _make_processor(test_config, subtitle_parser=sp1, anki_service=anki1).process_reading(
        _document([_unit(0), _unit(1)])
    )
    assert anki1.create_cards_batch.call_args.args[0].__len__() == 2

    # =2: only 頻 (3 occurrences) survives.
    cfg2 = replace(test_config, reading_min_occurrence=2)
    sp2 = MagicMock()
    sp2.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki2 = _make_anki_service()
    res = _make_processor(cfg2, subtitle_parser=sp2, anki_service=anki2).process_reading(
        _document([_unit(0), _unit(1)])
    )
    assert res.cards_created == 1
    fronts = {p.word.lemma for p in anki2.last_card_data}
    assert fronts == {"頻"}


def test_min_occurrence_precedes_sentence_dedup(test_config):
    shared_sentence = "共有文"
    rare = replace(_word("希", 0), sentence=shared_sentence)
    common = replace(_word("常", 0), sentence=shared_sentence)
    counts = collections.Counter({"希": 1, "常": 2})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning([rare, common], None, counts)
    anki = _make_anki_service()
    cfg = replace(
        test_config,
        reading_min_occurrence=2,
        deduplicate_sentences=True,
    )

    with patch(_IMG), patch("anki_miner.orchestration.episode_processor.log_summary") as summary:
        result = _make_processor(cfg, subtitle_parser=sp, anki_service=anki).process_reading(_document([_unit(0)]))

    assert result.cards_created == 1
    assert [payload.word.mined_form for payload in anki.last_card_data] == ["常"]
    phase2 = next(call for call in summary.call_args_list if call.args[1] == "Phase 2 filter")
    assert phase2.kwargs["episode_rejects"] == 1
    assert phase2.kwargs["duplicate_sentence_rejects"] == 0


def test_bypass_skips_the_occurrence_floor(test_config):
    """P1 (audit L5-001): the floor is a coverage filter like the others, so
    ``bypass_optional_filters`` skips it too."""
    from tests.conftest import build_processor

    cfg = replace(test_config, include_known_words=True, bypass_optional_filters=True, reading_min_occurrence=3)
    definitions = MagicMock()
    definitions.offline_term_identities.return_value = {}
    processor = build_processor(config=cfg, word_filter=WordFilterService(cfg), definition_service=definitions)
    word = _word("食べる", 0, pos="動詞")
    ctx = _EpisodeContext(0.0, "", "", "episode", "series", "")

    result = processor._phase2_filter(ctx, [word], None, None, occurrence_counts={"食べる": 2}, min_occurrence=3)

    assert [w.mined_form for w in result] == ["食べる"]


def test_whitelist_force_includes_past_min_occurrence(test_config, tmp_path):
    """A whitelisted hapax survives reading_min_occurrence=2 (force-include bypasses
    the reading path's pre-dedup occurrence floor in _phase2_filter)."""
    wl = tmp_path / "wl.txt"
    wl.write_text("稀\n", encoding="utf-8")
    wls = WordListService(whitelist_path=wl)
    wls.load()

    cfg = replace(test_config, reading_min_occurrence=2, use_whitelist=True)
    words = [_word("頻", 0), _word("稀", 1)]  # 頻 appears 3×, 稀 is a hapax
    counts = collections.Counter({"頻": 3, "稀": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()

    _make_processor(cfg, subtitle_parser=sp, anki_service=anki, word_list_service=wls).process_reading(
        _document([_unit(0), _unit(1)])
    )

    # Both survive: 頻 by occurrence count, 稀 by whitelist force-include.
    fronts = [p.word.lemma for p in anki.last_card_data]
    assert fronts == ["稀", "頻"]


def test_whitelist_does_not_admit_lemma_sibling_at_floor3(test_config, tmp_path):
    """掛ける on the whitelist does not force 賭ける (UniDic lemma 掛ける) past the floor:
    the front's kanji 賭 says it is another word."""
    wl = tmp_path / "wl.txt"
    wl.write_text("掛ける\n", encoding="utf-8")
    wls = WordListService(whitelist_path=wl)
    wls.load()

    cfg = replace(test_config, reading_min_occurrence=3, use_whitelist=True)
    sibling = _word("掛ける", 0, pos="動詞", surface="賭けた")
    sibling.orth_base = "賭ける"
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning([sibling], None, collections.Counter({"賭ける": 1}))
    anki = _make_anki_service()

    _make_processor(cfg, subtitle_parser=sp, anki_service=anki, word_list_service=wls).process_reading(
        _document([_unit(0)])
    )

    assert anki.last_card_data == []


def test_front_whitelist_does_not_force_distinct_lemma_sibling(test_config, tmp_path):
    wl = tmp_path / "wl.txt"
    wl.write_text("賭ける\n", encoding="utf-8")
    wls = WordListService(whitelist_path=wl)
    wls.load()

    cfg = replace(test_config, reading_min_occurrence=3, use_whitelist=True)
    whitelisted = _word("掛ける", 0, pos="動詞", surface="賭けた")
    whitelisted.orth_base = "賭ける"
    sibling = _word("掛ける", 1, pos="動詞", surface="掛けた")
    sibling.orth_base = "掛ける"
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(
        [whitelisted, sibling],
        None,
        collections.Counter({"掛ける": 2}),
    )
    definitions = MagicMock()
    definitions.offline_term_identities.return_value = {
        ("賭ける", "かな"): {("jmdict", 1, "かける")},
        ("掛ける", "かな"): {("jmdict", 2, "かける")},
    }
    anki = _make_anki_service()

    _make_processor(
        cfg,
        subtitle_parser=sp,
        anki_service=anki,
        definition_service=definitions,
        word_list_service=wls,
    ).process_reading(_document([_unit(0), _unit(1)]))

    assert [payload.word.mined_form for payload in anki.last_card_data] == ["賭ける"]


def test_no_mineable_words_message_names_filters_on_reading_path(test_config):
    """Regression B (reading path): reading_min_occurrence can empty the list
    after words survive the known-vocab filter. The shared terminal helper must
    then say 'removed by active filters', NOT 'All words already in Anki!' —
    proving the filter-agnostic wording remains correct."""
    words = [_word("犬", 0), _word("猫", 1)]
    counts = collections.Counter({"犬": 1, "猫": 1})  # both hapax
    cfg = replace(test_config, reading_min_occurrence=2)  # drops every hapax → empty set

    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    presenter = MagicMock(spec=NullPresenter())
    proc = _make_processor(cfg, subtitle_parser=sp, presenter=presenter)

    result = proc.process_reading(_document([_unit(0), _unit(1)]))

    assert result.zero_cards_reason is ZeroCardsReason.FILTERED
    assert any(
        "removed by active filters" in str(c.args[0]).lower() for c in presenter.show_warning.call_args_list
    ), presenter.show_warning.call_args_list
    assert not any("already in anki" in str(c.args[0]).lower() for c in presenter.show_info.call_args_list)


def test_occurrence_counts_attached_for_curation(test_config):
    """4. attach_occurrence_counts effect visible to the curation callback."""
    words = [_word("犬", 0), _word("猫", 1)]
    counts = collections.Counter({"犬": 5, "猫": 2})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    proc = _make_processor(test_config, subtitle_parser=sp)

    seen = {}

    def curate(curated_words):
        for w in curated_words:
            seen[w.lemma] = w.occurrence_count
        return curated_words

    proc.process_reading(_document([_unit(0), _unit(1)]), curation_callback=curate)
    assert seen == {"犬": 5, "猫": 2}


def test_line_unknown_counts_attached_for_curation(test_config):
    """The curator sees the i+1 signal for every word it is offered."""
    words = [_word("犬", 0), _word("猫", 1)]
    line_index = [
        LineLemmas(
            line_text="犬の文",
            lemmas=frozenset({"犬", "猫"}),
            start_time=0.0,
            end_time=0.0,
            duration=0.0,
        ),
        LineLemmas(
            line_text="猫の文",
            lemmas=frozenset({"猫"}),
            start_time=1.0,
            end_time=1.0,
            duration=0.0,
        ),
    ]
    counts = collections.Counter({"犬": 1, "猫": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, line_index, counts)
    proc = _make_processor(test_config, subtitle_parser=sp)

    seen = {}

    def curate(curated_words):
        for w in curated_words:
            seen[w.lemma] = w.line_unknown_count
        return curated_words

    proc.process_reading(_document([_unit(0), _unit(1)]), curation_callback=curate)

    # 犬's line carries both unknowns; 猫's line carries only 猫 — an i+1 line.
    assert seen == {"犬": 2, "猫": 1}


def _on_unit(lemma: str, index: int, text: str) -> TokenizedWord:
    """A word whose sentence is its unit's card sentence, as parse_text_units gives it."""
    start = text.index(lemma)
    return replace(_word(lemma, index), sentence=text, surface_start=start, surface_end=start + len(lemma))


def test_a_curated_line_expansion_merges_the_neighbouring_units(test_config):
    """The --api callback's line_expansion: the merged sentence, the named unit's crop and location."""
    config = replace(test_config, crop_manga_to_text=True)
    page = ImageRef(Path("/pages/page01.png"))
    texts = ["前の吹き出し", "犬がいる", "次の吹き出し"]
    units = [
        ReadingUnit(text=t, index=i, location_label=f"p.{i + 1}", image_ref=page, block_box=(i, i, 10 + i, 10 + i))
        for i, t in enumerate(texts)
    ]
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(
        [_on_unit("犬", 1, "犬がいる")], None, collections.Counter({"犬": 1})
    )
    sp.reading_entries.return_value = [(float(i), float(i), t) for i, t in enumerate(texts)]
    anki = _make_anki_service()
    proc = _make_processor(config, subtitle_parser=sp, anki_service=anki)

    with patch(_IMG, return_value=Path("/tmp/reading_crop.jpg")) as prepare:
        proc.process_reading(
            _document(units), curation_callback=lambda words: [replace(words[0], line_expansion=(1, 1))]
        )

    sp.reading_entries.assert_called_once_with(units, subtitle_cleanup=False)
    [card] = anki.last_card_data
    assert card.word.sentence == "前の吹き出し 犬がいる 次の吹き出し"
    assert card.word.sentence[card.word.surface_start : card.word.surface_end] == "犬"
    assert prepare.call_args.kwargs["block_box"] == (1, 1, 11, 11)  # unit 1's crop, not unit 0's
    assert _sources(anki) == ["My Manga — vol01 @ p.2"]


def test_a_window_run_never_reads_the_entries(test_config):
    """The Word Curator stamps no expansion on a reading run: the fast path, as before."""
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning([_word("犬", 0)], None, collections.Counter({"犬": 1}))
    proc = _make_processor(test_config, subtitle_parser=sp)

    result = proc.process_reading(_document([_unit(0)]), curation_callback=lambda words: words)

    assert result.cards_created == 1
    sp.reading_entries.assert_not_called()


class _MakesWords:
    """A curation callback that makes its word itself, as the --api WordSelection does."""

    makes_words = True

    def __init__(self, made: TokenizedWord) -> None:
        self.made = made
        self.offered: list[list[TokenizedWord]] = []

    def __call__(self, words: list[TokenizedWord]) -> list[TokenizedWord]:
        self.offered.append(list(words))
        return [self.made]


@pytest.mark.parametrize("parsed", [[], [_word("稀", 0)]], ids=["empty-parse", "phase-2-leaves-nothing"])
def test_a_callback_that_makes_words_is_reached_when_nothing_is_left(test_config, parsed):
    config = replace(test_config, reading_min_occurrence=2)  # 稀 occurs once: phase 2 drops it
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(parsed, None, collections.Counter({"稀": 1}))
    anki = _make_anki_service()
    proc = _make_processor(config, subtitle_parser=sp, anki_service=anki)
    callback = _MakesWords(_word("犬", 1))

    result = proc.process_reading(_document([_unit(0), _unit(1)]), curation_callback=callback)

    assert callback.offered == [[]]
    assert result.cards_created == 1 and [c.word.lemma for c in anki.last_card_data] == ["犬"]
    assert _sources(anki) == ["My Manga — vol01 @ p.1"]


def test_without_makes_words_an_empty_run_still_ends_before_curation(test_config):
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning([], None, collections.Counter())
    proc = _make_processor(test_config, subtitle_parser=sp)
    offered = []

    proc.process_reading(_document([_unit(0)]), curation_callback=lambda words: offered.append(words) or words)

    assert offered == []


def test_the_api_overrides_name_the_source(test_config):
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning([_word("犬", 0)], None, collections.Counter({"犬": 1}))
    anki = _make_anki_service()
    stats = MagicMock()
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki, stats_service=stats)
    proc.process_reading(
        _document([_unit(0, label="p.1")]), series_name_override="Series", episode_name_override="Vol 2"
    )
    assert _sources(anki) == ["Series — Vol 2 @ p.1"]

    sp.parse_text_units.side_effect = _parse_returning([_word("犬", 0)], None, collections.Counter({"犬": 1}))
    proc.process_reading(
        _document([_unit(0, label="ch.3")], kind="book", episode="A Novel"), source_label_override="My Label"
    )
    assert _sources(anki) == ["My Label @ ch.3"]


def test_image_materialized_once_per_ref(test_config):
    """5. Shared page → one prepare_card_image call; each word gets the picture."""
    ref = ImageRef(Path("/pages/page01.png"))
    units = [_unit(0, image_ref=ref), _unit(1, image_ref=ref)]
    words = [_word("犬", 0), _word("猫", 1)]
    counts = collections.Counter({"犬": 1, "猫": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki)

    with patch(_IMG) as prep:
        prep.return_value = Path("/tmp/reading_abc.jpg")
        proc.process_reading(_document(units))

    assert prep.call_count == 1
    pics = {p.media.screenshot_filename for p in anki.last_card_data}
    assert pics == {"reading_abc.jpg"}


def test_unmapped_picture_skips_reading_image_materialization_and_media_request(test_config, tmp_path, monkeypatch):
    fields = dict(test_config.anki_fields)
    fields["picture"] = ""
    cfg = replace(test_config, anki_fields=fields)
    source = tmp_path / "page.png"
    Image.new("RGB", (2, 2), "white").save(source)
    word = _word("犬", 0)
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning([word], None, collections.Counter({"犬": 1}))
    anki = _make_anki_service()
    create_cards = anki.create_cards_batch.side_effect
    media_store = AnkiMediaStore(cfg)

    def _create_with_media_store(card_data, pc=None):
        media_store.store_batch(card_data)
        return create_cards(card_data, pc)

    anki.create_cards_batch.side_effect = _create_with_media_store
    proc = _make_processor(cfg, subtitle_parser=sp, anki_service=anki)
    monkeypatch.setenv("ANKI_MINER_KEEP_TEMP", "1")

    with patch("anki_miner.services._ankiconnect.requests.post") as media_request:
        result = proc.process_reading(_document([_unit(0, image_ref=ImageRef(source))]))

    assert result.cards_created == 1
    assert list(test_config.media_temp_folder.glob("run_*/images/*")) == []
    media_request.assert_not_called()


def test_cancel_during_image_loop_stops_further_prep(test_config):
    """Bug P5: cancel must be honored WITHIN the per-word image loop, not only
    after the whole (large mokuro) volume drains. Cancelling on the first page's
    materialization must break before the second word's page is prepared."""
    ref0 = ImageRef(Path("/pages/page00.png"))
    ref1 = ImageRef(Path("/pages/page01.png"))
    units = [_unit(0, image_ref=ref0), _unit(1, image_ref=ref1)]
    words = [_word("犬", 0), _word("猫", 1)]
    counts = collections.Counter({"犬": 1, "猫": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    proc = _make_processor(test_config, subtitle_parser=sp)

    def _prep_then_cancel(ref, images_dir, *_args):
        proc.cancel()
        return Path("/tmp/reading_x.jpg")

    with patch(_IMG, side_effect=_prep_then_cancel) as prep:
        res = proc.process_reading(_document(units))

    assert prep.call_count == 1  # second word's page never materialized
    assert not res.success


def test_cover_fanout_book(test_config):
    """5b. Book cover shared by every unit → every word carries the cover."""
    cover = ImageRef(Path("/book.epub"), "cover.jpg")
    units = [_unit(0, image_ref=cover), _unit(1, image_ref=cover), _unit(2, image_ref=cover)]
    words = [_word("春", 0), _word("夏", 1), _word("秋", 2)]
    counts = collections.Counter({"春": 1, "夏": 1, "秋": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki)

    with patch(_IMG) as prep:
        prep.return_value = Path("/tmp/reading_cover.jpg")
        proc.process_reading(_document(units, kind="book", episode="Novel", title="Novel"))

    assert prep.call_count == 1
    assert all(p.media.screenshot_filename == "reading_cover.jpg" for p in anki.last_card_data)
    assert len(anki.last_card_data) == 3


def test_unmatched_page_no_picture(test_config):
    """6. Word with image_ref=None → no picture, run completes."""
    units = [_unit(0, image_ref=None)]
    words = [_word("犬", 0)]
    counts = collections.Counter({"犬": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki)

    with patch(_IMG) as prep:
        res = proc.process_reading(_document(units))

    prep.assert_not_called()
    assert res.cards_created == 1
    assert anki.last_card_data[0].media.screenshot_filename is None


def test_unsafe_archive_warns_once_imageless(test_config):
    """7. Unsafe archive with 2 refs → one warning, no pictures, run completes."""
    archive = Path("/vol.cbz")
    units = [
        _unit(0, image_ref=ImageRef(archive, "p1.jpg")),
        _unit(1, image_ref=ImageRef(archive, "p2.jpg")),
    ]
    words = [_word("犬", 0), _word("猫", 1)]
    counts = collections.Counter({"犬": 1, "猫": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()
    presenter = MagicMock(name="Presenter")
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki, presenter=presenter)

    with patch(_IMG, side_effect=SetupError("unsafe zip")):
        res = proc.process_reading(_document(units))

    assert presenter.show_warning.call_count == 1
    assert res.cards_created == 2
    assert all(p.media.screenshot_filename is None for p in anki.last_card_data)


def test_undecodable_page_warns_once_imageless(test_config):
    """7b. An undecodable page (PIL UnidentifiedImageError) never aborts the
    volume: one warning, that word imageless, other pages still materialize."""
    bad = ImageRef(Path("/pages/bad.png"))
    good = ImageRef(Path("/pages/good.png"))
    units = [_unit(0, image_ref=bad), _unit(1, image_ref=good)]
    words = [_word("犬", 0), _word("猫", 1)]
    counts = collections.Counter({"犬": 1, "猫": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()
    presenter = MagicMock(name="Presenter")
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki, presenter=presenter)

    def _prep(ref, dest, *_args):
        if ref == bad:
            raise UnidentifiedImageError("boom")
        return Path("/tmp/reading_good.jpg")

    with patch(_IMG, side_effect=_prep):
        res = proc.process_reading(_document(units))

    assert presenter.show_warning.call_count == 1
    assert res.cards_created == 2
    by_lemma = {p.word.lemma: p.media.screenshot_filename for p in anki.last_card_data}
    assert by_lemma["犬"] is None  # undecodable page → no picture
    assert by_lemma["猫"] == "reading_good.jpg"  # the good page still materialized


def test_damaged_reading_image_skipped_rest_still_usable(test_config):
    bad = ImageRef(Path("/pages/bad.png"))
    good = ImageRef(Path("/pages/good.png"))
    units = [_unit(0, image_ref=bad), _unit(1, image_ref=good)]
    words = [_word("犬", 0), _word("猫", 1)]
    counts = collections.Counter({"犬": 1, "猫": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()
    presenter = MagicMock(name="Presenter")
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki, presenter=presenter)

    def _prep(ref, _dest, *_args):
        if ref == bad:
            raise NotImplementedError("unsupported compression")
        return Path("/tmp/reading_good.jpg")

    with patch(_IMG, side_effect=_prep):
        result = proc.process_reading(_document(units))

    assert result.cards_created == 2
    assert presenter.show_warning.call_count == 1
    by_lemma = {payload.word.lemma: payload.media.screenshot_filename for payload in anki.last_card_data}
    assert by_lemma == {"犬": None, "猫": "reading_good.jpg"}


def test_reading_image_memory_error_propagates(test_config):
    units = [_unit(0, image_ref=ImageRef(Path("/pages/page.png")))]
    words = [_word("犬", 0)]
    counts = collections.Counter({"犬": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=_make_anki_service())

    with patch(_IMG, side_effect=MemoryError("allocation failed")), pytest.raises(MemoryError):
        proc.process_reading(_document(units))


def test_corrupt_archive_warns_once_imageless(test_config):
    """7c. A corrupt archive (BadZipFile — NOT an OSError subclass) shared by 2
    refs → exactly one warning, all its words imageless, run completes."""
    archive = Path("/vol.cbz")
    units = [
        _unit(0, image_ref=ImageRef(archive, "p1.jpg")),
        _unit(1, image_ref=ImageRef(archive, "p2.jpg")),
    ]
    words = [_word("犬", 0), _word("猫", 1)]
    counts = collections.Counter({"犬": 1, "猫": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()
    presenter = MagicMock(name="Presenter")
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki, presenter=presenter)

    with patch(_IMG, side_effect=zipfile.BadZipFile("corrupt")) as prep:
        res = proc.process_reading(_document(units))

    assert prep.call_count == 1  # second ref short-circuits on failed_archives
    assert presenter.show_warning.call_count == 1
    assert res.cards_created == 2
    assert all(p.media.screenshot_filename is None for p in anki.last_card_data)


def test_unit_labels_hit_and_miss(test_config):
    """8. unit_labels hit → '@ p.42'; miss (synthetic start_time) → timestamp fallback."""
    units = [_unit(0, label="p.42")]  # only index 0 has a label
    words = [_word("犬", 0), _word("猫", 999)]  # 猫 has no matching unit
    counts = collections.Counter({"犬": 1, "猫": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki)

    proc.process_reading(_document(units))

    by_lemma = {p.word.lemma: p.extra_fields["source"] for p in anki.last_card_data}
    assert by_lemma["犬"] == "My Manga — vol01 @ p.42"
    assert by_lemma["猫"] == f"My Manga — vol01 @ {_format_timestamp(999.0)}"


def test_expression_audio_after_images(test_config):
    """9. Expression audio fetched after images, band consumed when active."""
    cfg = replace(test_config, anki_fields={**dict(test_config.anki_fields), "expression_audio": "ExprAudio"})
    units = [_unit(0, image_ref=ImageRef(Path("/p0.png"))), _unit(1, image_ref=ImageRef(Path("/p1.png")))]
    words = [_word("犬", 0), _word("猫", 1)]
    counts = collections.Counter({"犬": 1, "猫": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    order: list[str] = []
    fetcher = MagicMock(name="AudioFetcher")
    fetcher.stats.return_value = {}
    fetcher.fetch_candidates.side_effect = lambda cands, cancelled_check=None: order.append("fetch") or None
    proc = _make_processor(cfg, subtitle_parser=sp, expression_audio_fetcher=fetcher)
    assert proc._audio_stage.expression_audio_active is True

    def _prep(ref, dest, *_args):
        order.append("prep")
        return Path("/tmp/reading_x.jpg")

    rec = _RecordingProgress()
    with patch(_IMG, side_effect=_prep):
        proc.process_reading(_document(units), progress_callback=rec)

    assert fetcher.fetch_candidates.call_count == 2  # once per word
    assert order == ["prep", "prep", "fetch", "fetch"]  # every image before any audio
    assert rec.stages == READING_STAGES


def test_note_ids_reset_at_run_start(test_config):
    """10. Stale note IDs from a prior run don't leak into a mid-run failure."""
    words = [_word("犬", 0)]
    counts = collections.Counter({"犬": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()
    anki.last_created_note_ids = [999]  # stale from a previous run
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki)
    # Fail in phase 4, before any card is created (override the helper default).
    proc.definition_service.get_definitions_batch.side_effect = AnkiMinerException("phase4 boom")

    with patch(_IMG):
        res = proc.process_reading(_document([_unit(0)]))

    assert res.card_ids == []  # not [999]
    assert res.cards_created == 0


@pytest.mark.parametrize("glossary", [True, False])
def test_every_stage_is_announced_once_in_order(test_config, glossary):
    """11. The five stages are announced exactly once each, in order.

    The optional glossary lookup lives *inside* stage 4 and does not add a
    stage: the pipeline is five stages long whatever the field mapping, so the
    denominator the user sees cannot silently change between runs.
    """
    fields = dict(test_config.anki_fields)
    if glossary:
        fields["glossary"] = "Glossary"
    cfg = replace(test_config, anki_fields=fields)
    words = [_word("犬", 0), _word("猫", 1), _word("鳥", 2)]
    counts = collections.Counter({"犬": 1, "猫": 1, "鳥": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    proc = _make_processor(cfg, subtitle_parser=sp)

    rec = _RecordingProgress()
    with patch(_IMG) as prep:
        prep.return_value = Path("/tmp/reading_p.jpg")
        proc.process_reading(_document([_unit(0), _unit(1), _unit(2)]), progress_callback=rec)

    assert rec.stages == READING_STAGES


def test_within_stage_counts_never_exceed_their_declared_total(test_config):
    """11a. Every count is a real position inside its own stage's own total."""
    words = [_word("犬", 0), _word("猫", 1), _word("鳥", 2)]
    counts = collections.Counter({"犬": 1, "猫": 1, "鳥": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    proc = _make_processor(test_config, subtitle_parser=sp)

    rec = _RecordingProgress()
    with patch(_IMG) as prep:
        prep.return_value = Path("/tmp/reading_p.jpg")
        proc.process_reading(_document([_unit(0), _unit(1), _unit(2)]), progress_callback=rec)

    assert rec.starts  # every reporting stage declares its own denominator
    assert all(total == len(words) for total, _ in rec.starts)
    assert rec.counts and max(rec.counts) <= len(words)


def test_text_only_document_still_declares_the_image_stage(test_config):
    """11b. A text-only volume announces stage 3 with a real total of zero work."""
    units = [_unit(0, image_ref=None), _unit(1, image_ref=None)]
    words = [_word("犬", 0), _word("猫", 1)]
    counts = collections.Counter({"犬": 1, "猫": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    proc = _make_processor(test_config, subtitle_parser=sp)

    rec = _RecordingProgress()
    with patch(_IMG) as prep:
        proc.process_reading(_document(units), progress_callback=rec)

    prep.assert_not_called()
    assert rec.stages == READING_STAGES
    assert (len(words), "Preparing page images") in rec.starts


def test_book_image_stage_strings(test_config):
    """T2. Book document → 'card images' wording at all three image-stage sites."""
    units = [_unit(0, image_ref=ImageRef(Path("/book.epub"), "cover.jpg"))]
    words = [_word("犬", 0)]
    counts = collections.Counter({"犬": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    presenter = MagicMock(name="Presenter")
    proc = _make_processor(test_config, subtitle_parser=sp, presenter=presenter)

    rec = _RecordingProgress()
    with patch(_IMG) as prep:
        prep.return_value = Path("/tmp/reading_cover.jpg")
        proc.process_reading(
            _document(units, kind="book", episode="Novel", title="Novel"),
            progress_callback=rec,
        )

    stages = [c.args for c in presenter.show_stage.call_args_list]
    assert (3, 5, "Preparing card images") in stages  # stage announcement
    assert rec.start_descs[:2] == ["Parsing text", "Preparing card images"]  # on_start desc
    assert f"Card image: {words[0].mined_form}" in rec.progress_descs  # per-word
    # No manga wording leaks into a book run.
    assert (3, 5, "Preparing page images") not in stages
    assert "Preparing page images" not in rec.start_descs
    assert "Page image: 犬" not in rec.progress_descs


def test_manga_image_stage_strings_unchanged(test_config):
    """T2. Manga document keeps 'page images' wording (regression guard)."""
    units = [_unit(0, image_ref=ImageRef(Path("/vol.cbz"), "p1.jpg"))]
    words = [_word("犬", 0)]
    counts = collections.Counter({"犬": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    presenter = MagicMock(name="Presenter")
    proc = _make_processor(test_config, subtitle_parser=sp, presenter=presenter)

    rec = _RecordingProgress()
    with patch(_IMG) as prep:
        prep.return_value = Path("/tmp/reading_p.jpg")
        proc.process_reading(_document(units, kind="manga"), progress_callback=rec)

    stages = [c.args for c in presenter.show_stage.call_args_list]
    assert (3, 5, "Preparing page images") in stages  # stage announcement
    assert rec.start_descs[:2] == ["Parsing text", "Preparing page images"]  # on_start desc
    assert f"Page image: {words[0].mined_form}" in rec.progress_descs  # per-word
    assert "Card image: 犬" not in rec.progress_descs


def test_book_stages_match_manga(test_config):
    """T2. Book run announces the same stages as manga — the change is label-only."""
    words = [_word("犬", 0), _word("猫", 1), _word("鳥", 2)]
    counts = collections.Counter({"犬": 1, "猫": 1, "鳥": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    proc = _make_processor(test_config, subtitle_parser=sp)

    rec = _RecordingProgress()
    with patch(_IMG) as prep:
        prep.return_value = Path("/tmp/reading_p.jpg")
        proc.process_reading(
            _document([_unit(0), _unit(1), _unit(2)], kind="book", episode="Novel", title="Novel"),
            progress_callback=rec,
        )

    # Identical stage structure to manga (test 11), with only stage 3 reworded.
    assert rec.stages == [s if s[0] != 3 else (3, 5, "Preparing card images") for s in READING_STAGES]


def test_warnings_emitted_before_phase1(test_config):
    """12. Each document.warnings entry surfaced via presenter.show_warning up front."""
    words = [_word("犬", 0)]
    counts = collections.Counter({"犬": 1})
    order: list[str] = []
    sp = MagicMock()

    def _parse(units, want_line_index, *, subtitle_cleanup=False, on_progress=None, cancel_check=None):
        order.append("parse")
        return (list(words), None, counts)

    sp.parse_text_units.side_effect = _parse
    presenter = MagicMock(name="Presenter")
    presenter.show_warning.side_effect = lambda msg: order.append(f"warn:{msg}")
    proc = _make_processor(test_config, subtitle_parser=sp, presenter=presenter)

    with patch(_IMG):
        proc.process_reading(_document([_unit(0)], warnings=["text-only volume", "unusable cover"]))

    assert order[:2] == ["warn:text-only volume", "warn:unusable cover"]
    assert order.index("parse") > 1  # both warnings drained before parsing


def test_stats_records_document_identity(test_config):
    """13. _record_session records the document's series/episode."""
    words = [_word("犬", 0)]
    counts = collections.Counter({"犬": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    stats = MagicMock(name="StatsService")
    stats.is_available.return_value = True
    proc = _make_processor(test_config, subtitle_parser=sp, stats_service=stats)

    with patch(_IMG):
        proc.process_reading(_document([_unit(0)], series="ShowX", episode="ep07"))

    session = stats.record_session.call_args.args[0]
    assert session.series_name == "ShowX"
    assert session.episode_name == "ep07"


def test_source_label_manga_vs_book(test_config):
    """14. Manga → sanitized 'series — episode'; book → episode (title) only."""
    words = [_word("犬", 0)]
    counts = collections.Counter({"犬": 1})

    sp_m = MagicMock()
    sp_m.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki_m = _make_anki_service()
    _make_processor(test_config, subtitle_parser=sp_m, anki_service=anki_m).process_reading(
        _document([_unit(0, label="p.1")], kind="manga", series="My Show", episode="vol02 [JA]-Grp")
    )
    # sanitize_source_label strips the trailing *arr metadata block.
    assert _sources(anki_m)[0] == "My Show — vol02 @ p.1"

    sp_b = MagicMock()
    sp_b.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki_b = _make_anki_service()
    _make_processor(test_config, subtitle_parser=sp_b, anki_service=anki_b).process_reading(
        _document([_unit(0, label="ch.3")], kind="book", series="ignored", episode="A Fine Novel", title="A Fine Novel")
    )
    assert _sources(anki_b)[0] == "A Fine Novel @ ch.3"


def test_subtitle_kind_locks_label_and_image_wording(test_config):
    """14b. Subtitle document → 'Series — Episode @ m:ss' source (manga-style
    label) but book-style 'card images' wording — locks BOTH kind switches."""
    words = [_word("犬", 0)]
    counts = collections.Counter({"犬": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()
    presenter = MagicMock(name="Presenter")
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki, presenter=presenter)

    rec = _RecordingProgress()
    with patch(_IMG) as prep:
        proc.process_reading(
            _document(
                [_unit(0, label="1:23", image_ref=None)],
                kind="subtitle",
                series="MyShow",
                episode="Ep01",
                title="Ep01",
            ),
            progress_callback=rec,
        )

    prep.assert_not_called()
    # Source label: series-prefixed like manga, with the cue-time unit label.
    assert _sources(anki)[0] == "MyShow — Ep01 @ 1:23"
    # Image-stage wording: book-style, never manga's "page images".
    stages = [c.args for c in presenter.show_stage.call_args_list]
    assert (3, 5, "Preparing card images") in stages
    assert rec.start_descs[:2] == ["Parsing text", "Preparing card images"]
    assert (3, 5, "Preparing page images") not in stages
    assert "Preparing page images" not in rec.start_descs


@pytest.mark.parametrize(
    ("delivery", "expected_status", "expected_ids"),
    [
        ("written", "success", [111]),
        ("duplicate", "success", []),
        ("all_blocked", "failed", []),
        ("write_failed", "failed", [222]),
        ("ambiguous_null", "failed", [333]),
    ],
)
def test_reading_target_conflicts_dont_erase_confirmed_delivery(
    test_config,
    tmp_path,
    monkeypatch,
    caplog,
    delivery,
    expected_status,
    expected_ids,
):
    from anki_miner.gui.workers.reading_queue_worker import ReadingQueueWorker
    from anki_miner.models.learning_candidate import LearningCandidate
    from anki_miner.models.mining_queue import ReadyItemStatus
    from anki_miner.models.processing import MiningOutcome, classify_result
    from anki_miner.models.reading import ReadingSourceRef
    from anki_miner.models.reading_queue import ReadingQueueItem

    config = replace(test_config, language="de", output_mode="anki_only")
    words = [_word("aufpassen", 0, pos="VERB")]
    if delivery != "all_blocked":
        words.append(_word("lernen", 1, pos="VERB"))
    if delivery == "ambiguous_null":
        words.append(_word("lesen", 2, pos="VERB"))
    parser = MagicMock()
    parser.parse_text_units.return_value = (words, None, collections.Counter(word.lemma for word in words))
    anki = _make_anki_service()
    presenter = MagicMock()
    processor = _make_processor(config, subtitle_parser=parser, presenter=presenter, anki_service=anki)

    def fake_handoff(ctx, *_args):
        ctx.learning_candidates = [
            LearningCandidate(
                "phrase",
                "aufpassen",
                "aufpassen",
                "fixed_expression",
                source_sentence="Du musst aufpassen.",
                curation_state="accepted",
            )
        ]
        return PostCurationHandoffDecision(output_mode="anki_only")

    def create(card_data, _progress=None):
        assert [payload.word.mined_form for payload in card_data] == (
            [] if delivery == "all_blocked" else ["lernen", "lesen"] if delivery == "ambiguous_null" else ["lernen"]
        )
        if delivery in {"duplicate", "ambiguous_null"}:
            anki.last_skipped_duplicates = 1
            anki.last_not_created = {"lernen": "duplicate" if delivery == "duplicate" else "refused"}
        if delivery == "write_failed":
            anki.last_created_note_ids = [222]
            anki.anki_write_state = AnkiWriteState.NOTE_WRITE_CONFIRMED
            raise AnkiMinerException("write failed after a confirmed note")
        anki.last_created_note_ids = expected_ids
        if expected_ids:
            anki.anki_write_state = AnkiWriteState.NOTE_WRITE_CONFIRMED
        return expected_ids

    monkeypatch.setattr(processor, "_reading_handoff", fake_handoff)
    anki.create_cards_batch.side_effect = create
    with caplog.at_level("INFO"):
        result = processor.process_reading(
            _document([_unit(i) for i in range(len(words))], kind="book"),
            handoff_callback=lambda _ctx: PostCurationHandoffDecision(output_mode="anki_only"),
        )

    assert result.card_ids == expected_ids and result.cards_created == len(expected_ids)
    if expected_ids:
        assert result.anki_write_state is AnkiWriteState.NOTE_WRITE_CONFIRMED
        assert not result.auto_retry_eligible
    assert classify_result(result) is MiningOutcome(expected_status)
    assert result.anki_conflict_targets == ("aufpassen",)
    messages = [str(call.args[0]) for call in presenter.show_warning.call_args_list]
    assert sum("aufpassen" in msg and "skipped Anki write" in msg for msg in messages) == 1
    assert f"outcome={expected_status}" in caplog.text
    if delivery == "all_blocked":
        assert "skipped Anki write" in result.errors[0]
    if delivery == "write_failed":
        assert "write failed after a confirmed note" in result.errors
        assert not result.auto_retry_eligible

    if delivery == "ambiguous_null":
        assert "Anki did not confirm writing 1 submitted note(s)." in result.errors

    item = ReadingQueueItem(ReadingSourceRef("markdown", path=tmp_path / "book.md"), "Book", "markdown")
    worker = ReadingQueueWorker(processor, config, [item], None)
    worker._record_result(0, item, result)
    assert item.status is (ReadyItemStatus.COMPLETED if expected_status == "success" else ReadyItemStatus.ERROR)
    assert item.cards_created == len(expected_ids)


def test_partial_failure_carries_partial_ids(test_config):
    """16. Exception mid-phase-5 with partial ids → _partial_failure_result path."""
    words = [_word("犬", 0)]
    counts = collections.Counter({"犬": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()

    def _boom(card_data, pc=None):
        anki.last_created_note_ids = [1, 2]  # partial batch landed before failure
        raise AnkiMinerException("card creation failed")

    anki.create_cards_batch.side_effect = _boom
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki)

    with patch(_IMG):
        res = proc.process_reading(_document([_unit(0)]))

    assert res.card_ids == [1, 2]
    assert res.cards_created == 2
    assert not res.success  # errors recorded


# --------------------------------------------------------------------------- #
# Sentence TTS (reading-only sentence audio)
# --------------------------------------------------------------------------- #
def _tts_config(test_config, **overrides):
    """test_config with sentence TTS switched on (master flag)."""
    return replace(test_config, reading_tts_enabled=True, **overrides)


def _make_sentence_fetcher(path: Path | None = Path("/tmp/tts/sentencetts_google_abc.mp3")):
    fetcher = MagicMock(name="SentenceFetcher")
    fetcher.fetch.side_effect = lambda sentence, cancelled_check=None: path
    fetcher.stats.return_value = {}
    return fetcher


class TestReadingSentenceTts:
    def test_gate_default_off_fetcher_never_called(self, test_config):
        """Default config (master OFF) never touches the fetcher; bands unchanged."""
        words = [_word("犬", 0)]
        counts = collections.Counter({"犬": 1})
        sp = MagicMock()
        sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
        fetcher = _make_sentence_fetcher()
        proc = _make_processor(test_config, subtitle_parser=sp, sentence_audio_fetcher=fetcher)
        assert proc._reading_tts_active is False

        rec = _RecordingProgress()
        with patch(_IMG):
            proc.process_reading(_document([_unit(0)]), progress_callback=rec)

        fetcher.fetch.assert_not_called()
        # An inactive optional sub-stage changes no stage count: the pipeline is
        # five stages long regardless of which optional work is switched on.
        assert rec.stages == READING_STAGES

    def test_gate_matrix(self, test_config):
        """Gate inactive when: master off / audio unmapped / both providers off / no fetcher."""
        fetcher = _make_sentence_fetcher()
        # master off
        proc = _make_processor(test_config, sentence_audio_fetcher=fetcher)
        assert proc._reading_tts_active is False
        # audio field unmapped
        cfg = _tts_config(test_config, anki_fields={**dict(test_config.anki_fields), "audio": ""})
        assert _make_processor(cfg, sentence_audio_fetcher=fetcher)._reading_tts_active is False
        # both providers off
        cfg = _tts_config(test_config, reading_tts_google_enabled=False, reading_tts_papago_enabled=False)
        assert _make_processor(cfg, sentence_audio_fetcher=fetcher)._reading_tts_active is False
        # fetcher missing
        assert _make_processor(_tts_config(test_config))._reading_tts_active is False
        # fully on
        assert _make_processor(_tts_config(test_config), sentence_audio_fetcher=fetcher)._reading_tts_active is True

    def test_sentence_audio_after_expression_audio(self, test_config):
        """TTS runs after images AND after expression audio; progress monotonic to 100."""
        cfg = _tts_config(
            test_config,
            anki_fields={**dict(test_config.anki_fields), "expression_audio": "ExprAudio"},
        )
        units = [_unit(0, image_ref=ImageRef(Path("/p0.png"))), _unit(1, image_ref=ImageRef(Path("/p1.png")))]
        words = [_word("犬", 0), _word("猫", 1)]
        counts = collections.Counter({"犬": 1, "猫": 1})
        sp = MagicMock()
        sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
        order: list[str] = []
        expr = MagicMock(name="ExprFetcher")
        expr.stats.return_value = {}
        expr.fetch_candidates.side_effect = lambda cands, cancelled_check=None: order.append("expr") or None
        tts = MagicMock(name="SentenceFetcher")
        tts.stats.return_value = {}
        tts.fetch.side_effect = lambda sentence, cancelled_check=None: order.append("tts") or None
        proc = _make_processor(cfg, subtitle_parser=sp, expression_audio_fetcher=expr, sentence_audio_fetcher=tts)

        rec = _RecordingProgress()
        with patch(_IMG, side_effect=lambda ref, dest, *_args: order.append("prep") or Path("/tmp/reading_x.jpg")):
            proc.process_reading(_document(units), progress_callback=rec)

        assert order == ["prep", "prep", "expr", "expr", "tts", "tts"]
        assert rec.stages == READING_STAGES

    def test_sentence_audio_sets_media_fields(self, test_config, tmp_path):
        """A fetch hit lands on media.audio_path/audio_filename; cards carry it."""
        mp3 = tmp_path / "sentencetts_google_deadbeef.mp3"
        mp3.write_bytes(b"ID3")
        words = [_word("犬", 0)]
        counts = collections.Counter({"犬": 1})
        sp = MagicMock()
        sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
        anki = _make_anki_service()
        fetcher = _make_sentence_fetcher(mp3)
        proc = _make_processor(
            _tts_config(test_config), subtitle_parser=sp, anki_service=anki, sentence_audio_fetcher=fetcher
        )

        with patch(_IMG):
            res = proc.process_reading(_document([_unit(0)]))

        assert res.cards_created == 1
        payload = anki.last_card_data[0]
        assert payload.media.audio_path == mp3
        assert payload.media.audio_filename == mp3.name

    def test_sentence_audio_failure_leaves_fields_none_cards_still_created(self, test_config):
        words = [_word("犬", 0)]
        counts = collections.Counter({"犬": 1})
        sp = MagicMock()
        sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
        anki = _make_anki_service()
        fetcher = _make_sentence_fetcher(None)
        proc = _make_processor(
            _tts_config(test_config), subtitle_parser=sp, anki_service=anki, sentence_audio_fetcher=fetcher
        )

        with patch(_IMG):
            res = proc.process_reading(_document([_unit(0)]))

        assert res.cards_created == 1
        payload = anki.last_card_data[0]
        assert payload.media.audio_path is None
        assert payload.media.audio_filename is None

    def test_dedup_one_fetch_per_unique_sentence(self, test_config, tmp_path):
        """Words sharing a sentence trigger ONE synthesis; both cards share the file."""
        mp3 = tmp_path / "sentencetts_google_cafe.mp3"
        mp3.write_bytes(b"ID3")
        shared = "犬と猫の文"
        w1 = replace(_word("犬", 0), sentence=shared)
        w2 = replace(_word("猫", 0), sentence=shared)
        counts = collections.Counter({"犬": 1, "猫": 1})
        sp = MagicMock()
        sp.parse_text_units.side_effect = _parse_returning([w1, w2], None, counts)
        anki = _make_anki_service()
        fetcher = _make_sentence_fetcher(mp3)
        # deduplicate_sentences would collapse the pair in phase 2 before TTS
        # ever sees it; disable so BOTH words reach phase 3' sharing a sentence.
        cfg = _tts_config(test_config, deduplicate_sentences=False)
        proc = _make_processor(cfg, subtitle_parser=sp, anki_service=anki, sentence_audio_fetcher=fetcher)

        with patch(_IMG):
            proc.process_reading(_document([_unit(0)]))

        assert fetcher.fetch.call_count == 1
        assert [p.media.audio_filename for p in anki.last_card_data] == [mp3.name, mp3.name]

    def test_dedup_memoizes_failures(self, test_config):
        """A failing shared sentence is fetched once, not re-hammered."""
        shared = "共有の文"
        w1 = replace(_word("犬", 0), sentence=shared)
        w2 = replace(_word("猫", 0), sentence=shared)
        counts = collections.Counter({"犬": 1, "猫": 1})
        sp = MagicMock()
        sp.parse_text_units.side_effect = _parse_returning([w1, w2], None, counts)
        fetcher = _make_sentence_fetcher(None)
        cfg = _tts_config(test_config, deduplicate_sentences=False)
        proc = _make_processor(cfg, subtitle_parser=sp, sentence_audio_fetcher=fetcher)

        with patch(_IMG):
            proc.process_reading(_document([_unit(0)]))

        assert fetcher.fetch.call_count == 1

    def test_empty_sentence_skipped_still_ticks_progress(self, test_config):
        w = replace(_word("犬", 0), sentence="   ")
        counts = collections.Counter({"犬": 1})
        sp = MagicMock()
        sp.parse_text_units.side_effect = _parse_returning([w], None, counts)
        fetcher = _make_sentence_fetcher()
        proc = _make_processor(_tts_config(test_config), subtitle_parser=sp, sentence_audio_fetcher=fetcher)

        rec = _RecordingProgress()
        with patch(_IMG):
            res = proc.process_reading(_document([_unit(0)]), progress_callback=rec)

        fetcher.fetch.assert_not_called()
        assert res.cards_created == 1
        # The skipped sentence still ticks its sub-operation's true count, so
        # the TTS pass does not silently under-report how far it got.
        assert rec.stages == READING_STAGES
        assert (1, "Generating sentence audio") in rec.starts

    def test_band_consumed_when_zero_words(self, test_config):
        """Active gate + zero mineable words: band still consumed, progress sane."""
        counts: collections.Counter = collections.Counter()
        sp = MagicMock()
        sp.parse_text_units.side_effect = _parse_returning([], None, counts)
        fetcher = _make_sentence_fetcher()
        proc = _make_processor(_tts_config(test_config), subtitle_parser=sp, sentence_audio_fetcher=fetcher)

        rec = _RecordingProgress()
        with patch(_IMG):
            res = proc.process_reading(_document([_unit(0)]), progress_callback=rec)

        fetcher.fetch.assert_not_called()
        assert res.cards_created == 0

    def test_cancellation_mid_loop_completes_band(self, test_config):
        """Cancel during the TTS loop: on_complete fires, run reports cancelled."""
        words = [_word("犬", 0), _word("猫", 1)]
        counts = collections.Counter({"犬": 1, "猫": 1})
        sp = MagicMock()
        sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
        fetcher = MagicMock(name="SentenceFetcher")
        fetcher.stats.return_value = {}
        proc = _make_processor(_tts_config(test_config), subtitle_parser=sp, sentence_audio_fetcher=fetcher)

        def _fetch_and_cancel(sentence, cancelled_check=None):
            proc.cancel()
            return None

        fetcher.fetch.side_effect = _fetch_and_cancel

        with patch(_IMG):
            res = proc.process_reading(_document([_unit(0), _unit(1)]))

        assert fetcher.fetch.call_count == 1  # second word never fetched
        assert res.cards_created == 0
        assert not res.success

    def test_tts_reads_post_phase2_sentence(self, test_config):
        """Invariant: TTS synthesizes the FINAL word.sentence (post i+1/curation swap)."""
        cfg = _tts_config(test_config, use_i_plus_one_filter=True)
        words = [_word("犬", 0)]
        counts = collections.Counter({"犬": 1})
        sp = MagicMock()
        sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
        fetched: list[str] = []
        fetcher = MagicMock(name="SentenceFetcher")
        fetcher.stats.return_value = {}
        fetcher.fetch.side_effect = lambda sentence, cancelled_check=None: fetched.append(sentence) or None
        proc = _make_processor(cfg, subtitle_parser=sp, sentence_audio_fetcher=fetcher)
        # Simulate the i+1 swap re-stamping the card sentence in phase 2.
        swapped = replace(words[0], sentence="i+1で入れ替えた文")
        proc.word_filter.filter_i_plus_one = MagicMock(return_value=[swapped])

        with patch(_IMG):
            proc.process_reading(_document([_unit(0)]))

        assert fetched == ["i+1で入れ替えた文"]

    def test_aggregated_summary_counts_unique_sentences(self, test_config):
        """Info line reports hits/unique-sentences; warning uses len(memo) denominator."""
        shared = "共有の文"
        w1 = replace(_word("犬", 0), sentence=shared)
        w2 = replace(_word("猫", 0), sentence=shared)
        w3 = _word("鳥", 1)
        counts = collections.Counter({"犬": 1, "猫": 1, "鳥": 1})
        sp = MagicMock()
        sp.parse_text_units.side_effect = _parse_returning([w1, w2, w3], None, counts)
        presenter = MagicMock(name="Presenter")
        fetcher = MagicMock(name="SentenceFetcher")
        # Both unique sentences fail with connection errors -> dominant cause. The
        # tally is lifetime-cumulative: the stage diffs it against its start.
        tally = {"ssl": 0, "connection": 0, "timeout": 0, "http_status": 0, "non_audio": 0}

        def _fail(sentence, cancelled_check=None):
            tally["connection"] += 1

        fetcher.fetch.side_effect = _fail
        fetcher.stats.side_effect = lambda: dict(tally)
        cfg = _tts_config(test_config, deduplicate_sentences=False)
        proc = _make_processor(cfg, subtitle_parser=sp, presenter=presenter, sentence_audio_fetcher=fetcher)

        with patch(_IMG):
            proc.process_reading(_document([_unit(0), _unit(1)]))

        infos = [c.args[0] for c in presenter.show_info.call_args_list]
        assert "Sentence audio: 0/2 sentences" in infos  # unique sentences, not 3 words
        warnings = [c.args[0] for c in presenter.show_warning.call_args_list]
        assert any("Sentence-audio TTS connection" in w for w in warnings)


class TestReadingAnkiWriteProvenance:
    """D30 on the reading path: it shares ``_run_pipeline``'s stamping funnel,
    so the same three answers must reach a reading result."""

    @staticmethod
    def _transient() -> AnkiConnectionError:
        try:
            try:
                raise requests.exceptions.ConnectionError("reset by peer")
            except requests.exceptions.ConnectionError as cause:
                raise AnkiConnectionError("Cannot connect to AnkiConnect. Is Anki running?") from cause
        except AnkiConnectionError as exc:
            return exc

    def _run(self, test_config, anki):
        words = [_word("犬", 0), _word("猫", 1)]
        counts = collections.Counter({"犬": 1, "猫": 1})
        sp = MagicMock(name="SubtitleParser")
        sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
        proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki)
        return proc, proc.process_reading(_document([_unit(0), _unit(1)]))

    def test_successful_volume_carries_the_confirmation(self, test_config):
        anki = _make_anki_service()

        def _create(card_data, pc=None):
            anki.anki_write_state = AnkiWriteState.NOTE_WRITE_CONFIRMED
            anki.last_created_note_ids = [1, 2]
            return [1, 2]

        anki.create_cards_batch.side_effect = _create

        _, result = self._run(test_config, anki)

        assert result.cards_created == 2
        assert result.anki_write_state is AnkiWriteState.NOTE_WRITE_CONFIRMED
        assert result.auto_retry_eligible is False

    def test_transient_failure_before_anki_is_auto_retryable(self, test_config):
        anki = _make_anki_service()
        sp = MagicMock(name="SubtitleParser")
        sp.parse_text_units.side_effect = self._transient()
        proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki)

        result = proc.process_reading(_document([_unit(0)]))

        assert result.success is False
        assert result.failure_is_transient is True
        assert result.anki_write_state is AnkiWriteState.NO_NOTE_WRITE
        assert result.auto_retry_eligible is True

    def test_transient_failure_mid_write_keeps_partial_ids_and_blocks_retry(self, test_config):
        anki = _make_anki_service()
        transient = self._transient()

        def _create(card_data, pc=None):
            anki.anki_write_state = AnkiWriteState.NOTE_WRITE_UNCERTAIN
            anki.last_created_note_ids = [7]
            raise transient

        anki.create_cards_batch.side_effect = _create

        _, result = self._run(test_config, anki)

        assert result.card_ids == [7]
        assert result.failure_is_transient is True
        assert result.anki_write_state is AnkiWriteState.NOTE_WRITE_UNCERTAIN
        assert result.auto_retry_eligible is False

    def test_next_volume_resets_state_before_preflight(self, test_config):
        """Folder runs reuse one AnkiService: volume two must not inherit
        volume one's confirmed write."""
        anki = _make_anki_service()

        def _create(card_data, pc=None):
            anki.anki_write_state = AnkiWriteState.NOTE_WRITE_CONFIRMED
            return [1, 2]

        anki.create_cards_batch.side_effect = _create
        proc, first = self._run(test_config, anki)
        assert first.anki_write_state is AnkiWriteState.NOTE_WRITE_CONFIRMED

        anki.verify_card_target.side_effect = SetupError("note type is missing a field")
        with pytest.raises(SetupError):
            proc.process_reading(_document([_unit(0)]))

        assert anki.anki_write_state is AnkiWriteState.NO_NOTE_WRITE


def test_reading_export_only_writes_native_records_without_media_or_anki_mutation(test_config, tmp_path):
    words = [_word("犬", 4), _word("猫", 4)]
    parser = MagicMock(name="SubtitleParser")
    parser.parse_text_units.side_effect = _parse_returning(words, None, collections.Counter({"犬": 1, "猫": 1}))
    anki = _make_anki_service()
    anki.get_existing_vocabulary.return_value = {"猫"}
    config = replace(
        test_config,
        output_mode="export_only",
        use_known_words_db=True,
        known_from_reviewed_cards=True,
        rich_export_format="json",
        rich_export_path=tmp_path / "reading.json",
    )
    proc = _make_processor(config, subtitle_parser=parser, anki_service=anki)
    known_word_db = MagicMock(name="KnownWordDB")
    known_word_db.is_available.return_value = True
    known_word_db.get_words_by_source.return_value = set()
    known_word_db.get_known_words.return_value = set()
    known_word_db.get_reviewed_words.return_value = set()
    proc.known_word_db = known_word_db

    with patch.object(proc, "_phase3_reading_media", side_effect=AssertionError("media must be skipped")):
        result = proc.process_reading(_document([_unit(4, label="p.42")]))

    records = json.loads(config.rich_export_path.read_text(encoding="utf-8"))["records"]
    assert result.exported_count == 1
    assert result.export_path == str(config.rich_export_path)
    assert records[0]["expression"] == "犬"
    assert records[0]["source"] == "My Manga — vol01 @ p.42"
    assert records[0]["episode"] == "vol01"
    assert records[0]["cue_start"] is None and records[0]["cue_end"] is None
    anki.create_cards_batch.assert_not_called()
    anki.upload_media.assert_not_called()
    proc.media_extractor.extract_media_batch.assert_not_called()
    anki.get_existing_vocabulary.assert_called()
    known_word_db.sync_with_anki.assert_not_called()
    known_word_db.mark_reviewed.assert_not_called()


def test_empty_reading_export_only_does_not_create_anki_notes(test_config, tmp_path):
    parser = MagicMock(name="SubtitleParser")
    parser.parse_text_units.side_effect = _parse_returning([], None, collections.Counter())
    anki = _make_anki_service()
    config = replace(
        test_config,
        output_mode="export_only",
        rich_export_format="json",
        rich_export_path=tmp_path / "empty.json",
    )
    proc = _make_processor(config, subtitle_parser=parser, anki_service=anki)

    with patch.object(proc, "_phase3_reading_media", side_effect=AssertionError("media must be skipped")):
        result = proc.process_reading(_document([_unit(0)]))

    assert result.exported_count == 0
    assert json.loads(config.rich_export_path.read_text(encoding="utf-8"))["records"] == []
    anki.create_cards_batch.assert_not_called()
    anki.upload_media.assert_not_called()


def test_reading_anki_and_export_preserves_file_when_anki_preflight_is_offline(test_config, tmp_path):
    word = _word("犬", 0)
    parser = MagicMock(name="SubtitleParser")
    parser.parse_text_units.side_effect = _parse_returning([word], None, collections.Counter({"犬": 1}))
    anki = _make_anki_service()
    anki.verify_card_target.side_effect = AnkiConnectionError("offline")
    config = replace(
        test_config,
        output_mode="anki_and_export",
        rich_export_format="json",
        rich_export_path=tmp_path / "reading.json",
    )
    proc = _make_processor(config, subtitle_parser=parser, anki_service=anki)

    with patch.object(proc, "_phase3_reading_media", side_effect=AssertionError("media must be skipped")):
        result = proc.process_reading(_document([_unit(0, label="p.1")]))

    records = json.loads(config.rich_export_path.read_text(encoding="utf-8"))["records"]
    assert result.success is False
    assert result.exported_count == 1
    assert result.export_path == str(config.rich_export_path)
    assert records[0]["review_flags"] == ["anki_check_incomplete"]
    assert "offline" in result.errors
    assert "anki_check_incomplete" in result.ai_warning_codes
    anki.create_cards_batch.assert_not_called()


def test_reading_export_only_recoverable_vocab_scan_timeout_marks_incomplete_and_keeps_db(test_config, tmp_path):
    from anki_miner.services.anki_service import AnkiService
    from anki_miner.services.known_word_db import KnownWordDB

    db_path = tmp_path / "known_words.db"
    real_db = KnownWordDB(db_path, language="ja")
    real_db.initialize()
    real_db.add_words({"猫"}, source="anki")
    real_db.add_words({"本"}, source="user")

    words = [_word("猫", 0), _word("本", 0), _word("犬", 0)]
    parser = MagicMock(name="SubtitleParser")
    parser.parse_text_units.side_effect = _parse_returning(
        words, None, collections.Counter({"猫": 1, "本": 1, "犬": 1})
    )
    config = replace(
        test_config,
        output_mode="export_only",
        use_known_words_db=True,
        include_known_words=False,
        known_words_db_path=db_path,
        rich_export_format="json",
        rich_export_path=tmp_path / "reading_timeout.json",
    )
    presenter = MagicMock()
    anki = AnkiService(config)
    proc = _make_processor(config, subtitle_parser=parser, anki_service=anki, presenter=presenter)
    proc.known_word_db = real_db

    with (
        patch("anki_miner.services._ankiconnect.requests.post", side_effect=requests.exceptions.Timeout("timed out")),
        patch.object(proc, "_phase3_reading_media", side_effect=AssertionError("media must be skipped")),
    ):
        result = proc.process_reading(_document([_unit(0, label="p.1")]))

    records = json.loads(config.rich_export_path.read_text(encoding="utf-8"))["records"]
    assert result.success is True
    assert result.exported_count == 1
    assert [r["expression"] for r in records] == ["犬"]
    assert records[0]["review_flags"] == ["anki_check_incomplete"]
    assert "anki_check_incomplete" in result.ai_warning_codes
    presenter.show_warning.assert_called_once()


def test_reading_anki_only_recoverable_vocab_scan_timeout_continues_mining_with_db_and_reviewed_cards(
    test_config, tmp_path
):
    from anki_miner.services.anki_service import AnkiService
    from anki_miner.services.known_word_db import KnownWordDB

    db_path = tmp_path / "known_words.db"
    real_db = KnownWordDB(db_path, language="ja")
    real_db.initialize()
    real_db.add_words({"猫"}, source="anki")
    real_db.add_words({"本"}, source="user")

    words = [_word("猫", 0), _word("本", 0), _word("犬", 0)]
    parser = MagicMock(name="SubtitleParser")
    parser.parse_text_units.side_effect = _parse_returning(
        words, None, collections.Counter({"猫": 1, "本": 1, "犬": 1})
    )
    config = replace(
        test_config,
        output_mode="anki_only",
        use_known_words_db=True,
        known_from_reviewed_cards=True,
        include_known_words=False,
        known_words_db_path=db_path,
    )
    presenter = MagicMock()
    anki = AnkiService(config)
    proc = _make_processor(config, subtitle_parser=parser, anki_service=anki, presenter=presenter)
    proc.known_word_db = real_db

    fields = [target for target in config.anki_fields.values() if target]
    find_notes_calls = 0

    def _resp(result):
        resp = MagicMock()
        resp.content = b"{}"
        resp.json.return_value = {"result": result, "error": None}
        return resp

    def _fake_post(*_args, **kwargs):
        nonlocal find_notes_calls
        action = kwargs["json"]["action"]
        if action == "modelNames":
            return _resp([config.anki_note_type])
        if action == "modelFieldNames":
            return _resp(fields)
        if action == "deckNames":
            return _resp([config.anki_deck_name])
        if action == "getActiveProfile":
            return _resp(None)
        if action == "findNotes":
            find_notes_calls += 1
            raise requests.exceptions.Timeout("findNotes timed out")
        if action == "canAddNotesWithErrorDetail":
            return _resp([{"canAdd": True, "error": None} for _ in kwargs["json"]["params"]["notes"]])
        if action == "addNotes":
            return _resp([901 + i for i in range(len(kwargs["json"]["params"]["notes"]))])
        raise AssertionError(f"Unexpected AnkiConnect action: {action}")

    curated_forms = []

    def _curate(curated):
        curated_forms.extend(w.mined_form for w in curated)
        return list(curated)

    with (
        patch("anki_miner.services._ankiconnect.requests.post", side_effect=_fake_post),
        patch.object(real_db, "sync_with_anki", wraps=real_db.sync_with_anki) as sync_spy,
        patch.object(real_db, "mark_reviewed", wraps=real_db.mark_reviewed) as review_spy,
    ):
        result = proc.process_reading(_document([_unit(0, label="p.1")]), curation_callback=_curate)

    assert find_notes_calls == 1
    assert curated_forms == ["犬"]
    assert result.success is True
    assert result.cards_created == 1
    assert result.card_ids == [901]
    assert "anki_check_incomplete" in result.ai_warning_codes
    presenter.show_warning.assert_called_once()
    presenter.show_error.assert_not_called()
    sync_spy.assert_not_called()
    review_spy.assert_not_called()


def test_reading_anki_only_still_creates_cards_without_export(test_config, tmp_path):
    word = _word("犬", 0)
    parser = MagicMock(name="SubtitleParser")
    parser.parse_text_units.side_effect = _parse_returning([word], None, collections.Counter({"犬": 1}))
    anki = _make_anki_service()
    config = replace(test_config, output_mode="anki_only", rich_export_path=tmp_path / "reading.json")
    proc = _make_processor(config, subtitle_parser=parser, anki_service=anki)

    result = proc.process_reading(_document([_unit(0, label="p.1")]))

    assert result.cards_created == 1
    assert result.exported_count == 0
    assert result.export_path == ""
    anki.create_cards_batch.assert_called_once()
    assert not config.rich_export_path.exists()


def test_reading_curation_materializes_a_sentence_edit(test_config):
    """A manga OCR slip fixed in the curator reaches phase 3' as the rebuilt word."""
    original = _word("時給", 0)
    edited = "持久系のスポーツ"
    rebuilt = replace(_word("持久", 0), sentence=edited, surface_start=0, surface_end=2, mined_form_override="持久")
    parser = MagicMock(name="SubtitleParser")

    def _parse(units, want_line_index, *, subtitle_cleanup=False, on_progress=None, cancel_check=None):
        if units[0].text == edited:
            return ([rebuilt], None, collections.Counter())
        return ([original], None, collections.Counter({"時給": 1}))

    parser.parse_text_units.side_effect = _parse
    proc = _make_processor(test_config, subtitle_parser=parser)
    intent = replace(original, sentence_edit=SentenceEdit(text=edited, target_start=0, target_end=2))

    result = proc.process_reading(_document([_unit(0)]), curation_callback=lambda ws: [intent])

    assert result.cards_created == 1
    submitted = proc.anki_service.last_card_data  # _make_anki_service records the CardPayloads
    assert [item.word.mined_form for item in submitted] == ["持久"]
    assert submitted[0].word.sentence == edited
    assert submitted[0].word.start_time == 0.0


def test_parse_sentence_forwards_the_run_s_cleanup_flag(test_config):
    parser = MagicMock(name="SubtitleParser")
    parser.parse_text_units.return_value = ([], None, collections.Counter())
    proc = _make_processor(test_config, subtitle_parser=parser)

    proc.parse_sentence_fn("x")
    proc._sentence_parse_cleanup = True
    proc.parse_sentence_fn("x")

    assert [c.kwargs["subtitle_cleanup"] for c in parser.parse_text_units.call_args_list] == [False, True]


@pytest.mark.parametrize(("kind", "cleanup"), [("subtitle", True), ("manga", False), ("book", False)])
def test_sentence_edit_reparse_uses_the_document_s_cleanup(test_config, kind, cleanup):
    """The editor's per-sentence parse strips annotations exactly when phase 1
    did, or the words it offers are not the words the run mined."""
    original = _word("時給", 0)
    edited = "持久系のスポーツ"
    rebuilt = replace(_word("持久", 0), sentence=edited, surface_start=0, surface_end=2, mined_form_override="持久")
    parser = MagicMock(name="SubtitleParser")
    sentence_parses: list[bool] = []

    def _parse(units, want_line_index, *, subtitle_cleanup=False, on_progress=None, cancel_check=None):
        if units[0].text == edited:
            sentence_parses.append(subtitle_cleanup)
            return ([rebuilt], None, collections.Counter())
        return ([original], None, collections.Counter({"時給": 1}))

    parser.parse_text_units.side_effect = _parse
    proc = _make_processor(test_config, subtitle_parser=parser)
    intent = replace(original, sentence_edit=SentenceEdit(text=edited, target_start=0, target_end=2))

    def _curate(words):
        proc.parse_sentence_fn(edited)  # what the editor dialog does while the curator is open
        return [intent]

    with patch(_IMG):
        proc.process_reading(
            _document([_unit(0)], kind=kind, series="S", episode="E", title="E"), curation_callback=_curate
        )

    # One parse from the curator's editor, one from _materialize_sentence_edits.
    assert sentence_parses == [cleanup, cleanup]


def test_expression_audio_probe_attached_for_curation(test_config):
    """Reading path parity: the curator sees the audio state for every word."""

    class _Chain:
        def fetch(self, mined_form, reading, cancelled_check=None):
            return None

        def fetch_candidates(self, candidates, cancelled_check=None):
            return None

        def has_cached_candidates(self, candidates):
            return bool(candidates) and candidates[0][0] == "犬"

    words = [_word("犬", 0), _word("猫", 1)]
    # This module's _word() leaves expression_reading empty, and
    # audio_fetch_common.expression_audio_candidates drops empty-kana pairs, so
    # the ladder would be [] and every word would probe as a definitive miss.
    # A real parse always stamps a reading; stamp one here so the ladder exists.
    for word in words:
        word.expression_reading = "カナ"
    counts = collections.Counter({"犬": 1, "猫": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    cfg = replace(test_config, anki_fields={**test_config.anki_fields, "expression_audio": "ExpressionAudio"})
    proc = _make_processor(cfg, subtitle_parser=sp, expression_audio_fetcher=_Chain())

    seen = {}

    def curate(curated_words):
        for w in curated_words:
            seen[w.lemma] = w.expression_audio_available
        return curated_words

    proc.process_reading(_document([_unit(0), _unit(1)]), curation_callback=curate)

    assert seen == {"犬": True, "猫": False}


def test_zero_word_document_does_not_blame_subtitles(test_config):
    """A manga volume or book has no subtitles at all.

    ``process_reading`` passes ``subtitle_file_str=""``, so the shared zero-word
    warning must name the document it actually parsed.
    """
    unit = ReadingUnit(text="犬猫", index=0, location_label="p.0", image_ref=None)
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning([], None, collections.Counter())
    presenter = MagicMock(spec=NullPresenter())

    _make_processor(test_config, subtitle_parser=sp, presenter=presenter).process_reading(_document([unit]))

    warnings = [str(c.args[0]) for c in presenter.show_warning.call_args_list]
    assert "No words found in this document" in warnings, warnings


def test_wrong_script_document_names_the_document_not_subtitles(test_config):
    """The wrong-language branch also runs on the reading path."""
    unit = ReadingUnit(text="latin only", index=0, location_label="p.0", image_ref=None)
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning([], None, collections.Counter())
    presenter = MagicMock(spec=NullPresenter())

    _make_processor(test_config, subtitle_parser=sp, presenter=presenter).process_reading(_document([unit]))

    warnings = [str(c.args[0]) for c in presenter.show_warning.call_args_list]
    assert "This document contains no 日本語 text" in warnings, warnings


# --------------------------------------------------------------------------- #
# kind="deck": an existing Anki deck's card brings its own audio + translation
# --------------------------------------------------------------------------- #
def _deck_unit(index: int, *, audio_ref: Path | None = None, translation: str = "") -> ReadingUnit:
    return ReadingUnit(
        text=f"unit{index}",
        index=index,
        location_label=f"#{index + 1}",
        audio_ref=audio_ref,
        translation=translation,
    )


def _deck_document(units: list[ReadingUnit]) -> ReadingDocument:
    return _document(units, kind="deck", series="My Deck", episode="My Deck", title="My Deck")


def _run_deck(config, units, *, fetcher=None, rec=None):
    words = [_word("犬", 0)]
    counts = collections.Counter({"犬": 1})
    sp = MagicMock()
    sp.parse_text_units.side_effect = _parse_returning(words, None, counts)
    anki = _make_anki_service()
    presenter = MagicMock(name="Presenter")
    proc = _make_processor(
        config, subtitle_parser=sp, anki_service=anki, presenter=presenter, sentence_audio_fetcher=fetcher
    )
    with patch(_IMG):
        proc.process_reading(_deck_document(units), progress_callback=rec)
    return anki, presenter


def test_deck_unit_audio_and_translation_reach_the_card(test_config, tmp_path):
    clip = tmp_path / "line.mp3"
    clip.write_bytes(b"ID3")
    anki, _ = _run_deck(test_config, [_deck_unit(0, audio_ref=clip, translation="I like dogs")])

    (payload,) = anki.last_card_data
    assert payload.media.audio_path == clip
    assert payload.media.audio_filename == "line.mp3"
    assert payload.word.sentence_translation == "I like dogs"


def test_deck_audio_stays_off_when_no_audio_field_is_mapped(test_config, tmp_path):
    clip = tmp_path / "line.mp3"
    clip.write_bytes(b"ID3")
    cfg = replace(test_config, anki_fields={**dict(test_config.anki_fields), "audio": ""})
    anki, _ = _run_deck(cfg, [_deck_unit(0, audio_ref=clip)])

    assert anki.last_card_data[0].media.audio_path is None


def test_deck_kind_labels_the_card_with_the_deck_and_says_card_images(test_config):
    rec = _RecordingProgress()
    anki, presenter = _run_deck(test_config, [_deck_unit(0)], rec=rec)

    assert _sources(anki)[0] == "My Deck @ #1"
    stages = [c.args for c in presenter.show_stage.call_args_list]
    assert (3, 5, "Preparing card images") in stages
    assert rec.start_descs[:2] == ["Parsing text", "Preparing card images"]


def test_sentence_tts_never_replaces_the_decks_own_audio(test_config, tmp_path):
    clip = tmp_path / "line.mp3"
    clip.write_bytes(b"ID3")
    fetcher = _make_sentence_fetcher()
    anki, _ = _run_deck(_tts_config(test_config), [_deck_unit(0, audio_ref=clip)], fetcher=fetcher)

    fetcher.fetch.assert_not_called()
    assert anki.last_card_data[0].media.audio_path == clip


def test_no_sentence_audio_line_when_every_deck_card_brought_its_own(test_config, tmp_path):
    clip = tmp_path / "line.mp3"
    clip.write_bytes(b"ID3")
    _, presenter = _run_deck(
        _tts_config(test_config), [_deck_unit(0, audio_ref=clip)], fetcher=_make_sentence_fetcher()
    )

    infos = [c.args[0] for c in presenter.show_info.call_args_list]
    assert not [line for line in infos if line.startswith("Sentence audio:")]  # no "0/0 sentences"


def test_sentence_tts_still_voices_a_deck_card_without_audio(test_config):
    fetcher = _make_sentence_fetcher()
    anki, _ = _run_deck(_tts_config(test_config), [_deck_unit(0)], fetcher=fetcher)

    fetcher.fetch.assert_called_once()
    assert anki.last_card_data[0].media.audio_filename == "sentencetts_google_abc.mp3"


def test_a_reading_run_reports_its_parse_rejects(test_config):
    parser = MagicMock(name="SubtitleParser")
    parser.parse_text_units.side_effect = _parse_returning([_word("犬", 0)], None, collections.Counter({"犬": 1}))
    parser.last_parse_rejects = {"ちょっと": NotMinedReason.KANA_ONLY}

    result = _make_processor(test_config, subtitle_parser=parser).process_reading(_document([_unit(0)]))

    assert result.not_mined is not None
    assert result.not_mined.forms(NotMinedReason.KANA_ONLY) == {"ちょっと"}


@pytest.mark.parametrize("stop", ["cancel_in_parse", "phase2_failure"])
def test_item_without_known_filter_does_not_drag_comprehension(test_config, stop):
    """R1a-002: a Stop while parsing, or a failure before phase 2's known share,
    reports no assessed words, so View details keeps the finished items' 80%."""
    import threading
    import time

    from anki_miner.gui.controllers.run_receipt import RunReceiptAccumulator
    from anki_miner.models.processing import ProcessingResult

    words = [_word("犬", 0), _word("猫", 1)]
    counts = collections.Counter({"犬": 1, "猫": 1})
    cancel_event = threading.Event()
    parse = _parse_returning(words, None, counts)
    sp = MagicMock(name="SubtitleParser")
    anki = _make_anki_service()
    if stop == "cancel_in_parse":

        def _parse_then_cancel(*args, **kwargs):
            cancel_event.set()
            return parse(*args, **kwargs)

        sp.parse_text_units.side_effect = _parse_then_cancel
    else:
        sp.parse_text_units.side_effect = parse
        anki.get_existing_vocabulary.side_effect = AnkiConnectionError("timed out in 'findNotes'")
    proc = _make_processor(test_config, subtitle_parser=sp, anki_service=anki)

    result = proc.process_reading(_document([_unit(0), _unit(1)]), cancel_event=cancel_event)

    assert not result.success
    assert result.total_words_found == 0
    assert result.new_words_found == 0
    receipt = RunReceiptAccumulator(2, monotonic_start=time.monotonic(), wall_start=time.time())
    receipt.record_result(
        ProcessingResult(total_words_found=15, new_words_found=3, cards_created=3, comprehension_percentage=80.0)
    )
    receipt.record_result(result)
    aggregate = receipt.finish(monotonic_now=time.monotonic(), wall_now=time.time()).aggregate_result()
    assert aggregate is not None
    assert aggregate.comprehension_percentage == pytest.approx(80.0)


def test_generated_reading_example_is_exported_without_original_sentence_media(test_config, tmp_path):
    from anki_miner.services.sentence_edit import generated_example_word

    original = replace(
        _word("Design", 0),
        sentence="Design in a noisy block.",
        frequency_rank=102,
        sentence_translation="Unrelated to the generated line",
        sentence_translation_source="subtitle",
    )
    unit = replace(
        _unit(0, label="Chapter 2", image_ref=ImageRef(Path("/cover.png"))),
        audio_ref=tmp_path / "source-audio.mp3",
        translation="Unrelated source translation",
    )
    text = "Das Design ist schlicht."
    token = replace(_word("Design", 0), sentence=text, surface_start=4, surface_end=10)
    parser = MagicMock()
    parser.parse_text_units.side_effect = _parse_returning([original], None, collections.Counter({"Design": 1}))
    anki = _make_anki_service()
    config = replace(
        test_config,
        output_mode="anki_and_export",
        rich_export_format="json",
        rich_export_path=tmp_path / "example.json",
    )
    proc = _make_processor(config, subtitle_parser=parser, anki_service=anki)

    def choose(words):
        candidate = generated_example_word(words[0], [token])
        assert candidate is not None
        assert candidate.mined_form == "Design" and candidate.frequency_rank == 102
        return [candidate]

    with patch(_IMG) as original_picture:
        result = proc.process_reading(
            _document([unit], kind="book", episode="Novel", title="Novel"),
            curation_callback=choose,
        )
    assert result.success
    original_picture.assert_not_called()
    card = anki.last_card_data[0]
    assert card.word.mined_form == "Design"
    assert card.word.sentence == text
    assert card.word.sentence_translation == ""
    assert card.media.audio_path is None
    data = json.loads(config.rich_export_path.read_text(encoding="utf-8"))
    item = data["records"][0]
    assert item["source_sentence"] == text
    assert "Chapter 2 (AI-generated example)" in item["source"]
    assert item["sentence_translation"] is None


@pytest.mark.parametrize("output_mode", ["anki_only", "export_only", "anki_and_export"])
def test_reading_ai_only_reviews_then_delivers_source_backed_candidate(test_config, tmp_path, monkeypatch, output_mode):
    exported = tmp_path / "reading-ai.json"
    config = replace(
        test_config,
        ai_enabled=True,
        ai_provider="custom",
        ai_provider_base_urls={"custom": "http://localhost:20128/v1"},
        ai_default_model="test-model",
        ai_cache_enabled=False,
        ai_sentence_translation_enabled=True,
        merge_incomplete_cues=True,
    )
    unit = ReadingUnit("Das kommt darauf an.", 9, "ch.1", translation="It depends.")
    doc = _document([unit], kind="book")
    parser = MagicMock()
    parser.parse_text_units.return_value = ([], [], {})
    parser.reading_entries.return_value = [(9.0, 9.0, unit.text)]
    anki = _make_anki_service()
    proc = _make_processor(config, subtitle_parser=parser, anki_service=anki)
    calls = []

    def enrich(sentences, *_args, **_kwargs):
        calls.append("ai")
        assert len(sentences) == 1
        sentence = sentences[0]
        assert sentence.text == unit.text
        assert not sentence.translation_requested
        result = validate_enrichment_response(
            {
                "sentences": [
                    {
                        "sentence_id": sentence.sentence_id,
                        "items": [
                            {
                                "expression": "Das kommt darauf an",
                                "category": "conversational_chunk",
                                "evidence_ranges": [{"start": 0, "end": 3}],
                                "meaning": "It depends.",
                            }
                        ],
                    }
                ]
            },
            sentences,
        ).sentences[0]
        return EnrichmentRunResult((SentenceEnrichment(sentence.sentence_id, result, "succeeded"),))

    def handoff(context):
        calls.append(context.stage)
        assert context.subtitle_file is None
        if context.stage == "post_native":
            assert context.native_selected_count == 0
            assert context.ai_eligible_sentences == 1
            return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)
        assert context.ai_selected_count == 1
        anki.verify_card_target.assert_called_once()
        return PostCurationHandoffDecision(output_mode, "json", exported)

    def review(words, *, candidates):
        calls.append("review")
        assert words == []
        (candidate,) = candidates
        assert candidate.source == "vol01 @ ch.1"
        assert candidate.sentence_translation == "It depends."
        assert candidate.occurrences[0].cue_start is None
        return [replace(candidate, curation_state="accepted")]

    review.curates_learning_candidates = True
    monkeypatch.setattr(enrichment_pipeline, "enrich_sentences", enrich)
    monkeypatch.setattr(enrichment_pipeline.OSKeyringCredentialBackend, "get_api_key", lambda *_: "")
    result = proc.process_reading(doc, handoff_callback=handoff, ai_review_callback=review)

    assert calls == ["post_native", "ai", "review", "output"]
    assert result.success, result.errors
    if output_mode != "anki_only":
        (record,) = json.loads(exported.read_text(encoding="utf-8"))["records"]
        assert record["expression"] == "Das kommt darauf an"
        assert record["source"] == "vol01 @ ch.1"
        assert record["cue_start"] is None and record["cue_end"] is None
    if output_mode == "export_only":
        anki.verify_card_target.assert_called_once()
        anki.create_cards_batch.assert_not_called()
    else:
        (payload,) = anki.last_card_data
        assert payload.extra_fields["source"] == "vol01 @ ch.1"


@pytest.mark.parametrize("continue_ai", [False, True])
def test_reading_enrichment_scope_is_opt_in_and_limited(test_config, tmp_path, continue_ai):
    from anki_miner.services.enrichment.pipeline import EpisodeEnrichment

    native = _word("Hallo", 4)
    doc = _document([_unit(4), _unit(5)], kind="book")
    parser = MagicMock()
    parser.parse_text_units.side_effect = _parse_returning([native], None, collections.Counter({"Hallo": 1}))
    parser.reading_entries.return_value = [(4.0, 4.0, "Hallo."), (5.0, 5.0, "Nicht senden.")]
    proc = _make_processor(replace(test_config, ai_enabled=True), subtitle_parser=parser)
    proc._READING_AI_UNIT_LIMIT = 1
    remaining = []

    def choose(context):
        assert context.ai_eligible_sentences == 2
        assert context.ai_selected_word_sentences == 1
        if context.stage == "post_native":
            return PostCurationHandoffDecision(run_ai_enrichment=True, ai_sentence_scope="all")
        remaining.append(context.remaining_ai_units)
        if context.remaining_ai_units and continue_ai:
            return PostCurationHandoffDecision(output_selected=False, continue_reading_ai=True)
        return PostCurationHandoffDecision("export_only", "json", tmp_path / "native.json")

    with patch.object(proc, "_enrich_reading_entries", return_value=(0, EpisodeEnrichment())) as enrich:
        result = proc.process_reading(doc, handoff_callback=choose)
        assert result.success, result.errors
        assert result.exported_count == 1
        assert [call.args[3][0][0] for call in enrich.call_args_list] == ([4.0, 5.0] if continue_ai else [4.0])
        assert remaining == ([1, 0] if continue_ai else [1])

    def skip(_context):
        return PostCurationHandoffDecision("export_only", "json", tmp_path / "skip.json")

    with patch.object(proc, "_enrich_reading_entries") as enrich:
        result = proc.process_reading(doc, handoff_callback=skip)
        assert result.success, result.errors
        assert result.exported_count == 1
        enrich.assert_not_called()


def test_reading_selected_scope_and_cancel_before_delivery(test_config):
    native = _word("Hallo", 4)
    doc = _document([_unit(4), _unit(5)], kind="book")
    parser = MagicMock()
    parser.parse_text_units.side_effect = _parse_returning([native], None, collections.Counter({"Hallo": 1}))
    parser.reading_entries.return_value = [(4.0, 4.0, "Hallo."), (5.0, 5.0, "Not selected.")]
    proc = _make_processor(replace(test_config, ai_enabled=True), subtitle_parser=parser)

    def choose(context):
        if context.stage == "post_native":
            return PostCurationHandoffDecision(run_ai_enrichment=True)
        return None

    from anki_miner.services.enrichment.pipeline import EpisodeEnrichment

    with patch.object(proc, "_enrich_reading_entries", return_value=(0, EpisodeEnrichment())) as enrich:
        result = proc.process_reading(doc, handoff_callback=choose)
    assert not result.success
    assert enrich.call_args.args[3] == [(4.0, 4.0, "Hallo.")]
    proc.anki_service.create_cards_batch.assert_not_called()


def test_reading_does_not_send_text_when_anki_check_fails_and_warning_is_declined(test_config):
    parser = MagicMock()
    parser.parse_text_units.return_value = ([], [], {})
    parser.reading_entries.return_value = [(4.0, 4.0, "Hallo Welt.")]
    anki = _make_anki_service()
    anki.verify_card_target.side_effect = SetupError("Invalid note type")
    proc = _make_processor(replace(test_config, ai_enabled=True), subtitle_parser=parser, anki_service=anki)
    warned = []

    def choose(context):
        warned.append(context.export_only_required)
        if context.export_only_required:
            return None
        return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)

    with patch.object(proc, "_enrich_reading_entries") as enrich:
        result = proc.process_reading(_document([_unit(4)], kind="book"), handoff_callback=choose)
    assert warned == [False, True]
    assert not result.success
    enrich.assert_not_called()
    anki.create_cards_batch.assert_not_called()


def test_novel_worker_reopens_without_loading_parsing_or_delivering(test_config, tmp_path):
    from anki_miner.gui.workers.reading_queue_worker import ReadingQueueWorker
    from anki_miner.models.reading import ReadingSourceRef
    from anki_miner.models.reading_queue import ReadingQueueItem

    path = tmp_path / "chapter.md"
    path.write_text("A book.", encoding="utf-8")
    config = replace(test_config, known_words_db_path=tmp_path / "checkpoints" / "known.sqlite3")
    ref = ReadingSourceRef("markdown", path=path)
    item = ReadingQueueItem(ref, "Chapter", "markdown")
    word = _word("本", 0)
    document = _document([_unit(0)], kind="book")
    observed = []

    class Review:
        def review(self, words):
            observed.append([word.mined_form for word in words])
            return None  # window close, not permission to export or write to Anki

    parser = MagicMock()
    parser.parse_text_units.return_value = ([word], [], collections.Counter({word.mined_form: 1}))
    svc = _make_anki_service()
    processor = _make_processor(config, subtitle_parser=parser, anki_service=svc)
    review = Review()

    def make_worker(attempt_config):
        worker = ReadingQueueWorker(
            processor=processor, config=attempt_config, items=[item], curation_callback=review.review
        )
        worker.configure_novel_sessions(start_fresh=False)
        return worker

    with patch("anki_miner.gui.workers.reading_queue_worker.load_reading_source", return_value=document) as load:
        original = make_worker(config)
        original._mine_one(0, item)
        # Reopening gets a fresh worker and reads SQLite checkpoints, not the
        # first worker's memoized state. AI being enabled does not affect parsing.
        reopened = make_worker(replace(config, ai_enabled=True))
        reopened._mine_one(0, item)
        assert load.call_count == 1
        assert parser.parse_text_units.call_count == 1
        assert reopened.curation_session_resuming
        assert reopened.curation_session_key == original.curation_session_key

    assert observed == [[word.mined_form], [word.mined_form]]
    assert not svc.create_cards_batch.called


def test_novel_mine_resume_reopens_curator_with_selected_words(qtbot, test_config, tmp_path):
    from PyQt6.QtCore import Qt

    from anki_miner.gui.widgets.reading_novels_tab import ReadingNovelsTab

    path = tmp_path / "chapter.md"
    path.write_text("A book.", encoding="utf-8")
    config = replace(test_config, known_words_db_path=tmp_path / "checkpoints" / "known.sqlite3")
    document = _document([_unit(0), _unit(1)], kind="book")
    words = [_word("本", 0), _word("猫", 1)]
    parser = MagicMock()
    parser.parse_text_units.return_value = (words, [], collections.Counter(w.mined_form for w in words))
    svc = _make_anki_service()

    def screen(active_config):
        processor = _make_processor(active_config, subtitle_parser=parser, anki_service=svc)
        tab = ReadingNovelsTab(active_config, processor=processor, presenter=NullPresenter())
        qtbot.addWidget(tab)
        tab.book_selector.set_path(str(path))
        return tab

    with patch("anki_miner.gui.workers.reading_queue_worker.load_reading_source", return_value=document) as load:
        first = screen(config)
        first.review_words_checkbox.setChecked(True)
        assert first._novel_ai_status.text() == "AI enrichment: off."
        first.mine_button.click()
        qtbot.waitUntil(lambda: first._active_curation_dialog is not None, timeout=8000)
        dialog = first._active_curation_dialog
        row = dialog._visual_row_for_index(0)
        dialog._set_check_state([row], Qt.CheckState.Unchecked)
        selected = [word.mined_form for word in dialog.get_selected_words()]
        assert len(selected) == 1
        dialog.close()
        qtbot.waitUntil(lambda: first.worker_thread is None, timeout=8000)

        reopened = screen(replace(config, ai_enabled=True))
        reopened.review_words_checkbox.setChecked(False)
        assert "starts only on request" in reopened._novel_ai_status.text()
        reopened.mine_button.click()
        qtbot.waitUntil(lambda: reopened._active_curation_dialog is not None, timeout=8000)
        dialog = reopened._active_curation_dialog
        assert [word.mined_form for word in dialog.get_selected_words()] == selected
        assert dialog.cancel_button.text() == "Pause session"
        dialog.close()
        qtbot.waitUntil(lambda: reopened.worker_thread is None, timeout=8000)

    assert load.call_count == 1
    assert parser.parse_text_units.call_count == 1
    assert not svc.create_cards_batch.called


@pytest.mark.parametrize(
    "export_format,output_mode,use_original,selected_only",
    [
        ("json", "anki_and_export", False, False),
        ("json", "anki_and_export", True, False),
        ("markdown", "export_only", False, False),
        ("json", "export_only", False, True),
    ],
)
def test_book_bulk_study_correction_uses_selected_exact_units_and_keeps_source(
    test_config,
    tmp_path,
    monkeypatch,
    export_format,
    output_mode,
    use_original,
    selected_only,
):
    from anki_miner.models import MediaData
    from anki_miner.models.export import RichExportPolicy
    from anki_miner.services.anki_note_builder import build_note

    original = "Elegantes Design und intuitive Bedienung"
    correction = "Es bietet elegantes Design und intuitive Bedienung."
    stale = "Einfache Hilfe und Wartung"
    source_translation = "Elegant design and intuitive operation"
    entries = [(3.0, 3.0, original), (4.0, 4.0, stale), (5.0, 5.0, "Heute ist Montag.")]
    initial_words = [
        replace(
            _word("Design", 3),
            sentence=original,
            surface_start=9,
            surface_end=15,
            sentence_bolded="OLD ORIGINAL BOLD",
            sentence_translation=source_translation,
        ),
        replace(_word("Hilfe", 4), sentence=stale),
    ]
    doc = _document(
        [
            ReadingUnit(text, int(start), f"ch.{int(start)}", translation=source_translation if start == 3 else "")
            for start, _, text in entries
        ],
        kind="book",
    )
    export = tmp_path / ("reading-study.md" if export_format == "markdown" else "reading-study.json")
    config = replace(
        test_config,
        ai_enabled=True,
        ai_provider="custom",
        ai_provider_base_urls={"custom": "http://localhost:20128/v1"},
        ai_default_model="test-model",
        ai_cache_enabled=False,
        language="de",
        anki_fields={**test_config.anki_fields, "sentence_translation": "Translation"},
    )
    parser = MagicMock()
    parser.reading_entries.return_value = entries
    parser.parse_text_units.return_value = (initial_words, [], collections.Counter(w.mined_form for w in initial_words))
    anki = _make_anki_service()
    proc = _make_processor(config, subtitle_parser=parser, anki_service=anki)
    calls = []

    def enrich(sentences, *_args, **_kwargs):
        calls.append("one-ai-pass")
        assert [sentence.study_sentence_forms for sentence in sentences] == [("Design",), ("Hilfe",), ()]
        payload = {
            "sentences": [
                {"sentence_id": sentence.sentence_id, "items": [], "study_sentence": suggestion}
                for sentence, suggestion in zip(
                    sentences, (correction, "Ganz neues Thema.", "Heute ist Freitag."), strict=True
                )
            ]
        }
        validated = validate_enrichment_response(payload, sentences, source_language="de")
        return EnrichmentRunResult(
            tuple(
                SentenceEnrichment(sentence.sentence_id, result, "succeeded")
                for sentence, result in zip(sentences, validated.sentences, strict=True)
            )
        )

    def handoff(context):
        calls.append(context.stage)
        if context.stage == "post_native":
            return PostCurationHandoffDecision(run_ai_enrichment=True, ai_sentence_scope="all", output_selected=False)
        (study,) = context.native_study_examples
        assert (study.unit, study.original, study.study) == (3, original, correction)
        assert context.unresolved_native_study_units == 1
        return PostCurationHandoffDecision(
            output_mode,
            export_format,
            export,
            native_use_original_units=(3,) if use_original else (),
            rich_export_fields=("expression", "source_sentence") if selected_only else None,
            rich_export_policy=RichExportPolicy(json_scope="selected_fields" if selected_only else "full_provenance"),
        )

    monkeypatch.setattr(enrichment_pipeline, "enrich_sentences", enrich)
    monkeypatch.setattr(enrichment_pipeline.OSKeyringCredentialBackend, "get_api_key", lambda *_: "")
    result = proc.process_reading(doc, handoff_callback=handoff)
    assert result.success, result.errors
    assert calls == ["post_native", "one-ai-pass", "output"]
    assert all(word.study_sentence is None for word in initial_words)
    if export_format == "markdown":
        markdown = export.read_text(encoding="utf-8")
        assert "Study sentence" in markdown and correction.replace(".", r"\.") in markdown and original in markdown
        anki.create_cards_batch.assert_not_called()
        return
    if selected_only:
        records = json.loads(export.read_text(encoding="utf-8"))["records"]
        assert {"expression": "Design", "source_sentence": original} in records
        assert all(set(record) == {"expression", "source_sentence"} for record in records)
        anki.create_cards_batch.assert_not_called()
        return
    payload = next(card for card in anki.last_card_data if card.word.mined_form == "Design")
    assert payload.word.sentence == original
    assert payload.word.start_time == payload.word.end_time == 3
    assert payload.word.study_sentence == (None if use_original else correction)
    stored = {"source.mp3", "source.jpg"}
    source_media = MediaData(audio_filename="source.mp3", screenshot_filename="source.jpg")
    fields = build_note(replace(payload, media=source_media), config, stored).note["fields"]
    assert fields["sentence"] == (original if use_original else correction)
    assert fields["audio"] == ("[sound:source.mp3]" if use_original else "")
    assert ("source.jpg" in fields["picture"]) == use_original
    assert fields["Translation"] == (source_translation if use_original else "")
    if not use_original:
        assert original in fields["definition"] and source_translation in fields["definition"]
    [record] = [
        record
        for record in json.loads(export.read_text(encoding="utf-8"))["records"]
        if record["expression"] == "Design"
    ]
    assert record["source_sentence"] == original
    assert record.get("study_sentence") == (None if use_original else correction)
    assert record["cue_start"] is None
    if not use_original:
        assert record["study_sentence_source"] == "ai"
        assert record["sentence_translation"] is None
        assert record["source_sentence_translation"] == source_translation
        assert record["occurrences"][0]["sentence_translation"] == source_translation


@pytest.mark.parametrize("explicit_retry", [False, True])
def test_novel_missing_study_retry_is_explicit_study_only_and_waits_for_output(
    test_config,
    tmp_path,
    monkeypatch,
    explicit_retry,
):
    from anki_miner.models.export import RichExportPolicy
    from anki_miner.models.learning_candidate import LearningCandidate
    from anki_miner.orchestration import episode_processor as processor_module
    from anki_miner.services.enrichment.pipeline import EpisodeEnrichment
    from anki_miner.services.enrichment.schemas import SentenceResult

    source1 = "Elegantes Design und intuitive Bedienung"
    study1 = "Es bietet elegantes Design und intuitive Bedienung."
    source2 = "Einfache Hilfe und Wartung"
    study2 = "Es gibt einfache Hilfe und Wartung."
    positions = [(3.0, 3.0, source1), (4.0, 4.0, source2)]
    initial = [replace(_word("Design", 3), sentence=source1), replace(_word("Hilfe", 4), sentence=source2)]
    doc = _document(
        [ReadingUnit(source, int(start), f"ch.{int(start)}") for start, _, source in positions],
        kind="book",
    )
    export = tmp_path / "reading-study-retry.json"
    config = replace(test_config, ai_enabled=True, language="de")
    parser = MagicMock()
    parser.reading_entries.return_value = positions
    parser.parse_text_units.return_value = (initial, [], collections.Counter(w.mined_form for w in initial))
    anki = _make_anki_service()
    processor = _make_processor(config, subtitle_parser=parser, anki_service=anki)
    calls = []
    first = (
        SentenceEnrichment("s1", SentenceResult("s1", "success", (), ()), "succeeded"),
        SentenceEnrichment("s2", SentenceResult("s2", "success", (), ()), "succeeded", study_retry_available=True),
    )
    phrase = LearningCandidate(
        kind="phrase",
        canonical_expression="intuitive Bedienung",
        surface="intuitive Bedienung",
        category="collocation",
        source_sentence=source1,
        extraction_method="ai",
    )
    reviewed = replace(phrase, definition="Reviewed by user", curation_state="accepted")
    reviewed_count = 0

    def enrich(_config, **kwargs):
        retrying = kwargs["retry_study_sentences"]
        calls.append("study-only" if retrying else "initial")
        assert not export.exists()
        assert kwargs["entries"] == positions
        assert kwargs["study_sentence_forms"] == {positions[0]: ("Design",), positions[1]: ("Hilfe",)}
        if retrying:
            assert kwargs["prior_sentences"] == first
            # Do not let a retry overwrite the already reviewed AI choices.
            return EpisodeEnrichment(candidates=[phrase], study_sentences={positions[1]: study2})
        assert kwargs["prior_sentences"] is None
        return EpisodeEnrichment(
            candidates=[phrase],
            sentences=first,
            study_sentences={positions[0]: study1},
            study_retryable_entries={positions[1]},
        )

    def review(words, *, candidates):
        nonlocal reviewed_count
        reviewed_count += 1
        assert not words and candidates == [phrase]
        return [reviewed]

    review.curates_learning_candidates = True
    output = PostCurationHandoffDecision(
        output_mode="export_only",
        rich_export_format="json",
        rich_export_path=export,
        rich_export_fields=("expression", "definition", "source_sentence", "study_sentence"),
        rich_export_policy=RichExportPolicy(json_scope="selected_fields"),
        native_use_original_units=(3,),
    )

    def handoff(context):
        calls.append(context.stage)
        assert not export.exists()
        if context.stage == "post_native":
            return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)
        if context.prior_output_decision is None:
            assert context.retryable_native_study_units == 1
            assert context.unresolved_native_study_units == 1
            assert [entry.unit for entry in context.native_study_examples] == [3]
            if explicit_retry:
                return replace(output, output_selected=False, retry_native_study_sentences=True)
            return output
        assert context.prior_output_decision == replace(
            output, output_selected=False, retry_native_study_sentences=True
        )
        assert context.retryable_native_study_units == 0
        assert context.unresolved_native_study_units == 0
        assert [entry.unit for entry in context.native_study_examples] == [3, 4]
        return output

    monkeypatch.setattr(processor_module, "enrich_subtitle_entries", enrich)
    with patch.object(processor, "_write_learning_export", wraps=processor._write_learning_export) as publish:
        result = processor.process_reading(doc, handoff_callback=handoff, ai_review_callback=review)
        publish.assert_called_once()
    assert result.success, result.errors
    assert calls == ["post_native", "initial", "output"] + (["study-only", "output"] if explicit_retry else [])
    assert reviewed_count == 1
    records = {record["expression"]: record for record in json.loads(export.read_text(encoding="utf-8"))["records"]}
    assert records["intuitive Bedienung"]["definition"] == "Reviewed by user"
    assert records["Design"].get("study_sentence") in (None, "")
    assert records["Hilfe"].get("study_sentence") == (study2 if explicit_retry else None)
    anki.create_cards_batch.assert_not_called()


def test_reading_unit_original_overrides_only_automatic_study_at_selected_occurrence(
    test_config,
    tmp_path,
    monkeypatch,
):
    from anki_miner.models.curation import CandidateEdit, resolve_candidate
    from anki_miner.models.learning_candidate import CandidateOccurrence, LearningCandidate, OccurrenceLearning
    from anki_miner.orchestration import episode_processor as processor_module
    from anki_miner.services.anki_note_builder import build_note
    from anki_miner.services.enrichment.pipeline import EpisodeEnrichment

    original = "Elegantes Design und intuitive Bedienung"
    auto_study = "Es bietet elegantes Design und intuitive Bedienung."
    manual_study = "Eine manuell verfasste Studie zum Design."
    source_translation = "Elegant design and intuitive operation"
    entries = [(3.0, 3.0, original), (7.0, 7.0, original)]
    # Identical content and page labels but two distinct attested occurrences.
    document = _document(
        [ReadingUnit(original, 3, "p.1"), ReadingUnit(original, 7, "p.1")],
        kind="book",
    )
    native = replace(_word("Design", 3), sentence=original)
    export = tmp_path / "reading-original.json"
    config = replace(
        test_config,
        ai_enabled=True,
        language="de",
        anki_fields={**test_config.anki_fields, "sentence_translation": "Translation"},
    )
    parser = MagicMock()
    parser.reading_entries.return_value = entries
    parser.parse_text_units.return_value = ([native], [], collections.Counter(Design=1))
    anki = _make_anki_service()
    processor = _make_processor(config, subtitle_parser=parser, anki_service=anki)

    def occurrence(unit, *, origin="ai"):
        return CandidateOccurrence(
            source_sentence=original,
            sentence_id=f"unit-{unit}",
            episode="vol01",
            cue_start=float(unit),
            cue_end=float(unit),
            source_spans=((3, 5),),
            sentence_translation=source_translation,
            sentence_translation_source="ai",
            learning=OccurrenceLearning(
                surface="intuitive Bedienung",
                category="collocation",
                study_example=auto_study,
                study_example_source=origin,
            ),
        )

    def phrase(expression, occurrences):
        occ = occurrences[0]
        return LearningCandidate(
            kind="phrase",
            canonical_expression=expression,
            surface="intuitive Bedienung",
            category="collocation",
            source_sentence=original,
            sentence_id=occ.sentence_id,
            source_spans=occ.source_spans,
            episode=occ.episode,
            cue_start=occ.cue_start,
            cue_end=occ.cue_end,
            extraction_method="ai",
            occurrences=list(occurrences),
        )

    candidates = [
        phrase("same occurrence", [occurrence(3)]),
        phrase("other occurrence", [occurrence(3), occurrence(7)]),
        phrase("manual choice", [occurrence(3)]),
        phrase("source excerpt choice", [occurrence(3, origin="source_excerpt")]),
        phrase("unknown occurrence", [occurrence(9)]),
        phrase("mismatched projection", [occurrence(3)]),
    ]
    reviewed = {}

    def enrich(_config, **kwargs):
        assert kwargs["entries"] == entries
        return EpisodeEnrichment(candidates=candidates, study_sentences={entries[0]: auto_study})

    def review(words, *, candidates):
        for candidate in candidates:
            expression = candidate.canonical_expression
            edit = CandidateEdit(study_sentence=manual_study) if expression == "manual choice" else None
            resolved = resolve_candidate(
                candidate,
                occurrence_index=1 if expression == "other occurrence" else 0,
                edit=edit,
                curation_state="accepted",
            )
            if expression == "mismatched projection":
                resolved = replace(resolved, sentence_id="unproven-projection")
            reviewed[expression] = resolved
        return list(reviewed.values())

    review.curates_learning_candidates = True

    def handoff(context):
        if context.stage == "post_native":
            return PostCurationHandoffDecision(run_ai_enrichment=True, ai_sentence_scope="all", output_selected=False)
        assert [row.unit for row in context.native_study_examples] == [3]
        return PostCurationHandoffDecision(
            "anki_and_export",
            "json",
            export,
            native_use_original_units=(3,),
        )

    monkeypatch.setattr(processor_module, "enrich_subtitle_entries", enrich)
    result = processor.process_reading(document, handoff_callback=handoff, ai_review_callback=review)
    assert result.success, result.errors
    by_front = {
        (
            payload.word.canonical_expression
            if isinstance(payload.word, LearningCandidate)
            else payload.word.mined_form
        ): payload
        for payload in anki.last_card_data
    }
    exported = {item["expression"]: item for item in json.loads(export.read_text(encoding="utf-8"))["records"]}
    assert by_front["Design"].word.study_sentence is None
    for expression in ("same occurrence", "source excerpt choice"):
        payload = by_front[expression]
        assert payload.word.study_sentence is None and payload.word.study_sentence_source == "original"
        assert payload.word.occurrences == reviewed[expression].occurrences
        assert payload.word.source_spans == ((3, 5),)
        assert payload.word.sentence_id == "unit-3"
        assert reviewed[expression].study_sentence == auto_study
        fields = build_note(payload, config, set()).note["fields"]
        assert fields["sentence"] == original and fields["Translation"] == source_translation
        item = exported[expression]
        assert item["source_sentence"] == original and item.get("study_sentence") is None
        assert item["sentence_translation"] == source_translation and item["cue_start"] is None
    assert exported["other occurrence"]["study_sentence"] == auto_study
    assert exported["other occurrence"]["sentence_id"] == "unit-7"
    assert exported["manual choice"]["study_sentence"] == manual_study
    assert exported["unknown occurrence"]["study_sentence"] == auto_study
    assert exported["mismatched projection"]["study_sentence"] == auto_study


@pytest.mark.parametrize("use_original", [False, True])
def test_reading_study_uses_exact_local_excerpt_without_requesting_clean_native_examples(
    test_config,
    tmp_path,
    monkeypatch,
    use_original,
):
    from anki_miner.models.learning_candidate import from_tokenized_word
    from anki_miner.orchestration import episode_processor as processor_module
    from anki_miner.services.enrichment.pipeline import EpisodeEnrichment

    heading = "Wege nach der Schule Wie soll es nach dem Schulabschluss weitergehen?"
    exact = "Wie soll es nach dem Schulabschluss weitergehen?"
    clean = "Leider fehlt der bestellte Artikel."
    fragment = "Kleinwagen und Ersatzteile"
    two_sentences = "Bauarbeiten sind geplant. Die Straße ist gesperrt."
    sources = [(103.0, 103.0, heading), (141.0, 141.0, clean), (67.0, 67.0, fragment), (172.0, 172.0, two_sentences)]
    document = _document(
        [ReadingUnit(source, int(start), "p.1") for start, _, source in sources],
        kind="book",
    )

    def selected(surface, unit, source):
        offset = source.index(surface)
        return replace(
            _word(surface, unit),
            sentence=source,
            surface_start=offset,
            surface_end=offset + len(surface),
        )

    words = [
        selected("Schulabschluss", 103, heading),
        selected("Leider", 141, clean),
        selected("Kleinwagen", 67, fragment),
        # A corresponding excerpt must include every selected source anchor.
        selected("Bauarbeiten", 172, two_sentences),
        selected("Straße", 172, two_sentences),
    ]
    config = replace(test_config, ai_enabled=True, language="de")
    parser = MagicMock()
    parser.reading_entries.return_value = sources
    parser.parse_text_units.return_value = (words, [], collections.Counter(w.mined_form for w in words))
    anki = _make_anki_service()
    processor = _make_processor(config, subtitle_parser=parser, anki_service=anki)
    calls = []

    def enrich(_config, **kwargs):
        calls.append(kwargs)
        # Phrase extraction still sees the selected scope, but no paid native
        # study proposal is needed for either the exact excerpt or clean prose.
        assert kwargs["entries"] == sources
        assert kwargs["study_sentence_forms"] == {
            sources[2]: ("Kleinwagen",),
            sources[3]: ("Bauarbeiten", "Straße"),
        }
        return EpisodeEnrichment(study_retryable_entries={sources[2], sources[3]})

    def handoff(context):
        if context.stage == "post_native":
            return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)
        (item,) = context.native_study_examples
        assert (item.unit, item.original, item.study) == (103, heading, exact)
        assert context.unresolved_native_study_units == context.retryable_native_study_units == 2
        return PostCurationHandoffDecision(
            "anki_and_export",
            "json",
            tmp_path / "pass.json",
            native_use_original_units=(103,) if use_original else (),
        )

    monkeypatch.setattr(processor_module, "enrich_subtitle_entries", enrich)
    result = processor.process_reading(document, handoff_callback=handoff)
    assert result.success, result.errors
    assert len(calls) == 1
    cards = {card.word.mined_form: card.word for card in anki.last_card_data}
    chosen = cards["Schulabschluss"]
    assert chosen.sentence == heading
    assert chosen.study_sentence == (None if use_original else exact)
    assert chosen.study_sentence_source == ("original" if use_original else "source_excerpt")
    assert from_tokenized_word(chosen).study_sentence_source == chosen.study_sentence_source
    assert cards["Leider"].study_sentence is None
    assert cards["Kleinwagen"].study_sentence is None
    assert cards["Bauarbeiten"].study_sentence is None
    assert cards["Straße"].study_sentence is None


@pytest.mark.parametrize("accepted", [False, True])
def test_reading_continuation_retains_review_and_new_occurrence(test_config, tmp_path, monkeypatch, accepted):
    from anki_miner.models.learning_candidate import CandidateOccurrence, LearningCandidate, OccurrenceLearning
    from anki_miner.services.enrichment.pipeline import EpisodeEnrichment

    doc = _document([_unit(4), _unit(5)], kind="book")
    parser = MagicMock()
    parser.parse_text_units.return_value = ([_word("Hallo", 4)], None, collections.Counter({"Hallo": 1}))
    parser.reading_entries.return_value = [(4.0, 4.0, "Einsatz zeigen"), (5.0, 5.0, "Sie muss Einsatz zeigen.")]
    proc = _make_processor(replace(test_config, ai_enabled=True), subtitle_parser=parser)
    proc._READING_AI_UNIT_LIMIT = 1
    reviews = []

    def enrich(ctx, _document, _words, batch, *_args, **_kwargs):
        [(start, _, text)] = batch
        occurrence = CandidateOccurrence(
            source=f"unit {start}",
            sentence_id=str(start),
            source_sentence=text,
            learning=OccurrenceLearning(
                surface="Einsatz zeigen",
                category="collocation",
                study_example=f"Study at unit {start}.",
                study_example_source="ai",
            ),
        )
        ctx.learning_candidates = [
            LearningCandidate(
                kind="phrase",
                canonical_expression="Einsatz zeigen",
                surface="Einsatz zeigen",
                category="collocation",
                source=occurrence.source,
                sentence_id=occurrence.sentence_id,
                source_sentence=text,
                occurrences=[occurrence],
                study_sentence=occurrence.learning.study_example,
                study_sentence_source="ai",
            )
        ]
        return 0, EpisodeEnrichment()

    def review(_words, *, candidates):
        [candidate] = candidates
        reviews.append(candidate.sentence_id)
        return (
            [
                replace(
                    candidate,
                    study_sentence="Manual example.",
                    study_sentence_source="manual",
                    curation_state="accepted",
                )
            ]
            if accepted
            else []
        )

    def choose(context):
        if context.stage == "post_native":
            return PostCurationHandoffDecision(run_ai_enrichment=True, ai_sentence_scope="all")
        if context.remaining_ai_units:
            return PostCurationHandoffDecision(continue_reading_ai=True, output_selected=False)
        return PostCurationHandoffDecision("export_only", "json", tmp_path / "output.json")

    review.curates_learning_candidates = True
    monkeypatch.setattr(proc, "_enrich_reading_entries", enrich)
    result = proc.process_reading(doc, handoff_callback=choose, ai_review_callback=review)

    assert result.success, result.errors
    assert reviews == ["4.0"]
    if accepted:
        [row] = result.learning_candidates
        assert row.sentence_id == "4.0"
        assert row.study_sentence == "Manual example."
        assert row.study_sentence_source == "manual"
        assert [o.sentence_id for o in row.occurrences] == ["4.0", "5.0"]
        assert row.occurrences[1].learning.study_example == "Study at unit 5.0."
    else:
        assert not result.learning_candidates


def test_reading_activity_distinguishes_two_chunks_and_study_retry(test_config, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from anki_miner.gui.widgets._mining_tab_base import MiningTabBase
    from anki_miner.orchestration import episode_processor as processor_module
    from anki_miner.services.enrichment.pipeline import EpisodeEnrichment
    from anki_miner.services.enrichment.schemas import SentenceResult

    source = "Elegantes Design und intuitive Bedienung"
    clean = "Hilfe ist verfügbar."
    entries = [(3.0, 3.0, source), (4.0, 4.0, clean)]
    doc = _document([ReadingUnit(text, int(start), "ch.1") for start, _, text in entries], kind="book")
    words = [replace(_word("Design", 3), sentence=source), replace(_word("Hilfe", 4), sentence=clean)]
    parser = MagicMock()
    parser.reading_entries.return_value = entries
    parser.parse_text_units.return_value = (words, [], collections.Counter(w.mined_form for w in words))
    proc = _make_processor(replace(test_config, ai_enabled=True, language="de"), subtitle_parser=parser)
    proc._READING_AI_UNIT_LIMIT = 1

    def enrich(_config, **kwargs):
        [entry] = kwargs["entries"]
        sid = str(entry[0])
        outcome = SentenceEnrichment(sid, SentenceResult(sid, "success", (), ()), "succeeded")
        if kwargs["retry_study_sentences"]:
            assert entry == entries[0]
            return EpisodeEnrichment(
                sentences=(outcome,),
                sentence_counts={"succeeded": 1},
                study_sentences={entry: "Es bietet elegantes Design und intuitive Bedienung."},
            )
        return EpisodeEnrichment(
            sentences=(outcome,),
            sentence_counts={"succeeded": 1},
            study_retryable_entries={entry} if entry == entries[0] else set(),
        )

    log = MagicMock()
    gui = SimpleNamespace(log_widget=log, _ai_cancel_requested=False, _ai_task_handle=None)
    payloads = []

    class Handoff:
        def on_ai_enrichment_finished(self, **payload):
            payloads.append(payload["reading_activity"])
            MiningTabBase._gui_on_ai_finished(gui, payload)

        def choose(self, context):
            if context.stage == "post_native":
                return PostCurationHandoffDecision(run_ai_enrichment=True, ai_sentence_scope="all")
            if context.remaining_ai_units:
                return PostCurationHandoffDecision(continue_reading_ai=True, output_selected=False)
            if context.retryable_native_study_units:
                return PostCurationHandoffDecision(retry_native_study_sentences=True, output_selected=False)
            return PostCurationHandoffDecision("export_only", "json", tmp_path / "output.json")

    monkeypatch.setattr(processor_module, "enrich_subtitle_entries", enrich)
    result = proc.process_reading(doc, handoff_callback=Handoff().choose)
    assert result.success, result.errors
    assert result.ai_sentence_counts == {"succeeded": 2}
    assert [activity.extracted_total for activity in payloads] == [1, 2, 2]
    first, second, retry = [call.args[0] for call in log.append_success.call_args_list]
    assert "Current Reading chunk: 1/1" in first and "Reading extraction total: 1/1" in first
    assert "Current Reading chunk: 1/1" in second and "Reading extraction total: 2/2" in second
    assert "Reading study retry: 1/1" in retry and "Reading extraction total: 2/2" in retry
    assert "candidate" not in retry


def test_reading_selected_repair_reaches_mixed_review_before_output(test_config, tmp_path, monkeypatch):
    from anki_miner.orchestration import episode_processor as processor_module
    from anki_miner.services.enrichment.pipeline import EpisodeEnrichment

    original = "Das Fahrrad hat einen Bordcomputer."
    fragment = "eine eingebaute Lupe für die genaue Arbeit"
    fixed = "Es gibt eine eingebaute Lupe für die genaue Arbeit."
    entries = [(0.0, 0.0, original), (1.0, 1.0, fragment)]
    words = [
        replace(
            _word(form, int(start)),
            sentence=text,
            surface_start=text.index(form),
            surface_end=text.index(form) + len(form),
        )
        for (start, _, text), form in zip(entries, ("Fahrrad", "Lupe"), strict=True)
    ]
    doc = _document(
        [ReadingUnit(text, int(start), "p.1") for start, _, text in entries],
        kind="book",
    )
    parser = MagicMock()
    parser.reading_entries.return_value = entries
    parser.parse_text_units.return_value = (words, [], collections.Counter(w.mined_form for w in words))
    processor = _make_processor(replace(test_config, ai_enabled=True, language="de"), subtitle_parser=parser)
    destination = tmp_path / "reading.json"
    steps = []

    def enrich(_config, **kwargs):
        steps.append("provider")
        plan = kwargs["selected_word_plan"]
        assert [ex.text for ex in plan.pattern_examples] == [original]
        [repair] = plan.repair_inputs
        assert repair.text == fragment
        return EpisodeEnrichment(selected_word_plan=plan, selected_word_repairs={repair.sentence_id: fixed})

    class Review:
        def __call__(self, _words):
            raise AssertionError("Do not drop back to an AI-only table")

        def enrichment_curation_callback(self, shown, **kwargs):
            steps.append("review")
            assert [w.sentence for w in shown] == [original, fragment]
            assert shown[1].study_sentence == fixed
            assert not kwargs["candidates"] and not kwargs["needing_example"]
            assert not destination.exists()
            return shown

    def handoff(context):
        if context.stage == "post_native":
            steps.append("choice")
            return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)
        steps.append("output")
        return PostCurationHandoffDecision("export_only", "json", destination)

    monkeypatch.setattr(processor_module, "enrich_subtitle_entries", enrich)
    result = processor.process_reading(doc, handoff_callback=handoff, ai_review_callback=Review())
    assert result.success, result.errors
    assert result.exported_count == 2 and result.cards_created == 0
    assert steps == ["choice", "provider", "review", "output"]


def test_reading_keeps_candidate_outcome_id_but_displays_the_expression(test_config, monkeypatch):
    from anki_miner.gui.utils.result_copy import not_mined_lines
    from anki_miner.models.learning_candidate import LearningCandidate

    config = replace(test_config, language="de", output_mode="anki_only")
    parser = MagicMock()
    parser.parse_text_units.return_value = ([], None, collections.Counter())
    anki = _make_anki_service()
    processor = _make_processor(config, subtitle_parser=parser, anki_service=anki)
    candidate = LearningCandidate(
        "phrase",
        "unter Druck stehen",
        "steht unter Druck",
        "collocation",
        source_sentence="Er steht unter Druck.",
        curation_state="accepted",
    )
    machine_key = f"candidate:{candidate.candidate_id}"

    def fake_handoff(ctx, *_args):
        ctx.learning_candidates = [candidate]
        return PostCurationHandoffDecision(output_mode="anki_only")

    def create(card_data, _progress=None):
        assert [payload.word.canonical_expression for payload in card_data] == [candidate.canonical_expression]
        anki.last_not_created = {machine_key: "duplicate"}
        anki.last_skipped_duplicates = 1
        return []

    monkeypatch.setattr(processor, "_reading_handoff", fake_handoff)
    anki.create_cards_batch.side_effect = create
    result = processor.process_reading(
        _document([_unit(0)], kind="book"),
        handoff_callback=lambda _ctx: PostCurationHandoffDecision(output_mode="anki_only"),
    )

    assert result.not_mined is not None
    assert result.not_mined.forms(NotMinedReason.ANKI_DUPLICATE) == {machine_key}
    assert anki.last_not_created == {machine_key: "duplicate"}
    assert not_mined_lines(result.not_mined) == [
        (NotMinedReason.ANKI_DUPLICATE, "Anki already has a card for it (1): unter Druck stehen"),
    ]
