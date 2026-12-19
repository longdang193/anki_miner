"""Focused regression tests for Markdown/CSV/JSON terminal reporting, retry, and AI diagnostic Activity details."""

from __future__ import annotations

import contextlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from anki_miner.cli import discover, entry
from anki_miner.config import AnkiMinerConfig
from anki_miner.gui.capabilities import CapabilityTarget
from anki_miner.gui.controllers.task_registry import TaskRegistry
from anki_miner.gui.widgets._mining_tab_base import MiningTabBase
from anki_miner.gui.widgets.log_widget import LogWidget
from anki_miner.models.curation import PostCurationHandoffContext, PostCurationHandoffDecision
from anki_miner.models.learning_candidate import CandidateOccurrence, LearningCandidate
from anki_miner.orchestration import episode_processor as ep_mod
from anki_miner.presenters import NullPresenter
from anki_miner.services import rich_export as rich_export_mod
from anki_miner.services.enrichment.pipeline import EpisodeEnrichment
from anki_miner.services.enrichment.schemas import SentenceDiagnostic, SentenceResult, ValidationFlag
from anki_miner.services.enrichment.service import SentenceEnrichment
from anki_miner.services.word_filter import WordFilterService
from anki_miner.utils.atomic_io import atomic_write_new_path
from tests.conftest import build_processor
from tests.unit._processor_fixtures import make_word


class _ActivityTab(MiningTabBase):
    TASK_ID = "single_episode"
    TASK_OWNER = CapabilityTarget(main_tab="Mine", subtab="Single Episode")

    def __init__(self, config: AnkiMinerConfig) -> None:
        super().__init__()
        self.config = config
        self.worker_thread = None
        self.log_widget = LogWidget()
        self.registry = TaskRegistry()
        self._task_registry = self.registry
        self._init_curation_bridge()

    def _commit_known_words(self, forms):
        return len(list(forms))


@pytest.fixture
def processor(test_config, mock_services):
    return build_processor(
        config=test_config,
        **mock_services,
        presenter=NullPresenter(),
    )


def _sample_ai_candidate(expression: str = "keine Ahnung haben") -> LearningCandidate:
    occ = CandidateOccurrence(
        source="ep01.srt",
        episode="ep01",
        sentence_id="ep01:abc:0",
        source_sentence="Ich habe keine Ahnung.",
        source_spans=((2, 3),),
        cue_start=1.0,
        cue_end=2.5,
    )
    return LearningCandidate(
        kind="phrase",
        canonical_expression=expression,
        surface="keine Ahnung",
        category="collocation",
        definition="to have no idea",
        sentence_id="ep01:abc:0",
        source_sentence="Ich habe keine Ahnung.",
        source_spans=((2, 3),),
        cue_start=1.0,
        cue_end=2.5,
        source="ep01.srt",
        episode="ep01",
        occurrences=[occ],
        extraction_method="ai",
    )


def test_ai_activity_details_show_safe_sentence_item_and_reason_without_secrets(qtbot, tmp_path: Path) -> None:
    sub = tmp_path / "ep01.srt"
    sub.write_text("", encoding="utf-8")
    tab = _ActivityTab(AnkiMinerConfig(ai_enabled=True))
    qtbot.addWidget(tab)

    diag = SentenceDiagnostic(
        sentence_id="ep01:abc:0",
        code="invalid_item",
        message="Category is not allowed",
        item_index=1,
    )
    partial = EpisodeEnrichment(
        sentences=(
            SentenceEnrichment(
                "ep01:abc:0",
                SentenceResult(
                    "ep01:abc:0",
                    "partial",
                    (),
                    (ValidationFlag("invalid_item", "Category is not allowed", item_index=1),),
                ),
                "partial",
                warning_codes=("invalid_item",),
                diagnostics=(diag,),
            ),
        ),
        candidates=[],
        warning_codes=["invalid_item"],
        sentence_counts={"partial": 1},
        state="partial",
        error_detail="Provider key sk-secret-99999999 rejected",
        run_id="run-diag-1",
        diagnostics=(diag,),
    )
    try:
        tab.on_ai_enrichment_started(sub, "ep01")
        tab.on_ai_enrichment_finished(
            enrichment=partial,
            subtitle_file=sub,
            video_file=None,
            episode_name="ep01",
            source_label="Show — ep01",
            dialogue_entries=[(1.0, 2.5, "Geheimer Dialog")],
            handoff_decision=PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False),
        )
        qtbot.waitUntil(lambda: tab.log_widget.ai_activity_state() == "partial", timeout=3000)

        err_text = tab.log_widget.ai_error_label.text()
        assert "ep01:abc:0" in err_text
        assert "item 1" in err_text
        assert "Category is not allowed" in err_text
        assert "invalid_item" in err_text
        assert "sk-secret-99999999" not in err_text
        assert "Geheimer Dialog" not in err_text
    finally:
        tab.registry.shutdown()


@pytest.mark.parametrize("fmt,ext,label", [("markdown", "md", "Markdown"), ("csv", "csv", "CSV"), ("json", "json", "JSON")])
def test_export_terminal_outcomes_and_retry_across_formats_independent_of_ai_and_anki(
    processor, mock_services, tmp_path: Path, qtbot, monkeypatch, fmt: str, ext: str, label: str
) -> None:
    sub = tmp_path / "ep01.srt"
    vid = tmp_path / "ep01.mkv"
    sub.write_text("", encoding="utf-8")
    vid.write_text("", encoding="utf-8")
    dest = tmp_path / f"candidates.{ext}"

    processor.config = replace(processor.config, ai_enabled=True, language="de", merge_incomplete_cues=False)
    word = make_word(lemma="Ahnung", surface="Ahnung", start_time=1.0, pos="NOUN")
    mock_services["subtitle_parser"].parse_subtitle_file.return_value = [word]
    mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([word], [])
    mock_services["subtitle_parser"].parse_raw_entries_with_source.return_value = [
        (1.0, 2.5, "Ich habe keine Ahnung.", "Ich habe keine Ahnung.")
    ]
    mock_services["anki_service"].get_existing_vocabulary.return_value = set()
    mock_services["word_filter"].filter_unknown.return_value = [word]
    mock_services["definition_service"].get_definitions_batch.return_value = ["idea"]

    ai_calls = 0

    def fake_enrich(*_a, **_kw):
        nonlocal ai_calls
        ai_calls += 1
        diag = SentenceDiagnostic("ep01:abc:0", "invalid_item", "Category is not allowed", item_index=1)
        return EpisodeEnrichment(
            candidates=[_sample_ai_candidate()],
            sentences=(
                SentenceEnrichment(
                    "ep01:abc:0",
                    SentenceResult("ep01:abc:0", "partial", (), (ValidationFlag("invalid_item", "Category is not allowed", 1),)),
                    "partial",
                    warning_codes=("invalid_item",),
                    diagnostics=(diag,),
                ),
            ),
            warning_codes=["invalid_item"],
            sentence_counts={"partial": 1},
            state="partial",
            run_id="run-partial-export",
            diagnostics=(diag,),
        )

    monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", fake_enrich)

    tab = _ActivityTab(processor.config)
    qtbot.addWidget(tab)

    try:
        # 1) Publication fails while AI was partial -> export strip/log report failure, AI warning remains visible.
        @contextlib.contextmanager
        def fail_publish(target: Path):
            with atomic_write_new_path(target) as staged:
                yield staged
                raise OSError("RAW_OS_ERR /secret/path Geheimer Dialog")

        monkeypatch.setattr(rich_export_mod, "atomic_write_new_path", fail_publish)

        def accept_all(words, *, candidates=None):
            for c in candidates or ():
                c.curation_state = "accepted"
            return list(candidates if candidates is not None else words)

        accept_all.curates_learning_candidates = True  # type: ignore[attr-defined]

        def handoff(ctx: PostCurationHandoffContext) -> PostCurationHandoffDecision:
            if ctx.stage == "post_native":
                return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)
            return PostCurationHandoffDecision(
                output_mode="export_only",
                rich_export_format=fmt,
                rich_export_path=dest,
                run_ai_enrichment=False,
            )

        res = processor.process_episode(
            vid,
            sub,
            curation_callback=accept_all,
            handoff_callback=handoff,
        )
        assert res.export_outcome is not None
        assert res.export_outcome.status == "failed"
        assert (res.export_outcome.expected_count, res.export_outcome.published_count, res.export_outcome.failed_count) == (
            2,
            0,
            2,
        )
        assert not dest.exists()
        assert len(res.prepared_export_candidates) == 2

        tab.on_ai_enrichment_finished(
            enrichment=fake_enrich(),
            subtitle_file=sub,
            video_file=vid,
            episode_name="ep01",
            source_label="Show — ep01",
            dialogue_entries=[(1.0, 2.5, "Ich habe keine Ahnung.")],
            handoff_decision=PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False),
        )
        tab._record_receipt_result(res)

        assert tab.log_widget.ai_activity_state() == "partial"
        assert tab.log_widget.export_activity_state() == "failed"
        assert f"{label} Export" in tab.log_widget.export_task_label.text()
        assert "expected 2" in tab.log_widget.export_progress_label.text()
        assert "published 0" in tab.log_widget.export_progress_label.text()
        assert "RAW_OS_ERR" not in tab.log_widget.export_error_label.text()
        assert tab.log_widget.export_retry_button.isEnabled()

        # 2) Retry export without rerunning AI enrichment -> succeeds and distinguishes retry.
        monkeypatch.undo()
        ai_calls_before_retry = ai_calls

        def _fake_create_proc(cfg, _pres, _stats):
            return build_processor(config=cfg, **mock_services, presenter=NullPresenter())

        with patch("anki_miner.gui.utils.service_factory.create_episode_processor", _fake_create_proc):
            tab.log_widget.export_retry_button.click()
            qtbot.waitUntil(lambda: tab.log_widget.export_activity_state() == "succeeded", timeout=4000)

        assert ai_calls == ai_calls_before_retry
        assert dest.is_file()
        assert "Retry #2" in tab.log_widget.export_task_label.text()
        assert "2 published" in tab.log_widget.export_progress_label.text()
        assert f"[Export] {label} retry #2 succeeded: 2 record(s) written to {dest}" in tab.log_widget.text_edit.toPlainText()
        assert tab.log_widget.ai_activity_state() == "partial"
    finally:
        tab.registry.shutdown()


@pytest.mark.parametrize("fmt,ext,label", [("markdown", "md", "Markdown"), ("csv", "csv", "CSV"), ("json", "json", "JSON")])
def test_cancelled_export_reports_cancelled_not_success_and_writes_no_file(
    processor, mock_services, tmp_path: Path, qtbot, monkeypatch, fmt: str, ext: str, label: str
) -> None:
    sub = tmp_path / "ep01.srt"
    vid = tmp_path / "ep01.mkv"
    sub.write_text("", encoding="utf-8")
    vid.write_text("", encoding="utf-8")
    dest = tmp_path / f"cancelled.{ext}"

    processor.config = replace(processor.config, ai_enabled=False)
    word = make_word(lemma="食べる", surface="食べた", pos="動詞")
    mock_services["subtitle_parser"].parse_subtitle_file.return_value = [word]
    mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([word], [])
    mock_services["anki_service"].get_existing_vocabulary.return_value = set()
    mock_services["word_filter"].filter_unknown.return_value = [word]

    def cancel_during_lookup(*_a, **_kw):
        processor.cancel()
        return ["to eat"]

    mock_services["definition_service"].get_definitions_batch.side_effect = cancel_during_lookup

    res = processor.process_episode(
        vid,
        sub,
        curation_callback=lambda words, **kw: list(words),
        handoff_callback=lambda _ctx: PostCurationHandoffDecision(
            output_mode="export_only",
            rich_export_format=fmt,
            rich_export_path=dest,
            run_ai_enrichment=False,
        ),
    )

    assert res.export_outcome is not None
    assert res.export_outcome.status == "cancelled"
    assert res.export_outcome.published_count == 0
    assert res.exported_count == 0
    assert res.export_path == ""
    assert not dest.exists()

    tab = _ActivityTab(processor.config)
    qtbot.addWidget(tab)
    try:
        tab._record_receipt_result(res)
        assert tab.log_widget.export_activity_state() == "cancelled"
        assert f"[Export] {label} cancelled before publication" in tab.log_widget.text_edit.toPlainText()
        assert tab.log_widget.export_retry_button.isEnabled()
    finally:
        tab.registry.shutdown()


def test_cli_discover_reports_reconciled_export_counts_when_export_fails_and_anki_succeeds(
    monkeypatch, capfd, test_config, tmp_path: Path
) -> None:
    cfg = replace(
        test_config,
        known_words_db_path=tmp_path / "known_words.db",
        stats_db_path=tmp_path / "stats.db",
        anki_fields={**test_config.anki_fields, "audio": "", "picture": ""},
        ai_enabled=False,
    )
    monkeypatch.setattr(entry, "_prepare_process", lambda: None)
    monkeypatch.setattr(entry, "_start_log", lambda _log_path: None)
    monkeypatch.setattr(entry, "_settings_exist", lambda: True)
    monkeypatch.setattr(entry.GUIConfigManager, "load_config", classmethod(lambda cls: cfg))
    monkeypatch.setattr(discover, "stale_resource_reimport_error", lambda _cfg: None, raising=False)
    monkeypatch.setattr("anki_miner.cli.runner.stale_resource_reimport_error", lambda _cfg: None)

    sub = tmp_path / "ep01.srt"
    sub.write_text("1\n00:00:01,000 --> 00:00:02,000\n猫がいる。\n", encoding="utf-8")
    export_file = tmp_path / "out.json"

    word = make_word(lemma="猫", surface="猫", pos="名詞")
    parser = MagicMock()
    parser.last_parse_rejects = {}
    parser.ambiguous_reading_count = 0
    parser.parse_subtitle_file.return_value = [word]
    parser.parse_subtitle_file_with_index.return_value = ([word], [])
    parser.count_lemmas.return_value = {"猫": 1}

    defs = MagicMock()
    defs.has_usable_offline_provider.return_value = True
    defs.has_offline_definitions.return_value = {word.mined_form: True}
    defs.offline_term_identities.return_value = {}
    defs.offline_term_readings.return_value = {}
    defs.get_definitions_batch.return_value = ["cat"]

    anki = MagicMock()
    anki.verify_card_target.return_value = None
    anki.get_existing_vocabulary.return_value = set()
    anki.create_cards_batch.return_value = [501]
    anki.last_created_note_ids = [501]
    anki.last_created_mined_forms = [word.mined_form]
    anki.last_created_lemmas = ["猫"]
    anki.last_not_created = {}
    anki.last_media_store_failures = 0
    anki.last_skipped_duplicates = 0

    shared = MagicMock()
    shared.definition_service = defs
    shared.load_result.info = []
    shared.load_result.warnings = []

    monkeypatch.setattr(discover, "AnkiService", lambda _cfg: anki)
    monkeypatch.setattr(discover, "create_shared_lookup_services", lambda _cfg: shared)
    monkeypatch.setattr(
        discover,
        "create_episode_processor",
        lambda config, presenter, stats_service, *, anki_service, shared_lookup, with_known_words_db=True: build_processor(
            config=config,
            subtitle_parser=parser,
            word_filter=WordFilterService(config),
            definition_service=defs,
            anki_service=anki_service,
            presenter=presenter,
            stats_service=stats_service,
        ),
    )

    @contextlib.contextmanager
    def fail_publish(target: Path):
        with atomic_write_new_path(target) as staged:
            yield staged
            raise OSError("simulated failure")

    monkeypatch.setattr(rich_export_mod, "atomic_write_new_path", fail_publish)

    rc = entry.main(
        [
            "discover",
            str(sub),
            "--output-mode",
            "anki_and_export",
            "--output",
            str(export_file),
            "--accept-all",
        ]
    )

    assert rc == 1
    events = [json.loads(line) for line in capfd.readouterr().out.splitlines()]
    result = events[-1]
    assert result["status"] == "partial"
    assert result["destinations"]["anki"]["status"] == "succeeded"
    assert result["destinations"]["anki"]["cards_created"] == 1
    exp = result["destinations"]["export"]
    assert exp["status"] == "failed"
    assert exp["expected_count"] == 1
    assert exp["serialized_count"] == 1
    assert exp["published_count"] == 0
    assert exp["failed_count"] == 1
    assert exp["path"] is None
    assert not export_file.exists()


@pytest.mark.parametrize("available", [False, True])
def test_retry_discovery_media_retains_source_fields_and_acceptance_metadata(
    processor, mock_services, tmp_path, qtbot, monkeypatch, available,
):
    sub = tmp_path / "ep01.srt"
    video = tmp_path / "ep01.mp4"
    target = tmp_path / "candidates.json"
    sub.touch()
    video.touch()
    processor.config = replace(
        processor.config, ai_enabled=True, output_mode="export_only", rich_export_path=target, rich_export_format="json"
    )
    candidate = _sample_ai_candidate()
    mock_services["subtitle_parser"].parse_subtitle_file.return_value = []
    mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([], [])
    mock_services["subtitle_parser"].parse_raw_entries.return_value = [(1.0, 2.5, "Ich habe keine Ahnung.")]
    extractor = mock_services["media_extractor"]
    extractor.extract_media_batch.return_value = []

    ai_calls = 0

    def fake_enrich(ctx, *_args, **_kwargs):
        nonlocal ai_calls
        ai_calls += 1
        ctx.learning_candidates = [candidate]

    monkeypatch.setattr(processor, "_enrich_episode_sentences", fake_enrich)
    fields = ("expression", "audio", "screenshot")
    discovery = processor.discover_subtitles(sub, video_file=video, export_fields=fields)
    result = discovery.result
    assert result.export_outcome is not None
    assert result.export_outcome.error_code == "export_required_media_missing"
    assert not target.exists()
    assert result.prepared_export_fields == fields
    assert result.prepared_export_candidates[0].video_file == video
    assert candidate.video_file is None

    def extract(source, words, _progress, *, temp_folder, include_screenshot, include_audio, **_kwargs):
        from anki_miner.models.media import MediaData

        assert source == video
        assert include_screenshot and include_audio
        audio = temp_folder / "clip.mp3"
        picture = temp_folder / "frame.png"
        audio.write_bytes(b"synthetic audio")
        if not available:
            picture.write_bytes(b"synthetic image")
        return [(word, MediaData(audio_path=audio, screenshot_path=picture)) for word in words]

    extractor.extract_media_batch.side_effect = extract
    monkeypatch.setattr(
        "anki_miner.gui.utils.service_factory.create_episode_processor",
        lambda cfg, _pres, _stats: build_processor(config=cfg, **mock_services, presenter=NullPresenter()),
    )
    tab = _ActivityTab(processor.config)
    qtbot.addWidget(tab)
    try:
        tab._record_receipt_result(result)
        if available:
            assert not tab.log_widget.export_retry_available_button.isHidden()
            tab.log_widget.export_retry_available_button.click()
        else:
            tab.log_widget.export_retry_button.click()
        qtbot.waitUntil(lambda: tab.log_widget.export_activity_state() == "succeeded", timeout=3000)
        data = json.loads(target.read_text())
        record = data["records"][0]
        assert data["discovery_id"] == discovery.discovery_id
        assert (target.parent / record["audio"]).is_file()
        if available:
            assert record["screenshot"] is None
            assert record["audio_status"] == "available" and record["screenshot_status"] == "missing"
        else:
            assert (target.parent / record["screenshot"]).is_file()
        assert ai_calls == 1
        mock_services["anki_service"].create_cards_batch.assert_not_called()
    finally:
        tab.registry.shutdown()
