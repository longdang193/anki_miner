"""Regression tests for confirmed post-curation handoff, AI pass, Activity strip, and resume."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPalette
from PyQt6.QtWidgets import QApplication, QDialog, QVBoxLayout

from anki_miner.config import AnkiMinerConfig
from anki_miner.exceptions import AnkiConnectionError, SetupError
from anki_miner.gui.capabilities import CapabilityTarget
from anki_miner.gui.controllers.task_registry import TaskOutcome, TaskRegistry
from anki_miner.gui.resources.styles.theme import Theme
from anki_miner.gui.widgets._mining_tab_base import MiningTabBase, RetainedAIEnrichmentRun
from anki_miner.gui.widgets.base import WorkflowActionBar
from anki_miner.gui.widgets.dialogs.post_curation_handoff_dialog import PostCurationHandoffDialog
from anki_miner.gui.widgets.dialogs.word_curation_dialog import WordCurationDialog
from anki_miner.gui.widgets.log_widget import LogWidget
from anki_miner.gui.widgets.progress_widget import ProgressWidget
from anki_miner.models.curation import (
    PostCurationHandoffContext,
    PostCurationHandoffDecision,
)
from anki_miner.models.learning_candidate import CandidateOccurrence, LearningCandidate
from anki_miner.orchestration import episode_processor as ep_mod
from anki_miner.presenters import NullPresenter
from anki_miner.services.ai.client import ConnectionData, Provider
from anki_miner.services.enrichment import service as enrich_svc
from anki_miner.services.enrichment.pipeline import EpisodeEnrichment
from anki_miner.services.enrichment.schemas import (
    SentenceResult,
    make_sentence,
)
from anki_miner.services.enrichment.service import (
    EnrichmentProgress,
    EnrichmentRunOptions,
    SentenceEnrichment,
    enrich_sentences,
)
from tests.conftest import build_processor
from tests.unit._processor_fixtures import make_media, make_word


@pytest.fixture
def processor(test_config, mock_services):
    return build_processor(
        config=test_config,
        **mock_services,
        presenter=NullPresenter(),
    )


class _WorkflowTab(MiningTabBase):
    TASK_ID = "single_episode"
    TASK_OWNER = CapabilityTarget(main_tab="Mine", subtab="Single Episode")

    def __init__(self) -> None:
        super().__init__()
        self.config = AnkiMinerConfig(
            ai_enabled=True,
            ai_provider="openai",
            ai_default_model="gpt-4o-mini",
            ai_provider_base_urls={"openai": "https://api.openai.com/v1"},
        )
        self.worker_thread = None
        self.log_widget = LogWidget()
        self.registry = TaskRegistry()
        self._task_registry = self.registry
        self._init_curation_bridge()

    def _commit_known_words(self, forms):
        return len(list(forms))


def test_running_ai_owns_stall_warning_instead_of_waiting_queue(qtbot, monkeypatch, caplog):
    class _ReadingWorkflowTab(_WorkflowTab):
        TASK_ID = "queue.reading.novels"
        TASK_OWNER = CapabilityTarget(main_tab="Reading", subtab="Novels")

    tab = _ReadingWorkflowTab()
    qtbot.addWidget(tab)
    registry = tab.registry
    clock = 0.0
    monkeypatch.setattr(registry, "_now", lambda now: clock if now is None else now)
    parent = tab._publish_task_start("Reading queue", total=1)
    assert parent is not None
    parent.stage(index=0, total=0, name="Checking Anki destination")
    clock = 2.0
    tab.on_ai_enrichment_started(None, "Novel")
    clock = 45.0
    tab.on_ai_enrichment_progress(EnrichmentProgress("in_progress", 2703, 17, 17, 0, 0, 0, 2686, 100, 1))

    registry.tick(now=63.0)
    parent_snapshot = registry.snapshot(tab.TASK_ID)
    child_snapshot = registry.snapshot(f"{tab.TASK_ID}.ai")
    assert parent_snapshot is not None and child_snapshot is not None
    assert (child_snapshot.current, child_snapshot.total) == (17, 2703)
    assert (parent_snapshot.current, parent_snapshot.total) == (0, 1)
    assert not [record for record in caplog.records if record.getMessage().startswith("Task stalled:")]
    assert parent_snapshot.stage_name == "Running AI sentence enrichment"

    registry.tick(now=110.0)
    stalls = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Task stalled:")]
    assert len(stalls) == 1
    assert "id=queue.reading.novels.ai " in stalls[0]

    clock = 120.0
    tab.on_ai_enrichment_finished(enrichment=EpisodeEnrichment())
    assert tab._ai_task_handle is None
    assert registry.snapshot(tab.TASK_ID).stage_name == ""
    registry.tick(now=180.0)
    stalls = [record.getMessage() for record in caplog.records if record.getMessage().startswith("Task stalled:")]
    assert len(stalls) == 2
    assert "id=queue.reading.novels " in stalls[-1]
    registry.shutdown()


def _sample_candidate(expression: str = "Wie bitte") -> LearningCandidate:
    occ = CandidateOccurrence(
        source="ep01.srt",
        episode="ep01",
        sentence_id="s1",
        source_sentence="Wie bitte?",
        source_spans=((0, 1),),
        cue_start=1.0,
        cue_end=2.5,
    )
    return LearningCandidate(
        kind="phrase",
        canonical_expression=expression,
        surface=expression,
        category="conversational_chunk",
        definition="pardon?",
        sentence_id="s1",
        source_sentence="Wie bitte?",
        source_spans=((0, 1),),
        cue_start=1.0,
        cue_end=2.5,
        source="ep01.srt",
        episode="ep01",
        occurrences=[occ],
        extraction_method="ai",
    )


class TestPostCurationHandoffDialog:
    def test_selected_json_and_available_media_are_explicit_output_choices(self, qtbot, tmp_path) -> None:
        context = PostCurationHandoffContext(
            native_selected_count=1,
            native_total_count=1,
            episode_name="Sample",
            subtitle_file=tmp_path / "source.srt",
            stage="output",
        )
        config = AnkiMinerConfig(
            output_mode="export_only",
            rich_export_format="json",
            rich_export_path=tmp_path / "sample.json",
        )
        dialog = PostCurationHandoffDialog(context, config)
        qtbot.addWidget(dialog)
        dialog.show()
        assert dialog.json_scope_combo.currentData() == "full_provenance"
        assert dialog.media_policy_combo.currentData() == "require_all"
        assert not dialog.export_audio_checkbox.isChecked()
        dialog.json_scope_combo.setCurrentIndex(dialog.json_scope_combo.findData("selected_fields"))
        for index in range(dialog.export_field_list.count()):
            item = dialog.export_field_list.item(index)
            if item.text() != "Expression":
                item.setCheckState(Qt.CheckState.Unchecked)
        dialog.export_audio_checkbox.click()
        dialog.media_policy_combo.setCurrentIndex(dialog.media_policy_combo.findData("available"))
        dialog.confirm_output_button.click()
        decision = dialog.decision()
        assert decision.rich_export_fields == ("expression", "audio", "audio_clip_start", "audio_clip_end")
        assert decision.rich_export_policy.json_scope == "selected_fields"
        assert decision.rich_export_policy.media_policy == "available"

    def test_export_only_guard_disables_anki_destinations_and_labels_paid_action(self, qtbot) -> None:
        context = PostCurationHandoffContext(
            native_selected_count=1,
            native_total_count=1,
            episode_name="Ch. 1",
            subtitle_file=None,
            anki_available=False,
            export_only_required=True,
        )
        config = AnkiMinerConfig(
            ai_enabled=True,
            ai_default_model="test-model",
            ai_provider="openai",
            ai_provider_base_urls={"openai": "https://api.openai.com/v1"},
        )
        dialog = PostCurationHandoffDialog(context, config)
        qtbot.addWidget(dialog)
        dialog.show()
        assert "File Export" in dialog.start_ai_button.text()
        dialog.start_ai_button.click()
        assert dialog.decision().run_ai_enrichment
        assert dialog.decision().output_mode == "export_only"
        assert not dialog.decision().output_selected

        output = PostCurationHandoffDialog(replace(context, stage="output"), config)
        qtbot.addWidget(output)
        assert not output.anki_only_radio.isEnabled()
        assert not output.anki_and_export_radio.isEnabled()
        assert output.selected_output_mode() == "export_only"

    @pytest.mark.parametrize("native_total", [0, 4])
    def test_export_only_guard_can_finish_without_ai_or_output(self, qtbot, native_total) -> None:
        context = PostCurationHandoffContext(
            native_selected_count=0,
            native_total_count=native_total,
            episode_name="Episode",
            subtitle_file=None,
            anki_available=False,
            export_only_required=True,
        )
        config = AnkiMinerConfig(
            ai_enabled=True,
            ai_default_model="test-model",
            ai_provider="openai",
            ai_provider_base_urls={"openai": "https://api.openai.com/v1"},
        )
        dialog = PostCurationHandoffDialog(context, config)
        qtbot.addWidget(dialog)
        dialog.show()
        assert dialog.continue_without_ai_button.text() == "Finish (no output)"

        dialog.continue_without_ai_button.click()

        assert dialog.result() == QDialog.DialogCode.Accepted
        decision = dialog.decision()
        assert decision is not None
        assert decision.output_mode == "export_only"
        assert not decision.run_ai_enrichment
        assert decision.rich_export_path is None

    def test_reading_scope_limit_can_switch_back_to_selected_words(self, qtbot) -> None:
        context = PostCurationHandoffContext(
            subtitle_file=None,
            episode_name="Ch. 1",
            native_selected_count=1,
            native_total_count=3,
            ai_selected_word_sentences=1,
            ai_eligible_sentences=301,
            ai_unit_limit=300,
        )
        config = AnkiMinerConfig(
            ai_enabled=True,
            ai_default_model="test-model",
            ai_provider="openai",
            ai_provider_base_urls={"openai": "https://api.openai.com/v1"},
        )
        dialog = PostCurationHandoffDialog(context, config)
        qtbot.addWidget(dialog)
        dialog.show()

        assert dialog.start_ai_button.isEnabled()
        assert "only for repair" in dialog.ai_description_label.text()
        dialog.all_sentences_scope_radio.click()
        assert dialog.start_ai_button.isEnabled()
        assert "start with 300" in dialog.ai_status_label.text()
        dialog.selected_words_scope_radio.click()
        assert dialog.start_ai_button.isEnabled()
        dialog.continue_without_ai_button.click()
        assert dialog.output_card.isVisible()
        assert dialog.export_only_radio.isVisible()

    def test_defaults_validation_and_zero_native_state(self, tmp_path: Path, qtbot) -> None:
        sub = tmp_path / "ep01.srt"
        sub.write_text("", encoding="utf-8")
        cfg = AnkiMinerConfig(
            ai_enabled=True,
            ai_provider="openai",
            ai_default_model="gpt-4o-mini",
            ai_provider_base_urls={"openai": "https://api.openai.com/v1"},
        )
        # 1) Post-native handoff with AI ready hides output destination until AI review or AI decline.
        ctx = PostCurationHandoffContext(
            subtitle_file=sub,
            episode_name="ep01",
            native_selected_count=0,
            native_total_count=2,
            anki_available=False,
            ai_eligible_sentences=5,
        )
        dlg = PostCurationHandoffDialog(ctx, cfg)
        qtbot.addWidget(dlg)
        dlg.show()

        assert not dlg.output_card.isVisible()
        assert dlg.ai_card.isVisible()
        assert dlg.start_ai_button.isEnabled()
        assert not dlg.selected_words_scope_radio.isEnabled()
        assert dlg.all_sentences_scope_radio.isChecked()
        assert dlg.selected_ai_sentence_scope() == "all"
        assert "ai-only" in dlg.ai_description_label.text().lower()
        assert "5 eligible unit(s) (all dialogue)" in dlg.ai_status_label.text()
        assert dlg.continue_without_ai_button.text() == "Finish (no output)"
        assert dlg.continue_without_ai_button.isEnabled()

        dlg.start_ai_button.click()
        decision = dlg.decision()
        assert decision == PostCurationHandoffDecision(
            output_mode="anki_only",
            rich_export_format="markdown",
            rich_export_path=None,
            run_ai_enrichment=True,
            ai_sentence_scope="all",
            output_selected=False,
        )

        # 2) Declining AI when native words are confirmed transitions to output destination choice.
        native_ctx = PostCurationHandoffContext(
            subtitle_file=sub,
            episode_name="ep01",
            native_selected_count=2,
            native_total_count=2,
            anki_available=True,
            ai_eligible_sentences=5,
        )
        native_dlg = PostCurationHandoffDialog(native_ctx, cfg)
        qtbot.addWidget(native_dlg)
        native_dlg.show()
        assert not native_dlg.output_card.isVisible()
        assert native_dlg.continue_without_ai_button.text() == "Continue without AI"
        native_dlg.continue_without_ai_button.click()
        assert native_dlg.output_card.isVisible()
        assert not native_dlg.ai_card.isVisible()
        assert native_dlg.anki_only_radio.isChecked()
        assert native_dlg.confirm_output_button.isEnabled()
        native_dlg.set_output_mode("export_only")
        assert not native_dlg.confirm_output_button.isEnabled()
        assert not native_dlg.export_validation_label.isHidden()
        native_dlg.back_button.click()
        assert native_dlg.ai_card.isVisible()
        assert not native_dlg.output_card.isVisible()
        native_dlg.close()

        # 3) Post-AI output stage presents Anki-only default and export format/path validation.
        output_ctx = PostCurationHandoffContext(
            subtitle_file=sub,
            episode_name="ep01",
            native_selected_count=2,
            native_total_count=4,
            anki_available=False,
            stage="output",
            ai_selected_count=3,
        )
        out_dlg = PostCurationHandoffDialog(output_ctx, cfg)
        qtbot.addWidget(out_dlg)
        out_dlg.show()
        assert out_dlg.output_card.isVisible()
        assert not out_dlg.ai_card.isVisible()
        assert out_dlg.anki_only_radio.isChecked()
        assert out_dlg.selected_output_mode() == "anki_only"
        assert out_dlg.anki_offline_note.isVisible()
        assert out_dlg.confirm_output_button.isEnabled()

        out_dlg.set_output_mode("export_only")
        assert not out_dlg.confirm_output_button.isEnabled()
        assert not out_dlg.export_validation_label.isHidden()

        export_path = tmp_path / "out.csv"
        out_dlg.rich_export_format_combo.setCurrentIndex(out_dlg.rich_export_format_combo.findData("csv"))
        out_dlg.rich_export_path_edit.setText(str(export_path))
        assert out_dlg.confirm_output_button.isEnabled()
        assert out_dlg.export_validation_label.isHidden()

        out_dlg.confirm_output_button.click()
        assert out_dlg.decision() == PostCurationHandoffDecision(
            output_mode="export_only",
            rich_export_format="csv",
            rich_export_path=export_path,
            run_ai_enrichment=False,
            ai_sentence_scope="with_unknown",
            output_selected=True,
        )

    def test_ai_scope_defaults_to_selected_words_and_updates_counts_and_descriptions(
        self, tmp_path: Path, qtbot
    ) -> None:
        sub = tmp_path / "ep01.srt"
        sub.write_text("", encoding="utf-8")
        cfg = AnkiMinerConfig(
            ai_enabled=True,
            ai_provider="openai",
            ai_default_model="gpt-4o-mini",
            ai_provider_base_urls={"openai": "https://api.openai.com/v1"},
            ai_sentence_scope="all",
        )
        ctx = PostCurationHandoffContext(
            subtitle_file=sub,
            episode_name="ep01",
            native_selected_count=2,
            native_total_count=4,
            anki_available=None,
            ai_eligible_sentences=5,
            ai_selected_word_sentences=2,
        )
        dlg = PostCurationHandoffDialog(ctx, cfg)
        qtbot.addWidget(dlg)
        dlg.show()

        assert dlg.selected_words_scope_radio.isEnabled()
        assert dlg.selected_words_scope_radio.isChecked()
        assert dlg.selected_ai_sentence_scope() == "with_unknown"
        assert "2 of 5 eligible unit(s) (selected native words)" in dlg.ai_status_label.text()
        assert "selected examples locally" in dlg.ai_description_label.text().lower()

        dlg.all_sentences_scope_radio.click()
        assert dlg.selected_ai_sentence_scope() == "all"
        assert "5 eligible unit(s) (all dialogue)" in dlg.ai_status_label.text()
        assert "broad pass" in dlg.ai_description_label.text().lower()

        dlg.set_ai_sentence_scope("with_unknown")
        assert dlg.selected_ai_sentence_scope() == "with_unknown"
        assert "2 of 5 eligible unit(s) (selected native words)" in dlg.ai_status_label.text()

        dlg.start_ai_button.click()
        decision = dlg.decision()
        assert decision is not None
        assert decision.run_ai_enrichment is True
        assert decision.ai_sentence_scope == "with_unknown"

    def test_unknown_anki_status_until_destination_selected_shows_truthful_note(self, tmp_path: Path, qtbot) -> None:
        sub = tmp_path / "ep01.srt"
        sub.write_text("", encoding="utf-8")
        cfg = AnkiMinerConfig(output_mode="anki_only")
        ctx = PostCurationHandoffContext(
            subtitle_file=sub,
            episode_name="ep01",
            native_selected_count=1,
            native_total_count=1,
            anki_available=None,
        )
        dlg = PostCurationHandoffDialog(ctx, cfg)
        qtbot.addWidget(dlg)
        dlg.show()

        assert hasattr(dlg, "anki_status_note")
        assert dlg.anki_status_note.isVisible()
        assert "checked only if you select an anki output mode" in dlg.anki_status_note.text().lower()
        assert not hasattr(dlg, "anki_offline_note")

    @pytest.mark.parametrize("theme_key", ["dark", "light"])
    @pytest.mark.parametrize("scale", [1.0, 1.5])
    def test_switching_to_export_mode_keeps_controls_unclipped_across_themes_and_scales(
        self, tmp_path: Path, qtbot, qapp, theme_key: str, scale: float
    ) -> None:
        sub = tmp_path / "ep01.srt"
        sub.write_text("", encoding="utf-8")
        orig_scale = Theme.get_font_scale()
        orig_sheet = qapp.styleSheet()
        orig_palette = QPalette(qapp.palette())
        try:
            Theme.set_font_scale(scale)
            Theme.apply_to_app(qapp, theme_key)
            cfg = AnkiMinerConfig(output_mode="anki_only")
            ctx = PostCurationHandoffContext(
                subtitle_file=sub,
                episode_name="ep01",
                native_selected_count=5,
                native_total_count=10,
                anki_available=None,
            )
            dlg = PostCurationHandoffDialog(ctx, cfg)
            qtbot.addWidget(dlg)
            dlg.show()
            QApplication.processEvents()

            dlg.set_output_mode("export_only")
            QApplication.processEvents()

            assert dlg.export_options_widget.isVisible()
            assert dlg.rich_export_format_combo.isVisible()
            assert dlg.rich_export_path_edit.isVisible()
            assert dlg.rich_export_browse_button.isVisible()
            assert not dlg.export_validation_label.isHidden()

            dest_row_widget = dlg.rich_export_path_edit.parentWidget()
            assert dest_row_widget is not None
            assert dest_row_widget.height() >= dlg.rich_export_browse_button.height()
            assert dlg.rich_export_path_edit.width() >= 120
            for control in (
                dlg.rich_export_format_combo,
                dlg.rich_export_path_edit,
                dlg.rich_export_browse_button,
                dlg.export_validation_label,
            ):
                assert control.height() >= control.fontMetrics().height()
            dlg.close()
        finally:
            Theme.set_font_scale(orig_scale)
            qapp.setStyleSheet(orig_sheet)
            qapp.setPalette(orig_palette)

    def test_constrained_window_height_scrolls_without_clipping_export_controls(
        self, tmp_path: Path, qtbot, qapp
    ) -> None:
        sub = tmp_path / "ep01.srt"
        sub.write_text("", encoding="utf-8")
        orig_sheet = qapp.styleSheet()
        orig_palette = QPalette(qapp.palette())
        try:
            Theme.apply_to_app(qapp, "dark")
            cfg = AnkiMinerConfig(output_mode="export_only")
            ctx = PostCurationHandoffContext(
                subtitle_file=sub,
                episode_name="ep01",
                native_selected_count=5,
                native_total_count=10,
                anki_available=None,
            )
            dlg = PostCurationHandoffDialog(ctx, cfg)
            qtbot.addWidget(dlg)
            dlg.show()
            dlg.resize(dlg.width(), 420)
            QApplication.processEvents()

            dest_row_widget = dlg.rich_export_path_edit.parentWidget()
            assert dest_row_widget is not None
            assert dest_row_widget.height() >= dlg.rich_export_browse_button.height()
            for control in (
                dlg.rich_export_format_combo,
                dlg.rich_export_path_edit,
                dlg.rich_export_browse_button,
            ):
                assert control.height() >= control.fontMetrics().height()
            dlg.close()
        finally:
            qapp.setStyleSheet(orig_sheet)
            qapp.setPalette(orig_palette)


class TestHandoffOrchestrationWorkflow:
    def test_declining_ai_in_export_only_makes_zero_ai_requests_and_zero_anki_mutations(
        self, processor, mock_services, tmp_path: Path, monkeypatch
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        out_md = tmp_path / "review.md"

        processor.config = replace(processor.config, ai_enabled=True)
        word = make_word(lemma="食べる", surface="食べた", pos="動詞")
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = [word]
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([word], [])
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        # Simulate offline Anki on write/preflight APIs — export-only must never hit Anki.
        mock_services["anki_service"].verify_card_target.side_effect = AnkiConnectionError("offline")
        mock_services["anki_service"].check_card_exists.side_effect = AnkiConnectionError("offline")
        mock_services["anki_service"].create_cards_batch.side_effect = AnkiConnectionError("offline")
        mock_services["word_filter"].filter_unknown.return_value = [word]
        mock_services["media_extractor"].extract_media_batch.return_value = [(word, make_media("taberu"))]
        mock_services["definition_service"].get_definitions_batch.return_value = ["to eat"]

        ai_called: list[object] = []
        monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", lambda *a, **kw: ai_called.append(a))

        events: list[str] = []

        def curate_words(words, *, candidates=None):
            events.append(f"curate:{len(words)}:{len(candidates or [])}")
            return list(words)

        curate_words.curates_learning_candidates = True  # type: ignore[attr-defined]

        def handoff(ctx: PostCurationHandoffContext) -> PostCurationHandoffDecision:
            events.append(f"handoff:native={ctx.native_selected_count}")
            assert not out_md.exists(), "export file must not exist before handoff confirms"
            return PostCurationHandoffDecision(
                output_mode="export_only",
                rich_export_format="markdown",
                rich_export_path=out_md,
                run_ai_enrichment=False,
            )

        result = processor.process_episode(
            vid,
            sub,
            curation_callback=curate_words,
            handoff_callback=handoff,
        )

        assert events == ["curate:1:0", "handoff:native=1"]
        assert ai_called == []
        assert result.cards_created == 0
        assert result.exported_count == 1
        assert result.export_path == str(out_md)
        assert out_md.is_file()
        assert "食べる" in out_md.read_text(encoding="utf-8")
        mock_services["anki_service"].verify_card_target.assert_not_called()
        mock_services["anki_service"].check_card_exists.assert_not_called()
        mock_services["anki_service"].create_cards_batch.assert_not_called()

    @pytest.mark.parametrize("action", ["cancel", "finish", "enrich"])
    @pytest.mark.parametrize("target_error", [SetupError, AnkiConnectionError])
    def test_paid_enrichment_requires_export_only_confirmation_if_anki_check_fails(
        self,
        processor,
        mock_services,
        tmp_path,
        monkeypatch,
        qtbot,
        action,
        target_error,
    ):
        sub = tmp_path / "episode.srt"
        vid = tmp_path / "episode.mkv"
        sub.touch()
        vid.touch()
        output = tmp_path / "approved.json"
        processor.config = replace(processor.config, ai_enabled=True)
        parser = mock_services["subtitle_parser"]
        parser.parse_subtitle_file.return_value = []
        parser.parse_subtitle_file_with_index.return_value = ([], [])
        anki = mock_services["anki_service"]
        anki.get_existing_vocabulary.return_value = set()
        events = []

        def check_target():
            events.append("check")
            raise target_error("Anki destination invalid")

        def fake_enrich(*_args, **_kwargs):
            events.append("provider")
            return EpisodeEnrichment(candidates=[_sample_candidate()])

        def handoff(context):
            if context.stage == "output":
                assert context.export_only_required
                assert not output.exists()
                events.append("output")
                return PostCurationHandoffDecision("export_only", "json", output)
            if not context.export_only_required:
                events.append("start")
                return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)
            events.append("warn")
            assert context.anki_available is False
            if action == "enrich":
                return PostCurationHandoffDecision("export_only", run_ai_enrichment=True, output_selected=False)
            if action == "finish":
                dialog = PostCurationHandoffDialog(
                    context,
                    replace(
                        processor.config,
                        ai_default_model="test-model",
                        ai_provider="openai",
                        ai_provider_base_urls={"openai": "https://api.openai.com/v1"},
                    ),
                )
                qtbot.addWidget(dialog)
                dialog.show()
                dialog.continue_without_ai_button.click()
                return dialog.decision()
            return None

        anki.verify_card_target.side_effect = check_target
        monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", fake_enrich)
        result = processor.process_episode(vid, sub, handoff_callback=handoff)
        assert events == ["start", "check", "warn"] + (["provider", "output"] if action == "enrich" else [])
        assert result.success == (action != "cancel")
        assert result.exported_count == int(action == "enrich")
        assert output.exists() == (action == "enrich")
        anki.create_cards_batch.assert_not_called()

    def test_verify_card_target_setup_error_skipped_until_anki_destination_selected(
        self, processor, mock_services, tmp_path: Path, monkeypatch
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        out_md = tmp_path / "setup_err_export.md"

        processor.config = replace(processor.config, output_mode="anki_only", ai_enabled=False)
        word = make_word(lemma="食べる", surface="食べた", pos="動詞")
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = [word]
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([word], [])
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        mock_services["anki_service"].verify_card_target.side_effect = SetupError("Invalid Anki note type")
        mock_services["word_filter"].filter_unknown.return_value = [word]
        mock_services["media_extractor"].extract_media_batch.return_value = [(word, make_media("taberu"))]
        mock_services["definition_service"].get_definitions_batch.return_value = ["to eat"]
        monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", lambda *a, **kw: None)

        seen_anki_available: list[bool | None] = []

        def choose_export_only(ctx: PostCurationHandoffContext) -> PostCurationHandoffDecision:
            seen_anki_available.append(ctx.anki_available)
            return PostCurationHandoffDecision(
                output_mode="export_only",
                rich_export_format="markdown",
                rich_export_path=out_md,
                run_ai_enrichment=False,
            )

        export_res = processor.process_episode(
            vid,
            sub,
            curation_callback=lambda words, **kw: list(words),
            handoff_callback=choose_export_only,
        )

        assert seen_anki_available == [None]
        assert export_res.success is True
        assert export_res.cards_created == 0
        assert export_res.exported_count == 1
        assert out_md.is_file()
        mock_services["anki_service"].verify_card_target.assert_not_called()
        mock_services["anki_service"].check_card_exists.assert_not_called()
        mock_services["anki_service"].create_cards_batch.assert_not_called()

        # Selecting anki_only runs target preflight after handoff and reports the SetupError cleanly.
        anki_res = processor.process_episode(
            vid,
            sub,
            curation_callback=lambda words, **kw: list(words),
            handoff_callback=lambda _ctx: PostCurationHandoffDecision(
                output_mode="anki_only",
                run_ai_enrichment=False,
            ),
        )
        assert anki_res.success is False
        assert anki_res.cards_created == 0
        assert any("Invalid Anki note type" in err for err in anki_res.errors)
        assert mock_services["anki_service"].verify_card_target.call_count == 1
        mock_services["anki_service"].create_cards_batch.assert_not_called()

        # Selecting anki_and_export keeps export successful even when verify_card_target raises SetupError.
        combined_md = tmp_path / "combined_setup_err.md"
        combined_res = processor.process_episode(
            vid,
            sub,
            curation_callback=lambda words, **kw: list(words),
            handoff_callback=lambda _ctx: PostCurationHandoffDecision(
                output_mode="anki_and_export",
                rich_export_format="markdown",
                rich_export_path=combined_md,
                run_ai_enrichment=False,
            ),
        )
        assert combined_res.exported_count == 1
        assert combined_md.is_file()
        assert combined_res.cards_created == 0
        assert any("Invalid Anki note type" in err for err in combined_res.errors)
        assert mock_services["anki_service"].verify_card_target.call_count == 2
        mock_services["anki_service"].create_cards_batch.assert_not_called()

    @pytest.mark.parametrize("review_native", [False, True])
    def test_zero_native_words_still_opens_handoff_and_can_run_ai_into_ai_only_curation(
        self,
        processor,
        mock_services,
        tmp_path: Path,
        monkeypatch,
        review_native,
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        out_json = tmp_path / "ai_only.json"

        processor.config = replace(processor.config, ai_enabled=True)
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = []
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([], [])
        mock_services["subtitle_parser"].parse_raw_entries.return_value = [(1.0, 2.5, "Wie bitte?")]
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        mock_services["anki_service"].create_cards_batch.side_effect = AssertionError("must not touch Anki")

        candidate = _sample_candidate()

        def fake_enrich(config, **kwargs):
            return EpisodeEnrichment(
                candidates=[candidate],
                sentence_counts={"succeeded": 1},
                state="completed",
                run_id="run-zero-native",
            )

        monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", fake_enrich)

        seen_phases: list[str] = []

        def curate(words, *, candidates=None):
            seen_phases.append(f"curate:{len(words)}:{len(candidates or [])}")
            assert words == []
            assert not out_json.exists(), "export must not write before output handoff"
            for item in candidates or ():
                item.curation_state = "accepted"
            return list(candidates or ())

        curate.curates_learning_candidates = True  # type: ignore[attr-defined]

        def handoff(ctx: PostCurationHandoffContext) -> PostCurationHandoffDecision:
            seen_phases.append(f"handoff:{ctx.stage}:{ctx.native_selected_count}:{ctx.ai_selected_count}")
            if ctx.stage == "post_native":
                assert not ai_called_yet()
                return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)
            assert ai_called_yet()
            assert not out_json.exists()
            return PostCurationHandoffDecision(
                output_mode="export_only",
                rich_export_format="json",
                rich_export_path=out_json,
                run_ai_enrichment=False,
            )

        def ai_called_yet() -> bool:
            return "curate:0:1" in seen_phases

        result = processor.process_episode(
            vid,
            sub,
            curation_callback=curate if review_native else None,
            handoff_callback=handoff,
            post_curation_callback=None if review_native else curate,
            audio_only=not review_native,
        )

        assert seen_phases == ["handoff:post_native:0:0", "curate:0:1", "handoff:output:0:1"]
        assert result.cards_created == 0
        assert result.exported_count == 1
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert len(data["records"]) == 1
        assert data["records"][0]["expression"] == "Wie bitte"
        assert data["records"][0]["timing_scope"] == "subtitle_cue"

    def test_zero_native_declining_ai_produces_no_output_and_no_ai_call(
        self, processor, mock_services, tmp_path: Path, monkeypatch
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        out_json = tmp_path / "should_not_exist.json"

        processor.config = replace(processor.config, ai_enabled=True)
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = []
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([], [])
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()

        ai_calls: list[object] = []
        monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", lambda *a, **kw: ai_calls.append(a))

        result = processor.process_episode(
            vid,
            sub,
            handoff_callback=lambda ctx: PostCurationHandoffDecision(
                output_mode="export_only",
                rich_export_format="json",
                rich_export_path=out_json,
                run_ai_enrichment=False,
            ),
        )

        assert ai_calls == []
        assert result.cards_created == 0
        assert result.exported_count == 0
        assert not out_json.exists()

    def test_rejecting_all_native_candidates_still_reaches_ai_handoff(
        self, processor, mock_services, tmp_path, monkeypatch
    ):
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        word = make_word(lemma="食べる", surface="食べた", pos="動詞")
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = [word]
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([word], [])
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        mock_services["word_filter"].filter_unknown.return_value = [word]
        processor.config = replace(processor.config, ai_enabled=True)

        ai_called: list[object] = []
        monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", lambda *a, **kw: ai_called.append(a))
        handoff_contexts: list[PostCurationHandoffContext] = []

        def reject_all(words, *, candidates=None):
            assert list(words) == [word]
            return []

        reject_all.curates_learning_candidates = True  # type: ignore[attr-defined]

        def start_ai(context: PostCurationHandoffContext) -> PostCurationHandoffDecision:
            handoff_contexts.append(context)
            return PostCurationHandoffDecision(run_ai_enrichment=True)

        processor.process_episode(
            vid,
            sub,
            curation_callback=reject_all,
            handoff_callback=start_ai,
        )

        assert len(handoff_contexts) == 1
        assert handoff_contexts[0].native_selected_count == 0
        assert handoff_contexts[0].native_total_count == 1
        assert len(ai_called) == 1

    def test_combined_anki_and_export_keeps_destinations_independent_when_anki_offline(
        self, processor, mock_services, tmp_path: Path, monkeypatch
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        out_md = tmp_path / "combined.md"

        processor.config = replace(processor.config, ai_enabled=False)
        word = make_word(lemma="食べる", surface="食べた", pos="動詞")
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = [word]
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([word], [])
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        mock_services["anki_service"].verify_card_target.side_effect = AnkiConnectionError("Anki offline")
        mock_services["anki_service"].check_card_exists.side_effect = AnkiConnectionError("Anki offline")
        mock_services["anki_service"].create_cards_batch.side_effect = AnkiConnectionError("Anki offline")
        mock_services["word_filter"].filter_unknown.return_value = [word]
        mock_services["media_extractor"].extract_media_batch.return_value = [(word, make_media("taberu"))]
        mock_services["definition_service"].get_definitions_batch.return_value = ["to eat"]

        monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", lambda *a, **kw: None)

        result = processor.process_episode(
            vid,
            sub,
            curation_callback=lambda words, **kw: list(words),
            handoff_callback=lambda ctx: PostCurationHandoffDecision(
                output_mode="anki_and_export",
                rich_export_format="markdown",
                rich_export_path=out_md,
                run_ai_enrichment=False,
            ),
        )

        # Export succeeds independently even though Anki failed.
        assert result.exported_count == 1
        assert out_md.is_file()
        assert result.cards_created == 0
        assert result.errors
        assert any("Anki" in err or "offline" in err for err in result.errors)

    def test_handoff_defaults_to_selected_word_sentences_and_keeps_sentence_level_extraction(
        self, processor, mock_services, tmp_path: Path, monkeypatch
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        out_json = tmp_path / "selected_scope.json"

        processor.config = replace(
            processor.config,
            language="de",
            ai_enabled=True,
            ai_sentence_scope="all",
            merge_incomplete_cues=False,
        )
        selected_word = make_word(lemma="Ahnung", surface="Ahnung", start_time=3.0, pos="NOUN")
        rejected_word = make_word(lemma="selten", surface="selten", start_time=6.0, pos="ADJ")
        raw_entries = [
            (1.0, 2.0, "Das ist ein bekannter Satz.", "Das ist ein bekannter Satz."),
            (3.0, 4.5, "Ich habe keine Ahnung davon.", "Ich habe keine Ahnung davon."),
            (6.0, 7.5, "Noch ein selten Wort hier.", "Noch ein selten Wort hier."),
        ]
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = [selected_word, rejected_word]
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = (
            [selected_word, rejected_word],
            [],
        )
        mock_services["subtitle_parser"].parse_raw_entries_with_source.return_value = raw_entries
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        mock_services["anki_service"].create_cards_batch.side_effect = AssertionError("must not touch Anki")
        mock_services["word_filter"].filter_unknown.return_value = [selected_word, rejected_word]
        mock_services["definition_service"].get_definitions_batch.return_value = ["idea"]

        seen_entries: list[list[tuple]] = []

        def fake_enrich(config, *, entries, **_kwargs):
            del config
            seen_entries.append(list(entries))
            occ = CandidateOccurrence(
                source="ep01.srt",
                episode="ep01",
                sentence_id="s2",
                source_sentence="Ich habe keine Ahnung davon.",
                source_spans=((2, 3),),
                cue_start=3.0,
                cue_end=4.5,
            )
            return EpisodeEnrichment(
                candidates=[
                    LearningCandidate(
                        kind="phrase",
                        canonical_expression="keine Ahnung haben",
                        surface="keine Ahnung",
                        category="collocation",
                        definition="to have no idea",
                        sentence_id="s2",
                        source_sentence="Ich habe keine Ahnung davon.",
                        source_spans=((2, 3),),
                        cue_start=3.0,
                        cue_end=4.5,
                        source="ep01.srt",
                        episode="ep01",
                        occurrences=[occ],
                        extraction_method="ai",
                    )
                ],
                sentence_counts={"succeeded": 1},
                state="completed",
                run_id="run-selected-scope",
            )

        monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", fake_enrich)

        seen_curate_calls: list[tuple[list[object], list[object]]] = []

        def curate(words, *, candidates=None):
            seen_curate_calls.append((list(words), list(candidates or ())))
            if candidates:
                for cand in candidates:
                    cand.curation_state = "accepted"
                return list(candidates)
            return [selected_word]

        curate.curates_learning_candidates = True  # type: ignore[attr-defined]
        seen_contexts: list[PostCurationHandoffContext] = []

        def handoff(ctx: PostCurationHandoffContext) -> PostCurationHandoffDecision:
            seen_contexts.append(ctx)
            if ctx.stage == "post_native":
                return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)
            return PostCurationHandoffDecision(
                output_mode="export_only",
                rich_export_format="json",
                rich_export_path=out_json,
                run_ai_enrichment=False,
            )

        result = processor.process_episode(
            vid,
            sub,
            curation_callback=curate,
            handoff_callback=handoff,
        )

        assert len(seen_contexts) == 2
        assert seen_contexts[0].stage == "post_native"
        assert seen_contexts[0].native_selected_count == 1
        assert seen_contexts[0].ai_selected_word_sentences == 1
        assert seen_contexts[0].ai_eligible_sentences == 3
        assert seen_contexts[1].stage == "output"
        assert seen_contexts[1].native_selected_count == 1
        assert seen_contexts[1].ai_selected_count == 1
        assert seen_curate_calls[1][0] == []
        assert len(seen_curate_calls[1][1]) == 1
        assert seen_entries == [[raw_entries[1]]]
        assert result.cards_created == 0
        assert result.exported_count == 2
        expressions = [r["expression"] for r in json.loads(out_json.read_text(encoding="utf-8"))["records"]]
        assert set(expressions) == {"Ahnung", "keine Ahnung haben"}

    def test_handoff_explicit_all_scope_sends_all_eligible_dialogue_units(
        self, processor, mock_services, tmp_path: Path, monkeypatch
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        out_json = tmp_path / "all_scope.json"

        processor.config = replace(
            processor.config,
            language="de",
            ai_enabled=True,
            ai_sentence_scope="all",
            merge_incomplete_cues=False,
        )
        selected_word = make_word(lemma="Ahnung", surface="Ahnung", start_time=3.0, pos="NOUN")
        raw_entries = [
            (1.0, 2.0, "Das ist ein bekannter Satz.", "Das ist ein bekannter Satz."),
            (3.0, 4.5, "Ich habe keine Ahnung davon.", "Ich habe keine Ahnung davon."),
        ]
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = [selected_word]
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([selected_word], [])
        mock_services["subtitle_parser"].parse_raw_entries_with_source.return_value = raw_entries
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        mock_services["word_filter"].filter_unknown.return_value = [selected_word]
        mock_services["definition_service"].get_definitions_batch.return_value = ["idea"]

        seen_entries: list[list[tuple]] = []

        def fake_enrich(config, *, entries, **_kwargs):
            del config
            seen_entries.append(list(entries))
            return EpisodeEnrichment(candidates=[], sentence_counts={"succeeded": len(entries)}, state="completed")

        monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", fake_enrich)

        result = processor.process_episode(
            vid,
            sub,
            curation_callback=lambda words, **_kw: list(words),
            handoff_callback=lambda _ctx: PostCurationHandoffDecision(
                output_mode="export_only",
                rich_export_format="json",
                rich_export_path=out_json,
                run_ai_enrichment=True,
                ai_sentence_scope="all",
            ),
        )

        assert seen_entries == [raw_entries]
        assert result.exported_count == 1

    def test_handoff_selected_scope_retains_only_scoped_entries_for_resume(
        self, processor, mock_services, tmp_path: Path, monkeypatch
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        out_json = tmp_path / "partial_scope.json"

        processor.config = replace(
            processor.config,
            language="de",
            ai_enabled=True,
            ai_sentence_scope="all",
            merge_incomplete_cues=False,
        )
        selected_word = make_word(lemma="Ahnung", surface="Ahnung", start_time=3.0, pos="NOUN")
        raw_entries = [
            (1.0, 2.0, "Erster Satz.", "Erster Satz."),
            (3.0, 4.5, "Ich habe keine Ahnung davon.", "Ich habe keine Ahnung davon."),
        ]
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = [selected_word]
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([selected_word], [])
        mock_services["subtitle_parser"].parse_raw_entries_with_source.return_value = raw_entries
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        mock_services["word_filter"].filter_unknown.return_value = [selected_word]
        mock_services["definition_service"].get_definitions_batch.return_value = ["idea"]

        monkeypatch.setattr(
            ep_mod,
            "enrich_subtitle_entries",
            lambda *a, **kw: EpisodeEnrichment(
                sentences=(
                    SentenceEnrichment(
                        "s0", SentenceResult("s0", "missing", (), ()), "failed", error_code="connection_error"
                    ),
                ),
                candidates=[],
                sentence_counts={"failed": 1},
                state="partial",
                run_id="run-partial-scoped",
            ),
        )

        finished_payloads: list[dict[str, object]] = []

        class _Owner:
            def curate(self, words, **_kw):
                return list(words)

            def handoff(self, _ctx: PostCurationHandoffContext) -> PostCurationHandoffDecision:
                return PostCurationHandoffDecision(
                    output_mode="export_only",
                    rich_export_format="json",
                    rich_export_path=out_json,
                    run_ai_enrichment=True,
                    ai_sentence_scope="with_unknown",
                )

            def on_ai_enrichment_finished(self, **payload: object) -> None:
                finished_payloads.append(payload)

        owner = _Owner()
        processor.process_episode(
            vid,
            sub,
            curation_callback=owner.curate,
            handoff_callback=owner.handoff,
        )

        assert len(finished_payloads) == 1
        assert finished_payloads[0]["dialogue_entries"] == [raw_entries[1]]
        assert finished_payloads[0]["handoff_decision"].ai_sentence_scope == "with_unknown"


class TestActivityResumeAndPartialRecovery:
    def test_enrich_sentences_resumes_without_re_requesting_succeeded_sentences(self, monkeypatch) -> None:
        s1 = make_sentence("s1", "Hallo Welt.")
        s2 = make_sentence("s2", "Wie geht es dir?")

        requests_seen: list[list[str]] = []

        class _FakeClient:
            def __init__(self, **_kwargs) -> None:
                pass

            def complete(self, _conn, messages):
                payload = json.loads(messages[1]["content"])
                sent_ids = [item["sentence_id"] for item in payload["sentences"]]
                requests_seen.append(sent_ids)
                text = json.dumps(
                    {
                        "sentences": [
                            {
                                "sentence_id": sid,
                                "items": [
                                    {
                                        "expression": "Hallo Welt" if sid == "s1" else "Wie geht es dir?",
                                        "category": "collocation" if sid == "s1" else "conversational_chunk",
                                        "evidence_ranges": [{"start": 0, "end": 1 if sid == "s1" else 3}],
                                        "meaning": "Hello world" if sid == "s1" else "How are you?",
                                    }
                                ],
                            }
                            for sid in sent_ids
                        ]
                    }
                )
                return type("Completion", (), {"text": text})()

        monkeypatch.setattr(enrich_svc, "AIClient", _FakeClient)
        opts = EnrichmentRunOptions(
            connection=ConnectionData(
                provider=Provider.CUSTOM,
                base_url="https://example.test/v1",
                model="test-model",
                credential="sk-secret-value-1234",
            ),
            source_language="de",
            target_cefr="B1",
            explanation_language="en",
            categories=("collocation", "conversational_chunk"),
            cache_enabled=False,
            batch_size=4,
        )
        first = enrich_sentences([s1], opts, cache=None)
        assert first.sentences[0].result.state == "success"
        requests_seen.clear()
        prior = {
            "s1": first.sentences[0],
            "s2": SentenceEnrichment(
                "s2",
                SentenceResult("s2", "missing", (), ()),
                "failed",
                error_code="connection_error",
            ),
        }
        seen_progress: list[EnrichmentProgress] = []
        resumed = enrich_sentences(
            [s1, s2],
            opts,
            cache=None,
            prior_results=prior,
            progress_callback=seen_progress.append,
        )

        # Already-succeeded s1 was NOT sent again.
        assert requests_seen == [["s2"]]
        assert resumed.state == "completed"
        assert len(resumed.sentences) == 2
        assert resumed.sentences[0].result.items[0].expression == "Hallo Welt"
        assert resumed.sentences[1].result.items[0].expression == "Wie geht es dir?"
        assert seen_progress[-1].state == "completed"
        assert seen_progress[-1].succeeded_sentences == 2
        assert seen_progress[-1].pending_sentences == 0

    def test_activity_strip_redacts_secrets_and_resume_delivers_curated_candidates(
        self, tmp_path: Path, qtbot, monkeypatch
    ) -> None:
        sub = tmp_path / "ep01.srt"
        sub.write_text("", encoding="utf-8")
        export_path = tmp_path / "resumed.json"

        tab = _WorkflowTab()
        qtbot.addWidget(tab)
        tab.show()

        # Simulate started -> partial run with secret inside raw error detail -> finished.
        tab.on_ai_enrichment_started(sub, "ep01")
        task = tab.registry.snapshot("single_episode.ai")
        assert task is not None
        assert task.is_running
        assert task.outcome is None

        s1_done = SentenceEnrichment("s1", SentenceResult("s1", "success", (), ()), "succeeded")
        s2_failed = SentenceEnrichment(
            "s2",
            SentenceResult("s2", "missing", (), ()),
            "failed",
            error_code="connection_error",
        )
        decision = PostCurationHandoffDecision(
            output_mode="export_only",
            rich_export_format="json",
            rich_export_path=export_path,
            run_ai_enrichment=True,
        )
        partial_enrichment = EpisodeEnrichment(
            sentences=(s1_done, s2_failed),
            candidates=[],
            warning_codes=["connection_error"],
            sentence_counts={"succeeded": 1, "failed": 1},
            state="partial",
            error_detail="Authorization: Bearer sk-secret-value-1234 failed",
            run_id="run-partial-1",
        )
        secondary_entries = [(1.0, 2.5, "Wie bitte? — Übersetzung")]
        tab.on_ai_enrichment_finished(
            enrichment=partial_enrichment,
            subtitle_file=sub,
            video_file=None,
            episode_name="ep01",
            source_label="Show — ep01",
            dialogue_entries=[(1.0, 2.5, "Wie bitte?")],
            secondary_entries=secondary_entries,
            translation_offset=0.35,
            handoff_decision=decision,
        )

        # Activity Console shows distinguishable AI partial status, redacted secret, and Resume AI.
        assert not tab.log_widget.ai_status_panel.isHidden()
        assert tab.log_widget.ai_activity_state() == "partial"
        assert "1/2" in tab.log_widget.ai_progress_label.text()
        assert "1 not fully verified" in tab.log_widget.ai_progress_label.text()
        assert "sk-secret-value-1234" not in tab.log_widget.ai_error_label.text()
        assert "sk-secret-value-1234" not in tab.log_widget.text_edit.toPlainText()
        assert tab.log_widget.ai_resume_button.isEnabled()
        finished_task = tab.registry.snapshot("single_episode.ai")
        assert finished_task is not None
        assert finished_task.outcome == TaskOutcome.PARTIAL

        # Now click Resume AI: mock enrich_subtitle_entries + WordCurationDialog + EpisodeProcessor delivery.
        resumed_candidate = _sample_candidate("Wie bitte")
        enrich_calls: list[dict[str, object]] = []

        def fake_resume_enrich(config, **kwargs):
            enrich_calls.append(kwargs)
            return EpisodeEnrichment(
                sentences=(
                    s1_done,
                    SentenceEnrichment("s2", SentenceResult("s2", "success", (), ()), "succeeded"),
                ),
                candidates=[resumed_candidate],
                sentence_counts={"succeeded": 2},
                state="completed",
                run_id="run-partial-1",
            )

        class _AutoAcceptCurator(QDialog):
            def __init__(self, items, parent=None, **_kwargs) -> None:
                super().__init__(parent)
                self._items = list(items) + list(_kwargs.get("candidates") or ())
                self._accepted = False

            def show(self) -> None:
                super().show()
                self._accepted = True
                self.accept()

            def get_curation_decisions(self):
                from anki_miner.models.curation import build_curation_decisions

                return build_curation_decisions([(i, item, True) for i, item in enumerate(self._items)])

            def get_selected_words(self):
                return list(self._items)

        fake_proc = MagicMock()

        def fake_deliver(candidates, handoff_dec, **_kw):
            from anki_miner.models import ProcessingResult
            from anki_miner.services.rich_export import write_rich_export

            assert callable(_kw["cancelled_check"])
            assert _kw["cancelled_check"]() is False
            count = write_rich_export(handoff_dec.rich_export_path, candidates, handoff_dec.rich_export_format)
            return ProcessingResult(
                total_words_found=0,
                new_words_found=0,
                cards_created=0,
                exported_count=count,
                export_path=str(handoff_dec.rich_export_path),
                learning_candidates=list(candidates),
            )

        fake_proc.deliver_candidates_for_handoff.side_effect = fake_deliver

        with (
            patch("anki_miner.gui.widgets._mining_tab_base.enrich_subtitle_entries", fake_resume_enrich),
            patch("anki_miner.gui.widgets._mining_tab_base.WordCurationDialog", _AutoAcceptCurator),
            patch("anki_miner.gui.utils.service_factory.create_episode_processor", return_value=fake_proc),
        ):
            tab.log_widget.ai_resume_button.click()
            qtbot.waitUntil(lambda: tab.log_widget.ai_activity_state() == "completed", timeout=4000)
            qtbot.waitUntil(lambda: export_path.is_file(), timeout=4000)
            qtbot.waitUntil(lambda: "[AI] Exported" in tab.log_widget.text_edit.toPlainText(), timeout=4000)

        assert len(enrich_calls) == 1
        assert enrich_calls[0]["run_id"] == "run-partial-1"
        assert len(enrich_calls[0]["prior_sentences"]) == 2
        assert enrich_calls[0]["secondary_entries"] is secondary_entries
        assert enrich_calls[0]["translation_offset"] == 0.35
        payload = json.loads(export_path.read_text(encoding="utf-8"))
        assert len(payload["records"]) == 1
        assert payload["records"][0]["expression"] == "Wie bitte"


class _RecordingProgressCallback:
    def __init__(self) -> None:
        self.stages: list[tuple[int, int, str]] = []
        self.starts: list[tuple[int, str]] = []
        self.updates: list[tuple[int, str]] = []
        self.completes: int = 0

    def on_stage(self, index: int, total: int, name: str) -> None:
        self.stages.append((index, total, name))

    def on_start(self, total: int, description: str) -> None:
        self.starts.append((total, description))

    def on_progress(self, current: int, item_description: str) -> None:
        self.updates.append((current, item_description))

    def on_complete(self) -> None:
        self.completes += 1

    def on_error(self, item_description: str, error_message: str) -> None:
        pass


class TestProgressStageTransitions:
    def test_export_only_progress_never_leaves_stage2_or_invents_anki_stages(
        self, processor, mock_services, tmp_path: Path, monkeypatch
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        out_md = tmp_path / "export.md"

        processor.config = replace(processor.config, ai_enabled=False)
        word = make_word(lemma="食べる", surface="食べた", pos="動詞")
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = [word]
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([word], [])
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        mock_services["word_filter"].filter_unknown.return_value = [word]
        mock_services["definition_service"].get_definitions_batch.return_value = ["to eat"]
        monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", lambda *a, **kw: None)

        rec = _RecordingProgressCallback()
        result = processor.process_episode(
            vid,
            sub,
            progress_callback=rec,
            curation_callback=lambda words, **kw: list(words),
            handoff_callback=lambda _ctx: PostCurationHandoffDecision(
                output_mode="export_only",
                rich_export_format="markdown",
                rich_export_path=out_md,
                run_ai_enrichment=False,
            ),
        )

        assert result.exported_count == 1
        assert [s[:2] for s in rec.stages] == [(1, 5), (2, 5), (0, 0), (0, 0), (0, 0), (0, 0)]
        assert [s[2] for s in rec.stages[2:]] == [
            "Choosing output options",
            "Output selected: Export only (no Anki changes)",
            "Looking up export definitions",
            "Writing export file",
        ]
        # Export-only never invents Anki pipeline stages 3, 4, or 5.
        assert not any(idx in (3, 4, 5) for idx, _tot, _name in rec.stages)

    def test_ai_plus_export_and_anki_and_export_stage_progression(
        self, processor, mock_services, tmp_path: Path, monkeypatch
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        out_json = tmp_path / "ai_export.json"

        processor.config = replace(processor.config, ai_enabled=True)
        word = make_word(lemma="食べる", surface="食べた", pos="動詞")
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = [word]
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([word], [])
        mock_services["subtitle_parser"].parse_raw_entries.return_value = [(1.0, 2.5, "Wie bitte?")]
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        mock_services["word_filter"].filter_unknown.return_value = [word]
        mock_services["definition_service"].get_definitions_batch.return_value = ["to eat"]

        candidate = _sample_candidate()
        monkeypatch.setattr(
            ep_mod,
            "enrich_subtitle_entries",
            lambda *a, **kw: EpisodeEnrichment(
                candidates=[candidate], sentence_counts={"succeeded": 1}, state="completed", run_id="r1"
            ),
        )

        def accept_all(words, *, candidates=None):
            for c in candidates or ():
                c.curation_state = "accepted"
            return list(words)

        accept_all.curates_learning_candidates = True  # type: ignore[attr-defined]

        rec_ai = _RecordingProgressCallback()
        processor.process_episode(
            vid,
            sub,
            progress_callback=rec_ai,
            curation_callback=accept_all,
            handoff_callback=lambda _ctx: PostCurationHandoffDecision(
                output_mode="export_only",
                rich_export_format="json",
                rich_export_path=out_json,
                run_ai_enrichment=True,
            ),
        )
        assert rec_ai.stages == [
            (1, 5, rec_ai.stages[0][2]),
            (2, 5, "Filtering against known vocabulary"),
            (0, 0, "Optional AI enrichment"),
            (0, 0, "Running AI sentence enrichment"),
            (0, 0, "Choosing output options"),
            (0, 0, "Output selected: Export only (no Anki changes)"),
            (0, 0, "Looking up export definitions"),
            (0, 0, "Writing export file"),
        ]

        # Combined anki_and_export transitions cleanly into Stages 3, 4, 5 after export.
        out_md = tmp_path / "combined.md"
        mock_services["media_extractor"].extract_media_batch.return_value = [(word, make_media("taberu"))]
        mock_services["anki_service"].create_cards_batch.return_value = [1]
        rec_combo = _RecordingProgressCallback()
        processor.process_episode(
            vid,
            sub,
            progress_callback=rec_combo,
            curation_callback=accept_all,
            handoff_callback=lambda _ctx: PostCurationHandoffDecision(
                output_mode="anki_and_export",
                rich_export_format="markdown",
                rich_export_path=out_md,
                run_ai_enrichment=False,
            ),
        )
        assert [s[:2] for s in rec_combo.stages] == [
            (1, 5),
            (2, 5),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (3, 5),
            (4, 5),
            (5, 5),
        ]

    def test_gui_curation_confirm_handoff_and_task_end_never_leave_stage2(self, tmp_path: Path, qtbot, caplog) -> None:
        import logging

        class _StageTab(MiningTabBase):
            TASK_ID = "single_episode"
            TASK_OWNER = CapabilityTarget(main_tab="video", subtab="single")

            def __init__(self) -> None:
                super().__init__()
                self.config = AnkiMinerConfig(output_mode="anki_only", ai_enabled=False)
                self.worker_thread = None
                layout = QVBoxLayout(self)
                self.progress_widget = ProgressWidget()
                self.action_bar = WorkflowActionBar()
                self.log_widget = LogWidget()
                layout.addWidget(self.progress_widget)
                layout.addWidget(self.action_bar)
                self._init_curation_bridge()

            def _commit_known_words(self, forms):
                return 0

        class _ConfirmCurator(QDialog):
            def __init__(self, words, parent=None, **_kwargs) -> None:
                super().__init__(parent)
                self._words = list(words)

            def get_selected_words(self):
                return list(self._words)

            def force_reject(self) -> None:
                self.reject()

        tab = _StageTab()
        qtbot.addWidget(tab)
        registry = TaskRegistry()
        tab.bind_task_registry(registry)

        sub = tmp_path / "ep01.srt"
        sub.write_text("", encoding="utf-8")
        out_md = tmp_path / "review.md"

        try:
            tab._publish_task_start("Single episode")
            tab._on_progress_stage(2, 5, "Filtering against known vocabulary")
            snap = registry.snapshot("single_episode")
            assert snap is not None and snap.stage_index == 2

            # 1) Open curator -> waiting for review; accept -> immediately leaves Stage 2.
            with patch("anki_miner.gui.widgets._mining_tab_base.WordCurationDialog", _ConfirmCurator):
                tab._show_curation_dialog([make_word()], None, None, None)
            curator = tab._active_curation_dialog
            assert curator is not None
            assert registry.snapshot("single_episode").stage_name == "Waiting for your word review"
            curator.accept()

            after_curate = registry.snapshot("single_episode")
            assert after_curate is not None
            assert after_curate.stage_index == 0
            assert "Filtering" not in after_curate.stage_name

            # 2) Post-curation handoff opens -> Choosing output options (never Stage 2).
            ctx = PostCurationHandoffContext(
                subtitle_file=sub,
                episode_name="ep01",
                native_selected_count=291,
                native_total_count=291,
                anki_available=None,
            )
            tab._on_handoff_requested(ctx)
            handoff_dlg = tab._active_handoff_dialog
            assert handoff_dlg is not None
            during_handoff = registry.snapshot("single_episode")
            assert during_handoff is not None
            assert during_handoff.stage_name == "Choosing output options"
            assert tab.action_bar.stage_label.full_text == "Choosing output options"
            assert tab.progress_widget.progress_bar.value() == 20  # no invented percent

            handoff_dlg.set_output_mode("export_only")
            handoff_dlg.rich_export_path_edit.setText(str(out_md))
            handoff_dlg.continue_without_ai_button.click()

            # 3) Export definition lookup & file write execute without Stage 2 or fake stages.
            tab._on_progress_stage(0, 0, "Looking up export definitions")
            tab._on_progress_start(291, "Looking up definitions")
            tab._on_progress_update(291, "Definition found: word")
            assert "Stage 2" not in tab.progress_widget.status_label.text()
            assert "Stage 0" not in tab.progress_widget.status_label.text()
            assert registry.snapshot("single_episode").current == 291
            assert registry.snapshot("single_episode").total == 291

            tab._on_progress_stage(0, 0, "Writing export file")
            with caplog.at_level(logging.INFO, logger="anki_miner.gui.controllers.task_registry"):
                tab._publish_task_finish(TaskOutcome.SUCCEEDED)

            task_end_lines = [r.getMessage() for r in caplog.records if "Task end" in r.getMessage()]
            assert len(task_end_lines) == 1
            assert 'stage="Writing export file"' in task_end_lines[0]
            assert "Filtering against known vocabulary" not in task_end_lines[0]
            assert "2/5" not in task_end_lines[0]
        finally:
            registry.shutdown()


class TestPostAIOutputAndAIOnlyReviewRegressions:
    @pytest.mark.parametrize("audio_only", [False, True], ids=["video", "audiobook"])
    def test_gui_bridge_ai_review_includes_confirmed_native_words_and_output_follows_review(
        self, processor, mock_services, tmp_path: Path, qtbot, monkeypatch, audio_only
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        out_json = tmp_path / "post_ai_output.json"

        processor.config = replace(
            processor.config,
            language="de",
            ai_enabled=True,
            ai_provider="openai",
            ai_default_model="gpt-4o-mini",
            ai_provider_base_urls={"openai": "https://api.openai.com/v1"},
            output_mode="anki_only",
            merge_incomplete_cues=False,
        )
        w1 = make_word(lemma="Ahnung", surface="Ahnung", start_time=1.0, pos="NOUN")
        w2 = make_word(lemma="Fehler", surface="Fehler", start_time=3.0, pos="NOUN")
        raw_entries = [
            (1.0, 2.5, "Ich habe keine Ahnung.", "Ich habe keine Ahnung."),
            (3.0, 4.5, "Das war ein Fehler.", "Das war ein Fehler."),
        ]
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = [w1, w2]
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([w1, w2], [])
        mock_services["subtitle_parser"].parse_raw_entries_with_source.return_value = raw_entries
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        mock_services["anki_service"].create_cards_batch.side_effect = AssertionError("export-only must not write Anki")
        mock_services["word_filter"].filter_unknown.return_value = [w1, w2]
        mock_services["definition_service"].get_definitions_batch.return_value = ["idea"]

        ai1 = _sample_candidate("keine Ahnung haben")
        ai2 = _sample_candidate("sich irren")
        monkeypatch.setattr(
            ep_mod,
            "enrich_subtitle_entries",
            lambda *a, **kw: EpisodeEnrichment(
                candidates=[ai1, ai2],
                sentence_counts={"succeeded": 1},
                state="completed",
                run_id="gui-bridge-r1",
            ),
        )

        tab = _WorkflowTab()
        qtbot.addWidget(tab)
        tab.config = processor.config

        dialog_payloads: list[list[object]] = []
        handoff_stages: list[tuple[str, int, int, bool, bool]] = []
        original_dialog_cls = WordCurationDialog

        class _CapturingCurationDialog(original_dialog_cls):
            def __init__(self, words, parent=None, **kwargs) -> None:
                super().__init__(words, parent, **kwargs)
                dialog_payloads.append(list(self._words))

        run_results: list[object] = []

        def _run_episode() -> None:
            res = processor.process_episode(
                vid,
                sub,
                curation_callback=tab._curation_bridge,
                audio_only=audio_only,
            )
            run_results.append(res)

        try:
            with patch("anki_miner.gui.widgets._mining_tab_base.WordCurationDialog", _CapturingCurationDialog):
                worker = threading.Thread(target=_run_episode, daemon=True)
                worker.start()

                # 1) Native curation dialog: keep w1, uncheck w2.
                qtbot.waitUntil(lambda: tab._active_curation_dialog is not None, timeout=5000)
                native_dlg = tab._active_curation_dialog
                assert native_dlg is not None
                native_dlg.table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
                native_dlg.accept()

                # 2) Post-native handoff: output card hidden, AI choice shown -> Start AI.
                qtbot.waitUntil(lambda: tab._active_handoff_dialog is not None, timeout=5000)
                ai_handoff_dlg = tab._active_handoff_dialog
                assert ai_handoff_dlg is not None
                handoff_stages.append(
                    (
                        ai_handoff_dlg._context.stage,
                        ai_handoff_dlg._context.native_selected_count,
                        ai_handoff_dlg._context.ai_selected_count,
                        ai_handoff_dlg.output_card.isVisible(),
                        ai_handoff_dlg.ai_card.isVisible(),
                    )
                )
                assert ai_handoff_dlg.start_ai_button.isEnabled()
                ai_handoff_dlg.start_ai_button.click()

                # 3) Post-AI review dialog: keep confirmed w1 next to both AI discoveries.
                qtbot.waitUntil(lambda: tab._active_curation_dialog is not None, timeout=5000)
                ai_dlg = tab._active_curation_dialog
                assert ai_dlg is not None
                ai_dlg.table.item(2, 0).setCheckState(Qt.CheckState.Unchecked)
                assert not out_json.exists(), "export must not write before output selection"
                ai_dlg.accept()

                # 4) Post-review output selection dialog: output card shown, AI card hidden -> export_only.
                qtbot.waitUntil(lambda: tab._active_handoff_dialog is not None, timeout=5000)
                out_handoff_dlg = tab._active_handoff_dialog
                assert out_handoff_dlg is not None
                handoff_stages.append(
                    (
                        out_handoff_dlg._context.stage,
                        out_handoff_dlg._context.native_selected_count,
                        out_handoff_dlg._context.ai_selected_count,
                        out_handoff_dlg.output_card.isVisible(),
                        out_handoff_dlg.ai_card.isVisible(),
                    )
                )
                out_handoff_dlg.set_output_mode("export_only")
                out_handoff_dlg.rich_export_format_combo.setCurrentIndex(
                    out_handoff_dlg.rich_export_format_combo.findData("json")
                )
                out_handoff_dlg.rich_export_path_edit.setText(str(out_json))
                assert not out_json.exists()
                out_handoff_dlg.confirm_output_button.click()

                qtbot.waitUntil(lambda: len(run_results) == 1, timeout=5000)
                worker.join(timeout=2)
        finally:
            tab.registry.shutdown()

        assert len(dialog_payloads) == 2
        assert [getattr(item, "lemma", None) for item in dialog_payloads[0]] == ["Ahnung", "Fehler"]
        assert dialog_payloads[1][0].lemma == "Ahnung"
        assert all(isinstance(item, LearningCandidate) for item in dialog_payloads[1][1:])
        assert [c.canonical_expression for c in dialog_payloads[1][1:]] == ["keine Ahnung haben", "sich irren"]

        assert handoff_stages == [
            ("post_native", 1, 0, False, True),
            ("output", 1, 1, True, False),
        ]

        res = run_results[0]
        assert res.cards_created == 0
        assert res.exported_count == 2
        assert out_json.is_file()
        expressions = {r["expression"] for r in json.loads(out_json.read_text(encoding="utf-8"))["records"]}
        assert expressions == {"Ahnung", "keine Ahnung haben"}

    def test_rejecting_all_ai_candidates_preserves_native_selection_for_post_review_output(
        self, processor, mock_services, tmp_path: Path, monkeypatch
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")

        processor.config = replace(processor.config, ai_enabled=True, output_mode="anki_only")
        word = make_word(lemma="食べる", surface="食べた", pos="動詞")
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = [word]
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([word], [])
        mock_services["subtitle_parser"].parse_raw_entries_with_source.return_value = [
            (1.0, 2.5, "食べた。", "食べた。")
        ]
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        mock_services["anki_service"].create_cards_batch.return_value = [101]
        mock_services["word_filter"].filter_unknown.return_value = [word]
        mock_services["media_extractor"].extract_media_batch.return_value = [(word, make_media("taberu"))]
        mock_services["definition_service"].get_definitions_batch.return_value = ["to eat"]

        candidate = _sample_candidate("Wie bitte")
        monkeypatch.setattr(
            ep_mod,
            "enrich_subtitle_entries",
            lambda *a, **kw: EpisodeEnrichment(
                candidates=[candidate],
                sentence_counts={"succeeded": 1},
                state="completed",
                run_id="reject-ai-keep-native",
            ),
        )

        seen_curate_inputs: list[tuple[list[object], list[object]]] = []

        def curate(words, *, candidates=None):
            seen_curate_inputs.append((list(words), list(candidates or ())))
            if candidates:
                for cand in candidates:
                    cand.curation_state = "rejected"
                return []
            return list(words)

        curate.curates_learning_candidates = True  # type: ignore[attr-defined]
        seen_handoff_stages: list[tuple[str, int, int]] = []

        def handoff(ctx: PostCurationHandoffContext) -> PostCurationHandoffDecision:
            seen_handoff_stages.append((ctx.stage, ctx.native_selected_count, ctx.ai_selected_count))
            if ctx.stage == "post_native":
                return PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)
            return PostCurationHandoffDecision(output_mode="anki_only", run_ai_enrichment=False)

        result = processor.process_episode(
            vid,
            sub,
            curation_callback=curate,
            handoff_callback=handoff,
        )

        assert len(seen_curate_inputs) == 2
        assert seen_curate_inputs[0] == ([word], [])
        assert seen_curate_inputs[1] == ([], [candidate])
        assert seen_handoff_stages == [("post_native", 1, 0), ("output", 1, 0)]
        assert result.cards_created == 1
        assert result.card_ids == [101]
        submitted_payloads = mock_services["anki_service"].create_cards_batch.call_args.args[0]
        assert len(submitted_payloads) == 1
        assert submitted_payloads[0].word.lemma == "食べる"

    def test_post_ai_output_choice_overrides_pre_ai_config_and_controls_destination(
        self, processor, mock_services, tmp_path: Path, monkeypatch
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        pre_ai_path = tmp_path / "pre_ai_should_not_exist.json"
        combined_path = tmp_path / "combined_after_ai.json"

        processor.config = replace(
            processor.config,
            ai_enabled=True,
            output_mode="export_only",
            rich_export_format="json",
            rich_export_path=pre_ai_path,
        )
        word = make_word(lemma="食べる", surface="食べた", pos="動詞")
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = [word]
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([word], [])
        mock_services["subtitle_parser"].parse_raw_entries_with_source.return_value = [
            (1.0, 2.5, "食べた。", "食べた。")
        ]
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        mock_services["anki_service"].create_cards_batch.return_value = [201, 202]
        mock_services["word_filter"].filter_unknown.return_value = [word]
        mock_services["media_extractor"].extract_media_batch.return_value = [(word, make_media("taberu"))]
        mock_services["definition_service"].get_definitions_batch.return_value = ["to eat"]

        def _fake_enrich(*_a, **_kw):
            return EpisodeEnrichment(
                candidates=[_sample_candidate("Wie bitte")],
                sentence_counts={"succeeded": 1},
                state="completed",
                run_id="dest-override",
            )

        monkeypatch.setattr(ep_mod, "enrich_subtitle_entries", _fake_enrich)

        def curate(words, *, candidates=None):
            if candidates:
                for cand in candidates:
                    cand.curation_state = "accepted"
                return list(candidates)
            return list(words)

        curate.curates_learning_candidates = True  # type: ignore[attr-defined]

        # (a) Pre-AI handoff returned export_only, but post-AI choice picks anki_only -> writes Anki only, not file.
        def choose_anki_after_ai(ctx: PostCurationHandoffContext) -> PostCurationHandoffDecision:
            if ctx.stage == "post_native":
                return PostCurationHandoffDecision(
                    output_mode="export_only",
                    rich_export_format="json",
                    rich_export_path=pre_ai_path,
                    run_ai_enrichment=True,
                    output_selected=False,
                )
            mock_services["anki_service"].create_cards_batch.assert_not_called()
            return PostCurationHandoffDecision(output_mode="anki_only", run_ai_enrichment=False)

        anki_res = processor.process_episode(vid, sub, curation_callback=curate, handoff_callback=choose_anki_after_ai)
        assert anki_res.cards_created == 2
        assert anki_res.exported_count == 0
        assert not pre_ai_path.exists()

        # (b) Choosing anki_and_export after AI review sends native + AI to BOTH destinations.
        mock_services["anki_service"].create_cards_batch.reset_mock()
        combo_res = processor.process_episode(
            vid,
            sub,
            curation_callback=curate,
            handoff_callback=lambda ctx: (
                PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)
                if ctx.stage == "post_native"
                else PostCurationHandoffDecision(
                    output_mode="anki_and_export",
                    rich_export_format="json",
                    rich_export_path=combined_path,
                    run_ai_enrichment=False,
                )
            ),
        )
        assert combo_res.cards_created == 2
        assert combo_res.exported_count == 2
        assert combined_path.is_file()
        assert {r["expression"] for r in json.loads(combined_path.read_text(encoding="utf-8"))["records"]} == {
            "食べる",
            "Wie bitte",
        }

        # (c) Cancelling the post-AI output prompt writes neither Anki nor export file.
        mock_services["anki_service"].create_cards_batch.reset_mock()
        cancel_path = tmp_path / "cancelled_after_ai.json"
        cancel_res = processor.process_episode(
            vid,
            sub,
            curation_callback=curate,
            handoff_callback=lambda ctx: (
                PostCurationHandoffDecision(
                    output_mode="export_only",
                    rich_export_format="json",
                    rich_export_path=cancel_path,
                    run_ai_enrichment=True,
                    output_selected=False,
                )
                if ctx.stage == "post_native"
                else None
            ),
        )
        assert cancel_res.cards_created == 0
        assert cancel_res.exported_count == 0
        assert not cancel_path.exists()
        mock_services["anki_service"].create_cards_batch.assert_not_called()

    def test_cross_kind_collision_between_confirmed_native_and_accepted_ai_skips_anki_but_keeps_export(
        self, processor, mock_services, tmp_path: Path, monkeypatch
    ) -> None:
        sub = tmp_path / "ep01.srt"
        vid = tmp_path / "ep01.mkv"
        sub.write_text("", encoding="utf-8")
        vid.write_text("", encoding="utf-8")
        out_json = tmp_path / "collision_export.json"

        processor.config = replace(processor.config, language="de", ai_enabled=True)
        w_collide = make_word(lemma="aufpassen", surface="aufpassen", start_time=1.0, pos="VERB")
        w_keep = make_word(lemma="lernen", surface="lernen", start_time=3.0, pos="VERB")
        mock_services["subtitle_parser"].parse_subtitle_file.return_value = [w_collide, w_keep]
        mock_services["subtitle_parser"].parse_subtitle_file_with_index.return_value = ([w_collide, w_keep], [])
        mock_services["subtitle_parser"].parse_raw_entries_with_source.return_value = [
            (1.0, 2.5, "Du musst aufpassen.", "Du musst aufpassen."),
            (3.0, 4.5, "Wir lernen Deutsch.", "Wir lernen Deutsch."),
        ]
        mock_services["anki_service"].get_existing_vocabulary.return_value = set()
        mock_services["anki_service"].create_cards_batch.return_value = [301]
        mock_services["word_filter"].filter_unknown.return_value = [w_collide, w_keep]
        mock_services["media_extractor"].extract_media_batch.return_value = [(w_keep, make_media("lernen"))]
        mock_services["definition_service"].get_definitions_batch.side_effect = [
            ["to pay attention", "to learn"],
            ["to learn"],
        ]

        ai_phrase = _sample_candidate("aufpassen")
        monkeypatch.setattr(
            ep_mod,
            "enrich_subtitle_entries",
            lambda *a, **kw: EpisodeEnrichment(
                candidates=[ai_phrase],
                sentence_counts={"succeeded": 1},
                state="completed",
                run_id="collision-r1",
            ),
        )

        def curate(words, *, candidates=None):
            if candidates:
                for cand in candidates:
                    cand.curation_state = "accepted"
                return list(candidates)
            return list(words)

        curate.curates_learning_candidates = True  # type: ignore[attr-defined]

        result = processor.process_episode(
            vid,
            sub,
            curation_callback=curate,
            handoff_callback=lambda ctx: (
                PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False)
                if ctx.stage == "post_native"
                else PostCurationHandoffDecision(
                    output_mode="anki_and_export",
                    rich_export_format="json",
                    rich_export_path=out_json,
                    run_ai_enrichment=False,
                )
            ),
        )

        assert result.exported_count == 3
        records = json.loads(out_json.read_text(encoding="utf-8"))["records"]
        assert [(r["kind"], r["expression"]) for r in records] == [
            ("phrase", "aufpassen"),
            ("word", "aufpassen"),
            ("word", "lernen"),
        ]
        assert result.cards_created == 1
        submitted = mock_services["anki_service"].create_cards_batch.call_args.args[0]
        assert [p.word.lemma for p in submitted] == ["lernen"]
        assert result.success, result.errors
        assert result.anki_conflict_targets == ("aufpassen",)

    @pytest.mark.parametrize("start_fresh", [False, True])
    def test_resume_ai_cancelled_before_dispatch_keeps_recovery_unless_run_superseded(
        self,
        tmp_path: Path,
        qtbot,
        start_fresh: bool,
    ) -> None:
        from anki_miner.gui.workers.base_worker import SingleCallWorker

        tab = _WorkflowTab()
        qtbot.addWidget(tab)
        tab.show()
        finished = SentenceEnrichment("done", SentenceResult("done", "success", (), ()), "succeeded")
        pending = SentenceEnrichment(
            "pending",
            SentenceResult("pending", "missing", (), ()),
            "failed",
            error_code="connection_error",
        )
        retained = RetainedAIEnrichmentRun(
            config=tab.config,
            subtitle_file=tmp_path / "source.srt",
            video_file=None,
            episode_name="previous",
            source_label="previous",
            subtitle_offset=None,
            dialogue_entries=[(1.0, 2.0, "One source sentence.")],
            secondary_entries=None,
            translation_offset=0.0,
            native_words=[],
            handoff_decision=PostCurationHandoffDecision(run_ai_enrichment=True),
            audio_track_override=None,
            sentences=(finished, pending),
            candidates=[],
            run_id="run-cancel-before-dispatch",
            state="partial",
        )
        tab._retained_ai_run = retained
        tab.log_widget.update_ai_activity(
            "partial", completed=1, total=2, succeeded=1, pending_or_retryable=1, can_resume=True
        )

        started = threading.Event()
        dispatch = threading.Event()
        worker_run = SingleCallWorker.run

        def gated_run(worker):
            started.set()
            assert dispatch.wait(10)
            worker_run(worker)

        try:
            with (
                patch.object(SingleCallWorker, "run", gated_run),
                patch("anki_miner.gui.widgets._mining_tab_base.enrich_subtitle_entries") as request,
            ):
                tab.log_widget.ai_resume_button.click()
                qtbot.waitUntil(started.is_set, timeout=3000)
                assert tab._retained_ai_run is retained
                tab.log_widget.ai_cancel_button.click()
                if start_fresh:
                    tab.on_ai_enrichment_started(tmp_path / "fresh.srt", "fresh")
                    fresh_handle = tab._ai_task_handle
                dispatch.set()
                qtbot.waitUntil(lambda: tab._ai_resume_worker is None, timeout=3000)
                request.assert_not_called()

            if start_fresh:
                assert tab._retained_ai_run is None
                assert tab.log_widget.ai_activity_state() == "queued"
                assert tab._ai_task_handle is fresh_handle
                assert tab.log_widget.ai_resume_button.isHidden()
            else:
                assert tab.log_widget.ai_activity_state() == "cancelled"
                assert tab._ai_task_handle is None
                assert not tab.log_widget.ai_resume_button.isHidden()
                assert tab._retained_ai_run is not None
                assert tab._retained_ai_run.sentences == (finished, pending)
                assert tab._retained_ai_run.run_id == retained.run_id

                complete = EpisodeEnrichment(
                    sentences=(
                        finished,
                        SentenceEnrichment("pending", SentenceResult("pending", "success", (), ()), "succeeded"),
                    ),
                    state="completed",
                    run_id=retained.run_id,
                )
                with patch(
                    "anki_miner.gui.widgets._mining_tab_base.enrich_subtitle_entries", return_value=complete
                ) as retry:
                    tab.log_widget.ai_resume_button.click()
                    qtbot.waitUntil(lambda: tab._ai_resume_worker is None, timeout=3000)
                retry.assert_called_once()
                assert retry.call_args.kwargs["prior_sentences"] == (finished, pending)
                assert tab._retained_ai_run is None
                assert tab.log_widget.ai_activity_state() == "completed"
        finally:
            dispatch.set()
            worker = tab._ai_resume_worker
            if worker is not None:
                worker.cancel()
                assert worker.wait(3000)
            tab.registry.shutdown()

    def test_resume_ai_prompts_for_output_destination_when_output_not_yet_selected(self, tmp_path: Path, qtbot) -> None:
        sub = tmp_path / "ep01.srt"
        sub.write_text("", encoding="utf-8")
        export_path = tmp_path / "resumed_chosen_after_review.json"

        tab = _WorkflowTab()
        qtbot.addWidget(tab)
        tab.show()

        s1_done = SentenceEnrichment("s1", SentenceResult("s1", "success", (), ()), "succeeded")
        s2_failed = SentenceEnrichment(
            "s2", SentenceResult("s2", "missing", (), ()), "failed", error_code="connection_error"
        )
        tab._retained_ai_run = RetainedAIEnrichmentRun(
            config=tab.config,
            subtitle_file=sub,
            video_file=None,
            episode_name="ep01",
            source_label="Show — ep01",
            subtitle_offset=None,
            dialogue_entries=[(1.0, 2.5, "Wie bitte?")],
            secondary_entries=None,
            translation_offset=0.0,
            native_words=[],
            handoff_decision=PostCurationHandoffDecision(run_ai_enrichment=True, output_selected=False),
            audio_track_override=None,
            sentences=(s1_done, s2_failed),
            candidates=[],
            run_id="run-resume-select-output",
            state="partial",
        )
        tab.log_widget.update_ai_activity(
            "partial", completed=1, total=2, succeeded=1, pending_or_retryable=1, can_resume=True
        )

        resumed_candidate = _sample_candidate("Wie bitte")
        enrich_calls: list[dict[str, object]] = []

        def fake_resume_enrich(_config, **kwargs):
            enrich_calls.append(kwargs)
            return EpisodeEnrichment(
                sentences=(s1_done, SentenceEnrichment("s2", SentenceResult("s2", "success", (), ()), "succeeded")),
                candidates=[resumed_candidate],
                sentence_counts={"succeeded": 2},
                state="completed",
                run_id="run-resume-select-output",
            )

        seen_review_items: list[list[object]] = []

        class _AutoAcceptCurator(QDialog):
            def __init__(self, items, parent=None, **kwargs) -> None:
                super().__init__(parent)
                self._items = list(items) + list(kwargs.get("candidates") or ())
                seen_review_items.append(list(self._items))

            def show(self) -> None:
                super().show()
                self.accept()

            def get_curation_decisions(self):
                from anki_miner.models.curation import build_curation_decisions

                return build_curation_decisions([(i, item, True) for i, item in enumerate(self._items)])

            def force_reject(self) -> None:
                self.reject()

        fake_proc = MagicMock()

        def fake_deliver(candidates, handoff_dec, **_kw):
            from anki_miner.models import ProcessingResult
            from anki_miner.services.rich_export import write_rich_export

            count = write_rich_export(handoff_dec.rich_export_path, candidates, handoff_dec.rich_export_format)
            return ProcessingResult(
                total_words_found=0,
                new_words_found=0,
                cards_created=0,
                exported_count=count,
                export_path=str(handoff_dec.rich_export_path),
                learning_candidates=list(candidates),
            )

        fake_proc.deliver_candidates_for_handoff.side_effect = fake_deliver

        try:
            with (
                patch("anki_miner.gui.widgets._mining_tab_base.enrich_subtitle_entries", fake_resume_enrich),
                patch("anki_miner.gui.widgets._mining_tab_base.WordCurationDialog", _AutoAcceptCurator),
                patch("anki_miner.gui.utils.service_factory.create_episode_processor", return_value=fake_proc),
            ):
                tab.log_widget.ai_resume_button.click()
                qtbot.waitUntil(lambda: tab._ai_resume_output_dialog is not None, timeout=4000)
                output_dlg = tab._ai_resume_output_dialog
                assert output_dlg is not None
                assert output_dlg._context.stage == "output"
                assert output_dlg.output_card.isVisible()
                assert not output_dlg.ai_card.isVisible()
                assert not export_path.exists()

                output_dlg.set_output_mode("export_only")
                output_dlg.rich_export_format_combo.setCurrentIndex(
                    output_dlg.rich_export_format_combo.findData("json")
                )
                output_dlg.rich_export_path_edit.setText(str(export_path))
                output_dlg.confirm_output_button.click()

                qtbot.waitUntil(lambda: export_path.is_file(), timeout=4000)
                qtbot.waitUntil(lambda: "[AI] Exported" in tab.log_widget.text_edit.toPlainText(), timeout=4000)
        finally:
            tab.registry.shutdown()

        assert len(seen_review_items) == 1
        assert seen_review_items[0] == [resumed_candidate]
        assert enrich_calls[0]["secondary_entries"] is None
        assert enrich_calls[0]["translation_offset"] == 0.0
        payload = json.loads(export_path.read_text(encoding="utf-8"))
        assert [r["expression"] for r in payload["records"]] == ["Wie bitte"]

    @pytest.mark.parametrize("theme_key", ["dark", "light"])
    def test_output_stage_switching_to_export_mode_unclipped_across_themes(
        self, tmp_path: Path, qtbot, qapp, theme_key: str
    ) -> None:
        sub = tmp_path / "ep01.srt"
        sub.write_text("", encoding="utf-8")
        orig_sheet = qapp.styleSheet()
        orig_palette = QPalette(qapp.palette())
        try:
            Theme.apply_to_app(qapp, theme_key)
            cfg = AnkiMinerConfig(ai_enabled=True, output_mode="anki_only")
            ctx = PostCurationHandoffContext(
                subtitle_file=sub,
                episode_name="ep01",
                native_selected_count=2,
                native_total_count=4,
                anki_available=None,
                stage="output",
                ai_selected_count=3,
            )
            dlg = PostCurationHandoffDialog(ctx, cfg)
            qtbot.addWidget(dlg)
            dlg.show()
            QApplication.processEvents()

            assert dlg.output_card.isVisible()
            assert not dlg.ai_card.isVisible()
            assert dlg.anki_only_radio.isChecked()
            assert dlg.confirm_output_button.isVisible()

            dlg.set_output_mode("export_only")
            QApplication.processEvents()

            assert dlg.export_options_widget.isVisible()
            assert dlg.rich_export_format_combo.isVisible()
            assert dlg.rich_export_path_edit.isVisible()
            assert dlg.rich_export_browse_button.isVisible()
            assert dlg.rich_export_path_edit.width() >= 120
            dlg.close()
        finally:
            qapp.setStyleSheet(orig_sheet)
            qapp.setPalette(orig_palette)


def test_output_study_rows_default_to_study_and_allow_individual_original_override(qtbot):
    from PyQt6.QtWidgets import QCheckBox

    from anki_miner.models.curation import NativeStudyExample

    dialog = PostCurationHandoffDialog(
        PostCurationHandoffContext(
            native_selected_count=2,
            native_total_count=2,
            episode_name="Novel",
            subtitle_file=None,
            stage="output",
            native_study_examples=(
                NativeStudyExample(4, "Original A", "Study A."),
                NativeStudyExample(9, "Original B", "Study B."),
            ),
        ),
        AnkiMinerConfig(),
    )
    qtbot.addWidget(dialog)
    dialog.show()
    assert dialog.native_study_list is not None
    assert dialog.native_study_list.isHidden()
    compare = dialog.findChild(QCheckBox, "native-study-compare")
    assert compare is not None
    compare.click()
    assert dialog.native_study_list.isVisible()
    first = dialog.native_study_list.item(0)
    second = dialog.native_study_list.item(1)
    assert first is not None and second is not None
    assert "Original A" in first.text() and "Study A." in first.text()
    assert first.checkState() == second.checkState() == Qt.CheckState.Checked
    assert dialog._build_decision().native_use_original_units == ()
    second.setCheckState(Qt.CheckState.Unchecked)
    dialog.confirm_output_button.click()
    assert dialog.decision().native_use_original_units == (9,)


def test_output_reading_continuation_keeps_draft_without_confirming_output(qtbot, tmp_path):
    from anki_miner.gui.widgets.enhanced import ModernButton

    context = PostCurationHandoffContext(
        native_selected_count=1,
        native_total_count=1,
        episode_name="Novel",
        subtitle_file=None,
        stage="output",
        ai_unit_limit=300,
        remaining_ai_units=1,
    )
    dialog = PostCurationHandoffDialog(context, AnkiMinerConfig(ai_enabled=True))
    qtbot.addWidget(dialog)
    dialog.set_output_mode("export_only")
    destination = tmp_path / "study.md"
    dialog.rich_export_path_edit.setText(str(destination))
    dialog.show()
    more = dialog.findChild(ModernButton, "continue-reading-ai")
    assert more is not None and more.isVisible()
    assert "next 1" in more.text()
    more.click()
    draft = dialog.decision()
    assert draft.continue_reading_ai and not draft.output_selected and not draft.run_ai_enrichment
    assert draft.rich_export_path == destination
    assert draft.output_mode == "export_only"


def test_output_native_study_retry_keeps_draft_options_and_original_choices(qtbot, tmp_path):
    from anki_miner.gui.widgets.enhanced import ModernButton
    from anki_miner.models.curation import NativeStudyExample

    context = PostCurationHandoffContext(
        native_selected_count=2,
        native_total_count=2,
        episode_name="Novel",
        subtitle_file=None,
        stage="output",
        native_study_examples=(NativeStudyExample(4, "Source A", "Study A."),),
        retryable_native_study_units=1,
    )
    config = AnkiMinerConfig(ai_enabled=True)
    before = PostCurationHandoffDialog(context, config)
    qtbot.addWidget(before)
    before.set_output_mode("export_only")
    before.rich_export_format_combo.setCurrentIndex(before.rich_export_format_combo.findData("json"))
    path = tmp_path / "selected.json"
    before.rich_export_path_edit.setText(str(path))
    before.json_scope_combo.setCurrentIndex(before.json_scope_combo.findData("selected_fields"))
    want = {"expression", "study_sentence"}
    for index in range(before.export_field_list.count()):
        item = before.export_field_list.item(index)
        item.setCheckState(
            Qt.CheckState.Checked if item.data(Qt.ItemDataRole.UserRole) in want else Qt.CheckState.Unchecked
        )
    before.native_study_list.item(0).setCheckState(Qt.CheckState.Unchecked)
    retry = before.findChild(ModernButton, "retry-native-study")
    assert retry is not None
    retry.click()
    draft = before.decision()
    assert draft is not None and draft.retry_native_study_sentences and not draft.output_selected

    refreshed = PostCurationHandoffDialog(
        replace(
            context,
            retryable_native_study_units=0,
            prior_output_decision=draft,
            native_study_examples=(*context.native_study_examples, NativeStudyExample(9, "Source B", "Study B.")),
        ),
        config,
    )
    qtbot.addWidget(refreshed)
    assert refreshed.findChild(ModernButton, "retry-native-study") is None
    refreshed.confirm_output_button.click()
    final = refreshed.decision()
    assert final is not None and final.output_selected and not final.retry_native_study_sentences
    assert final.output_mode == "export_only" and final.rich_export_format == "json" and final.rich_export_path == path
    assert set(final.rich_export_fields or ()) == want
    assert final.native_use_original_units == (4,)
    assert refreshed.native_study_list.item(1).checkState() == Qt.CheckState.Checked


def test_output_study_choice_preserves_exact_opaque_media_unit_key(qtbot):
    from anki_miner.models.curation import NativeStudyExample

    unit = "cue:1234000:1800000:7fa3"
    dialog = PostCurationHandoffDialog(
        PostCurationHandoffContext(
            native_selected_count=1,
            native_total_count=1,
            episode_name="Video",
            subtitle_file=Path("episode.srt"),
            stage="output",
            native_study_examples=(NativeStudyExample(unit, "Exact cue text.", "Clean example."),),
        ),
        AnkiMinerConfig(),
    )
    qtbot.addWidget(dialog)
    assert dialog.native_study_list is not None
    item = dialog.native_study_list.item(0)
    assert item is not None
    assert item.checkState() == Qt.CheckState.Checked
    assert dialog._build_decision().native_use_original_units == ()
    item.setCheckState(Qt.CheckState.Unchecked)
    assert dialog._build_decision().native_use_original_units == (unit,)


def test_native_study_retry_keeps_source_media_export_options(qtbot, tmp_path):
    from anki_miner.gui.widgets.enhanced import ModernButton

    context = PostCurationHandoffContext(
        native_selected_count=1,
        native_total_count=1,
        episode_name="Video",
        subtitle_file=tmp_path / "source.srt",
        video_file=tmp_path / "source.mkv",
        stage="output",
        retryable_native_study_units=1,
    )
    config = AnkiMinerConfig(ai_enabled=True)
    before = PostCurationHandoffDialog(context, config)
    qtbot.addWidget(before)
    assert before.decision() is None
    before.set_output_mode("anki_and_export")
    before.rich_export_format_combo.setCurrentIndex(before.rich_export_format_combo.findData("json"))
    path = tmp_path / "media-study.json"
    before.rich_export_path_edit.setText(str(path))
    before.json_scope_combo.setCurrentIndex(before.json_scope_combo.findData("selected_fields"))
    selected = {"expression", "study_sentence"}
    for index in range(before.export_field_list.count()):
        item = before.export_field_list.item(index)
        assert item is not None
        item.setCheckState(
            Qt.CheckState.Checked if item.data(Qt.ItemDataRole.UserRole) in selected else Qt.CheckState.Unchecked
        )
    before.export_audio_checkbox.setChecked(True)
    before.export_screenshot_checkbox.setChecked(True)
    before.media_policy_combo.setCurrentIndex(before.media_policy_combo.findData("available"))

    retry = before.findChild(ModernButton, "retry-native-study")
    assert retry is not None
    retry.click()
    draft = before.decision()
    assert draft is not None and draft.retry_native_study_sentences and not draft.output_selected

    reopened = PostCurationHandoffDialog(
        replace(context, retryable_native_study_units=0, prior_output_decision=draft),
        config,
    )
    qtbot.addWidget(reopened)
    assert reopened.decision() is None  # Returning from the retry isn't consent to produce output.
    assert reopened.findChild(ModernButton, "retry-native-study") is None
    assert reopened.export_audio_checkbox.isChecked()
    assert reopened.export_screenshot_checkbox.isChecked()
    assert reopened.media_policy_combo.currentData() == "available"
    reopened.confirm_output_button.click()
    output = reopened.decision()
    assert output is not None and output.output_selected and not output.retry_native_study_sentences
    assert output.output_mode == draft.output_mode
    assert output.rich_export_format == draft.rich_export_format
    assert output.rich_export_path == draft.rich_export_path
    assert output.rich_export_policy == draft.rich_export_policy
    assert output.rich_export_fields == draft.rich_export_fields
    assert set(output.rich_export_fields or ()) == selected | {
        "audio",
        "audio_clip_start",
        "audio_clip_end",
        "screenshot",
    }


@pytest.mark.parametrize("audio_only", [False, True])
def test_native_study_media_label_tracks_original_and_audio_only_hides_screenshots(qtbot, tmp_path, audio_only):
    from anki_miner.models.curation import NativeStudyExample

    dialog = PostCurationHandoffDialog(
        PostCurationHandoffContext(
            native_selected_count=2,
            native_total_count=2,
            episode_name="Sample",
            subtitle_file=tmp_path / "source.srt",
            video_file=tmp_path / ("source.mp3" if audio_only else "source.mkv"),
            stage="output",
            native_study_examples=(
                NativeStudyExample("cue:1", "Original with media.", "Study variant.", source_media_available=True),
                NativeStudyExample("cue:2", "Original without media.", "Study variant."),
            ),
            audio_only=audio_only,
        ),
        AnkiMinerConfig(),
    )
    qtbot.addWidget(dialog)
    assert dialog.native_study_list is not None
    first = dialog.native_study_list.item(0)
    second = dialog.native_study_list.item(1)
    assert first is not None and second is not None
    media_label = "source audio belongs here" if audio_only else "source media belongs here"
    assert media_label in first.text().splitlines()[1]
    assert media_label not in first.text().splitlines()[0]
    assert media_label not in second.text()
    assert dialog.export_screenshot_checkbox.isHidden() == audio_only

    dialog.set_output_mode("export_only")
    dialog.export_audio_checkbox.setChecked(True)
    dialog.export_screenshot_checkbox.setChecked(True)
    fields = dialog._build_decision().rich_export_fields or ()
    assert "audio" in fields and "audio_clip_start" in fields and "audio_clip_end" in fields
    assert ("screenshot" in fields) == (not audio_only)


@pytest.mark.parametrize(
    ("button_label", "resume"),
    [("Resume AI", True), ("Review Completed", False), ("Cancel Mining", None)],
)
def test_interrupted_ai_handoff_cannot_choose_output(qtbot, button_label, resume):
    from anki_miner.gui.widgets.enhanced import ModernButton

    context = PostCurationHandoffContext(
        12,
        12,
        "book",
        None,
        stage="ai_interrupted",
        checkpointed_ai_units=6,
    )
    dialog = PostCurationHandoffDialog(context, AnkiMinerConfig(ai_enabled=True))
    qtbot.addWidget(dialog)
    dialog.show()
    assert dialog.is_ai_checkpoint
    next(button for button in dialog.findChildren(ModernButton) if button.text() == button_label).click()
    decision = dialog.decision()
    if resume is None:
        assert decision is None
    else:
        assert decision.resume_ai_enrichment is resume
        assert not decision.output_selected and not decision.run_ai_enrichment


def test_visible_ai_checkpoint_survives_font_change(qtbot):
    from anki_miner.gui.widgets.enhanced import ModernButton

    context = PostCurationHandoffContext(
        12,
        12,
        "book",
        None,
        stage="ai_interrupted",
        checkpointed_ai_units=6,
    )
    dialog = PostCurationHandoffDialog(context, AnkiMinerConfig(ai_enabled=True))
    qtbot.addWidget(dialog)
    dialog.show()
    assert dialog.isVisible()
    font = dialog.font()
    font.setPointSize(max(1, font.pointSize()) + 4)
    with qtbot.captureExceptions() as errors:
        dialog.setFont(font)
    assert not errors

    review = next(button for button in dialog.findChildren(ModernButton) if button.text() == "Review Completed")
    review.click()
    decision = dialog.decision()
    assert decision is not None
    assert decision.resume_ai_enrichment is False
    assert not decision.output_selected


def test_visible_output_handoff_still_refits_after_font_change(qtbot):
    context = PostCurationHandoffContext(1, 1, "book", None, stage="output")
    dialog = PostCurationHandoffDialog(context, AnkiMinerConfig())
    qtbot.addWidget(dialog)
    dialog.show()
    font = dialog.font()
    font.setPointSize(max(1, font.pointSize()) + 4)
    with (
        patch.object(dialog, "_fit_dialog_to_content", wraps=dialog._fit_dialog_to_content) as fit,
        qtbot.captureExceptions() as errors,
    ):
        dialog.setFont(font)
    assert not errors
    fit.assert_called_with(grow_only=True)
    assert dialog.confirm_output_button.isVisible()
