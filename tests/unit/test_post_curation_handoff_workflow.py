"""Regression tests for confirmed post-curation handoff, AI pass, Activity strip, and resume."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtGui import QPalette
from PyQt6.QtWidgets import QApplication, QDialog, QVBoxLayout

from anki_miner.config import AnkiMinerConfig
from anki_miner.exceptions import AnkiConnectionError, SetupError
from anki_miner.gui.capabilities import CapabilityTarget
from anki_miner.gui.controllers.task_registry import TaskOutcome, TaskRegistry
from anki_miner.gui.resources.styles.theme import Theme
from anki_miner.gui.widgets._mining_tab_base import MiningTabBase
from anki_miner.gui.widgets.base import WorkflowActionBar
from anki_miner.gui.widgets.dialogs.post_curation_handoff_dialog import PostCurationHandoffDialog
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
    EnrichmentItem,
    EvidenceRange,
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
    def test_defaults_validation_and_zero_native_state(self, tmp_path: Path, qtbot) -> None:
        sub = tmp_path / "ep01.srt"
        sub.write_text("", encoding="utf-8")
        cfg = AnkiMinerConfig(
            ai_enabled=True,
            ai_provider="openai",
            ai_default_model="gpt-4o-mini",
            ai_provider_base_urls={"openai": "https://api.openai.com/v1"},
        )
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

        assert dlg.anki_only_radio.isChecked()
        assert dlg.selected_output_mode() == "anki_only"
        assert dlg.anki_offline_note.isVisible()
        assert dlg.start_ai_button.isEnabled()
        assert not dlg.selected_words_scope_radio.isEnabled()
        assert dlg.all_sentences_scope_radio.isChecked()
        assert dlg.selected_ai_sentence_scope() == "all"
        assert "ai-only" in dlg.ai_description_label.text().lower()
        assert "5 eligible unit(s) (all dialogue)" in dlg.ai_status_label.text()

        # Zero native words: Finish (no output) stays enabled; Start AI requires valid export path.
        dlg.set_output_mode("export_only")
        assert dlg.continue_without_ai_button.text() == "Finish (no output)"
        assert dlg.continue_without_ai_button.isEnabled()
        assert not dlg.start_ai_button.isEnabled()
        assert not dlg.export_validation_label.isHidden()

        # When native words were selected, Continue without AI also requires a valid export destination.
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
        native_dlg.set_output_mode("export_only")
        assert not native_dlg.continue_without_ai_button.isEnabled()
        assert not native_dlg.start_ai_button.isEnabled()
        native_dlg.close()

        export_path = tmp_path / "out.csv"
        dlg.rich_export_format_combo.setCurrentIndex(dlg.rich_export_format_combo.findData("csv"))
        dlg.rich_export_path_edit.setText(str(export_path))
        assert dlg.continue_without_ai_button.isEnabled()
        assert dlg.start_ai_button.isEnabled()
        assert dlg.export_validation_label.isHidden()

        dlg.start_ai_button.click()
        decision = dlg.decision()
        assert decision == PostCurationHandoffDecision(
            output_mode="export_only",
            rich_export_format="csv",
            rich_export_path=export_path,
            run_ai_enrichment=True,
            ai_sentence_scope="all",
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
        assert "selected native word" in dlg.ai_description_label.text().lower()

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

    def test_zero_native_words_still_opens_handoff_and_can_run_ai_into_shared_curation(
        self, processor, mock_services, tmp_path: Path, monkeypatch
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
            for item in candidates or ():
                item.curation_state = "accepted"
            return list(words) + list(candidates or ())

        curate.curates_learning_candidates = True  # type: ignore[attr-defined]

        def handoff(ctx: PostCurationHandoffContext) -> PostCurationHandoffDecision:
            seen_phases.append(f"handoff:{ctx.native_selected_count}")
            assert not ai_called_yet()
            return PostCurationHandoffDecision(
                output_mode="export_only",
                rich_export_format="json",
                rich_export_path=out_json,
                run_ai_enrichment=True,
            )

        def ai_called_yet() -> bool:
            return "curate:0:1" in seen_phases

        result = processor.process_episode(
            vid,
            sub,
            curation_callback=curate,
            handoff_callback=handoff,
        )

        assert seen_phases == ["handoff:0", "curate:0:1"]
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

    def test_rejecting_all_native_candidates_still_reaches_ai_handoff(self, processor, mock_services, tmp_path, monkeypatch):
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

        def curate(words, *, candidates=None):
            if candidates:
                for cand in candidates:
                    cand.curation_state = "accepted"
                return list(words) + list(candidates)
            return [selected_word]

        curate.curates_learning_candidates = True  # type: ignore[attr-defined]
        seen_contexts: list[PostCurationHandoffContext] = []

        def handoff(ctx: PostCurationHandoffContext) -> PostCurationHandoffDecision:
            seen_contexts.append(ctx)
            return PostCurationHandoffDecision(
                output_mode="export_only",
                rich_export_format="json",
                rich_export_path=out_json,
                run_ai_enrichment=True,
            )

        result = processor.process_episode(
            vid,
            sub,
            curation_callback=curate,
            handoff_callback=handoff,
        )

        assert len(seen_contexts) == 1
        assert seen_contexts[0].native_selected_count == 1
        assert seen_contexts[0].ai_selected_word_sentences == 1
        assert seen_contexts[0].ai_eligible_sentences == 3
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
                                        "expression": "Wie geht es dir?",
                                        "category": "conversational_chunk",
                                        "evidence_ranges": [{"start": 0, "end": 3}],
                                        "meaning": "How are you?",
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
            categories=("conversational_chunk",),
            cache_enabled=False,
            batch_size=4,
        )
        prior_item = EnrichmentItem(
            expression="Hallo Welt",
            category="collocation",
            evidence=(EvidenceRange(0, 1, 0, 9, "Hallo Welt"),),
            meaning="Hello world",
            grammar_pattern=None,
            example_sentence=None,
            cefr=None,
            learning_reason=None,
            flags=(),
        )
        prior = {
            "s1": SentenceEnrichment(
                "s1",
                SentenceResult("s1", "success", (prior_item,), ()),
                "succeeded",
            ),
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
        tab.on_ai_enrichment_finished(
            enrichment=partial_enrichment,
            subtitle_file=sub,
            video_file=None,
            episode_name="ep01",
            source_label="Show — ep01",
            dialogue_entries=[(1.0, 2.5, "Wie bitte?")],
            handoff_decision=decision,
        )

        # Activity Console shows distinguishable AI partial status, redacted secret, and Resume AI.
        assert not tab.log_widget.ai_status_panel.isHidden()
        assert tab.log_widget.ai_activity_state() == "partial"
        assert "1/2" in tab.log_widget.ai_progress_label.text()
        assert "1 pending/retryable" in tab.log_widget.ai_progress_label.text()
        assert "sk-secret-value-1234" not in tab.log_widget.ai_error_label.text()
        assert "sk-secret-value-1234" not in tab.log_widget.text_edit.toPlainText()
        assert tab.log_widget.ai_resume_button.isEnabled()
        finished_task = tab.registry.snapshot("single_episode.ai")
        assert finished_task is not None
        assert finished_task.outcome == TaskOutcome.FAILED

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
            (0, 0, "Choosing output options"),
            (0, 0, "Output selected: Export only (no Anki changes)"),
            (0, 0, "Running AI sentence enrichment"),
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

    def test_gui_curation_confirm_handoff_and_task_end_never_leave_stage2(
        self, tmp_path: Path, qtbot, caplog
    ) -> None:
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
