from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from anki_miner.gui.widgets._mining_tab_base import MiningTabBase
from anki_miner.services.enrichment.pipeline import EpisodeEnrichment
from anki_miner.services.enrichment.schemas import SentenceResult
from anki_miner.services.enrichment.service import SentenceEnrichment


def test_ai_summary_distinguishes_empty_extraction_rejected_and_unattempted_repair() -> None:
    log = Mock()
    tab = SimpleNamespace(log_widget=log, _ai_cancel_requested=False, _ai_task_handle=None)
    empty = SentenceEnrichment("a", SentenceResult("a", "success", (), ()), "succeeded")
    pending = SentenceEnrichment("b", SentenceResult("b", "missing", (), ()), "failed", error_code="provider_error")
    report = EpisodeEnrichment(
        sentences=(empty, pending),
        phrase_repair_counts={
            "eligible": 20, "cached": 2, "accepted": 3, "no_usable_result": 4,
            "transient_failed": 1, "provider_failed": 1, "cancelled_after_dispatch": 1,
            "not_attempted": 8,
        },
    )

    MiningTabBase._gui_on_ai_finished(tab, {"enrichment": report})

    lines = [entry.args[0] for entry in log.append_info.call_args_list]
    assert lines == [
        "[AI] No expressions found in 1 processed unit(s).",
        "[AI] Study-example repair: 5 ready (2 reused), 4 without a usable result, "
        "3 interrupted or failed, 8 not attempted.",
    ]


def test_no_repair_summary_when_stage_was_not_invoked() -> None:
    log = Mock()
    tab = SimpleNamespace(log_widget=log, _ai_cancel_requested=False, _ai_task_handle=None)
    MiningTabBase._gui_on_ai_finished(tab, {"enrichment": EpisodeEnrichment()})
    log.append_info.assert_not_called()


def test_selected_activity_separates_successful_extraction_from_missing_examples(qtbot):
    from anki_miner.gui.widgets.log_widget import LogWidget
    from anki_miner.models.curation import ReadingEnrichmentActivity
    from anki_miner.services.enrichment.selected_words import SelectedExampleRow, SelectedWordPlan

    log = LogWidget()
    qtbot.addWidget(log)
    tab = SimpleNamespace(log_widget=log, _ai_cancel_requested=False, _ai_task_handle=None)
    plan = SelectedWordPlan("de", (
        SelectedExampleRow(0, (0.0, 0.0, "source"), "source", 0, 6, "source"),
        SelectedExampleRow(1, (0.0, 0.0, "repair"), "repair", 0, 6, "repair", repair_id="fixed"),
        SelectedExampleRow(2, (0.0, 0.0, "draft"), "draft", 0, 5, "repair", repair_id="draft"),
        SelectedExampleRow(3, (0.0, 0.0, "draft"), "draft", 0, 5, "repair", repair_id="draft"),
        SelectedExampleRow(4, (0.0, 0.0, "absent"), "absent", 0, 6, "unresolved"),
    ), (), ())
    empty = SentenceEnrichment("a", SentenceResult("a", "success", (), ()), "succeeded")
    report = EpisodeEnrichment(
        sentences=(empty,), selected_word_plan=plan, selected_word_repairs={"fixed": "Verified."},
        selected_word_drafts={"draft": "Provisional."},
    )
    MiningTabBase._gui_on_ai_finished(tab, {
        "enrichment": report, "reading_activity": ReadingEnrichmentActivity(extracted_total=1, extracted_success=1),
    })

    assert log.ai_activity_state() == "completed_with_review"
    assert log.ai_resume_button.isHidden()
    assert log.ai_progress_label.text().startswith("Study examples: 2 ready, 2 for review, 1 missing.")
    assert "Pattern extraction: 1/1 source units succeeded" in log.ai_progress_label.text()
    assert "Retained" not in log.ai_progress_label.text()


def test_study_repair_progress_is_labeled_and_keeps_cancel_available(qtbot):
    from anki_miner.gui.widgets.log_widget import LogWidget
    from anki_miner.services.enrichment.service import EnrichmentProgress

    log = LogWidget()
    qtbot.addWidget(log)
    task_handle = Mock()
    tab = SimpleNamespace(log_widget=log, _ai_task_handle=task_handle)
    MiningTabBase._gui_on_ai_progress(tab, EnrichmentProgress(
        state="in_progress", stage="study_repair", total_sentences=5, completed_sentences=2,
        succeeded_sentences=1, partial_sentences=0, failed_sentences=1, cancelled_sentences=0,
        pending_sentences=3, total_batches=0, completed_batches=0,
    ))
    assert log.ai_activity_state() == "in_progress"
    assert log.ai_progress_label.text() == "Study-example repair: 2/5 processed"
    assert not log.ai_cancel_button.isHidden() and log.ai_cancel_button.isEnabled()
    task_handle.count.assert_called_once_with(current=2, total=5, detail="Repairing study examples")


@pytest.mark.parametrize(("stage", "finished", "active", "expected"), [
    ("pattern_correction", 327, 4, "Correcting pattern replies: 327 requests finished, 4 in flight"),
    ("translation_recovery", 3, 2, "Retrying missing translations: 3 requests finished, 2 in flight"),
    ("finalizing", 0, 0, "Preparing enrichment results"),
])
def test_post_batch_phase_replaces_the_stale_extraction_counter(qtbot, stage, finished, active, expected):
    from anki_miner.gui.widgets.log_widget import LogWidget
    from anki_miner.services.enrichment.service import EnrichmentProgress

    log = LogWidget()
    qtbot.addWidget(log)
    task_handle = Mock()
    tab = SimpleNamespace(log_widget=log, _ai_task_handle=task_handle)
    MiningTabBase._gui_on_ai_progress(tab, EnrichmentProgress(
        state="in_progress", stage=stage, total_sentences=2703, completed_sentences=2703,
        succeeded_sentences=2156, partial_sentences=545, failed_sentences=2, cancelled_sentences=0,
        pending_sentences=0, total_batches=2703, completed_batches=2703,
        completed_stage_requests=finished, active_stage_requests=active,
    ))
    assert log.ai_activity_state() == "in_progress"
    assert log.ai_progress_label.text() == expected
    assert not log.ai_cancel_button.isHidden() and log.ai_cancel_button.isEnabled()
    task_handle.count.assert_called_once_with(current=finished, total=None, detail=expected)


@pytest.mark.parametrize(("state", "outcome"), [("partial", "partial"), ("failed", "failed")])
def test_ai_terminal_registry_distinguishes_partial_results_from_failure(state, outcome):
    handle = Mock()
    tab = SimpleNamespace(log_widget=Mock(), _ai_cancel_requested=False, _ai_task_handle=handle)
    accepted = SentenceEnrichment("a", SentenceResult("a", "success", (), ()), "succeeded")
    missing = SentenceEnrichment("b", SentenceResult("b", "missing", (), ()), "failed", error_code="provider_error")
    report = EpisodeEnrichment(sentences=(accepted, missing) if state == "partial" else (missing,), state=state)

    MiningTabBase._gui_on_ai_finished(tab, {"enrichment": report})

    assert handle.finish.call_args.args[0].value == outcome
    assert tab.log_widget.update_ai_activity.call_args.args[0] == state
