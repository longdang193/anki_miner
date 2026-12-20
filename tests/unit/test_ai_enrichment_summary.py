from types import SimpleNamespace
from unittest.mock import Mock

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
