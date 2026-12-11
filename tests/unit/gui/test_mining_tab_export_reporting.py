"""UI regression tests for terminal export outcome deduplication in MiningTabBase."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from anki_miner.config import AnkiMinerConfig
from anki_miner.gui.capabilities import CapabilityTarget
from anki_miner.gui.controllers.task_registry import TaskRegistry
from anki_miner.gui.widgets import _mining_tab_base as mining_tab_base_mod
from anki_miner.gui.widgets._mining_tab_base import MiningTabBase
from anki_miner.gui.widgets.log_widget import LogWidget
from anki_miner.models.processing import RichExportAttemptResult


class _ExportReportingTab(MiningTabBase):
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


def _make_outcome(path: str = "/tmp/out.csv", *, attempt: int = 1) -> RichExportAttemptResult:
    return RichExportAttemptResult(
        format="csv",
        status="succeeded",
        path=path,
        expected_count=2,
        serialized_count=2,
        published_count=2,
        failed_count=0,
        attempt=attempt,
    )


def test_duplicate_delivery_of_same_outcome_reports_once(qtbot, tmp_path) -> None:
    tab = _ExportReportingTab(AnkiMinerConfig())
    qtbot.addWidget(tab)
    tab.log_widget.update_export_activity = MagicMock()
    try:
        outcome = _make_outcome(str(tmp_path / "ep01.csv"))
        result = SimpleNamespace(export_outcome=outcome)

        tab._record_receipt_result(result)
        tab._report_export_outcome(result)

        assert tab.log_widget.update_export_activity.call_count == 1
        assert tab.log_widget.text_edit.toPlainText().count("[Export] CSV succeeded:") == 1
    finally:
        tab.registry.shutdown()


def test_distinct_outcomes_with_identical_values_are_not_deduplicated(qtbot, tmp_path) -> None:
    tab = _ExportReportingTab(AnkiMinerConfig())
    qtbot.addWidget(tab)
    tab.log_widget.update_export_activity = MagicMock()
    try:
        path = str(tmp_path / "ep01.csv")
        first = _make_outcome(path)
        second = _make_outcome(path)
        assert first == second
        assert first is not second

        tab._record_receipt_result(SimpleNamespace(export_outcome=first))
        tab._record_receipt_result(SimpleNamespace(export_outcome=second))

        assert tab.log_widget.update_export_activity.call_count == 2
        assert tab.log_widget.text_edit.toPlainText().count("[Export] CSV succeeded:") == 2
    finally:
        tab.registry.shutdown()


def test_id_reuse_after_gc_does_not_suppress_distinct_terminal_outcome(
    qtbot, monkeypatch, tmp_path
) -> None:
    tab = _ExportReportingTab(AnkiMinerConfig())
    qtbot.addWidget(tab)
    tab.log_widget.update_export_activity = MagicMock()
    monkeypatch.setattr(mining_tab_base_mod, "id", lambda _obj: 424242, raising=False)
    try:
        first = _make_outcome(str(tmp_path / "first.csv"))
        first_ref = weakref.ref(first)
        tab._record_receipt_result(SimpleNamespace(export_outcome=first))
        del first
        gc.collect()
        assert first_ref() is None

        second = _make_outcome(str(tmp_path / "second.csv"))
        tab._record_receipt_result(SimpleNamespace(export_outcome=second))

        assert tab.log_widget.update_export_activity.call_count == 2
        log_text = tab.log_widget.text_edit.toPlainText()
        assert "first.csv" in log_text
        assert "second.csv" in log_text
    finally:
        tab.registry.shutdown()
