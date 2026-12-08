"""Tests for persisted output-mode and rich-export settings and UI controls."""

from __future__ import annotations

import contextlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from anki_miner.config import AnkiMinerConfig, create_default_config
from anki_miner.config.config import OUTPUT_MODES, RICH_EXPORT_FORMATS
from anki_miner.gui.utils.config_manager import GUIConfigManager
from anki_miner.gui.utils.profile_store import ProfileStore


class TestOutputModeConfigDefaultsAndValidation:
    def test_fresh_config_retains_anki_only_default(self) -> None:
        cfg = create_default_config()

        assert cfg.output_mode == "anki_only"
        assert cfg.rich_export_format == "markdown"
        assert cfg.rich_export_path is None
        assert cfg.ai_enabled is False

    @pytest.mark.parametrize("mode", OUTPUT_MODES)
    def test_valid_output_modes_are_preserved(self, mode: str) -> None:
        assert AnkiMinerConfig(output_mode=mode).output_mode == mode

    @pytest.mark.parametrize("fmt", RICH_EXPORT_FORMATS)
    def test_valid_rich_export_formats_are_preserved(self, fmt: str) -> None:
        assert AnkiMinerConfig(rich_export_format=fmt).rich_export_format == fmt

    def test_invalid_output_mode_and_format_reset_to_defaults(self) -> None:
        cfg = AnkiMinerConfig(output_mode="invalid_mode", rich_export_format="xml")

        assert cfg.output_mode == "anki_only"
        assert cfg.rich_export_format == "markdown"

    def test_rich_export_path_coerces_strings_and_empty_to_none(self) -> None:
        assert AnkiMinerConfig(rich_export_path="exports/out.md").rich_export_path == Path("exports/out.md")  # type: ignore[arg-type]
        assert AnkiMinerConfig(rich_export_path="").rich_export_path is None  # type: ignore[arg-type]


class TestOutputModePersistenceAndMigration:
    def test_legacy_config_without_output_fields_loads_anki_only_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg_path = tmp_path / "gui_config.json"
        monkeypatch.setattr(GUIConfigManager, "CONFIG_FILE", cfg_path)
        cfg_path.write_text(json.dumps({"anki_deck_name": "LegacyDeck"}), encoding="utf-8")

        loaded = GUIConfigManager.load_config()

        assert loaded.anki_deck_name == "LegacyDeck"
        assert loaded.output_mode == "anki_only"
        assert loaded.rich_export_format == "markdown"
        assert loaded.rich_export_path is None

    @pytest.mark.parametrize(
        ("mode", "fmt", "filename"),
        [
            ("anki_only", "markdown", None),
            ("export_only", "csv", "candidates.csv"),
            ("anki_and_export", "json", "candidates.json"),
        ],
    )
    def test_gui_config_manager_round_trips_output_settings(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mode: str,
        fmt: str,
        filename: str | None,
    ) -> None:
        cfg_path = tmp_path / "gui_config.json"
        monkeypatch.setattr(GUIConfigManager, "CONFIG_FILE", cfg_path)
        dest = tmp_path / filename if filename is not None else None

        cfg = replace(
            create_default_config(),
            output_mode=mode,
            rich_export_format=fmt,
            rich_export_path=dest,
        )
        GUIConfigManager.save_config(cfg)
        loaded = GUIConfigManager.load_config()

        assert loaded.output_mode == mode
        assert loaded.rich_export_format == fmt
        assert loaded.rich_export_path == dest

    def test_portable_export_keeps_mode_and_format_and_strips_machine_path(self, tmp_path: Path) -> None:
        export_file = tmp_path / "settings_export.json"
        source = replace(
            create_default_config(),
            output_mode="anki_and_export",
            rich_export_format="csv",
            rich_export_path=tmp_path / "local_only.csv",
        )
        GUIConfigManager.export_config(source, export_file)

        payload = json.loads(export_file.read_text(encoding="utf-8"))["settings"]
        assert payload["output_mode"] == "anki_and_export"
        assert payload["rich_export_format"] == "csv"
        assert "rich_export_path" not in payload

        current = replace(create_default_config(), rich_export_path=tmp_path / "keep_local.md")
        imported = GUIConfigManager.import_config(export_file, current).config
        assert imported.output_mode == "anki_and_export"
        assert imported.rich_export_format == "csv"
        assert imported.rich_export_path == tmp_path / "keep_local.md"

    def test_profile_store_round_trips_output_settings(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(GUIConfigManager, "CONFIG_FILE", tmp_path / "gui_config.json")
        dest = tmp_path / "study.md"
        cfg = replace(
            create_default_config(),
            output_mode="export_only",
            rich_export_format="markdown",
            rich_export_path=dest,
        )

        ProfileStore.write_profile("export-profile", cfg, name="Export")
        loaded = ProfileStore.read_profile("export-profile")

        assert loaded.output_mode == "export_only"
        assert loaded.rich_export_format == "markdown"
        assert loaded.rich_export_path == dest


class TestAnkiSettingsPanelOutputUI:
    def test_defaults_and_ui_selection_round_trip(self, tmp_path: Path, qtbot) -> None:
        pytest.importorskip("PyQt6.QtWidgets")
        from anki_miner.gui.widgets.panels.anki_settings_panel import AnkiSettingsPanel

        panel = AnkiSettingsPanel()
        qtbot.addWidget(panel)

        panel.load_from_config(create_default_config())
        assert panel.get_output_mode() == "anki_only"
        assert panel.get_rich_export_format() == "markdown"
        assert panel.get_rich_export_path() is None
        assert panel.is_output_config_valid() is True
        assert not panel.rich_export_status_label.isVisibleTo(panel)

        dest = tmp_path / "out.csv"
        panel.set_output_mode("export_only")
        panel.set_rich_export_format("csv")
        panel.set_rich_export_path(dest)

        assert panel.is_output_destination_valid() is True
        assert panel.is_output_config_valid() is True
        assert not panel.rich_export_status_label.isVisibleTo(panel)

        contributed = panel.contribute(create_default_config())
        assert contributed.output_mode == "export_only"
        assert contributed.rich_export_format == "csv"
        assert contributed.rich_export_path == dest

        panel.set_output_mode("anki_and_export")
        panel.set_rich_export_format("json")
        panel.set_rich_export_path(None)
        contributed_none = panel.contribute(contributed)
        assert contributed_none.output_mode == "anki_and_export"
        assert contributed_none.rich_export_format == "json"
        assert contributed_none.rich_export_path is None

    def test_empty_and_invalid_destination_represented_clearly_without_breaking_anki_only(
        self, tmp_path: Path, qtbot
    ) -> None:
        pytest.importorskip("PyQt6.QtWidgets")
        from anki_miner.gui.widgets.panels.anki_settings_panel import AnkiSettingsPanel

        panel = AnkiSettingsPanel()
        qtbot.addWidget(panel)
        panel.show()

        # Empty destination in export_only -> clear error, not valid for export.
        panel.set_output_mode("export_only")
        assert panel.validate_output_destination()[0] == "error"
        assert panel.rich_export_status_label.isVisibleTo(panel)
        assert "destination" in panel.rich_export_status_label.text().lower()
        assert panel.rich_export_path_input.property("error") is True
        assert panel.is_output_config_valid() is False

        # Switching back to anki_only clears the empty-destination error.
        panel.set_output_mode("anki_only")
        assert panel.validate_output_destination() == ("", "")
        assert not panel.rich_export_status_label.isVisibleTo(panel)
        assert panel.rich_export_path_input.property("error") is False
        assert panel.is_output_config_valid() is True

        # Existing folder path in combined mode -> error.
        panel.set_output_mode("anki_and_export")
        panel.set_rich_export_path(tmp_path)
        assert panel.validate_output_destination()[0] == "error"
        assert "folder" in panel.rich_export_status_label.text().lower()
        assert panel.rich_export_path_input.property("error") is True
        assert panel.is_output_config_valid() is False

        # Missing parent directory -> error in export mode, non-blocking info in anki_only.
        missing_parent = tmp_path / "does-not-exist" / "export.md"
        panel.set_rich_export_path(missing_parent)
        assert panel.validate_output_destination()[0] == "error"
        assert panel.is_output_config_valid() is False

        panel.set_output_mode("anki_only")
        status, message = panel.validate_output_destination()
        assert status == "info"
        assert "anki-only" in message.lower()
        assert panel.rich_export_status_label.isVisibleTo(panel)
        assert panel.rich_export_path_input.property("error") is False
        assert panel.is_output_config_valid() is True

    def test_output_options_changed_signal_behavior(self, tmp_path: Path, qtbot) -> None:
        pytest.importorskip("PyQt6.QtWidgets")
        from anki_miner.gui.widgets.panels.anki_settings_panel import AnkiSettingsPanel

        panel = AnkiSettingsPanel()
        qtbot.addWidget(panel)

        emitted: list[tuple[str, str, str]] = []
        panel.output_options_changed.connect(lambda m, f, p: emitted.append((m, f, p)))

        # Programmatic load_from_config must NOT emit user-change signals.
        panel.load_from_config(
            replace(
                create_default_config(),
                output_mode="export_only",
                rich_export_format="csv",
                rich_export_path=tmp_path / "loaded.csv",
            )
        )
        assert emitted == []

        panel.set_output_mode("anki_and_export")
        panel.set_rich_export_format("json")
        new_dest = tmp_path / "updated.json"
        panel.set_rich_export_path(new_dest)

        assert emitted == [
            ("anki_and_export", "csv", str(tmp_path / "loaded.csv")),
            ("anki_and_export", "json", str(tmp_path / "loaded.csv")),
            ("anki_and_export", "json", str(new_dest)),
        ]

    def test_browse_button_uses_save_file_picker_with_format_filter(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qtbot
    ) -> None:
        pytest.importorskip("PyQt6.QtWidgets")
        from anki_miner.gui.utils import file_dialogs
        from anki_miner.gui.widgets.panels.anki_settings_panel import AnkiSettingsPanel

        captured: list[tuple[str, str, str]] = []
        chosen = str(tmp_path / "picked.json")

        def fake_pick_save_file(parent, caption="", directory="", filter="", *, on_done):  # noqa: A002
            captured.append((caption, directory, filter))
            on_done(chosen)

        monkeypatch.setattr(file_dialogs, "pick_save_file", fake_pick_save_file)

        panel = AnkiSettingsPanel()
        qtbot.addWidget(panel)
        panel.set_rich_export_format("json")
        panel.rich_export_browse_button.click()

        assert len(captured) == 1
        assert "JSON (*.json)" in captured[0][2]
        assert panel.get_rich_export_path() == Path(chosen)


class TestSettingsTabOutputIntegration:
    def test_settings_tab_persists_output_options_and_anchors(
        self, test_config: AnkiMinerConfig, tmp_path: Path, qtbot
    ) -> None:
        pytest.importorskip("PyQt6.QtWidgets")
        from anki_miner.gui.widgets.settings_tab import SettingsTab

        tab = SettingsTab(test_config)
        qtbot.addWidget(tab)
        tab._debounce_timer.setInterval(60_000)
        try:
            anchor_ids = {a.stable_id for a in tab.setting_anchors()}
            assert {
                "anki.output_mode_combo",
                "anki.rich_export_format_combo",
                "anki.rich_export_path",
            } <= anchor_ids

            received: list[AnkiMinerConfig] = []
            tab.config_changed.connect(received.append)

            dest = tmp_path / "candidates.md"
            tab.anki_panel.set_output_mode("export_only")
            assert tab._debounce_timer.isActive()
            tab.anki_panel.set_rich_export_format("markdown")
            tab.anki_panel.set_rich_export_path(dest)

            tab.commit_settings()
            assert len(received) == 1
            assert received[0].output_mode == "export_only"
            assert received[0].rich_export_format == "markdown"
            assert received[0].rich_export_path == dest

            # Reload via update_config does not arm debounce.
            tab._debounce_timer.stop()
            tab.update_config(replace(received[0], output_mode="anki_only", rich_export_path=None))
            assert not tab._debounce_timer.isActive()
            assert tab.anki_panel.get_output_mode() == "anki_only"
            assert tab.anki_panel.get_rich_export_path() is None
        finally:
            tab.shutdown()
            for worker in tab.iter_close_workers():
                if worker is not None:
                    worker.wait(3000)
            qtbot.wait(10)
            with contextlib.suppress(RuntimeError):
                tab.deleteLater()
