"""Portable preview paths are chosen before the stable app can open state."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from anki_miner import preview

_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def test_preview_build_identity_comes_from_generated_module(monkeypatch):
    monkeypatch.setattr(preview, "import_module", lambda name: SimpleNamespace(PREVIEW_COMMIT=_COMMIT))
    assert preview._read_build_commit() == _COMMIT
    monkeypatch.setattr(preview, "import_module", lambda name: SimpleNamespace(PREVIEW_COMMIT="not-a-commit"))
    with pytest.raises(ValueError, match="Invalid generated"):
        preview._read_build_commit()


def test_preview_overrides_inherited_stable_home_without_touching_it(monkeypatch, tmp_path):
    stable = tmp_path / "stable"
    local = tmp_path / "local"
    stable.mkdir()
    original = stable / "config.json"
    original.write_text("stable data", encoding="utf-8")
    monkeypatch.setenv("ANKI_MINER_HOME", str(stable))
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setattr(preview, "PREVIEW_COMMIT", _COMMIT)
    preview.configure_preview_home()
    assert Path(os.environ["ANKI_MINER_HOME"]) == local / "Anki Miner Preview" / "profile"
    assert original.read_text(encoding="utf-8") == "stable data"
    assert not local.exists()  # Headless preparation does not create a profile.


def test_stable_keeps_its_inherited_home(monkeypatch, tmp_path):
    monkeypatch.setattr(preview, "PREVIEW_COMMIT", None)
    monkeypatch.setenv("ANKI_MINER_HOME", str(tmp_path))
    preview.configure_preview_home()
    assert Path(os.environ["ANKI_MINER_HOME"]) == tmp_path


@pytest.mark.parametrize("with_commit", [True, False])
def test_headless_preview_commit_uses_embedded_metadata_only(monkeypatch, capsys, with_commit):
    from anki_miner.gui import launch

    monkeypatch.setattr(sys, "argv", ["AnkiMiner", "--preview-commit"])
    monkeypatch.setattr(preview, "PREVIEW_COMMIT", _COMMIT if with_commit else None)
    for name in ("configure_preview_home", "_create_windows_app_mutex", "_install_early_crash_sink"):
        monkeypatch.setattr(launch, name, Mock(side_effect=AssertionError(name)))

    assert launch.main() == (0 if with_commit else 2)
    assert capsys.readouterr().out == (_COMMIT + "\n" if with_commit else "")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows handle only")
def test_windowed_metadata_uses_inherited_standard_output():
    script = (
        "import sys; from anki_miner import preview; "
        f"preview.PREVIEW_COMMIT={_COMMIT!r}; "
        "sys.stdout=None; raise SystemExit(preview.write_build_commit())"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        timeout=15,
        check=True,
        text=True,
    )
    assert result.stdout == _COMMIT + "\n"
    assert not result.stderr


def test_preview_mutex_does_not_signal_running_stable_installer(monkeypatch):
    import ctypes

    from anki_miner.gui import launch

    create = Mock(return_value=123)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=SimpleNamespace(CreateMutexW=create)), raising=False)
    monkeypatch.setattr(launch, "PREVIEW_COMMIT", _COMMIT)
    monkeypatch.setattr(launch, "_APP_MUTEX_HANDLE", None)
    launch._create_windows_app_mutex()
    create.assert_called_once_with(None, False, launch.PREVIEW_MUTEX_NAME)
    assert launch.PREVIEW_MUTEX_NAME != launch.APP_MUTEX_NAME


def test_preview_blocks_stable_updater_and_shortcut(monkeypatch):
    from anki_miner.services import app_updater, shortcut_service
    from anki_miner.services.update_checker import UpdateInfo

    monkeypatch.setattr(app_updater, "PREVIEW_COMMIT", _COMMIT)
    monkeypatch.setattr(shortcut_service, "PREVIEW_COMMIT", _COMMIT)
    info = UpdateInfo(
        "4.1", "https://github.com/release", "https://github.com/installer", "", "a" * 64, "windows-frozen"
    )
    assert not app_updater.in_place_supported(info)
    monkeypatch.setattr(shortcut_service.ShortcutService, "resolve_executable", Mock(side_effect=AssertionError))
    shortcut = shortcut_service.ShortcutService.create_shortcut()
    assert not shortcut.success
    assert "preview" in (shortcut.error or "").lower()


def test_about_shows_short_preview_commit_but_stable_does_not(qtbot, monkeypatch):
    from PyQt6.QtWidgets import QLabel

    from anki_miner.gui.widgets.dialogs import about_dialog

    def labels():
        dialog = about_dialog.AboutDialog("3.14.0", [])
        qtbot.addWidget(dialog)
        return dialog.findChildren(QLabel)

    monkeypatch.setattr(about_dialog, "PREVIEW_COMMIT", _COMMIT)
    preview_label = next(label for label in labels() if label.text() == f"Preview commit {_COMMIT[:7]}")
    assert preview_label.toolTip() == _COMMIT

    monkeypatch.setattr(about_dialog, "PREVIEW_COMMIT", None)
    assert all("Preview commit" not in label.text() for label in labels())
