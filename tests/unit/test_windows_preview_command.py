"""Offline contract checks for the GitHub Windows preview command."""

import shutil
import subprocess
from pathlib import Path

import pytest

_PWSH = shutil.which("pwsh")
_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(_PWSH is None, reason="PowerShell 7 is not installed")
def test_windows_preview_command_dispatch_and_retrieval(tmp_path, monkeypatch):
    # The PS script stubs gh; protect the fixture from a developer's real
    # LOCALAPPDATA even when its PowerShell default parameter evaluates.
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    result = subprocess.run(
        [
            str(_PWSH),
            "-NoProfile",
            "-File",
            str(_ROOT / "tests" / "unit" / "windows_preview_command_scenarios.ps1"),
            "-Root",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "Windows preview command scenarios passed." in result.stdout
