"""Offline digest and extracted-tree checks for Windows portable previews."""

import shutil
import subprocess
from pathlib import Path

import pytest

_PWSH = shutil.which("pwsh")
_SCENARIO = Path(__file__).with_name("windows_preview_artifact_scenarios.ps1")


@pytest.mark.skipif(_PWSH is None, reason="PowerShell 7 is not installed")
def test_windows_preview_artifact_rejects_archive_and_extracted_tree_tampering(tmp_path):
    result = subprocess.run(
        [
            str(_PWSH),
            "-NoProfile",
            "-File",
            str(_SCENARIO),
            "-Root",
            str(tmp_path / "preview"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
