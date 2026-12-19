"""Preview is an opt-in artifact build, not a path to the stable publisher."""

from pathlib import Path

import yaml

RELEASE = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "release.yml"


def _workflow():
    return yaml.load(RELEASE.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_preview_only_dispatch_does_not_change_default_release_jobs():
    workflow = _workflow()
    dispatch_inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert dispatch_inputs["preview"]["type"] == "boolean"
    assert dispatch_inputs["preview"]["default"] == "false"
    assert dispatch_inputs["platforms"]["default"] == "linux-windows"
    assert "format('Windows preview [{0}]', inputs.preview_request_id)" in workflow["run-name"]
    jobs = workflow["jobs"]
    assert jobs["release"]["if"] == jobs["ci-gate"]["if"] == "github.event_name == 'push'"
    matrix_step = jobs["setup"]["steps"][-1]
    assert matrix_step["env"]["PREVIEW_SHA"] == "${{ inputs.preview_sha }}"
    assert '"$PREVIEW_SHA" == "$GITHUB_SHA"' in matrix_step["run"]
    assert '"$PREVIEW_SHA" == "$(git rev-parse HEAD)"' in matrix_step["run"]
    assert "PLATFORMS=windows" in matrix_step["run"]


def test_preview_uses_release_freezer_but_not_windows_installer_steps():
    steps = _workflow()["jobs"]["build"]["steps"]
    named = {step["name"]: step for step in steps if "name" in step}
    enabled = "needs.setup.outputs.preview == 'true'"
    disabled = "needs.setup.outputs.preview != 'true'"
    freeze = named["Build with PyInstaller"]
    stamp = named["Stamp preview-only embedded commit"]
    assert steps.index(stamp) < steps.index(freeze)
    assert stamp["if"] == enabled
    assert "_preview_build.py" in stamp["run"]
    assert freeze["run"] == "pyinstaller anki_miner.spec"
    assert enabled in freeze["env"]["ANKI_MINER_PREVIEW_BUILD"]
    for name in (
        "Install Inno Setup (pinned)",
        "Build Windows installer",
        "Smoke Windows installer",
        "Smoke Windows installer upgrade (leg3)",
        "Upload artifact (Windows)",
    ):
        assert disabled in named[name]["if"], name
    verify = named["Verify and stage Windows portable preview"]
    upload = named["Upload Windows portable preview"]
    assert steps.index(verify) < steps.index(upload)
    assert enabled in verify["if"] and enabled in upload["if"]
    assert "Launch-AnkiMinerPreview.ps1" in verify["run"]
    assert "-VerifyCommit $env:GITHUB_SHA" in verify["run"]
    assert "'AnkiMiner-Windows-preview-' + $env:GITHUB_SHA.Substring(0, 12)" in verify["run"]
    assert upload["with"]["path"] == "dist/AnkiMiner/"
    assert upload["with"]["if-no-files-found"] == "error"
    env = named["Bundled smokes (youtube + asr + mpv + ffmpeg encoders + whispercpp-vulkan)"]["env"]
    assert enabled + " && 'de'" in env["BUNDLE_SMOKE_LANGS"]
    assert enabled + " && '1'" in env["BUNDLE_SMOKE_REQUIRE_LANGS"]
