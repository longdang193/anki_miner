"""Read stable-release contracts without treating fork previews as releases.

The upstream workflow has no preview input; this fork additionally dispatches a
German-only portable preview. Keep the language-pack assertions against the
real release path and test the preview path separately. Unsupported dynamic
expressions fail loudly rather than silently dropping a release check.
"""

from __future__ import annotations

import re

import yaml

_PREVIEW = "needs.setup.outputs.preview"
_SEED = 'fetch_language_pack_seeds.py "$RUNNER_TEMP/lang_pack_seeds"'
_LANG_BRANCH = re.compile(
    r"\$\{\{\s*needs\.setup\.outputs\.preview\s*==\s*'true'\s*&&\s*'([^']+)'\s*\|\|\s*'([^']+)'\s*\}\}"
)


def _steps(workflow: str) -> list[dict]:
    return yaml.load(workflow, Loader=yaml.BaseLoader)["jobs"]["build"]["steps"]


def _stable_step(step: dict) -> bool:
    condition = step.get("if", "")
    if _PREVIEW not in condition:
        return True
    condition = condition.removeprefix("${{").removesuffix("}}")
    clauses = [part.strip() for part in condition.split("&&")]
    assert "||" not in condition, f"Review the stable release condition: {condition}"
    if _PREVIEW + " == 'true'" in clauses:
        return False
    assert _PREVIEW + " != 'true'" in clauses, f"Unknown preview condition: {condition}"
    return True


def stable_release_seed_commands(workflow: str) -> list[str]:
    """The seed commands that execute during a full, non-preview release."""
    return [
        line
        for step in _steps(workflow)
        for line in step.get("run", "").splitlines()
        if _SEED in line and _stable_step(step)
    ]


def stable_release_smoke_languages(workflow: str) -> list[list[str]]:
    """Language vectors of the full-release smoke legs, excluding preview."""
    vectors = []
    for step in _steps(workflow):
        value = step.get("env", {}).get("BUNDLE_SMOKE_LANGS")
        if value is None or not _stable_step(step):
            continue
        if match := _LANG_BRANCH.fullmatch(value):
            value = match.group(2)
        assert "${{" not in value, f"Review the stable release language expression: {value}"
        vectors.append(value.split())
    return vectors
