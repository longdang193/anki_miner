"""The th extra and its typing override are declared in pyproject."""

import tomllib
from pathlib import Path

from tests._release_contract import stable_release_seed_commands, stable_release_smoke_languages

PYPROJECT = Path(__file__).resolve().parents[3] / "pyproject.toml"


def _data() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def test_th_extra_pins_pythainlp():
    assert _data()["project"]["optional-dependencies"]["th"] == ["pythainlp>=5.3.7,<6"]


def test_languages_extra_aggregates_th():
    assert "anki-miner[th]" in _data()["project"]["optional-dependencies"]["languages"]


def test_mypy_ignores_missing_pythainlp_imports():
    overrides = _data()["tool"]["mypy"]["overrides"]
    modules = {m for o in overrides if o.get("ignore_missing_imports") for m in o["module"]}
    assert "pythainlp.*" in modules


def test_the_release_workflow_seeds_and_smokes_thai():
    """The pack seed list and the bundle-smoke language list both carry th.

    The seed list is what fetches the th pack into BUNDLE_SMOKE_PACK_SEEDS, and
    BUNDLE_SMOKE_LANGS is what makes the bundled smoke actually mine a Thai
    line; seeding without smoking would download the pack and never use it.
    """
    workflow = (Path(__file__).resolve().parents[3] / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    seed_lines = stable_release_seed_commands(workflow)
    assert seed_lines, "release.yml no longer seeds language packs"
    assert any(" th" in line for line in seed_lines), seed_lines
    requested = stable_release_smoke_languages(workflow)
    assert requested, "release.yml no longer declares BUNDLE_SMOKE_LANGS"
    assert any("th" in group for group in requested), requested
