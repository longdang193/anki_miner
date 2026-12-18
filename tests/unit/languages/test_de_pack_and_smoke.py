"""The de model pack, the release smoke leg and the in-process smoke."""

from __future__ import annotations

from pathlib import Path

from anki_miner.gui import app as app_module
from anki_miner.services.language_pack_installer import load_pack

ROOT = Path(__file__).resolve().parents[3]
DE_WHEEL_SHA256 = "6da411d41d5b0465beb1725549039e05caf00fec9ae1dc41794c8f7555824905"


def test_the_model_pack_requires_the_engine():
    pack = load_pack("de")
    assert pack is not None and pack.requires == ("_spacy", "_spacy_transformer")
    (component,) = pack.components
    assert component.import_name == "de_dep_news_trf" and component.universal is not None
    runtime_pack = load_pack("_spacy_transformer")
    assert runtime_pack is not None
    plugin = next(c for c in runtime_pack.components if c.import_name == "spacy_curated_transformers")
    assert plugin.universal is not None
    assert plugin.universal.root_members == ("spacy_curated_transformers-0.2.2.dist-info/",)
    assert component.universal.sha256 == DE_WHEEL_SHA256
    assert component.universal.url == (
        "https://github.com/explosion/spacy-models/releases/download/de_dep_news_trf-3.8.0/de_dep_news_trf-3.8.0-py3-none-any.whl"
    )
    assert component.sentinels == ("__init__.py", "de_dep_news_trf-3.8.0/config.cfg", "de_dep_news_trf-3.8.0/meta.json")


def test_the_release_workflow_seeds_and_smokes_german():
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    seed_lines = [line for line in workflow.splitlines() if "fetch_language_pack_seeds.py" in line and "run:" in line]
    assert seed_lines and all(" de" in line for line in seed_lines)
    requested = [line.split(":", 1)[1].split() for line in workflow.splitlines() if "BUNDLE_SMOKE_LANGS:" in line]
    assert requested and all("de" in group for group in requested)


def test_the_de_leg_passes_in_process(capsys):
    assert app_module._run_language_bundled_smoke("de") == 0
    assert "BUNDLED_SMOKE_PASS: language de" in capsys.readouterr().out
