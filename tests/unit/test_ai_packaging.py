from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_ai_prompt_is_in_wheels_and_frozen_bundle() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    spec = (ROOT / "anki_miner.spec").read_text(encoding="utf-8")

    assert '"anki_miner.services.enrichment.prompts" = ["*.md"]' in pyproject
    assert '"services", "enrichment", "prompts"' in spec


def test_keyring_runtime_and_dynamic_backends_are_bundled() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    requirements = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    spec = (ROOT / "anki_miner.spec").read_text(encoding="utf-8")

    assert '"keyring>=25.7.0"' in pyproject
    assert "keyring==25.7.0" in requirements
    assert 'copy_metadata("keyring")' in spec
    assert 'collect_submodules("keyring.backends")' in spec
