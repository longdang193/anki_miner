"""Tests for AI enrichment configuration defaults, immutability, clamping, and serialization."""

from __future__ import annotations

import dataclasses
import json
import types
from dataclasses import replace
from pathlib import Path

import pytest

from anki_miner.config import AnkiMinerConfig, create_default_config
from anki_miner.config.config import (
    AI_CATEGORIES,
    AI_CEFR_LEVELS,
    AI_INDIVIDUAL_CEFR_LEVELS,
    AI_PROVIDERS,
    AI_SENTENCE_SCOPES,
    DEFAULT_AI_PROVIDER_BASE_URLS,
    normalize_ai_target_cefr,
)


class TestAIConfigDefaults:
    def test_fresh_install_ai_is_disabled_and_secret_free(self) -> None:
        cfg = create_default_config()

        assert cfg.ai_enabled is False
        assert cfg.ai_provider == "openai"
        assert dict(cfg.ai_provider_base_urls) == DEFAULT_AI_PROVIDER_BASE_URLS
        assert dict(cfg.ai_provider_models) == {}
        assert cfg.ai_default_model == ""
        assert cfg.ai_batch_model == ""
        assert cfg.ai_target_cefr == "B2-C1"
        assert cfg.ai_explanation_language == "en"
        assert cfg.ai_sentence_translation_enabled is False
        assert cfg.ai_sentence_scope == "all"
        assert cfg.ai_categories == (
            "collocation",
            "idiom",
            "fixed_expression",
            "conversational_chunk",
            "verb_preposition",
            "grammar_pattern",
            "sentence_structure",
            "modal_particle_usage",
        )
        assert cfg.ai_max_items_per_sentence == 3
        assert cfg.ai_concurrency == 4
        assert cfg.ai_batch_size == 10
        assert cfg.ai_timeout_seconds == 120.0
        assert cfg.ai_max_retries == 2
        assert cfg.ai_cache_enabled is True

    def test_no_secret_or_credential_reference_fields_exist(self) -> None:
        field_names = {f.name for f in dataclasses.fields(AnkiMinerConfig)}
        forbidden_substrings = ("api_key", "secret", "token", "password", "credential")
        assert [name for name in field_names if any(sub in name for sub in forbidden_substrings)] == []


class TestAIConfigImmutabilityAndNormalization:
    def test_provider_mappings_are_wrapped_read_only(self) -> None:
        urls = {"openai": "https://example.invalid/v1"}
        models = {"openai": "gpt-4o-mini"}
        cfg = AnkiMinerConfig(ai_provider_base_urls=urls, ai_provider_models=models)

        assert isinstance(cfg.ai_provider_base_urls, types.MappingProxyType)
        assert isinstance(cfg.ai_provider_models, types.MappingProxyType)
        urls["openai"] = "https://mutated.invalid/v1"
        models["openai"] = "mutated"
        assert cfg.ai_provider_base_urls["openai"] == "https://example.invalid/v1"
        assert cfg.ai_provider_models["openai"] == "gpt-4o-mini"

        with pytest.raises(TypeError):
            cfg.ai_provider_base_urls["custom"] = "http://localhost:11434/v1"  # type: ignore[index]

    def test_provider_urls_drop_embedded_credentials_and_query_values(self) -> None:
        cfg = AnkiMinerConfig(
            ai_provider_base_urls={
                **DEFAULT_AI_PROVIDER_BASE_URLS,
                "openai": "https://user:secret@example.invalid/v1?api_key=leak",
                "custom": "http://localhost:11434/v1?token=leak",
            }
        )

        assert cfg.ai_provider_base_urls["openai"] == DEFAULT_AI_PROVIDER_BASE_URLS["openai"]
        assert cfg.ai_provider_base_urls["custom"] == ""

    def test_categories_list_is_coerced_to_tuple(self) -> None:
        cfg = AnkiMinerConfig(ai_categories=["collocation", "grammar_pattern"])  # type: ignore[arg-type]
        assert isinstance(cfg.ai_categories, tuple)
        assert cfg.ai_categories == ("collocation", "grammar_pattern")

    @pytest.mark.parametrize("provider", AI_PROVIDERS)
    def test_known_providers_are_preserved(self, provider: str) -> None:
        assert AnkiMinerConfig(ai_provider=provider).ai_provider == provider

    @pytest.mark.parametrize("cefr", AI_CEFR_LEVELS)
    def test_known_cefr_levels_are_preserved(self, cefr: str) -> None:
        assert AnkiMinerConfig(ai_target_cefr=cefr).ai_target_cefr == cefr

    def test_unknown_cefr_resets_to_b2_c1(self) -> None:
        assert AnkiMinerConfig(ai_target_cefr="Z9").ai_target_cefr == "B2-C1"

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("A1,B1,C2", "A1,B1,C2"),
            ("B2,C1", "B2,C1"),
            ("A1,A2,B1,B2,C1,C2", "A1,A2,B1,B2,C1,C2"),
            ("C2,B1,A1", "A1,B1,C2"),
            (" c1 , a1 , b2 ", "A1,B2,C1"),
            (" b2-c1 ", "B2-C1"),
            (" b2 ", "B2"),
        ],
    )
    def test_multi_select_cefr_levels_preserve_and_normalize(self, raw: str, expected: str) -> None:
        assert normalize_ai_target_cefr(raw) == expected
        assert AnkiMinerConfig(ai_target_cefr=raw).ai_target_cefr == expected

    @pytest.mark.parametrize(
        "bad",
        [
            "   ",
            ",",
            "A1,",
            ",A1",
            "A1,,B2",
            "A1, ,B2",
            "A1,A1",
            "B2,a1,b2",
            "A1 B2",
            "A1-B2",
            "B2-C1,A1",
            "A1,Z9",
            None,
            123,
            ["A1", "B2"],
        ],
    )
    def test_malformed_duplicate_or_unsupported_cefr_resets_to_b2_c1(self, bad: object) -> None:
        with pytest.raises(ValueError):
            normalize_ai_target_cefr(bad)
        assert AnkiMinerConfig(ai_target_cefr=bad).ai_target_cefr == "B2-C1"  # type: ignore[arg-type]

    @pytest.mark.parametrize("scope", AI_SENTENCE_SCOPES)
    def test_known_sentence_scopes_are_preserved(self, scope: str) -> None:
        assert AnkiMinerConfig(ai_sentence_scope=scope).ai_sentence_scope == scope

    def test_numeric_bounds_are_clamped(self) -> None:
        low = AnkiMinerConfig(
            ai_max_items_per_sentence=0,
            ai_concurrency=0,
            ai_batch_size=0,
            ai_timeout_seconds=1.0,
            ai_max_retries=-2,
        )
        assert low.ai_max_items_per_sentence == 1
        assert low.ai_concurrency == 1
        assert low.ai_batch_size == 1
        assert low.ai_timeout_seconds == 5.0
        assert low.ai_max_retries == 0

        high = AnkiMinerConfig(
            ai_max_items_per_sentence=99,
            ai_concurrency=99,
            ai_batch_size=999,
            ai_timeout_seconds=999.0,
            ai_max_retries=99,
        )
        assert high.ai_max_items_per_sentence == 10
        assert high.ai_concurrency == 16
        assert high.ai_batch_size == 50
        assert high.ai_timeout_seconds == 300.0
        assert high.ai_max_retries == 5

    def test_constants_cover_expected_categories(self) -> None:
        assert AI_CATEGORIES == (
            "collocation",
            "idiom",
            "fixed_expression",
            "conversational_chunk",
            "verb_preposition",
            "grammar_pattern",
            "sentence_structure",
            "modal_particle_usage",
        )
        assert "B2-C1" in AI_CEFR_LEVELS
        assert AI_INDIVIDUAL_CEFR_LEVELS == ("A1", "A2", "B1", "B2", "C1", "C2")


class TestAIConfigPersistenceRoundTrip:
    def test_gui_config_and_profile_round_trip(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        pytest.importorskip("PyQt6")
        from anki_miner.gui.utils.config_manager import GUIConfigManager
        from anki_miner.gui.utils.profile_store import ProfileStore

        cfg_path = tmp_path / "gui_config.json"
        monkeypatch.setattr(GUIConfigManager, "CONFIG_FILE", cfg_path)

        cfg = replace(
            create_default_config(),
            ai_enabled=True,
            ai_provider="custom",
            ai_provider_base_urls={**DEFAULT_AI_PROVIDER_BASE_URLS, "custom": "http://localhost:11434/v1"},
            ai_provider_models={"custom": "llama3.1:8b"},
            ai_default_model="llama3.1:8b",
            ai_batch_model="llama3.1:8b",
            ai_target_cefr="B2",
            ai_explanation_language="de",
            ai_sentence_translation_enabled=True,
            ai_sentence_scope="with_unknown",
            ai_categories=("collocation", "grammar_pattern", "idiom"),
            ai_max_items_per_sentence=4,
            ai_concurrency=4,
            ai_batch_size=15,
            ai_timeout_seconds=45.5,
            ai_max_retries=3,
            ai_cache_enabled=False,
        )
        GUIConfigManager.save_config(cfg)
        loaded = GUIConfigManager.load_config()

        assert loaded.ai_enabled is True
        assert loaded.ai_provider == "custom"
        assert dict(loaded.ai_provider_base_urls)["custom"] == "http://localhost:11434/v1"
        assert dict(loaded.ai_provider_models) == {"custom": "llama3.1:8b"}
        assert loaded.ai_default_model == "llama3.1:8b"
        assert loaded.ai_batch_model == "llama3.1:8b"
        assert loaded.ai_target_cefr == "B2"
        assert loaded.ai_explanation_language == "de"
        assert loaded.ai_sentence_translation_enabled is True
        assert loaded.ai_sentence_scope == "with_unknown"
        assert loaded.ai_categories == ("collocation", "grammar_pattern", "idiom")
        assert loaded.ai_max_items_per_sentence == 4
        assert loaded.ai_concurrency == 4
        assert loaded.ai_batch_size == 15
        assert loaded.ai_timeout_seconds == 45.5
        assert loaded.ai_max_retries == 3
        assert loaded.ai_cache_enabled is False

        # Export / import round-trip
        export_path = tmp_path / "exported.json"
        GUIConfigManager.export_config(cfg, export_path)
        imported = GUIConfigManager.import_config(export_path, create_default_config())
        assert imported.config.ai_enabled is True
        assert imported.config.ai_provider == "custom"
        assert imported.config.ai_default_model == "llama3.1:8b"
        assert imported.config.ai_sentence_translation_enabled is True
        assert imported.config.ai_categories == ("collocation", "grammar_pattern", "idiom")

        # ProfileStore round-trip + verify zero secret keys in JSON artifacts
        ProfileStore.write_profile("study", cfg, name="Study")
        profile_loaded = ProfileStore.read_profile("study")
        assert profile_loaded.ai_provider == "custom"
        assert profile_loaded.ai_default_model == "llama3.1:8b"
        assert profile_loaded.ai_sentence_translation_enabled is True

        for artifact in (cfg_path, export_path, ProfileStore.profiles_dir() / "study.json"):
            payload = json.loads(artifact.read_text(encoding="utf-8"))
            serialized_keys = set(payload.get("settings", payload).keys())
            assert not any("api_key" in k or "secret" in k or "credential" in k for k in serialized_keys)

    def test_multi_select_cefr_round_trip(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        pytest.importorskip("PyQt6")
        from anki_miner.gui.utils.config_manager import GUIConfigManager
        from anki_miner.gui.utils.profile_store import ProfileStore

        cfg_path = tmp_path / "gui_config_cefr.json"
        monkeypatch.setattr(GUIConfigManager, "CONFIG_FILE", cfg_path)

        cfg = replace(create_default_config(), ai_target_cefr="A1,B1,C2")
        GUIConfigManager.save_config(cfg)
        assert GUIConfigManager.load_config().ai_target_cefr == "A1,B1,C2"

        ProfileStore.write_profile("cefr-multi", cfg, name="CEFR Multi")
        assert ProfileStore.read_profile("cefr-multi").ai_target_cefr == "A1,B1,C2"

    def test_legacy_config_and_profile_without_sentence_translation_toggle_default_off(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("PyQt6")
        from anki_miner.gui.utils.config_manager import GUIConfigManager
        from anki_miner.gui.utils.profile_store import ProfileStore

        cfg_path = tmp_path / "gui_config.json"
        monkeypatch.setattr(GUIConfigManager, "CONFIG_FILE", cfg_path)

        legacy_payload = {
            "config_schema_version": GUIConfigManager.CONFIG_SCHEMA_VERSION,
            "ai_enabled": True,
            "ai_explanation_language": "de",
            "anki_fields": {
                "word": "Expression",
                "sentence": "Sentence",
                "definition": "MainDefinition",
                "sentence_translation": "SentenceTranslation",
            },
        }
        cfg_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

        loaded = GUIConfigManager.load_config()
        assert loaded.ai_enabled is True
        assert loaded.ai_sentence_translation_enabled is False
        assert loaded.ai_explanation_language == "de"
        assert loaded.anki_fields["sentence_translation"] == "SentenceTranslation"

        profiles_dir = ProfileStore.profiles_dir()
        profiles_dir.mkdir(parents=True, exist_ok=True)
        legacy_profile = {**legacy_payload, "profile_name": "Legacy Profile"}
        (profiles_dir / "legacy.json").write_text(json.dumps(legacy_profile), encoding="utf-8")

        profile_loaded = ProfileStore.read_profile("legacy")
        assert profile_loaded.ai_enabled is True
        assert profile_loaded.ai_sentence_translation_enabled is False
        assert profile_loaded.ai_explanation_language == "de"
        assert profile_loaded.anki_fields["sentence_translation"] == "SentenceTranslation"

        # Non-boolean stored value falls back safely to default False.
        invalid_payload = {**legacy_payload, "ai_sentence_translation_enabled": "yes"}
        cfg_path.write_text(json.dumps(invalid_payload), encoding="utf-8")
        assert GUIConfigManager.load_config().ai_sentence_translation_enabled is False
