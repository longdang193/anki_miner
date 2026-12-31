"""Focused tests for AISettingsPanel and SettingsTab AI integration."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import threading
from collections.abc import Mapping

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QLabel, QLineEdit

from anki_miner.config import AnkiMinerConfig, create_default_config
from anki_miner.config.config import DEFAULT_AI_PROVIDER_BASE_URLS
from anki_miner.gui.resources.styles.theme import Theme
from anki_miner.gui.widgets.panels.ai_settings_panel import (
    AIConnectionRequest,
    AISettingsPanel,
)
from anki_miner.gui.widgets.settings_tab import SettingsTab


class _FakeCredentialBackend:
    def __init__(self, *, secure: bool = True, initial: dict[str, str] | None = None) -> None:
        self.secure = secure
        self.keys: dict[str, str] = dict(initial or {})
        self.set_calls: list[tuple[str, str]] = []
        self.delete_calls: list[str] = []

    def is_secure_storage_available(self) -> bool:
        return self.secure

    def get_api_key(self, provider: str) -> str | None:
        return self.keys.get(provider)

    def set_api_key(self, provider: str, api_key: str) -> bool:
        self.set_calls.append((provider, api_key))
        if not self.secure:
            return False
        self.keys[provider] = api_key
        return True

    def delete_api_key(self, provider: str) -> None:
        self.delete_calls.append(provider)
        self.keys.pop(provider, None)


class _FakeClientBackend:
    def __init__(
        self,
        *,
        models: list[str] | None = None,
        test_result: object = "Verified completion OK",
        error: Exception | None = None,
        gate: threading.Event | None = None,
    ) -> None:
        self.models = models if models is not None else ["gpt-4o-mini", "gpt-4.1-mini"]
        self.test_result = test_result
        self.error = error
        self.gate = gate
        self.started = threading.Event()
        self.calls: list[tuple[str, AIConnectionRequest, int]] = []

    def fetch_models(self, request: AIConnectionRequest) -> list[str]:
        self.calls.append(("fetch_models", request, threading.get_ident()))
        self.started.set()
        if self.gate is not None:
            self.gate.wait(timeout=2.0)
        if self.error is not None:
            raise self.error
        return list(self.models)

    def test_connection(self, request: AIConnectionRequest) -> object:
        self.calls.append(("test_connection", request, threading.get_ident()))
        self.started.set()
        if self.gate is not None:
            self.gate.wait(timeout=2.0)
        if self.error is not None:
            raise self.error
        return self.test_result


class TestAISettingsRoundTrip:
    def test_non_secret_fields_round_trip(self, qtbot) -> None:
        creds = _FakeCredentialBackend(secure=True)
        panel = AISettingsPanel(credential_backend=creds)
        qtbot.addWidget(panel)

        original = AnkiMinerConfig(
            ai_enabled=True,
            ai_provider="claude",
            ai_provider_base_urls={**DEFAULT_AI_PROVIDER_BASE_URLS, "claude": "https://proxy.example/v1"},
            ai_provider_models={"claude": "claude-3-5-haiku-latest"},
            ai_default_model="claude-3-5-haiku-latest",
            ai_batch_model="claude-3-5-sonnet-latest",
            ai_target_cefr="C1",
            ai_explanation_language="ja",
            ai_sentence_translation_enabled=True,
            ai_sentence_scope="without_unknown",
            ai_categories=("collocation", "verb_preposition", "grammar_pattern"),
            ai_max_items_per_sentence=5,
            ai_concurrency=6,
            ai_batch_size=20,
            ai_timeout_seconds=60.0,
            ai_max_retries=4,
            ai_cache_enabled=False,
        )

        panel.load_from_config(original)
        result = panel.contribute(create_default_config())

        for name in (
            "ai_enabled",
            "ai_provider",
            "ai_provider_base_urls",
            "ai_provider_models",
            "ai_default_model",
            "ai_batch_model",
            "ai_target_cefr",
            "ai_explanation_language",
            "ai_sentence_translation_enabled",
            "ai_sentence_scope",
            "ai_categories",
            "ai_max_items_per_sentence",
            "ai_concurrency",
            "ai_batch_size",
            "ai_timeout_seconds",
            "ai_max_retries",
            "ai_cache_enabled",
        ):
            assert getattr(result, name) == getattr(original, name), name

    def test_switching_providers_isolates_endpoints_models_and_credentials(self, qtbot) -> None:
        creds = _FakeCredentialBackend(secure=True, initial={"openai": "sk-openai-secret", "gemini": "AIza-gemini-key"})
        panel = AISettingsPanel(credential_backend=creds)
        qtbot.addWidget(panel)

        cfg = AnkiMinerConfig(
            ai_enabled=True,
            ai_provider="openai",
            ai_provider_models={"openai": "gpt-4o-mini", "gemini": "gemini-2.5-flash"},
            ai_default_model="gpt-4o-mini",
        )
        panel.load_from_config(cfg)
        assert panel.get_base_url() == DEFAULT_AI_PROVIDER_BASE_URLS["openai"]
        assert panel.get_default_model() == "gpt-4o-mini"
        assert panel.api_key_edit.text() == "sk-openai-secret"

        gemini_idx = panel.provider_combo.findData("gemini")
        panel.provider_combo.setCurrentIndex(gemini_idx)

        assert panel.get_provider() == "gemini"
        assert panel.get_base_url() == DEFAULT_AI_PROVIDER_BASE_URLS["gemini"]
        assert panel.get_default_model() == "gemini-2.5-flash"
        assert panel.api_key_edit.text() == "AIza-gemini-key"


class TestCredentialsAndSecurityUI:
    def test_api_key_masked_by_default_with_show_hide_and_clear(self, qtbot) -> None:
        creds = _FakeCredentialBackend(secure=True, initial={"openai": "sk-top-secret-12345"})
        panel = AISettingsPanel(credential_backend=creds)
        qtbot.addWidget(panel)
        panel.load_from_config(create_default_config())

        assert panel.api_key_edit.echoMode() == QLineEdit.EchoMode.Password
        panel.toggle_key_visibility_button.click()
        assert panel.api_key_edit.echoMode() == QLineEdit.EchoMode.Normal
        assert panel.toggle_key_visibility_button.text() == "Hide"

        panel.toggle_key_visibility_button.click()
        assert panel.api_key_edit.echoMode() == QLineEdit.EchoMode.Password
        assert panel.toggle_key_visibility_button.text() == "Show"

        panel.clear_key_button.click()
        assert panel.api_key_edit.text() == ""
        assert "openai" in creds.delete_calls

    def test_unavailable_secure_storage_offers_explicit_session_only_mode(self, qtbot) -> None:
        creds = _FakeCredentialBackend(secure=False)
        panel = AISettingsPanel(credential_backend=creds)
        qtbot.addWidget(panel)
        panel.show()
        panel.load_from_config(AnkiMinerConfig(ai_enabled=True, ai_default_model="gpt-4o-mini"))

        assert panel.storage_warning_label.isVisibleTo(panel)
        assert panel.session_only_checkbox.isVisibleTo(panel)
        assert not panel.session_only_checkbox.isChecked()
        assert not panel.api_key_edit.isEnabled()

        # Opting in allows session-only entry without persisting plaintext to config.
        panel.session_only_checkbox.setChecked(True)
        assert panel.api_key_edit.isEnabled()
        panel.api_key_edit.setText("sk-session-only-9999")
        assert panel.get_effective_api_key() == "sk-session-only-9999"
        assert creds.set_calls == []
        out = panel.contribute(create_default_config())
        serialized = json.dumps(
            {f.name: getattr(out, f.name) for f in dataclasses.fields(out)},
            default=lambda obj: dict(obj) if isinstance(obj, Mapping) else str(obj),
        )
        assert "sk-session-only-9999" not in serialized

        # Opting back out clears the session key.
        panel.session_only_checkbox.setChecked(False)
        assert panel.api_key_edit.text() == ""
        assert panel.get_effective_api_key() == ""

    def test_remote_http_shows_warning_while_localhost_does_not(self, qtbot) -> None:
        panel = AISettingsPanel(credential_backend=_FakeCredentialBackend(secure=True))
        qtbot.addWidget(panel)
        panel.show()
        panel.load_from_config(AnkiMinerConfig(ai_enabled=True, ai_provider="custom"))

        panel.base_url_edit.setText("http://localhost:11434/v1")
        assert not panel.http_warning_label.isVisibleTo(panel)

        panel.base_url_edit.setText("http://api.remote-gateway.example/v1")
        assert panel.http_warning_label.isVisibleTo(panel)

        panel.base_url_edit.setText("https://api.remote-gateway.example/v1")
        assert not panel.http_warning_label.isVisibleTo(panel)


class TestConnectionStateAndAsyncWorkers:
    def test_truthful_state_progression_and_off_thread_execution(self, qtbot) -> None:
        creds = _FakeCredentialBackend(secure=True, initial={"openai": "sk-real-secret-value"})
        gate = threading.Event()
        client = _FakeClientBackend(gate=gate)
        panel = AISettingsPanel(client_backend=client, credential_backend=creds)
        qtbot.addWidget(panel)

        # Disabled initially
        panel.load_from_config(create_default_config())
        assert panel.connection_state == "disabled"

        # Enabled but empty model -> not_configured
        panel.ai_enabled_checkbox.setChecked(True)
        assert panel.connection_state == "not_configured"

        # Nonempty model alone -> untested (never ready without a real completion!)
        panel.default_model_combo.setEditText("gpt-4o-mini")
        assert panel.connection_state == "untested"

        # Fetch models runs off-thread and does NOT mark connection ready
        gate.set()
        panel.fetch_models()
        qtbot.waitUntil(lambda: not panel._fetching_models_in_flight, timeout=3000)
        assert client.calls[-1][0] == "fetch_models"
        assert client.calls[-1][2] != threading.get_ident()
        assert panel.connection_state == "untested"
        assert [panel.default_model_combo.itemText(i) for i in range(panel.default_model_combo.count())] == [
            "gpt-4o-mini",
            "gpt-4.1-mini",
        ]
        assert panel.get_default_model() == "gpt-4o-mini"

        # Real connection test runs off-thread: testing -> ready
        gate.clear()
        panel.test_connection()
        assert panel.connection_state == "testing"
        assert client.started.wait(timeout=2.0)
        gate.set()
        qtbot.waitUntil(lambda: panel.connection_state == "ready", timeout=3000)
        assert client.calls[-1][0] == "test_connection"
        assert client.calls[-1][2] != threading.get_ident()

        # Any model edit invalidates ready -> untested
        panel.default_model_combo.setEditText("gpt-4.1-mini")
        assert panel.connection_state == "untested"

    def test_stale_test_result_ignored_after_model_edit(self, qtbot) -> None:
        creds = _FakeCredentialBackend(secure=True, initial={"openai": "sk-secret-123456"})
        gate = threading.Event()
        client = _FakeClientBackend(gate=gate)
        panel = AISettingsPanel(client_backend=client, credential_backend=creds)
        qtbot.addWidget(panel)

        panel.load_from_config(AnkiMinerConfig(ai_enabled=True, ai_default_model="gpt-4o-mini"))
        panel.test_connection()
        assert panel.connection_state == "testing"
        assert client.started.wait(timeout=2.0)

        # Edit model while request is in flight.
        panel.default_model_combo.setEditText("gpt-4.1-mini")
        assert panel.connection_state == "untested"

        # Release the in-flight worker; its stale completion must NOT mark ready!
        gate.set()
        qtbot.waitUntil(lambda: not panel._active_workers, timeout=3000)
        assert panel.connection_state == "untested"

    def test_error_redacts_secret_in_status_and_logs(self, qtbot, caplog) -> None:
        secret = "sk-super-secret-leak-test-9876"
        creds = _FakeCredentialBackend(secure=True, initial={"openai": secret})
        client = _FakeClientBackend(error=RuntimeError(f"401 Unauthorized for key {secret}"))
        panel = AISettingsPanel(client_backend=client, credential_backend=creds)
        qtbot.addWidget(panel)

        panel.load_from_config(AnkiMinerConfig(ai_enabled=True, ai_default_model="gpt-4o-mini"))
        with caplog.at_level(logging.WARNING):
            panel.test_connection()
            qtbot.waitUntil(lambda: panel.connection_state == "error", timeout=3000)

        assert secret not in panel.connection_status_detail.text()
        assert secret not in panel.connection_status_detail.toolTip()
        assert "[REDACTED]" in panel.connection_status_detail.text()
        assert secret not in caplog.text

    def test_fetch_models_error_redacts_secret_in_status_and_logs(self, qtbot, caplog) -> None:
        secret = "custom-gateway-secret-xyz-4321"
        creds = _FakeCredentialBackend(secure=True, initial={"custom": secret})
        client = _FakeClientBackend(error=RuntimeError(f"Upstream rejected token {secret}"))
        panel = AISettingsPanel(client_backend=client, credential_backend=creds)
        qtbot.addWidget(panel)

        panel.load_from_config(
            AnkiMinerConfig(
                ai_enabled=True,
                ai_provider="custom",
                ai_provider_base_urls={**DEFAULT_AI_PROVIDER_BASE_URLS, "custom": "http://localhost:11434/v1"},
                ai_default_model="llama3.1:8b",
            )
        )
        panel.api_key_edit.setText(secret)
        with caplog.at_level(logging.WARNING):
            panel.fetch_models()
            qtbot.waitUntil(lambda: not panel._fetching_models_in_flight, timeout=3000)

        assert secret not in panel.fetch_status_label.text()
        assert "[REDACTED]" in panel.fetch_status_label.text()
        assert secret not in caplog.text


class TestSettingsTabIntegration:
    def test_settings_tab_registers_ai_panel_anchors_and_save_round_trip(self, test_config, qtbot) -> None:
        creds = _FakeCredentialBackend(secure=True)
        tab = SettingsTab(test_config, ai_credential_backend=creds)
        qtbot.addWidget(tab)
        try:
            assert tab.ai_panel in tab._save_panels
            assert tab.ai_panel in tab.setting_anchor_hosts()
            assert "ai" in tab._subtab_index

            tab.open_subtab("ai")
            assert tab.current_subtab_key() == "ai"

            anchor_ids = {a.stable_id for a in tab.setting_anchors()}
            assert "ai.ai_enabled_checkbox" in anchor_ids
            assert "ai.api_key" in anchor_ids
            assert "ai.default_model_combo" in anchor_ids
            assert "ai.ai_target_cefr" in anchor_ids
            assert "ai.ai_sentence_translation_checkbox" in anchor_ids
            assert "ai.explanation_language_combo" in anchor_ids

            anchors_by_id = {a.stable_id: a for a in tab.setting_anchors()}
            assert (
                "Explanation and Translation Language"
                in anchors_by_id["ai.explanation_language_combo"].search_text()[0]
            )
            assert "Explanation Language" in anchors_by_id["ai.explanation_language_combo"].search_text()
            assert (
                "Enable AI sentence translation" in anchors_by_id["ai.ai_sentence_translation_checkbox"].search_text()
            )

            received: list[AnkiMinerConfig] = []
            tab.config_changed.connect(received.append)

            tab.ai_panel.ai_enabled_checkbox.setChecked(True)
            tab.ai_panel.ai_sentence_translation_checkbox.setChecked(True)
            tab.ai_panel.default_model_combo.setEditText("gpt-4o-mini")
            tab.commit_settings()
            assert len(received) == 1
            assert received[0].ai_enabled is True
            assert received[0].ai_sentence_translation_enabled is True
            assert received[0].ai_default_model == "gpt-4o-mini"
        finally:
            tab.shutdown()
            for worker in tab.iter_close_workers():
                if worker is not None:
                    worker.wait(3000)
            qtbot.wait(10)
            with contextlib.suppress(RuntimeError):
                tab.deleteLater()

    def test_settings_tab_shutdown_cancels_ai_workers(self, test_config, qtbot) -> None:
        gate = threading.Event()
        creds = _FakeCredentialBackend(secure=True, initial={"openai": "sk-close-test-1234"})
        client = _FakeClientBackend(gate=gate)
        tab = SettingsTab(test_config, ai_client_backend=client, ai_credential_backend=creds)
        qtbot.addWidget(tab)
        try:
            tab.ai_panel.ai_enabled_checkbox.setChecked(True)
            tab.ai_panel.default_model_combo.setEditText("gpt-4o-mini")
            tab.ai_panel.test_connection()
            assert client.started.wait(timeout=2.0)

            workers = tab.ai_panel.iter_close_workers()
            assert len(workers) == 1
            assert workers[0] in tab.iter_close_workers()

            tab.shutdown()
            assert workers[0].is_cancelled
            gate.set()
            for worker in tab.iter_close_workers():
                if worker is not None:
                    worker.wait(3000)
        finally:
            gate.set()
            qtbot.waitUntil(lambda: not tab.ai_panel._active_workers, timeout=3000)
            with contextlib.suppress(RuntimeError):
                tab.deleteLater()


class TestExplanationLanguageSizingAcrossThemes:
    def test_explanation_language_readable_and_selectable_across_all_themes(self, qtbot) -> None:
        app = QApplication.instance()
        assert app is not None
        orig_stylesheet = app.styleSheet()
        Theme.initialize(active="light", favorites=("light", "dark"), user_dir=None, state_listener=None)
        theme_keys = list(Theme.get_available_themes().keys())
        assert theme_keys
        try:
            for theme_key in theme_keys:
                Theme.apply_to_app(app, theme_key)
                panel = AISettingsPanel(credential_backend=_FakeCredentialBackend(secure=True))
                qtbot.addWidget(panel)
                min_hint = panel.minimumSizeHint()
                panel.resize(max(min_hint.width(), 1), max(min_hint.height(), 480))
                panel.show()
                qtbot.wait(10)

                combo = panel.explanation_language_combo
                assert combo.isVisible()
                view = combo.view()
                assert view is not None
                assert view.textElideMode() == Qt.TextElideMode.ElideNone
                fm = combo.fontMetrics()
                # Minimum readable width accommodates standard preset option text + combo chrome.
                assert combo.width() >= fm.horizontalAdvance("English (US)")

                idx = combo.findText("ja")
                assert idx == -1
                idx = combo.findData("ja")
                assert idx >= 0
                combo.setCurrentIndex(idx)
                assert combo.currentText() == "Japanese"
                committed = panel.contribute(create_default_config())
                assert committed.ai_explanation_language == "ja"
                panel.close()
        finally:
            Theme.initialize(active="light", favorites=("light", "dark"), user_dir=None, state_listener=None)
            app.setStyleSheet(orig_stylesheet)

    def test_explanation_language_popup_bounded_and_preserves_all_options(self, qtbot) -> None:
        panel = AISettingsPanel(credential_backend=_FakeCredentialBackend(secure=True))
        qtbot.addWidget(panel)
        panel.resize(640, 480)
        panel.show()
        qtbot.wait(10)

        combo = panel.explanation_language_combo
        assert [combo.itemText(i) for i in range(combo.count())] == [
            "English",
            "Japanese",
            "Chinese",
            "Korean",
            "German",
            "French",
            "Spanish",
            "Portuguese",
            "Italian",
            "Russian",
            "Vietnamese",
            "Arabic",
        ]
        assert combo.maximumWidth() == 240

        combo.showPopup()
        try:
            qtbot.wait(10)
            assert combo.maxVisibleItems() <= 6
            assert combo.maxVisibleItems() < combo.count()
            view = combo.view()
            assert view is not None
            assert view.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded
            popup = view.window()
            assert popup is not None
            screen = combo.screen() or QApplication.primaryScreen()
            if screen is not None:
                avail_height = screen.availableGeometry().height()
                assert view.maximumHeight() <= avail_height
                assert popup.height() <= avail_height
        finally:
            combo.hidePopup()
            panel.close()


class TestTargetCEFRMultiSelect:
    def test_individual_levels_and_default_b2_c1_compatibility(self, qtbot) -> None:
        panel = AISettingsPanel(credential_backend=_FakeCredentialBackend(secure=True))
        qtbot.addWidget(panel)

        assert list(panel.cefr_checkboxes.keys()) == ["A1", "A2", "B1", "B2", "C1", "C2"]

        default_cfg = create_default_config()
        panel.load_from_config(default_cfg)
        assert panel.get_target_cefr_levels() == ("B2", "C1")
        assert panel.get_target_cefr() == "B2-C1"
        assert panel.contribute(default_cfg).ai_target_cefr == "B2-C1"

        # B2 and C1 toggle independently.
        panel.cefr_checkboxes["C1"].setChecked(False)
        assert panel.get_target_cefr_levels() == ("B2",)
        assert panel.get_target_cefr() == "B2"
        assert panel.contribute(default_cfg).ai_target_cefr == "B2"

        panel.cefr_checkboxes["B2"].setChecked(False)
        panel.cefr_checkboxes["C1"].setChecked(True)
        assert panel.get_target_cefr_levels() == ("C1",)
        assert panel.get_target_cefr() == "C1"
        assert panel.contribute(default_cfg).ai_target_cefr == "C1"

        # Unchecking all represents Any level ("").
        panel.cefr_checkboxes["C1"].setChecked(False)
        assert panel.get_target_cefr_levels() == ()
        assert panel.get_target_cefr() == ""
        assert panel.contribute(default_cfg).ai_target_cefr == ""

        panel.load_from_config(AnkiMinerConfig(ai_target_cefr=""))
        assert panel.get_target_cefr_levels() == ()

        panel.load_from_config(AnkiMinerConfig(ai_target_cefr="A2"))
        assert panel.get_target_cefr_levels() == ("A2",)

    def test_arbitrary_multi_select_tracks_ui_state_independently(self, qtbot) -> None:
        panel = AISettingsPanel(credential_backend=_FakeCredentialBackend(secure=True))
        qtbot.addWidget(panel)
        panel.load_from_config(AnkiMinerConfig(ai_target_cefr=""))

        panel.cefr_checkboxes["A1"].setChecked(True)
        panel.cefr_checkboxes["B1"].setChecked(True)
        panel.cefr_checkboxes["C2"].setChecked(True)
        assert panel.get_target_cefr_levels() == ("A1", "B1", "C2")
        assert panel.get_target_cefr() == "A1,B1,C2"


class TestDisabledTestConnectionAndStaleResults:
    def test_connection_works_while_ai_disabled_without_toggling_checkbox(self, qtbot) -> None:
        creds = _FakeCredentialBackend(secure=True, initial={"openai": "sk-disabled-test-1234"})
        client = _FakeClientBackend()
        panel = AISettingsPanel(client_backend=client, credential_backend=creds)
        qtbot.addWidget(panel)

        cfg = AnkiMinerConfig(
            ai_enabled=False,
            ai_provider="openai",
            ai_default_model="gpt-4o-mini",
        )
        panel.load_from_config(cfg)

        assert panel.ai_enabled_checkbox.isChecked() is False
        assert panel._compute_connection_state() == "disabled"
        assert panel.test_connection_button.isEnabled() is True

        panel.test_connection()
        assert client.started.wait(timeout=2.0)
        qtbot.waitUntil(lambda: panel._compute_connection_state() == "ready", timeout=3000)

        assert panel.ai_enabled_checkbox.isChecked() is False
        assert panel.ai_sentence_translation_checkbox.isChecked() is False
        assert panel.ai_sentence_translation_checkbox.isEnabled() is False
        assert panel.contribute(cfg).ai_enabled is False
        assert panel.contribute(cfg).ai_sentence_translation_enabled is False

    def test_stale_test_result_ignored_when_model_changes_while_disabled(self, qtbot) -> None:
        gate = threading.Event()
        creds = _FakeCredentialBackend(secure=True, initial={"openai": "sk-stale-disabled-1234"})
        client = _FakeClientBackend(gate=gate)
        panel = AISettingsPanel(client_backend=client, credential_backend=creds)
        qtbot.addWidget(panel)

        panel.load_from_config(
            AnkiMinerConfig(
                ai_enabled=False,
                ai_provider="openai",
                ai_default_model="gpt-4o-mini",
            )
        )
        assert panel.ai_enabled_checkbox.isChecked() is False

        try:
            panel.test_connection()
            assert client.started.wait(timeout=2.0)
            assert panel._compute_connection_state() == "testing"

            panel.default_model_combo.setEditText("gpt-4.1")
            gate.set()
            qtbot.waitUntil(lambda: not panel._active_workers, timeout=3000)

            assert panel.ai_enabled_checkbox.isChecked() is False
            assert panel._compute_connection_state() == "disabled"
        finally:
            gate.set()
            qtbot.waitUntil(lambda: not panel._active_workers, timeout=3000)


class TestSentenceTranslationSettingsUI:
    def test_labels_and_default_off_state(self, qtbot) -> None:
        panel = AISettingsPanel(credential_backend=_FakeCredentialBackend(secure=True))
        qtbot.addWidget(panel)
        panel.show()
        panel.load_from_config(create_default_config())

        assert panel.explanation_language_combo.accessibleName() == "Explanation and Translation Language"
        label_texts = [label.text() for label in panel.findChildren(QLabel)]
        assert "Explanation and Translation Language:" in label_texts

        toggle = panel.ai_sentence_translation_checkbox
        assert toggle.isVisibleTo(panel)
        assert toggle.text() == "Enable AI sentence translation"
        assert toggle.isChecked() is False
        assert toggle.isEnabled() is False

    def test_translation_toggle_disabled_when_ai_disabled_without_affecting_ordinary_controls(self, qtbot) -> None:
        panel = AISettingsPanel(credential_backend=_FakeCredentialBackend(secure=True))
        qtbot.addWidget(panel)
        panel.load_from_config(create_default_config())

        # Ordinary AI enrichment controls stay usable while AI is disabled.
        assert panel.ai_enabled_checkbox.isChecked() is False
        assert panel.ai_sentence_translation_checkbox.isEnabled() is False
        assert panel.explanation_language_combo.isEnabled() is True
        assert panel.default_model_combo.isEnabled() is True
        assert panel.sentence_scope_combo.isEnabled() is True
        assert panel.cache_enabled_checkbox.isEnabled() is True
        assert panel.cefr_checkboxes["B2"].isEnabled() is True
        assert panel.category_checkboxes["collocation"].isEnabled() is True

        # Enabling AI unlocks the translation toggle without auto-enabling it.
        panel.ai_enabled_checkbox.setChecked(True)
        assert panel.ai_sentence_translation_checkbox.isEnabled() is True
        assert panel.ai_sentence_translation_checkbox.isChecked() is False

        # Opting into sentence translation, then disabling AI, locks the control
        # while preserving the saved toggle value.
        panel.ai_sentence_translation_checkbox.setChecked(True)
        assert panel.contribute(create_default_config()).ai_sentence_translation_enabled is True

        panel.ai_enabled_checkbox.setChecked(False)
        assert panel.ai_sentence_translation_checkbox.isEnabled() is False
        assert panel.ai_sentence_translation_checkbox.isChecked() is True
        assert panel.explanation_language_combo.isEnabled() is True

        persisted_while_ai_off = panel.contribute(create_default_config())
        assert persisted_while_ai_off.ai_enabled is False
        assert persisted_while_ai_off.ai_sentence_translation_enabled is True

        # Loading a config with AI disabled and translation saved True keeps the control unavailable.
        panel.load_from_config(AnkiMinerConfig(ai_enabled=False, ai_sentence_translation_enabled=True))
        assert panel.ai_sentence_translation_checkbox.isChecked() is True
        assert panel.ai_sentence_translation_checkbox.isEnabled() is False


def test_reading_sentence_repair_toggle_is_separate_and_default_on(qtbot):
    panel = AISettingsPanel(credential_backend=_FakeCredentialBackend(secure=True))
    qtbot.addWidget(panel)
    config = create_default_config()
    panel.load_from_config(config)
    toggle = panel.ai_reading_sentence_repair_checkbox
    assert toggle.isVisibleTo(panel) and not toggle.isEnabled() and toggle.isChecked()

    panel.ai_enabled_checkbox.setChecked(True)
    assert toggle.isEnabled() and toggle.isChecked()
    assert not panel.contribute(config).can_recommend_examples

    toggle.setChecked(False)
    saved = panel.contribute(config)
    assert not saved.ai_reading_sentence_repair_enabled
    assert not saved.ai_example_recommendation_enabled
    panel.load_from_config(saved)
    assert not toggle.isChecked() and toggle.isEnabled()

    panel.ai_enabled_checkbox.setChecked(False)
    saved = panel.contribute(saved)
    assert not saved.ai_reading_sentence_repair_enabled
    panel.load_from_config(saved)
    assert not toggle.isChecked() and not toggle.isEnabled()


def test_reading_repair_toggle_does_not_change_legacy_novel_recommendation(qtbot):
    panel = AISettingsPanel(credential_backend=_FakeCredentialBackend(secure=True))
    qtbot.addWidget(panel)
    config = AnkiMinerConfig(ai_enabled=True, ai_example_recommendation_enabled=True)
    panel.load_from_config(config)

    panel.ai_reading_sentence_repair_checkbox.setChecked(False)
    saved = panel.contribute(config)
    assert not saved.ai_reading_sentence_repair_enabled
    assert saved.can_recommend_examples
