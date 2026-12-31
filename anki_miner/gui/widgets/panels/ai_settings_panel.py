"""AI enrichment and connection settings panel."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol, runtime_checkable
from urllib.parse import urlparse

from PyQt6.QtCore import QT_TRANSLATE_NOOP, QCoreApplication, QPoint, QRect, Qt
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from anki_miner.config.config import (
    AI_CATEGORIES,
    AI_PROVIDERS,
    AI_SENTENCE_SCOPES,
    DEFAULT_AI_PROVIDER_BASE_URLS,
    AnkiMinerConfig,
)
from anki_miner.exceptions import AnkiMinerException, OperationCancelled
from anki_miner.gui.resources.styles import SPACING
from anki_miner.gui.utils.language_names import language_display_name
from anki_miner.gui.utils.qt_helpers import widget_alive
from anki_miner.gui.utils.run_off_thread import run_off_thread, still_running
from anki_miner.gui.widgets.base import FormPanel, StatusBadge
from anki_miner.gui.widgets.enhanced import ModernButton
from anki_miner.gui.workers.base_worker import SingleCallWorker
from anki_miner.services.ai.client import Provider, normalize_base_url
from anki_miner.utils.i18n import tr_format
from anki_miner.utils.logging_ext import log_summary

logger = logging.getLogger(__name__)

ConnectionState = Literal["disabled", "not_configured", "untested", "testing", "ready", "error"]

_TR_CONTEXT = "AISettingsPanel"

_PROVIDER_LABELS: dict[str, str] = {
    "openai": QT_TRANSLATE_NOOP("AISettingsPanel", "OpenAI"),
    "claude": QT_TRANSLATE_NOOP("AISettingsPanel", "Claude (Anthropic)"),
    "gemini": QT_TRANSLATE_NOOP("AISettingsPanel", "Google Gemini"),
    "custom": QT_TRANSLATE_NOOP("AISettingsPanel", "Custom (OpenAI-compatible)"),
}

_MODEL_PLACEHOLDERS: dict[str, str] = {
    "openai": "e.g. gpt-4o-mini",
    "claude": "e.g. claude-3-5-haiku-latest",
    "gemini": "e.g. gemini-2.5-flash",
    "custom": "e.g. llama3.1:8b",
}

_SENTENCE_SCOPE_LABELS: dict[str, str] = {
    "all": QT_TRANSLATE_NOOP("AISettingsPanel", "All eligible sentences"),
    "with_unknown": QT_TRANSLATE_NOOP("AISettingsPanel", "Only sentences with unknown words"),
    "without_unknown": QT_TRANSLATE_NOOP("AISettingsPanel", "Only sentences without unknown words"),
}

_CATEGORY_LABELS: dict[str, str] = {
    "collocation": QT_TRANSLATE_NOOP("AISettingsPanel", "Collocation"),
    "idiom": QT_TRANSLATE_NOOP("AISettingsPanel", "Idiom"),
    "fixed_expression": QT_TRANSLATE_NOOP("AISettingsPanel", "Fixed expression"),
    "conversational_chunk": QT_TRANSLATE_NOOP("AISettingsPanel", "Conversational chunk"),
    "verb_preposition": QT_TRANSLATE_NOOP("AISettingsPanel", "Verb + preposition"),
    "grammar_pattern": QT_TRANSLATE_NOOP("AISettingsPanel", "Grammar pattern"),
    "sentence_structure": QT_TRANSLATE_NOOP("AISettingsPanel", "Sentence structure"),
    "modal_particle_usage": QT_TRANSLATE_NOOP("AISettingsPanel", "Modal particle usage"),
}

_COMMON_EXPLANATION_LANGUAGES: tuple[str, ...] = (
    "en",
    "ja",
    "zh",
    "ko",
    "de",
    "fr",
    "es",
    "pt",
    "it",
    "ru",
    "vi",
    "ar",
)

_INDIVIDUAL_CEFR_LEVELS: tuple[str, ...] = ("A1", "A2", "B1", "B2", "C1", "C2")
_CEFR_LEVEL_INDEX: dict[str, int] = {level: idx for idx, level in enumerate(_INDIVIDUAL_CEFR_LEVELS)}


def _parse_cefr_levels(raw: str) -> frozenset[str]:
    """Parse a single, range (e.g. ``B2-C1``), or comma-separated CEFR string."""
    cleaned = raw.strip().upper()
    if not cleaned:
        return frozenset()
    selected: set[str] = set()
    for token in re.split(r"[\s,]+", cleaned):
        if not token:
            continue
        if token in _CEFR_LEVEL_INDEX:
            selected.add(token)
        elif "-" in token:
            parts = [part.strip() for part in token.split("-", 1)]
            if len(parts) == 2 and parts[0] in _CEFR_LEVEL_INDEX and parts[1] in _CEFR_LEVEL_INDEX:
                start_idx = _CEFR_LEVEL_INDEX[parts[0]]
                end_idx = _CEFR_LEVEL_INDEX[parts[1]]
                if start_idx <= end_idx:
                    selected.update(_INDIVIDUAL_CEFR_LEVELS[start_idx : end_idx + 1])
    return frozenset(selected)


def _format_cefr_levels(levels: Sequence[str]) -> str:
    """Format selected individual CEFR levels while preserving ``B2-C1`` compatibility."""
    ordered = tuple(level for level in _INDIVIDUAL_CEFR_LEVELS if level in levels)
    if not ordered:
        return ""
    if len(ordered) == 1:
        return ordered[0]
    if ordered == ("B2", "C1"):
        return "B2-C1"
    return ",".join(ordered)


class _BoundedPopupComboBox(QComboBox):
    """Combo box whose popup height scrolls within available screen space."""

    _MAX_VISIBLE_ITEMS = 6
    _MIN_POPUP_HEIGHT = 96
    _SCREEN_HEIGHT_RATIO = 0.4

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMaxVisibleItems(self._MAX_VISIBLE_ITEMS)
        view = self.view()
        if view is not None:
            view.setTextElideMode(Qt.TextElideMode.ElideNone)
            view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

    def showPopup(self) -> None:  # noqa: N802 - Qt override
        max_height, max_rows, available = self._popup_bounds()
        self.setMaxVisibleItems(max_rows)
        view = self.view()
        if view is not None:
            view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            view.setMaximumHeight(max_height)

        super().showPopup()

        if view is None:
            return
        popup = view.window()
        if popup is None or popup is self.window():
            return
        popup.setMaximumHeight(max_height)
        if popup.height() > max_height:
            new_y = popup.y()
            top_y = self.mapToGlobal(QPoint(0, 0)).y()
            if new_y < top_y:
                new_y = top_y - max_height
            if available is not None:
                new_y = max(available.top(), min(new_y, available.bottom() - max_height + 1))
            popup.setGeometry(popup.x(), new_y, popup.width(), max_height)

    def _popup_bounds(self) -> tuple[int, int, QRect | None]:
        screen = self.screen() or QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        view = self.view()
        row_height = view.sizeHintForRow(0) if view is not None and self.count() > 0 else -1
        if row_height <= 0:
            row_height = max(24, self.fontMetrics().height() + 10)
        frame_margin = 12

        if available is None:
            max_height = self._MAX_VISIBLE_ITEMS * row_height + frame_margin
            return max_height, self._MAX_VISIBLE_ITEMS, None

        top_y = self.mapToGlobal(QPoint(0, 0)).y()
        bottom_y = self.mapToGlobal(QPoint(0, self.height())).y()
        space_below = max(0, available.bottom() - bottom_y)
        space_above = max(0, top_y - available.top())
        available_space = max(space_below, space_above) or available.height()

        screen_cap = max(self._MIN_POPUP_HEIGHT, int(available.height() * self._SCREEN_HEIGHT_RATIO))
        max_height = min(screen_cap, available_space, available.height())
        max_height = max(min(self._MIN_POPUP_HEIGHT, available.height()), max_height)
        max_rows = max(2, min(self._MAX_VISIBLE_ITEMS, (max_height - frame_margin) // row_height))
        return max_height, max_rows, available


_LOCAL_HTTP_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_SECRET_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{12,}"),
)


@dataclass(frozen=True)
class AIConnectionRequest:
    """Inputs passed to an injected AI client backend for discovery or testing."""

    provider: str
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float
    max_retries: int
    cancel_check: Callable[[], bool] | None = None


@runtime_checkable
class AIClientBackend(Protocol):
    """Minimal injected transport interface for model discovery and connection testing."""

    def fetch_models(self, request: AIConnectionRequest) -> Sequence[str]: ...

    def test_connection(self, request: AIConnectionRequest) -> object: ...


@runtime_checkable
class AICredentialBackend(Protocol):
    """Minimal injected credential-storage interface kept outside AnkiMinerConfig."""

    def is_secure_storage_available(self) -> bool: ...

    def get_api_key(self, provider: str) -> str | None: ...

    def set_api_key(self, provider: str, api_key: str) -> bool: ...

    def delete_api_key(self, provider: str) -> None: ...


class SessionOnlyCredentialBackend:
    """In-memory fallback credential store when secure OS storage is unavailable."""

    def __init__(self) -> None:
        self._keys: dict[str, str] = {}

    def is_secure_storage_available(self) -> bool:
        return False

    def get_api_key(self, provider: str) -> str | None:
        return self._keys.get(provider)

    def set_api_key(self, provider: str, api_key: str) -> bool:
        if api_key:
            self._keys[provider] = api_key
        else:
            self._keys.pop(provider, None)
        return False

    def delete_api_key(self, provider: str) -> None:
        self._keys.pop(provider, None)


def redact_secret(text: str, secret: str = "") -> str:
    """Remove any secret value or bearer/API-key token pattern from diagnostic text."""
    cleaned = text
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
        stripped = secret.strip()
        if stripped:
            cleaned = cleaned.replace(stripped, "[REDACTED]")
    for pattern in _SECRET_TOKEN_PATTERNS:
        cleaned = pattern.sub(r"\1[REDACTED]", cleaned) if pattern.groups else pattern.sub("[REDACTED]", cleaned)
    return cleaned


def _redact_url_for_log(url: str) -> str:
    """Strip userinfo, query values, and fragments before logging a URL."""
    try:
        parsed = urlparse(url.strip())
        if not parsed.scheme or not parsed.netloc:
            return "<invalid-url>"
        netloc = parsed.netloc
        if parsed.username or parsed.password:
            host = parsed.hostname or ""
            if ":" in host:
                host = f"[{host}]"
            port = f":{parsed.port}" if parsed.port else ""
            netloc = f"[REDACTED]@{host}{port}"
    except ValueError:
        return "<invalid-url>"
    return parsed._replace(netloc=netloc, query="", fragment="").geturl()


def _run_sanitized_backend_call(call: Callable[[], object], secret: str) -> object:
    """Run a backend request and scrub secrets before any exception reaches worker logs."""
    try:
        return call()
    except OperationCancelled:
        raise
    except Exception as exc:
        sanitized = redact_secret(str(exc), secret) or type(exc).__name__
        raise AnkiMinerException(sanitized) from None


def is_insecure_remote_http(base_url: str) -> bool:
    """Return True when *base_url* uses unencrypted HTTP to a non-local host."""
    raw = base_url.strip()
    if not raw:
        return False
    try:
        parsed = urlparse(raw)
    except ValueError:
        return False
    if parsed.scheme.lower() != "http":
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    return host not in _LOCAL_HTTP_HOSTS and not host.endswith(".local")


class AISettingsPanel(FormPanel):
    """Panel for opt-in AI provider connection and enrichment settings."""

    ANCHOR_NAMESPACE = "ai"

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        client_backend: AIClientBackend | None = None,
        credential_backend: AICredentialBackend | None = None,
    ) -> None:
        super().__init__(self.tr("AI"), parent=parent)
        self._client_backend: AIClientBackend | None = client_backend
        self._credential_backend: AICredentialBackend = (
            credential_backend if credential_backend is not None else SessionOnlyCredentialBackend()
        )
        self._loading = False
        self._current_provider = "openai"
        self._provider_base_urls: dict[str, str] = dict(DEFAULT_AI_PROVIDER_BASE_URLS)
        self._provider_models: dict[str, str] = {}
        self._session_keys: dict[str, str] = {}

        # Monotonic generation + connection fingerprint for ignoring stale async results.
        self._connection_generation = 0
        self._testing_in_flight = False
        self._fetching_models_in_flight = False
        self._verified_fingerprint: tuple[str, str, str, str, str] | None = None
        self._ready_detail = ""
        self._error_fingerprint: tuple[str, str, str, str, str] | None = None
        self._last_error = ""

        # Live worker handles for shutdown / close lifecycle integration.
        self._test_worker: SingleCallWorker | None = None
        self._fetch_models_worker: SingleCallWorker | None = None
        self._active_workers: set[SingleCallWorker] = set()

        self._setup_fields()
        self._sync_storage_availability_ui()
        self._sync_ai_optional_control_state()
        self._sync_connection_status()

    # ------------------------------------------------------------------
    # Backend injection
    # ------------------------------------------------------------------

    def set_client_backend(self, backend: AIClientBackend | None) -> None:
        """Install or replace the AI client backend used for discovery and test completions."""
        self._client_backend = backend

    def set_credential_backend(self, backend: AICredentialBackend | None) -> None:
        """Install or replace the credential backend and reload the current provider's key state."""
        self._credential_backend = backend if backend is not None else SessionOnlyCredentialBackend()
        self._sync_storage_availability_ui()
        self._load_provider_credential(self._current_provider)
        self._invalidate_connection_state()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_fields(self) -> None:
        self.add_section(self.tr("AI Enrichment"))

        self.ai_enabled_checkbox = QCheckBox(self.tr("Enable AI expression & grammar enrichment"))
        self.ai_enabled_checkbox.toggled.connect(self._on_enabled_toggled)
        self.add_field(
            "",
            self.ai_enabled_checkbox,
            helper=self.tr("Opt-in only (off by default). Native word mining stays unchanged when AI is disabled."),
        )

        self.privacy_notice_label = QLabel(
            self.tr(
                "When enabled, eligible subtitle dialogue and nearby context are sent to your configured "
                "provider. Remote providers and local gateways may receive or forward sent subtitle text. "
                "API keys are never stored in config or exported profiles."
            )
        )
        self.privacy_notice_label.setObjectName("helper-text")
        self.privacy_notice_label.setWordWrap(True)
        self.add_widget(self.privacy_notice_label)

        self.connection_status_badge = StatusBadge(self.tr("Disabled"), status="info", clickable=False)
        self.connection_status_detail = QLabel("")
        self.connection_status_detail.setObjectName("validation-status")
        status_container = QWidget()
        status_row = QHBoxLayout(status_container)
        status_row.setContentsMargins(0, 0, 0, 0)
        status_row.setSpacing(SPACING.sm)
        status_row.addWidget(self.connection_status_badge)
        status_row.addWidget(self.connection_status_detail, 1)
        self.add_field(
            self.tr("Status"),
            status_container,
            anchor_ignore="read-only AI connection status indicator",
        )

        # --- Connection section ---
        self.add_section(self.tr("Connection"))

        self.provider_combo = QComboBox()
        for provider in AI_PROVIDERS:
            label = QCoreApplication.translate(_TR_CONTEXT, _PROVIDER_LABELS[provider])
            self.provider_combo.addItem(label, provider)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        self.add_field(
            self.tr("Provider"),
            self.provider_combo,
            helper=self.tr("Each provider keeps its own endpoint URL, model choice, and credential."),
        )

        self.base_url_edit = QLineEdit()
        self.base_url_edit.setPlaceholderText("https://api.openai.com/v1")
        self.base_url_edit.textChanged.connect(self._on_base_url_changed)
        self.add_field(
            self.tr("Base URL"),
            self.base_url_edit,
            helper=self.tr("API endpoint base URL (OpenAI-compatible /v1 or provider endpoint)."),
        )

        self.http_warning_label = QLabel(
            self.tr(
                "Warning: Using unencrypted HTTP with a remote host exposes your API key and subtitle text "
                "in transit. Prefer HTTPS unless connecting to a local gateway."
            )
        )
        self.http_warning_label.setObjectName("validation-status")
        self.http_warning_label.setProperty("status", "error")
        self.http_warning_label.setWordWrap(True)
        self.http_warning_label.setVisible(False)
        self.add_widget(self.http_warning_label)

        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText(self.tr("Enter API key"))
        self.api_key_edit.textChanged.connect(self._on_api_key_text_changed)
        self.api_key_edit.editingFinished.connect(self._on_api_key_editing_finished)

        self.toggle_key_visibility_button = ModernButton(self.tr("Show"), variant="secondary")
        self.toggle_key_visibility_button.setCheckable(True)
        self.toggle_key_visibility_button.setToolTip(self.tr("Show or hide the API key."))
        self.toggle_key_visibility_button.toggled.connect(self._on_toggle_key_visibility)

        self.clear_key_button = ModernButton(self.tr("Clear"), variant="secondary")
        self.clear_key_button.setToolTip(self.tr("Remove the API key for the selected provider."))
        self.clear_key_button.clicked.connect(self._on_clear_api_key)

        api_key_container = QWidget()
        api_key_row = QHBoxLayout(api_key_container)
        api_key_row.setContentsMargins(0, 0, 0, 0)
        api_key_row.setSpacing(SPACING.xs)
        api_key_row.addWidget(self.api_key_edit, 1)
        api_key_row.addWidget(self.toggle_key_visibility_button)
        api_key_row.addWidget(self.clear_key_button)
        self.add_field(
            self.tr("API Key"),
            api_key_container,
            helper=self.tr(
                "Stored only in your OS credential store when available; never saved in config or profiles."
            ),
            anchor="api_key",
            anchor_focus=self.api_key_edit,
            anchor_text=lambda: ("API Key", "Secret", "Credential", "Token"),
        )

        self.storage_warning_label = QLabel(
            self.tr(
                "Secure credential storage is unavailable on this system. API keys cannot be persisted "
                "and are never written to plaintext config or profile files."
            )
        )
        self.storage_warning_label.setObjectName("helper-text")
        self.storage_warning_label.setWordWrap(True)
        self.add_widget(self.storage_warning_label)

        self.session_only_checkbox = QCheckBox(
            self.tr("Use API key for this session only (cleared when Anki Miner closes)")
        )
        self.session_only_checkbox.toggled.connect(self._on_session_only_toggled)
        self.add_field(
            "",
            self.session_only_checkbox,
            helper=self.tr(
                "When secure storage is unavailable, opt in explicitly to keep a key in memory for this session."
            ),
        )

        self.default_model_combo = self._make_model_combo("e.g. gpt-4o-mini")
        self.default_model_combo.currentTextChanged.connect(self._on_model_changed)
        self.add_field(
            self.tr("Default Model"),
            self.default_model_combo,
            helper=self.tr("Model ID used for enrichment and connection tests. Manual model IDs are always allowed."),
        )

        self.batch_model_combo = self._make_model_combo(self.tr("(Same as default model)"))
        self.batch_model_combo.currentTextChanged.connect(self._on_model_changed)
        self.add_field(
            self.tr("Batch Model"),
            self.batch_model_combo,
            helper=self.tr("Optional separate model ID for batch enrichment. Leave empty to use the default model."),
        )

        self.fetch_models_button = ModernButton(self.tr("Fetch models"), variant="secondary")
        self.fetch_models_button.setToolTip(
            self.tr("Query the provider's models list off the UI thread. Optional: manual entry always works.")
        )
        self.fetch_models_button.clicked.connect(self.fetch_models)

        self.test_connection_button = ModernButton(self.tr("Test connection"), variant="primary")
        self.test_connection_button.setToolTip(
            self.tr("Send a minimal completion request to verify the active provider, key, and model.")
        )
        self.test_connection_button.clicked.connect(self.test_connection)

        self.fetch_status_label = QLabel("")
        self.fetch_status_label.setObjectName("validation-status")

        actions_container = QWidget()
        actions_layout = QVBoxLayout(actions_container)
        actions_layout.setContentsMargins(0, 0, 0, 0)
        actions_layout.setSpacing(SPACING.xxs)
        buttons_row = QHBoxLayout()
        buttons_row.setContentsMargins(0, 0, 0, 0)
        buttons_row.setSpacing(SPACING.xs)
        buttons_row.addWidget(self.fetch_models_button)
        buttons_row.addWidget(self.test_connection_button)
        buttons_row.addStretch()
        actions_layout.addLayout(buttons_row)
        actions_layout.addWidget(self.fetch_status_label)
        self.add_field(
            "",
            actions_container,
            anchor_ignore="connection test and model discovery action buttons",
        )

        # --- Extraction & Performance section ---
        self.add_section(self.tr("Extraction & Performance"))

        cefr_container = QWidget()
        cefr_container.setAccessibleName(self.tr("Target CEFR"))
        cefr_layout = QHBoxLayout(cefr_container)
        cefr_layout.setContentsMargins(0, 0, 0, 0)
        cefr_layout.setSpacing(SPACING.md)
        self.cefr_checkboxes: dict[str, QCheckBox] = {}
        for level in _INDIVIDUAL_CEFR_LEVELS:
            checkbox = QCheckBox(level)
            checkbox.setAccessibleName(tr_format(self.tr("Target CEFR %1"), level))
            self.cefr_checkboxes[level] = checkbox
            cefr_layout.addWidget(checkbox)
        cefr_layout.addStretch()
        self.add_field(
            self.tr("Target CEFR"),
            cefr_container,
            helper=self.tr(
                "Target learner CEFR levels used as guidance when selecting expressions and grammar. "
                "Leave all unchecked for any level."
            ),
            anchor="ai_target_cefr",
            anchor_focus=self.cefr_checkboxes[_INDIVIDUAL_CEFR_LEVELS[0]],
            anchor_text=lambda: (
                "Target CEFR",
                *(cb.text() for cb in self.cefr_checkboxes.values()),
            ),
        )

        self.explanation_language_combo = _BoundedPopupComboBox()
        self.explanation_language_combo.setEditable(True)
        self.explanation_language_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.explanation_language_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.explanation_language_combo.setMinimumContentsLength(14)
        self.explanation_language_combo.setMaximumWidth(240)
        self.explanation_language_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.explanation_language_combo.setAccessibleName(self.tr("Explanation and Translation Language"))
        for lang in _COMMON_EXPLANATION_LANGUAGES:
            self.explanation_language_combo.addItem(language_display_name(lang), lang)
        self.add_field(
            self.tr("Explanation and Translation Language"),
            self.explanation_language_combo,
            helper=self.tr(
                "Language code or name for generated meanings, learning explanations, and sentence translations "
                "(e.g. en, ja)."
            ),
            anchor_text=lambda: ("Explanation Language",),
        )

        self.ai_sentence_translation_checkbox = QCheckBox(self.tr("Enable AI sentence translation"))
        self.add_field(
            "",
            self.ai_sentence_translation_checkbox,
            helper=self.tr(
                "Opt-in only (off by default). Generates a sentence translation in Explanation and Translation "
                "Language during enrichment when no matched secondary-subtitle translation exists."
            ),
            anchor_text=lambda: ("Sentence Translation", "AI Sentence Translation"),
        )

        self.ai_reading_sentence_repair_checkbox = QCheckBox(self.tr("Suggest and repair study examples in Reading"))
        self.add_field(
            "",
            self.ai_reading_sentence_repair_checkbox,
            helper=self.tr(
                "Suggests verified examples and lets AI repair unusable ones in Reading. "
                "Video and Audiobooks keep the original wording so it stays aligned with the audio."
            ),
            anchor="ai_reading_sentence_repair_enabled",
        )

        self.sentence_scope_combo = QComboBox()
        for scope in AI_SENTENCE_SCOPES:
            self.sentence_scope_combo.addItem(
                QCoreApplication.translate(_TR_CONTEXT, _SENTENCE_SCOPE_LABELS[scope]),
                scope,
            )
        self.add_field(
            self.tr("Sentence Scope"),
            self.sentence_scope_combo,
            helper=self.tr("Which eligible subtitle sentences AI enrichment evaluates."),
        )

        categories_container = QWidget()
        categories_layout = QGridLayout(categories_container)
        categories_layout.setContentsMargins(0, 0, 0, 0)
        categories_layout.setHorizontalSpacing(SPACING.md)
        categories_layout.setVerticalSpacing(SPACING.xxs)
        self.category_checkboxes: dict[str, QCheckBox] = {}
        for index, category in enumerate(AI_CATEGORIES):
            checkbox = QCheckBox(QCoreApplication.translate(_TR_CONTEXT, _CATEGORY_LABELS[category]))
            self.category_checkboxes[category] = checkbox
            categories_layout.addWidget(checkbox, index // 2, index % 2)
        self.add_field(
            self.tr("Categories"),
            categories_container,
            helper=self.tr("Candidate kinds requested during sentence enrichment."),
            anchor="ai_categories",
            anchor_focus=self.category_checkboxes[AI_CATEGORIES[0]],
            anchor_text=lambda: (
                "Categories",
                *(cb.text() for cb in self.category_checkboxes.values()),
            ),
        )

        self.max_items_spinbox = QSpinBox()
        self.max_items_spinbox.setRange(1, 10)
        self.add_field(
            self.tr("Max Items per Sentence"),
            self.max_items_spinbox,
            helper=self.tr("Maximum AI candidates extracted from a single sentence (default 3)."),
        )

        self.concurrency_spinbox = QSpinBox()
        self.concurrency_spinbox.setRange(1, 16)
        self.add_field(
            self.tr("Concurrency"),
            self.concurrency_spinbox,
            helper=self.tr("Maximum concurrent AI requests during enrichment."),
        )

        self.batch_size_spinbox = QSpinBox()
        self.batch_size_spinbox.setRange(1, 50)
        self.add_field(
            self.tr("Batch Size"),
            self.batch_size_spinbox,
            helper=self.tr("Maximum sentences grouped into one enrichment request."),
        )

        self.timeout_spinbox = QDoubleSpinBox()
        self.timeout_spinbox.setRange(5.0, 300.0)
        self.timeout_spinbox.setSingleStep(5.0)
        self.timeout_spinbox.setDecimals(1)
        self.timeout_spinbox.setSuffix(self.tr(" s"))
        self.add_field(
            self.tr("Timeout"),
            self.timeout_spinbox,
            helper=self.tr("Per-request timeout in seconds."),
        )

        self.max_retries_spinbox = QSpinBox()
        self.max_retries_spinbox.setRange(0, 5)
        self.add_field(
            self.tr("Max Retries"),
            self.max_retries_spinbox,
            helper=self.tr("Bounded retries for transient failures (network, HTTP 429, HTTP 5xx)."),
        )

        self.cache_enabled_checkbox = QCheckBox(self.tr("Cache sentence enrichment results locally"))
        self.add_field(
            "",
            self.cache_enabled_checkbox,
            helper=self.tr("Reuse grounded enrichment results when sentence tokens and extraction settings match."),
        )

        self.add_stretch()

    @staticmethod
    def _make_model_combo(placeholder: str) -> QComboBox:
        combo = QComboBox()
        combo.setEditable(True)
        combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(22)
        line_edit = combo.lineEdit()
        if line_edit is not None:
            line_edit.setPlaceholderText(placeholder)
        return combo

    # ------------------------------------------------------------------
    # Config marshalling (_SavePathPanel contract)
    # ------------------------------------------------------------------

    def load_from_config(self, config: AnkiMinerConfig) -> None:
        """Populate UI widgets from *config* (never touches secrets)."""
        self._loading = True
        try:
            self.ai_enabled_checkbox.setChecked(bool(config.ai_enabled))

            base_urls = dict(DEFAULT_AI_PROVIDER_BASE_URLS)
            base_urls.update(dict(config.ai_provider_base_urls))
            self._provider_base_urls = base_urls
            self._provider_models = dict(config.ai_provider_models)

            provider = config.ai_provider if config.ai_provider in AI_PROVIDERS else "openai"
            self._current_provider = provider
            idx = self.provider_combo.findData(provider)
            self.provider_combo.setCurrentIndex(idx if idx >= 0 else 0)

            url = self._provider_base_urls.get(provider, DEFAULT_AI_PROVIDER_BASE_URLS.get(provider, ""))
            self.base_url_edit.setText(url)
            self._sync_http_warning(url)

            default_model = config.ai_default_model or self._provider_models.get(provider, "")
            self._provider_models[provider] = default_model
            self._set_model_combo_text(self.default_model_combo, default_model)
            self._set_model_combo_text(self.batch_model_combo, config.ai_batch_model)
            self._sync_model_placeholder(provider)

            self._load_provider_credential(provider)
            self._sync_storage_availability_ui()

            selected_cefr = _parse_cefr_levels(config.ai_target_cefr)
            for level, checkbox in self.cefr_checkboxes.items():
                checkbox.setChecked(level in selected_cefr)

            explanation_language = config.ai_explanation_language or "en"
            explanation_idx = self.explanation_language_combo.findData(explanation_language)
            if explanation_idx >= 0:
                self.explanation_language_combo.setCurrentIndex(explanation_idx)
            else:
                self.explanation_language_combo.setEditText(explanation_language)

            self.ai_sentence_translation_checkbox.setChecked(bool(config.ai_sentence_translation_enabled))
            self.ai_reading_sentence_repair_checkbox.setChecked(config.ai_reading_sentence_repair_enabled is True)

            scope_idx = self.sentence_scope_combo.findData(config.ai_sentence_scope)
            self.sentence_scope_combo.setCurrentIndex(scope_idx if scope_idx >= 0 else 0)

            selected_categories = set(config.ai_categories)
            for category, checkbox in self.category_checkboxes.items():
                checkbox.setChecked(category in selected_categories)

            self.max_items_spinbox.setValue(int(config.ai_max_items_per_sentence))
            self.concurrency_spinbox.setValue(int(config.ai_concurrency))
            self.batch_size_spinbox.setValue(int(config.ai_batch_size))
            self.timeout_spinbox.setValue(float(config.ai_timeout_seconds))
            self.max_retries_spinbox.setValue(int(config.ai_max_retries))
            self.cache_enabled_checkbox.setChecked(bool(config.ai_cache_enabled))
        finally:
            self._loading = False
        self._sync_ai_optional_control_state()
        self._invalidate_connection_state()

    def contribute(self, config: AnkiMinerConfig) -> AnkiMinerConfig:
        """Return a new frozen config with this panel's non-secret settings applied."""
        provider = self.get_provider()
        base_urls = dict(self._provider_base_urls)
        raw_url = self.get_base_url()
        try:
            base_urls[provider] = normalize_base_url(Provider(provider), raw_url) if raw_url else ""
        except ValueError:
            base_urls[provider] = config.ai_provider_base_urls.get(
                provider, DEFAULT_AI_PROVIDER_BASE_URLS.get(provider, "")
            )

        models = dict(self._provider_models)
        default_model = self.get_default_model()
        if default_model or provider in models:
            models[provider] = default_model

        categories = tuple(category for category in AI_CATEGORIES if self.category_checkboxes[category].isChecked())
        explanation_text = self.explanation_language_combo.currentText().strip()
        explanation_idx = self.explanation_language_combo.findText(explanation_text)
        explanation_lang = (
            str(self.explanation_language_combo.itemData(explanation_idx))
            if explanation_idx >= 0
            else explanation_text or "en"
        )

        return replace(
            config,
            ai_enabled=self.ai_enabled_checkbox.isChecked(),
            ai_provider=provider,
            ai_provider_base_urls=base_urls,
            ai_provider_models=models,
            ai_default_model=default_model,
            ai_batch_model=self.get_batch_model(),
            ai_target_cefr=self.get_target_cefr(),
            ai_explanation_language=explanation_lang,
            ai_sentence_translation_enabled=self.ai_sentence_translation_checkbox.isChecked(),
            ai_reading_sentence_repair_enabled=self.ai_reading_sentence_repair_checkbox.isChecked(),
            ai_sentence_scope=str(self.sentence_scope_combo.currentData() or "all"),
            ai_categories=categories,
            ai_max_items_per_sentence=self.max_items_spinbox.value(),
            ai_concurrency=self.concurrency_spinbox.value(),
            ai_batch_size=self.batch_size_spinbox.value(),
            ai_timeout_seconds=self.timeout_spinbox.value(),
            ai_max_retries=self.max_retries_spinbox.value(),
            ai_cache_enabled=self.cache_enabled_checkbox.isChecked(),
        )

    # ------------------------------------------------------------------
    # Getters & state inspection
    # ------------------------------------------------------------------

    def get_provider(self) -> str:
        data = self.provider_combo.currentData()
        return str(data) if data in AI_PROVIDERS else "openai"

    def get_base_url(self) -> str:
        return self.base_url_edit.text().strip()

    def get_default_model(self) -> str:
        return self.default_model_combo.currentText().strip()

    def get_batch_model(self) -> str:
        return self.batch_model_combo.currentText().strip()

    def get_target_cefr_levels(self) -> tuple[str, ...]:
        """Return selected individual CEFR levels in canonical order."""
        return tuple(level for level in _INDIVIDUAL_CEFR_LEVELS if self.cefr_checkboxes[level].isChecked())

    def get_target_cefr(self) -> str:
        """Return the formatted Target CEFR string for the selected levels."""
        return _format_cefr_levels(self.get_target_cefr_levels())

    def get_effective_api_key(self) -> str:
        """Return the API key eligible for in-memory requests, or empty string."""
        if not self._credential_backend.is_secure_storage_available() and not self.session_only_checkbox.isChecked():
            return ""
        return self.api_key_edit.text().strip()

    @property
    def connection_state(self) -> ConnectionState:
        """Current truthful connection state: disabled/not_configured/untested/testing/ready/error."""
        return self._compute_connection_state()

    # ------------------------------------------------------------------
    # Provider & credential slots
    # ------------------------------------------------------------------

    def _sync_ai_optional_control_state(self) -> None:
        """Keep optional AI controls unavailable whenever AI is disabled."""
        enabled = self.ai_enabled_checkbox.isChecked()
        self.ai_sentence_translation_checkbox.setEnabled(enabled)
        self.ai_reading_sentence_repair_checkbox.setEnabled(enabled)

    def _on_enabled_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        self._sync_ai_optional_control_state()
        if not checked:
            self._invalidate_connection_state()
        else:
            self._sync_connection_status()

    def _on_provider_changed(self, _index: int) -> None:
        if self._loading:
            return
        new_provider = self.get_provider()
        old_provider = self._current_provider
        if new_provider == old_provider:
            return

        # Save outgoing provider's in-progress connection fields.
        self._provider_base_urls[old_provider] = self.get_base_url()
        self._provider_models[old_provider] = self.get_default_model()
        self._save_current_key_to_store(old_provider)

        self._current_provider = new_provider
        self._loading = True
        try:
            next_url = self._provider_base_urls.get(
                new_provider,
                DEFAULT_AI_PROVIDER_BASE_URLS.get(new_provider, ""),
            )
            self.base_url_edit.setText(next_url)
            self._sync_http_warning(next_url)

            next_model = self._provider_models.get(new_provider, "")
            self.default_model_combo.clear()
            self.batch_model_combo.clear()
            self._set_model_combo_text(self.default_model_combo, next_model)
            self._set_model_combo_text(self.batch_model_combo, "")
            self._sync_model_placeholder(new_provider)
            self._load_provider_credential(new_provider)
        finally:
            self._loading = False

        self.set_status_text(self.fetch_status_label, "", status="info")
        self._invalidate_connection_state()

    def _on_base_url_changed(self, text: str) -> None:
        self._sync_http_warning(text)
        if self._loading:
            return
        self._provider_base_urls[self._current_provider] = text.strip()
        self._invalidate_connection_state()

    def _on_model_changed(self, _text: str) -> None:
        if self._loading:
            return
        self._provider_models[self._current_provider] = self.get_default_model()
        self._invalidate_connection_state()

    def _on_api_key_text_changed(self, _text: str) -> None:
        if self._loading:
            return
        self._invalidate_connection_state()

    def _on_api_key_editing_finished(self) -> None:
        if self._loading:
            return
        self._save_current_key_to_store(self._current_provider)

    def _on_toggle_key_visibility(self, visible: bool) -> None:
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password)
        self.toggle_key_visibility_button.setText(self.tr("Hide") if visible else self.tr("Show"))

    def _on_clear_api_key(self) -> None:
        provider = self._current_provider
        self._session_keys.pop(provider, None)
        try:
            self._credential_backend.delete_api_key(provider)
        except Exception as exc:  # noqa: BLE001 - surface credential store failure without leaking secrets
            self._report_credential_error(exc)
        self._loading = True
        try:
            self.api_key_edit.clear()
        finally:
            self._loading = False
        self._sync_ai_optional_control_state()
        self._invalidate_connection_state()

    def _on_session_only_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        if not checked:
            self._session_keys.pop(self._current_provider, None)
            self._loading = True
            try:
                self.api_key_edit.clear()
            finally:
                self._loading = False
        else:
            self._save_current_key_to_store(self._current_provider)
        self._sync_storage_availability_ui()
        self._invalidate_connection_state()

    def _load_provider_credential(self, provider: str) -> None:
        secure = self._credential_backend.is_secure_storage_available()
        loaded = ""
        if secure:
            try:
                loaded = self._credential_backend.get_api_key(provider) or ""
            except Exception as exc:  # noqa: BLE001 - never crash UI or leak secrets on keyring read errors
                self._report_credential_error(exc)
                loaded = ""
        else:
            loaded = self._session_keys.get(provider, "")
        was_loading = self._loading
        self._loading = True
        try:
            self.api_key_edit.setText(loaded)
        finally:
            self._loading = was_loading

    def _save_current_key_to_store(self, provider: str) -> None:
        raw_key = self.api_key_edit.text().strip()
        if not self._credential_backend.is_secure_storage_available():
            if self.session_only_checkbox.isChecked() and raw_key:
                self._session_keys[provider] = raw_key
            else:
                self._session_keys.pop(provider, None)
            return

        try:
            if raw_key:
                persisted = self._credential_backend.set_api_key(provider, raw_key)
                if not persisted:
                    self._session_keys[provider] = raw_key
                    self._sync_storage_availability_ui(force_unavailable=True)
            else:
                self._credential_backend.delete_api_key(provider)
        except Exception as exc:  # noqa: BLE001 - never silently write plaintext or leak key
            self._report_credential_error(exc, secret=raw_key)

    def _report_credential_error(self, exc: Exception, *, secret: str = "") -> None:
        detail = redact_secret(f"{type(exc).__name__}: {exc}", secret)
        log_summary(
            logger,
            "AI credential store error",
            level=logging.WARNING,
            provider=self._current_provider,
            error=detail,
        )
        self._error_fingerprint = self._connection_fingerprint()
        self._last_error = detail
        self._sync_connection_status()

    def _sync_storage_availability_ui(self, *, force_unavailable: bool = False) -> None:
        secure = False if force_unavailable else self._credential_backend.is_secure_storage_available()
        self.storage_warning_label.setVisible(not secure)
        self.session_only_checkbox.setVisible(not secure)
        if secure:
            self.api_key_edit.setEnabled(True)
        else:
            self.api_key_edit.setEnabled(self.session_only_checkbox.isChecked())

    def _sync_http_warning(self, base_url: str) -> None:
        self.http_warning_label.setVisible(is_insecure_remote_http(base_url))

    def _sync_model_placeholder(self, provider: str) -> None:
        line_edit = self.default_model_combo.lineEdit()
        if line_edit is not None:
            line_edit.setPlaceholderText(_MODEL_PLACEHOLDERS.get(provider, "e.g. model-id"))

    @staticmethod
    def _set_model_combo_text(combo: QComboBox, text: str) -> None:
        idx = combo.findText(text) if text else -1
        if idx >= 0:
            combo.setCurrentIndex(idx)
        else:
            combo.setCurrentIndex(-1)
            combo.setEditText(text)

    # ------------------------------------------------------------------
    # Truthful status & stale-result protection
    # ------------------------------------------------------------------

    def _connection_fingerprint(self) -> tuple[str, str, str, str, str]:
        return (
            self.get_provider(),
            self.get_base_url(),
            self.get_effective_api_key(),
            self.get_default_model(),
            self.get_batch_model(),
        )

    def _has_required_config(self) -> bool:
        provider = self.get_provider()
        base_url = self.get_base_url()
        if not base_url or not self.get_default_model():
            return False
        try:
            normalize_base_url(Provider(provider), base_url)
        except ValueError:
            return False
        return not (provider != "custom" and not self.get_effective_api_key())

    def _compute_connection_state(self) -> ConnectionState:
        if self._testing_in_flight:
            return "testing"
        if not self._has_required_config():
            return "disabled" if not self.ai_enabled_checkbox.isChecked() else "not_configured"
        fp = self._connection_fingerprint()
        if self._verified_fingerprint == fp:
            return "ready"
        if self._error_fingerprint == fp and self._last_error:
            return "error"
        if not self.ai_enabled_checkbox.isChecked():
            return "disabled"
        return "untested"

    def _invalidate_connection_state(self) -> None:
        self._connection_generation += 1
        self._testing_in_flight = False
        self._fetching_models_in_flight = False
        self._verified_fingerprint = None
        self._ready_detail = ""
        self._error_fingerprint = None
        self._last_error = ""
        self._sync_connection_status()

    def _sync_connection_status(self) -> None:
        state = self._compute_connection_state()
        if state == "disabled":
            self.connection_status_badge.set_name(self.tr("Disabled"))
            if self._has_required_config():
                disabled_msg = self.tr("AI enrichment is disabled. You can still test the configured connection.")
            else:
                disabled_msg = self.tr("AI enrichment is disabled.")
            self.connection_status_badge.set_status("info", disabled_msg)
            self.set_status_text(
                self.connection_status_detail,
                disabled_msg if self._has_required_config() else "",
                status="info",
            )
        elif state == "not_configured":
            self.connection_status_badge.set_name(self.tr("Not configured"))
            if self.get_base_url() and self.get_default_model() and not self._valid_base_url():
                missing_msg = self.tr(
                    "Use a base URL without credentials, query parameters, fragments, or operation paths."
                )
            else:
                missing_msg = (
                    self.tr("Enter base URL and default model.")
                    if self.get_provider() == "custom"
                    else self.tr("Enter base URL, API key, and default model.")
                )
            self.connection_status_badge.set_status("warning", missing_msg)
            self.set_status_text(self.connection_status_detail, missing_msg, status="info")
        elif state == "testing":
            self.connection_status_badge.set_name(self.tr("Testing"))
            msg = self.tr("Testing completion request…")
            self.connection_status_badge.set_status("checking", msg)
            self.set_status_text(self.connection_status_detail, msg, status="checking")
        elif state == "ready":
            self.connection_status_badge.set_name(self.tr("Ready"))
            detail = self._ready_detail or tr_format(self.tr("Verified (%1)"), self.get_default_model())
            if not self.ai_enabled_checkbox.isChecked():
                detail = tr_format(self.tr("%1 (enrichment disabled)"), detail)
            self.connection_status_badge.set_status("success", detail)
            self.set_status_text(self.connection_status_detail, detail, status="success")
        elif state == "error":
            self.connection_status_badge.set_name(self.tr("Error"))
            self.connection_status_badge.set_status("error", self._last_error)
            self.set_status_text(self.connection_status_detail, self._last_error, status="error")
        else:
            self.connection_status_badge.set_name(self.tr("Untested"))
            msg = self.tr("Configuration changed. Run Test connection to verify.")
            self.connection_status_badge.set_status("pending", msg)
            self.set_status_text(self.connection_status_detail, msg, status="info")

        self._sync_action_buttons(state)

    def _valid_base_url(self) -> bool:
        try:
            normalize_base_url(Provider(self.get_provider()), self.get_base_url())
        except ValueError:
            return False
        return True

    def _sync_action_buttons(self, state: ConnectionState) -> None:
        provider = self.get_provider()
        can_discover = (
            not self._fetching_models_in_flight
            and bool(self.get_base_url())
            and (provider == "custom" or bool(self.get_effective_api_key()))
        )
        self.fetch_models_button.setEnabled(can_discover)
        self.test_connection_button.setEnabled(self._has_required_config() and not self._testing_in_flight)

    # ------------------------------------------------------------------
    # Off-thread actions (Fetch models / Test connection)
    # ------------------------------------------------------------------

    def fetch_models(self) -> None:
        """Fetch available models off the UI thread without marking connection ready."""
        provider = self.get_provider()
        base_url = self.get_base_url()
        api_key = self.get_effective_api_key()
        if not base_url or (provider != "custom" and not api_key):
            self.set_status_text(
                self.fetch_status_label,
                self.tr("Enter connection credentials before fetching models."),
                status="error",
            )
            return
        if self._client_backend is None:
            self.set_status_text(
                self.fetch_status_label,
                self.tr("AI client backend is not available; enter model ID manually."),
                status="error",
            )
            return

        if self._fetch_models_worker is not None and still_running(self._fetch_models_worker):
            self._fetch_models_worker.cancel()

        self._save_current_key_to_store(provider)
        request_gen = self._connection_generation
        request_fp = self._connection_fingerprint()
        backend = self._client_backend
        timeout_seconds = float(self.timeout_spinbox.value())
        max_retries = int(self.max_retries_spinbox.value())

        self._fetching_models_in_flight = True
        self.set_status_text(self.fetch_status_label, self.tr("Fetching models…"), status="checking")
        self._sync_action_buttons(self._compute_connection_state())

        def work(cancel_check: Callable[[], bool]) -> object:
            req = AIConnectionRequest(
                provider=request_fp[0],
                base_url=request_fp[1],
                api_key=request_fp[2],
                model=request_fp[3],
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                cancel_check=cancel_check,
            )
            return _run_sanitized_backend_call(lambda: list(backend.fetch_models(req)), req.api_key)

        worker: SingleCallWorker | None = None

        def on_done(result: object) -> None:
            self._on_fetch_models_done(request_gen, request_fp, result)

        def on_error(err: str) -> None:
            self._on_fetch_models_error(request_gen, request_fp, err, api_key)

        def on_finished() -> None:
            self._release_worker("_fetch_models_worker", worker)

        worker = run_off_thread(
            self,
            work,
            on_done,
            on_error,
            pass_cancel_check=True,
            on_finished=on_finished,
        )
        self._fetch_models_worker = worker
        self._active_workers.add(worker)

    def _on_fetch_models_done(
        self,
        request_gen: int,
        request_fp: tuple[str, str, str, str, str],
        result: object,
    ) -> None:
        if not widget_alive(self):
            return
        if request_gen != self._connection_generation or request_fp != self._connection_fingerprint():
            return
        self._fetching_models_in_flight = False
        models = [str(m).strip() for m in (result if isinstance(result, Sequence) else ()) if str(m).strip()]
        if not models:
            self.set_status_text(
                self.fetch_status_label,
                self.tr("No models returned; you can still enter a model ID manually."),
                status="info",
            )
            self._sync_action_buttons(self._compute_connection_state())
            return

        current_default = self.get_default_model()
        current_batch = self.get_batch_model()
        self._loading = True
        try:
            self.default_model_combo.clear()
            self.default_model_combo.addItems(models)
            self._set_model_combo_text(self.default_model_combo, current_default)

            self.batch_model_combo.clear()
            self.batch_model_combo.addItems(models)
            self._set_model_combo_text(self.batch_model_combo, current_batch)
        finally:
            self._loading = False

        self.set_status_text(
            self.fetch_status_label,
            tr_format(self.tr("Loaded %1 model(s)."), len(models)),
            status="success",
        )
        # Model discovery alone never marks the connection ready.
        self._sync_connection_status()

    def _on_fetch_models_error(
        self,
        request_gen: int,
        request_fp: tuple[str, str, str, str, str],
        error: str,
        api_key: str,
    ) -> None:
        if not widget_alive(self):
            return
        if request_gen != self._connection_generation or request_fp != self._connection_fingerprint():
            return
        self._fetching_models_in_flight = False
        redacted = redact_secret(error, api_key)
        log_summary(
            logger,
            "AI fetch models failed",
            level=logging.WARNING,
            provider=request_fp[0],
            base_url=_redact_url_for_log(request_fp[1]),
            error=redacted,
        )
        self.set_status_text(self.fetch_status_label, redacted, status="error")
        self._sync_action_buttons(self._compute_connection_state())

    def test_connection(self) -> None:
        """Run a real completion test off the UI thread and verify the active settings."""
        if not self._has_required_config():
            self._sync_connection_status()
            return
        if self._client_backend is None:
            self._error_fingerprint = self._connection_fingerprint()
            self._last_error = self.tr("AI client backend is not available.")
            self._sync_connection_status()
            return

        if self._test_worker is not None and still_running(self._test_worker):
            self._test_worker.cancel()

        provider = self.get_provider()
        self._save_current_key_to_store(provider)
        request_gen = self._connection_generation
        request_fp = self._connection_fingerprint()
        backend = self._client_backend
        timeout_seconds = float(self.timeout_spinbox.value())
        max_retries = int(self.max_retries_spinbox.value())

        self._verified_fingerprint = None
        self._error_fingerprint = None
        self._last_error = ""
        self._testing_in_flight = True
        self._sync_connection_status()

        def work(cancel_check: Callable[[], bool]) -> object:
            req = AIConnectionRequest(
                provider=request_fp[0],
                base_url=request_fp[1],
                api_key=request_fp[2],
                model=request_fp[3],
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                cancel_check=cancel_check,
            )
            return _run_sanitized_backend_call(lambda: backend.test_connection(req), req.api_key)

        worker: SingleCallWorker | None = None

        def on_done(result: object) -> None:
            self._on_test_connection_done(request_gen, request_fp, result)

        def on_error(err: str) -> None:
            self._on_test_connection_error(request_gen, request_fp, err, request_fp[2])

        def on_finished() -> None:
            self._release_worker("_test_worker", worker)

        worker = run_off_thread(
            self,
            work,
            on_done,
            on_error,
            pass_cancel_check=True,
            on_finished=on_finished,
        )
        self._test_worker = worker
        self._active_workers.add(worker)

    def _on_test_connection_done(
        self,
        request_gen: int,
        request_fp: tuple[str, str, str, str, str],
        result: object,
    ) -> None:
        if not widget_alive(self):
            return
        if request_gen != self._connection_generation or request_fp != self._connection_fingerprint():
            return
        self._testing_in_flight = False
        if result is False or getattr(result, "ok", True) is False:
            raw_err = str(
                getattr(result, "error", "") or getattr(result, "message", "") or self.tr("Connection test failed.")
            )
            self._error_fingerprint = request_fp
            self._last_error = redact_secret(raw_err, request_fp[2])
            self._sync_connection_status()
            return

        detail = ""
        if isinstance(result, str) and result.strip():
            detail = redact_secret(result.strip(), request_fp[2])
        else:
            msg = getattr(result, "message", "")
            if isinstance(msg, str) and msg.strip():
                detail = redact_secret(msg.strip(), request_fp[2])
        self._verified_fingerprint = request_fp
        self._ready_detail = detail or tr_format(self.tr("Verified (%1)"), request_fp[3])
        self._error_fingerprint = None
        self._last_error = ""
        self._sync_connection_status()

    def _on_test_connection_error(
        self,
        request_gen: int,
        request_fp: tuple[str, str, str, str, str],
        error: str,
        api_key: str,
    ) -> None:
        if not widget_alive(self):
            return
        if request_gen != self._connection_generation or request_fp != self._connection_fingerprint():
            return
        self._testing_in_flight = False
        redacted = redact_secret(error, api_key)
        log_summary(
            logger,
            "AI connection test failed",
            level=logging.WARNING,
            provider=request_fp[0],
            base_url=_redact_url_for_log(request_fp[1]),
            model=request_fp[3],
            error=redacted,
        )
        self._verified_fingerprint = None
        self._error_fingerprint = request_fp
        self._last_error = redacted
        self._sync_connection_status()

    # ------------------------------------------------------------------
    # Close / worker lifecycle
    # ------------------------------------------------------------------

    def _release_worker(self, attr: str, worker: SingleCallWorker | None) -> None:
        if worker is None:
            return
        self._active_workers.discard(worker)
        if getattr(self, attr, None) is worker:
            setattr(self, attr, None)
        if worker is not None:
            worker.deleteLater()

    def iter_close_workers(self) -> tuple[SingleCallWorker, ...]:
        """Return live worker threads for SettingsTab / MainWindow close-time join."""
        return tuple(w for w in self._active_workers if still_running(w))

    def shutdown(self) -> None:
        """Cancel active AI probe workers and clear in-memory session credentials."""
        for worker in list(self._active_workers):
            if still_running(worker):
                worker.cancel()
        self._session_keys.clear()
        self._testing_in_flight = False
        self._fetching_models_in_flight = False
