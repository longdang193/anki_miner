"""Confirmed native-curation handoff dialog for output mode and optional AI pass."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PyQt6.QtCore import QEvent, QSize, Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from anki_miner.config import AnkiMinerConfig
from anki_miner.config.config import OUTPUT_MODES, RICH_EXPORT_FORMATS
from anki_miner.gui.resources.styles import SPACING
from anki_miner.gui.utils import file_dialogs
from anki_miner.gui.utils.dialog_paths import resolve_start_dir
from anki_miner.gui.widgets.base import EnhancedDialog, configure_expanding_container
from anki_miner.gui.widgets.enhanced import ModernButton
from anki_miner.models.curation import (
    HANDOFF_AI_SENTENCE_SCOPES,
    HandoffAISentenceScope,
    NativeStudyUnit,
    PostCurationHandoffContext,
    PostCurationHandoffDecision,
)
from anki_miner.models.export import RichExportPolicy
from anki_miner.services.rich_export import DEFAULT_FIELDS, SUPPORTED_FIELDS, export_field_label
from anki_miner.utils.i18n import tr_format

_FORMAT_EXTENSIONS: dict[str, str] = {
    "markdown": ".md",
    "csv": ".csv",
    "json": ".json",
}


class _HandoffScrollContent(QWidget):
    """Scroll body whose minimum height reflects its actual laid-out width."""

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        hint = super().minimumSizeHint()
        if self.width() > hint.width() and (layout := self.layout()) is not None and layout.hasHeightForWidth():
            height = layout.minimumHeightForWidth(self.width())
            if height > 0:
                return QSize(hint.width(), height)
        return hint


class _HandoffScrollArea(QScrollArea):
    """Vertical scroller that preserves content width while allowing compact height."""

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        hint = super().minimumSizeHint()
        content = self.widget()
        if content is None:
            return hint
        bar = self.verticalScrollBar()
        bar_width = bar.sizeHint().width() if bar is not None else 0
        width = content.minimumSizeHint().width() + bar_width + 2 * self.frameWidth()
        return QSize(max(hint.width(), width), hint.height())


class PostCurationHandoffDialog(EnhancedDialog):
    """Handoff shown after native curation confirmation or after final AI review.

    In ``stage="post_native"`` when AI enrichment is ready, lets the user start
    a resumable AI sentence enrichment pass or decline AI; declining AI with
    confirmed native words transitions directly to output destination choice.
    When AI is disabled/unconfigured, or in ``stage="output"`` after AI
    enrichment and AI review, lets the user select the output destination mode
    (Anki-only default, export-only, or Anki + Export with format and path)
    before any destination side effects.
    """

    def __init__(
        self,
        context: PostCurationHandoffContext,
        config: AnkiMinerConfig,
        parent: QWidget | None = None,
        *,
        retained_ai_summary: str = "",
    ) -> None:
        super().__init__(parent, title=self.tr("Output & AI Enrichment"))
        self._context = context
        self._config = config
        self._retained_ai_summary = retained_ai_summary
        self._run_ai_enrichment = False
        self._picker_open = False
        self._seeding = True
        self._decision: PostCurationHandoffDecision | None = None
        if context.stage == "ai_interrupted":
            self._build_ai_checkpoint()
            return
        ai_ok, _ = self._is_ai_ready()
        if self._context.stage == "output":
            self._step = "output"
        elif ai_ok:
            self._step = "ai_choice"
        else:
            self._step = "no_ai"
        self._build_ui()
        self._seed_from_config()
        self._seeding = False
        self._apply_header_for_step()
        self._sync_ui()
        self._fit_dialog_to_content()

    def _build_ai_checkpoint(self) -> None:
        self._step = "ai_interrupted"
        self.setWindowTitle(self.tr("AI Enrichment Interrupted"))
        self.set_header(
            "info",
            self.tr("AI Enrichment Interrupted"),
            tr_format(
                self.tr("%1 completed enrichment unit(s) are held for this run. Resume or review what finished."),
                self._context.checkpointed_ai_units,
            ),
        )
        buttons = QHBoxLayout()
        cancel = ModernButton(self.tr("Cancel Mining"), "secondary")
        cancel.clicked.connect(self.reject)
        review = ModernButton(self.tr("Review Completed"), "secondary")
        review.clicked.connect(lambda: self._resolve_ai_checkpoint(resume=False))
        resume = ModernButton(self.tr("Resume AI"), "primary")
        resume.clicked.connect(lambda: self._resolve_ai_checkpoint(resume=True))
        for button in (cancel, review, resume):
            buttons.addWidget(button)
        self._main_layout.addLayout(buttons)

    def _resolve_ai_checkpoint(self, *, resume: bool) -> None:
        self._decision = PostCurationHandoffDecision(output_selected=False, resume_ai_enrichment=resume)
        self.accept()

    def _apply_header_for_step(self) -> None:
        path = self._context.subtitle_file
        ep_label = self._context.episode_name or (path.name if path else self.tr("Reading"))
        native_count = self._context.native_selected_count
        ai_count = self._context.ai_selected_count
        offline_count = self._context.offline_phrase_selected_count
        if offline_count:
            # The output total includes both kinds of native row; the AI
            # selected-example workflow only accepts native word examples.
            if self._step == "ai_choice":
                self.setWindowTitle(self.tr("Optional AI Enrichment"))
                title = self.tr("Optional AI Enrichment")
            else:
                self.setWindowTitle(self.tr("Output Destination"))
                title = self.tr("Choose Output Destination")
            subtitle = tr_format(
                self.tr("%1 native word(s), %2 offline phrase(s), %3 AI candidate(s) confirmed from %4."),
                self._context.native_word_selected_count,
                offline_count,
                ai_count,
                ep_label,
            )
            self.set_header("info", title, subtitle)
            return
        if self._step == "output":
            self.setWindowTitle(self.tr("Output Destination"))
            if native_count > 0 and ai_count > 0:
                subtitle = tr_format(
                    self.tr("%1 native word(s) and %2 AI candidate(s) ready from %3."),
                    native_count,
                    ai_count,
                    ep_label,
                )
            elif ai_count > 0:
                subtitle = tr_format(
                    self.tr("%1 AI candidate(s) ready from %2."),
                    ai_count,
                    ep_label,
                )
            else:
                subtitle = tr_format(
                    self.tr("%1 native word(s) confirmed from %2."),
                    native_count,
                    ep_label,
                )
            self.set_header("info", self.tr("Choose Output Destination"), subtitle)
            return

        if self._step == "output_after_decline":
            self.setWindowTitle(self.tr("Output Destination"))
            subtitle = tr_format(
                self.tr("%1 native word(s) confirmed from %2."),
                native_count,
                ep_label,
            )
            self.set_header("info", self.tr("Choose Output Destination"), subtitle)
            return

        if self._step == "ai_choice":
            self.setWindowTitle(self.tr("Optional AI Enrichment"))
            if native_count > 0:
                subtitle = tr_format(
                    self.tr(
                        "%1 native word(s) confirmed from %2. Run optional AI enrichment before "
                        "choosing output, or continue without AI."
                    ),
                    native_count,
                    ep_label,
                )
                self.set_header("info", self.tr("Optional AI Enrichment"), subtitle)
                return

        self.setWindowTitle(self.tr("Output & AI Enrichment"))
        if native_count > 0:
            subtitle = tr_format(
                self.tr("%1 native word(s) confirmed from %2."),
                native_count,
                ep_label,
            )
            self.set_header("info", self.tr("Choose Output Destination"), subtitle)
        else:
            if self._context.native_total_count > 0:
                subtitle = self.tr(
                    "All native word candidates were excluded. You can still run AI enrichment "
                    "on the source text or finish without creating cards."
                )
            else:
                subtitle = self.tr(
                    "No unknown native words were found. You can still run AI enrichment "
                    "on the source text or finish without creating cards."
                )
            self.set_header("info", self.tr("No Native Words Selected"), subtitle)

    def _build_ui(self) -> None:
        self._main_layout.addStrut(560)

        self._scroll_content = _HandoffScrollContent()
        self._scroll_content.setObjectName("handoff-scroll-content")
        self._scroll_content_layout = QVBoxLayout(self._scroll_content)
        self._scroll_content_layout.setContentsMargins(0, 0, 0, 0)
        self._scroll_content_layout.setSpacing(SPACING.md)

        # --- Output Destination card ---
        output_card = QFrame()
        self.output_card = output_card
        output_card.setObjectName("card")
        configure_expanding_container(output_card)
        output_layout = QVBoxLayout(output_card)
        output_layout.setContentsMargins(SPACING.md, SPACING.md, SPACING.md, SPACING.md)
        output_layout.setSpacing(SPACING.sm)

        output_title = QLabel(self.tr("Output Destination"))
        output_title.setObjectName("heading3")
        output_layout.addWidget(output_title)
        self._add_native_study_review(output_layout)

        radio_group_layout = QVBoxLayout()
        radio_group_layout.setContentsMargins(0, 0, 0, 0)
        radio_group_layout.setSpacing(SPACING.xs)

        self.output_mode_group = QButtonGroup(self)
        self.anki_only_radio = QRadioButton(self.tr("Anki only — create cards (default)"))
        self.export_only_radio = QRadioButton(self.tr("Export only (Markdown / CSV / JSON — no Anki changes)"))
        self.anki_and_export_radio = QRadioButton(self.tr("Anki + Export — create cards and export a file"))
        for radio, mode in (
            (self.anki_only_radio, "anki_only"),
            (self.export_only_radio, "export_only"),
            (self.anki_and_export_radio, "anki_and_export"),
        ):
            radio.setProperty("output_mode", mode)
            self.output_mode_group.addButton(radio)
            radio.toggled.connect(self._on_output_mode_changed)
            radio_group_layout.addWidget(radio)
        output_layout.addLayout(radio_group_layout)

        if self._context.anki_available is False:
            self.anki_status_note = QLabel(
                self.tr("The Anki destination could not be validated. File export is still available.")
                if self._context.export_only_required
                else self.tr("AnkiConnect is currently unreachable. Export-only works offline.")
            )
            self.anki_offline_note = self.anki_status_note
            self.anki_status_note.setObjectName("helper-text")
            self.anki_status_note.setWordWrap(True)
            output_layout.addWidget(self.anki_status_note)
        elif self._context.anki_available is None:
            self.anki_status_note = QLabel(
                self.tr(
                    "Anki is checked before starting AI or when selecting an Anki output mode. "
                    "Export-only without AI works without Anki."
                )
                if self._step == "ai_choice"
                else self.tr(
                    "Anki destination availability and note-type validation are checked only if you "
                    "select an Anki output mode. Export-only works without Anki."
                )
            )
            self.anki_status_note.setObjectName("helper-text")
            self.anki_status_note.setWordWrap(True)
            output_layout.addWidget(self.anki_status_note)

        self.export_options_widget = QWidget()
        configure_expanding_container(self.export_options_widget)
        export_section_layout = QVBoxLayout(self.export_options_widget)
        export_section_layout.setContentsMargins(0, SPACING.xxs, 0, 0)
        export_section_layout.setSpacing(SPACING.sm)

        export_divider = QFrame()
        export_divider.setObjectName("divider")
        export_divider.setFrameShape(QFrame.Shape.HLine)
        export_section_layout.addWidget(export_divider)

        export_form = QFormLayout()
        export_form.setContentsMargins(0, 0, 0, 0)
        export_form.setHorizontalSpacing(SPACING.sm)
        export_form.setVerticalSpacing(SPACING.xs)
        export_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        export_form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        export_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self.rich_export_format_combo = QComboBox()
        self.rich_export_format_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.rich_export_format_combo.addItem(self.tr("Markdown (.md)"), "markdown")
        self.rich_export_format_combo.addItem(self.tr("CSV (.csv)"), "csv")
        self.rich_export_format_combo.addItem(self.tr("JSON (.json)"), "json")
        self.rich_export_format_combo.currentIndexChanged.connect(self._on_format_changed)
        export_form.addRow(self.tr("Export Format:"), self.rich_export_format_combo)
        self.json_scope_combo = QComboBox()
        self.json_scope_combo.addItem(self.tr("Full provenance (includes alternate occurrences)"), "full_provenance")
        self.json_scope_combo.addItem(self.tr("Selected fields only"), "selected_fields")
        self.json_scope_combo.currentIndexChanged.connect(self._on_output_mode_changed)
        export_form.addRow(self.tr("JSON contents:"), self.json_scope_combo)
        self.export_field_list = QListWidget()
        self.export_field_list.setAccessibleName(self.tr("Selected JSON fields"))
        self.export_field_list.setMaximumHeight(120)
        for field in SUPPORTED_FIELDS:
            if field in {"audio", "screenshot", "audio_clip_start", "audio_clip_end"}:
                continue
            item = QListWidgetItem(self.tr(export_field_label(field)), self.export_field_list)
            item.setData(Qt.ItemDataRole.UserRole, field)
            item.setCheckState(Qt.CheckState.Checked if field in DEFAULT_FIELDS else Qt.CheckState.Unchecked)
        export_form.addRow(self.tr("Fields:"), self.export_field_list)

        self.export_media_widget = QWidget()
        media_layout = QHBoxLayout(self.export_media_widget)
        media_layout.setContentsMargins(0, 0, 0, 0)
        self.export_audio_checkbox = QCheckBox(self.tr("Audio"))
        self.export_screenshot_checkbox = QCheckBox(self.tr("Screenshot"))
        self.export_screenshot_checkbox.setVisible(not self._context.audio_only)
        for checkbox in (self.export_audio_checkbox, self.export_screenshot_checkbox):
            media_layout.addWidget(checkbox)
            checkbox.toggled.connect(self._on_output_mode_changed)
        export_form.addRow(self.tr("Source media:"), self.export_media_widget)

        self.media_policy_combo = QComboBox()
        self.media_policy_combo.addItem(self.tr("Require all requested media (default)"), "require_all")
        self.media_policy_combo.addItem(self.tr("Export available media; mark missing"), "available")
        export_form.addRow(self.tr("If media is missing:"), self.media_policy_combo)
        self._export_form = export_form

        dest_row_widget = QWidget()
        configure_expanding_container(dest_row_widget)
        dest_row = QHBoxLayout(dest_row_widget)
        dest_row.setContentsMargins(0, 0, 0, 0)
        dest_row.setSpacing(SPACING.xs)
        self.rich_export_path_edit = QLineEdit()
        self.rich_export_path_edit.setPlaceholderText(self.tr("Choose an export file path..."))
        self.rich_export_path_edit.textChanged.connect(self._sync_ui)
        self.rich_export_browse_button = ModernButton(self.tr("Browse..."), variant="secondary")
        self.rich_export_browse_button.clicked.connect(self._on_browse_clicked)
        dest_row.addWidget(self.rich_export_path_edit, 1)
        dest_row.addWidget(self.rich_export_browse_button)
        export_form.addRow(self.tr("Export Destination:"), dest_row_widget)

        self.export_validation_label = QLabel("")
        self.export_validation_label.setObjectName("validation-status")
        self.export_validation_label.setProperty("status", "error")
        self.export_validation_label.setWordWrap(True)
        self.export_validation_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.export_validation_label.hide()
        export_form.addRow("", self.export_validation_label)

        export_section_layout.addLayout(export_form)
        output_layout.addWidget(self.export_options_widget)
        self._scroll_content_layout.addWidget(output_card)

        # --- Optional AI Enrichment card ---
        ai_card = QFrame()
        self.ai_card = ai_card
        ai_card.setObjectName("card")
        configure_expanding_container(ai_card)
        ai_layout = QVBoxLayout(ai_card)
        ai_layout.setContentsMargins(SPACING.md, SPACING.md, SPACING.md, SPACING.md)
        ai_layout.setSpacing(SPACING.xs)

        ai_title = QLabel(self.tr("Optional AI Sentence Enrichment"))
        ai_title.setObjectName("heading3")
        ai_layout.addWidget(ai_title)
        if self._context.export_only_required:
            warning = QLabel(
                self.tr(
                    "The Anki destination could not be validated. No text has been sent in this attempt. "
                    "Check the deck, note type, and field mappings in Settings → Cards & Anki. "
                    "Or continue with file export only. Sending text to your AI provider may incur charges."
                )
            )
            warning.setObjectName("helper-text")
            warning.setWordWrap(True)
            ai_layout.addWidget(warning)

        self.ai_description_label = QLabel("")
        self.ai_description_label.setObjectName("helper-text")
        self.ai_description_label.setWordWrap(True)
        ai_layout.addWidget(self.ai_description_label)

        ai_scope_layout = QVBoxLayout()
        ai_scope_layout.setContentsMargins(0, SPACING.xxs, 0, SPACING.xxs)
        ai_scope_layout.setSpacing(SPACING.xs)

        self.ai_scope_group = QButtonGroup(self)
        has_native_selected = self._context.native_word_selected_count > 0
        self.selected_words_scope_radio = QRadioButton(
            self.tr("Sentences with selected native words (default)")
            if has_native_selected
            else self.tr("Sentences with selected native words (none selected)")
        )
        self.all_sentences_scope_radio = QRadioButton(self.tr("All eligible source text (broad pass)"))
        for radio, scope in (
            (self.selected_words_scope_radio, "with_unknown"),
            (self.all_sentences_scope_radio, "all"),
        ):
            radio.setProperty("ai_sentence_scope", scope)
            self.ai_scope_group.addButton(radio)
            radio.toggled.connect(self._on_ai_scope_changed)
            ai_scope_layout.addWidget(radio)
        ai_layout.addLayout(ai_scope_layout)

        self.ai_status_label = QLabel("")
        self.ai_status_label.setObjectName("validation-status")
        self.ai_status_label.setProperty("status", "info")
        self.ai_status_label.setWordWrap(True)
        ai_layout.addWidget(self.ai_status_label)

        self._scroll_content_layout.addWidget(ai_card)
        self._scroll_content_layout.addStretch(1)

        scroll_area = _HandoffScrollArea()
        scroll_area.setObjectName("handoff-scroll")
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setWidget(self._scroll_content)
        if viewport := scroll_area.viewport():
            viewport.setObjectName("handoff-scroll-viewport")
        # Override common.qss's page-background scroll-area fill so the dialog's
        # surface background shows behind the cards across all themes.
        scroll_area.setStyleSheet(
            "QScrollArea#handoff-scroll, QWidget#handoff-scroll-viewport, QWidget#handoff-scroll-content "
            "{ background-color: transparent; }"
        )
        self.add_content(scroll_area, 1)

        # --- Footer buttons ---
        self.cancel_button = self.add_button(self.tr("Cancel"), "secondary", self.reject)
        self.back_button = self.add_button(self.tr("Back"), "secondary", self._on_back_to_ai_choice)
        self.continue_without_ai_button = self.add_button(
            self.tr("Continue without AI"),
            "secondary",
            self._on_continue_without_ai,
        )
        start_label = self.tr("Resume AI Enrichment") if self._retained_ai_summary else self.tr("Start AI Enrichment")
        if self._context.export_only_required:
            start_label = self.tr("Run AI for File Export")
        self.start_ai_button = self.add_button(start_label, "primary", self._on_start_ai)
        self.confirm_output_button = self.add_button(
            self.tr("Confirm Output"),
            "primary",
            self._on_confirm_output,
        )

        self._scroll_area = scroll_area

    def _add_native_study_review(self, layout: QVBoxLayout) -> None:
        self.native_study_list: QListWidget | None = None
        unresolved = self._context.unresolved_native_study_units
        if unresolved:
            label = QLabel(
                tr_format(
                    self.tr("%1 source unit(s) may need a better example. The original was kept."),
                    unresolved,
                )
            )
            label.setObjectName("helper-text")
            label.setWordWrap(True)
            layout.addWidget(label)
        remaining = self._context.remaining_ai_units
        limit = self._context.ai_unit_limit
        if remaining and limit and self._context.stage == "output" and self._config.ai_enabled:
            status = QLabel(
                tr_format(
                    self.tr("%1 text unit(s) remain. You can finish now or send the next group to your AI provider."),
                    remaining,
                )
            )
            status.setObjectName("helper-text")
            status.setWordWrap(True)
            layout.addWidget(status)
            more = ModernButton(
                tr_format(self.tr("Enrich next %1 text unit(s)"), min(remaining, limit)),
                variant="secondary",
            )
            more.setObjectName("continue-reading-ai")
            more.setToolTip(self.tr("No cards or files are created until you confirm output."))
            more.clicked.connect(self._on_continue_reading_ai)
            layout.addWidget(more)
        retry_count = self._context.retryable_native_study_units
        if retry_count > 0 and self._context.stage == "output" and self._config.ai_enabled:
            retry = ModernButton(self.tr("Retry missing study sentences"), variant="secondary")
            retry.setObjectName("retry-native-study")
            retry.setToolTip(
                tr_format(
                    self.tr(
                        "Send up to %1 selected source unit(s) back to the AI provider once. No cards or files yet."
                    ),
                    retry_count,
                )
            )
            retry.clicked.connect(self._on_retry_native_study_sentences)
            layout.addWidget(retry)
            note = QLabel(self.tr("This runs one AI retry pass. It does not create cards or export files."))
            note.setObjectName("helper-text")
            note.setWordWrap(True)
            layout.addWidget(note)
        examples = self._context.native_study_examples
        if not examples:
            return

        toggle = QCheckBox(self.tr("Compare study and original sentences"))
        toggle.setObjectName("native-study-compare")
        toggle.setToolTip(
            self.tr(
                "Uncheck a unit to keep the original for its native words and automatic AI suggestions "
                "from that same occurrence. Manually entered study sentences stay unchanged."
            )
        )
        layout.addWidget(toggle)
        review = QListWidget()
        review.setWordWrap(True)
        review.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        review.setMaximumHeight(210)
        review.setAccessibleName(self.tr("Study sentence choices"))
        prior = self._context.prior_output_decision
        use_original = set(prior.native_use_original_units) if prior is not None else set()
        for example in examples:
            if example.source_media_available and self._context.audio_only:
                template = self.tr("Use study sentence: %1\nOriginal (source audio belongs here): %2")
            elif example.source_media_available:
                template = self.tr("Use study sentence: %1\nOriginal (source media belongs here): %2")
            else:
                template = self.tr("Use study sentence: %1\nOriginal: %2")
            item = QListWidgetItem(tr_format(template, example.study, example.original))
            item.setData(Qt.ItemDataRole.UserRole, example.unit)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked if example.unit in use_original else Qt.CheckState.Checked)
            review.addItem(item)
        self.native_study_list = review
        layout.addWidget(review)
        review.hide()
        toggle.toggled.connect(review.setVisible)
        toggle.toggled.connect(self._sync_ui)

    def _seed_from_config(self) -> None:
        prior = self._context.prior_output_decision
        configured_mode = prior.output_mode if prior is not None else self._config.output_mode
        mode = configured_mode if configured_mode in OUTPUT_MODES else "anki_only"
        if self._context.export_only_required:
            mode = "export_only"
            self.anki_only_radio.setEnabled(False)
            self.anki_and_export_radio.setEnabled(False)
        for radio in (self.anki_only_radio, self.export_only_radio, self.anki_and_export_radio):
            if radio.property("output_mode") == mode:
                radio.setChecked(True)
                break
        else:
            self.anki_only_radio.setChecked(True)

        configured_format = prior.rich_export_format if prior is not None else self._config.rich_export_format
        fmt = configured_format if configured_format in RICH_EXPORT_FORMATS else "markdown"
        idx = self.rich_export_format_combo.findData(fmt)
        self.rich_export_format_combo.setCurrentIndex(idx if idx >= 0 else 0)

        path = prior.rich_export_path if prior is not None else self._config.rich_export_path
        if path is not None:
            self.rich_export_path_edit.setText(str(path))
        if prior is not None:
            fields = set(prior.rich_export_fields or ())
            if prior.rich_export_policy.json_scope == "selected_fields":
                self.json_scope_combo.setCurrentIndex(self.json_scope_combo.findData("selected_fields"))
                for index in range(self.export_field_list.count()):
                    if (item := self.export_field_list.item(index)) is not None:
                        item.setCheckState(
                            Qt.CheckState.Checked
                            if item.data(Qt.ItemDataRole.UserRole) in fields
                            else Qt.CheckState.Unchecked
                        )
            if self._context.subtitle_file is not None:
                self.export_audio_checkbox.setChecked("audio" in fields)
                self.export_screenshot_checkbox.setChecked("screenshot" in fields and not self._context.audio_only)
                self.media_policy_combo.setCurrentIndex(
                    self.media_policy_combo.findData(prior.rich_export_policy.media_policy)
                )

        if self._context.native_word_selected_count > 0:
            self.selected_words_scope_radio.setChecked(True)
        elif not self._context.offline_phrase_selected_count:
            self.all_sentences_scope_radio.setChecked(True)
        # Phrase-only output never defaults to a whole-source AI pass.
        # Leave both scopes unselected until the user expressly chooses all.

    def selected_output_mode(self) -> str:
        if self._context.export_only_required:
            return "export_only"
        for radio in (self.anki_only_radio, self.export_only_radio, self.anki_and_export_radio):
            if radio.isChecked():
                mode = radio.property("output_mode")
                if mode in OUTPUT_MODES:
                    return str(mode)
        return "anki_only"

    def set_output_mode(self, mode: str) -> None:
        for radio in (self.anki_only_radio, self.export_only_radio, self.anki_and_export_radio):
            if radio.property("output_mode") == mode:
                radio.setChecked(True)
                return

    def selected_rich_export_format(self) -> str:
        data = self.rich_export_format_combo.currentData()
        return str(data) if data in RICH_EXPORT_FORMATS else "markdown"

    def selected_rich_export_path(self) -> Path | None:
        raw = self.rich_export_path_edit.text().strip()
        return Path(raw) if raw else None

    def selected_ai_sentence_scope(self) -> HandoffAISentenceScope:
        for radio in (self.selected_words_scope_radio, self.all_sentences_scope_radio):
            if radio.isChecked():
                scope = radio.property("ai_sentence_scope")
                if scope == "with_unknown":
                    return "with_unknown"
                if scope == "all":
                    return "all"
        return "with_unknown" if self._context.native_word_selected_count > 0 else "all"

    def set_ai_sentence_scope(self, scope: str) -> None:
        if scope not in HANDOFF_AI_SENTENCE_SCOPES:
            raise ValueError(f"Unsupported handoff AI sentence scope: {scope}")
        if scope == "with_unknown" and self._context.native_word_selected_count == 0:
            return
        for radio in (self.selected_words_scope_radio, self.all_sentences_scope_radio):
            if radio.property("ai_sentence_scope") == scope:
                radio.setChecked(True)
                return

    def _ai_description_text(self, scope: HandoffAISentenceScope) -> str:
        if self._context.offline_phrase_selected_count and self._context.native_word_selected_count == 0:
            return self.tr(
                "Offline phrases remain selected for output. No native word examples are selected for AI. "
                "Continue without AI, or explicitly select all eligible source text for a broad pass."
            )
        if scope == "with_unknown":
            description = self.tr(
                "Check selected examples locally. Send usable source examples to find linguistic patterns, "
                "and send unusable examples only for repair. Review all selected words and discoveries before "
                "choosing output."
            )
            if self._context.offline_phrase_selected_count:
                description += " " + self.tr(
                    "Offline phrase suggestions stay in the output, not the selected-word AI scope."
                )
            return description
        if self._context.ai_unit_limit is not None:
            return self.tr("Scan all eligible text units in this reading item, including unselected text.")
        if self._context.native_selected_count > 0:
            return self.tr(
                "Broad pass: analyze all eligible subtitle dialogue—including sentences without selected "
                "native words—to extract expressions and grammar. Results open for AI review before output selection."
            )
        return self.tr(
            "Broad AI-only pass: no native words are selected, so AI enrichment will analyze all eligible "
            "subtitle dialogue as full sentences to extract expressions and grammar. "
            "Results open for AI review before output selection."
        )

    def _is_ai_ready(self) -> tuple[bool, str]:
        if not self._config.ai_enabled:
            return False, self.tr("AI enrichment is disabled in Settings → AI.")
        provider = self._config.ai_provider
        model = (
            self._config.ai_batch_model
            or self._config.ai_default_model
            or self._config.ai_provider_models.get(provider, "")
        ).strip()
        base_url = self._config.ai_provider_base_urls.get(provider, "").strip()
        if not model or not base_url:
            return False, self.tr("Configure an AI model and base URL in Settings → AI to run enrichment.")
        return True, tr_format(self.tr("Provider: %1 · Model: %2"), provider, model)

    def _ai_ready_reason(self) -> tuple[bool, str]:
        ready, summary = self._is_ai_ready()
        if not ready:
            return False, summary
        if (
            self._context.offline_phrase_selected_count
            and self._context.native_word_selected_count == 0
            and not self.all_sentences_scope_radio.isChecked()
        ):
            return False, self.tr("Choose the broad source scope explicitly to run AI, or continue without AI.")
        parts = [summary]
        scope = self.selected_ai_sentence_scope()
        limit = self._context.ai_unit_limit
        if limit is not None and scope == "all":
            count = self._context.ai_eligible_sentences
            if count == 0:
                return False, self.tr("There is no eligible text in this scope.")
            if count > limit:
                parts.append(
                    tr_format(
                        self.tr("%1 total; start with %2. More text requires a separate AI action."),
                        count,
                        limit,
                    )
                )
        if scope == "with_unknown":
            selected_count = self._context.ai_selected_word_sentences
            if selected_count is not None and (selected_count > 0 or self._context.ai_eligible_sentences > 0):
                if self._context.ai_eligible_sentences > 0:
                    parts.append(
                        tr_format(
                            self.tr("%1 of %2 eligible unit(s) (selected native words)"),
                            selected_count,
                            self._context.ai_eligible_sentences,
                        )
                    )
                else:
                    parts.append(tr_format(self.tr("%1 eligible unit(s) (selected native words)"), selected_count))
        elif self._context.ai_eligible_sentences > 0:
            parts.append(
                tr_format(
                    (
                        self.tr("%1 eligible unit(s) (all source text)")
                        if limit is not None
                        else self.tr("%1 eligible unit(s) (all dialogue)")
                    ),
                    self._context.ai_eligible_sentences,
                )
            )
        if self._retained_ai_summary:
            parts.append(self._retained_ai_summary)
        return True, " · ".join(parts)

    def _validate_export_destination(self) -> str:
        mode = self.selected_output_mode()
        if mode == "anki_only":
            return ""
        raw = self.rich_export_path_edit.text().strip()
        if not raw:
            return self.tr("Choose an export destination file path.")
        if "\x00" in raw:
            return self.tr("Export destination path is invalid.")
        path = Path(raw)
        try:
            if path.is_dir():
                return self.tr("Destination is a folder; choose a file path.")
            if not path.parent.is_dir():
                return self.tr("Destination folder does not exist.")
        except OSError:
            return self.tr("Export destination path cannot be accessed.")
        return ""

    def _on_output_mode_changed(self, _checked: bool) -> None:
        if not self._seeding:
            self._sync_ui()

    def _on_ai_scope_changed(self, _checked: bool) -> None:
        if not self._seeding:
            self._sync_ui()

    def _on_format_changed(self, _index: int) -> None:
        raw = self.rich_export_path_edit.text().strip()
        if raw:
            ext = _FORMAT_EXTENSIONS.get(self.selected_rich_export_format(), ".md")
            current = Path(raw)
            if current.suffix.lower() in {".md", ".markdown", ".csv", ".json"} and current.suffix.lower() != ext:
                self.rich_export_path_edit.setText(str(current.with_suffix(ext)))
        if not self._seeding:
            self._sync_ui()

    def _sync_ui(self) -> None:
        show_output_card = self._step in ("output", "output_after_decline") or (
            self._step == "no_ai" and self._context.native_selected_count > 0
        )
        show_ai_card = self._step in ("ai_choice", "no_ai")
        self.output_card.setVisible(show_output_card)
        self.ai_card.setVisible(show_ai_card)

        mode = self.selected_output_mode()
        needs_export = show_output_card and mode in ("export_only", "anki_and_export")
        self.export_options_widget.setVisible(needs_export)
        json_selected = self.selected_rich_export_format() == "json"
        self._export_form.setRowVisible(self.json_scope_combo, json_selected)
        self._export_form.setRowVisible(
            self.export_field_list,
            json_selected and self.json_scope_combo.currentData() == "selected_fields",
        )
        has_source_media = self._context.subtitle_file is not None
        self._export_form.setRowVisible(self.export_media_widget, has_source_media)
        self._export_form.setRowVisible(
            self.media_policy_combo,
            has_source_media
            and (
                self.export_audio_checkbox.isChecked()
                or (not self._context.audio_only and self.export_screenshot_checkbox.isChecked())
            ),
        )

        export_error = self._validate_export_destination() if show_output_card else ""
        if needs_export and export_error:
            self.export_validation_label.setText(export_error)
            self.export_validation_label.show()
        else:
            self.export_validation_label.clear()
            self.export_validation_label.hide()

        destination_ok = not (needs_export and bool(export_error))
        path_text = self.rich_export_path_edit.text().strip()
        self.rich_export_path_edit.setToolTip(path_text)

        ai_ok, ai_msg = self._ai_ready_reason()
        scope = self.selected_ai_sentence_scope()
        settings_ok, _ = self._is_ai_ready()
        self.selected_words_scope_radio.setEnabled(settings_ok and self._context.native_word_selected_count > 0)
        self.all_sentences_scope_radio.setEnabled(settings_ok)
        self.ai_description_label.setText(self._ai_description_text(scope))
        self.ai_status_label.setText(ai_msg)
        ai_status = "success" if ai_ok else "info"
        if self.ai_status_label.property("status") != ai_status:
            self.ai_status_label.setProperty("status", ai_status)
            if style := self.ai_status_label.style():
                style.unpolish(self.ai_status_label)
                style.polish(self.ai_status_label)

        if self._step == "ai_choice":
            self.back_button.setVisible(False)
            self.confirm_output_button.setVisible(False)
            self.continue_without_ai_button.setVisible(True)
            if self._context.native_selected_count == 0:
                self.continue_without_ai_button.setText(self.tr("Finish (no output)"))
            else:
                self.continue_without_ai_button.setText(self.tr("Continue without AI"))
            self.continue_without_ai_button.setEnabled(True)
            self.start_ai_button.setVisible(True)
            self.start_ai_button.setEnabled(ai_ok)
        elif self._step in ("output", "output_after_decline"):
            self.back_button.setVisible(self._step == "output_after_decline")
            self.continue_without_ai_button.setVisible(False)
            self.start_ai_button.setVisible(False)
            self.confirm_output_button.setVisible(True)
            self.confirm_output_button.setEnabled(destination_ok)
        else:  # no_ai
            self.back_button.setVisible(False)
            self.confirm_output_button.setVisible(False)
            self.continue_without_ai_button.setVisible(True)
            if self._context.native_selected_count == 0:
                self.continue_without_ai_button.setText(self.tr("Finish (no output)"))
                self.continue_without_ai_button.setEnabled(True)
            else:
                self.continue_without_ai_button.setText(self.tr("Continue without AI"))
                self.continue_without_ai_button.setEnabled(destination_ok)
            self.start_ai_button.setVisible(True)
            self.start_ai_button.setEnabled(False)

        self._scroll_content.updateGeometry()
        if self.isVisible():
            self._fit_dialog_to_content(grow_only=True)

    def _fit_dialog_to_content(self, *, grow_only: bool = False) -> None:
        """Size the dialog to show its cards without clipping, clamped to screen bounds."""
        # The AI checkpoint has its own layout. Qt can also deliver FontChange
        # while the full handoff UI is still being built.
        if not hasattr(self, "_scroll_area"):
            return

        self.ensurePolished()
        self._scroll_content_layout.activate()
        self._main_layout.activate()

        screen = self.screen() or QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        max_w = int(avail.width() * 0.95) if avail is not None else 1200
        max_h = int(avail.height() * 0.9) if avail is not None else 900

        margins = self._main_layout.contentsMargins()
        min_w = max(self._main_layout.minimumSize().width(), self.minimumSizeHint().width())
        base_w = max(self.width(), min_w) if grow_only else min_w
        target_w = min(base_w, max_w)

        inner_w = max(1, target_w - margins.left() - margins.right() - 2 * self._scroll_area.frameWidth())
        content_h = (
            self._scroll_content_layout.heightForWidth(inner_w)
            if self._scroll_content_layout.hasHeightForWidth()
            else -1
        )
        if content_h < 0:
            content_h = self._scroll_content.sizeHint().height()

        main_h = self._main_layout.heightForWidth(target_w) if self._main_layout.hasHeightForWidth() else -1
        if main_h < 0:
            main_h = self._main_layout.sizeHint().height()
        chrome_h = max(0, main_h - self._scroll_area.sizeHint().height())
        wanted_h = chrome_h + content_h
        target_h = max(self.minimumSizeHint().height(), min(wanted_h, max_h))

        if grow_only:
            if target_w > self.width() or target_h > self.height():
                self.resize(max(self.width(), target_w), max(self.height(), target_h))
        else:
            self.resize(target_w, target_h)

    def changeEvent(self, event: QEvent | None) -> None:  # noqa: N802 - Qt override
        super().changeEvent(event)
        if event is not None and event.type() == QEvent.Type.FontChange and self.isVisible():
            self._fit_dialog_to_content(grow_only=True)

    def _on_browse_clicked(self) -> None:
        if self._picker_open:
            return
        fmt = self.selected_rich_export_format()
        ext = _FORMAT_EXTENSIONS.get(fmt, ".md")
        path = self._context.subtitle_file
        stem = self._context.episode_name or (path.stem if path else "") or "candidates"
        current = self.selected_rich_export_path()
        if current is not None:
            start_path = str(current)
        else:
            start_dir = resolve_start_dir(None, file_mode=True)
            start_path = str(Path(start_dir) / f"{stem}{ext}")
        file_filter = {
            "markdown": self.tr("Markdown (*.md);;All Files (*)"),
            "csv": self.tr("CSV (*.csv);;All Files (*)"),
            "json": self.tr("JSON (*.json);;All Files (*)"),
        }.get(fmt, self.tr("All Files (*)"))

        def _on_picked(chosen: str) -> None:
            self._picker_open = False
            if chosen:
                self.rich_export_path_edit.setText(chosen)

        self._picker_open = True
        try:
            file_dialogs.pick_save_file(
                self,
                self.tr("Select Export Destination"),
                start_path,
                file_filter,
                on_done=_on_picked,
            )
        except Exception:
            self._picker_open = False
            raise

    def _on_continue_without_ai(self) -> None:
        if self._step == "ai_choice":
            if self._context.native_selected_count > 0:
                self._step = "output_after_decline"
                self._apply_header_for_step()
                self._sync_ui()
                return
            self._run_ai_enrichment = False
            self._decision = PostCurationHandoffDecision(
                output_mode=self.selected_output_mode(),
                rich_export_format=self.selected_rich_export_format(),
                rich_export_path=None,
                run_ai_enrichment=False,
                ai_sentence_scope=self.selected_ai_sentence_scope(),
                output_selected=True,
            )
            self.accept()
            return
        if self._context.native_selected_count > 0 and self._validate_export_destination():
            self._sync_ui()
            return
        self._run_ai_enrichment = False
        self._decision = self._build_decision(output_selected=True)
        self.accept()

    def _on_back_to_ai_choice(self) -> None:
        if self._step != "output_after_decline":
            return
        self._step = "ai_choice"
        self._apply_header_for_step()
        self._sync_ui()

    def _on_retry_native_study_sentences(self) -> None:
        if self._step != "output" or self._context.retryable_native_study_units <= 0 or not self._config.ai_enabled:
            return
        self._decision = replace(
            self._build_decision(output_selected=False),
            run_ai_enrichment=False,
            retry_native_study_sentences=True,
        )
        self.accept()

    def _on_continue_reading_ai(self) -> None:
        if self._step != "output" or not self._context.remaining_ai_units or not self._config.ai_enabled:
            return
        self._decision = replace(
            self._build_decision(output_selected=False),
            run_ai_enrichment=False,
            continue_reading_ai=True,
        )
        self.accept()

    def _on_confirm_output(self) -> None:
        if self._validate_export_destination():
            self._sync_ui()
            return
        self._run_ai_enrichment = False
        self._decision = self._build_decision(output_selected=True)
        self.accept()

    def _on_start_ai(self) -> None:
        ai_ok, _ = self._ai_ready_reason()
        if not ai_ok:
            self._sync_ui()
            return
        self._run_ai_enrichment = True
        self._decision = PostCurationHandoffDecision(
            output_mode="export_only" if self._context.export_only_required else "anki_only",
            rich_export_format=self.selected_rich_export_format(),
            rich_export_path=None,
            run_ai_enrichment=True,
            ai_sentence_scope=self.selected_ai_sentence_scope(),
            output_selected=False,
        )
        self.accept()

    def _build_decision(self, *, output_selected: bool = True) -> PostCurationHandoffDecision:
        mode = self.selected_output_mode()
        json_selected = (
            self.selected_rich_export_format() == "json" and self.json_scope_combo.currentData() == "selected_fields"
        )
        fields = (
            [
                item.data(Qt.ItemDataRole.UserRole)
                for index in range(self.export_field_list.count())
                if (item := self.export_field_list.item(index)) is not None
                and item.checkState() == Qt.CheckState.Checked
            ]
            if json_selected
            else list(DEFAULT_FIELDS)
        )
        media_requested = False
        if self._context.subtitle_file is not None:
            if self.export_audio_checkbox.isChecked():
                fields.extend(("audio", "audio_clip_start", "audio_clip_end"))
                media_requested = True
            if not self._context.audio_only and self.export_screenshot_checkbox.isChecked():
                fields.append("screenshot")
                media_requested = True
        review = self.native_study_list
        use_original: list[NativeStudyUnit] = []
        if review is not None:
            for index in range(review.count()):
                item = review.item(index)
                if item is not None and item.checkState() == Qt.CheckState.Unchecked:
                    unit = item.data(Qt.ItemDataRole.UserRole)
                    if isinstance(unit, str) or type(unit) is int:
                        use_original.append(unit)
        return PostCurationHandoffDecision(
            output_mode=mode,
            native_use_original_units=tuple(use_original),
            rich_export_format=self.selected_rich_export_format(),
            rich_export_path=self.selected_rich_export_path() if mode != "anki_only" else None,
            run_ai_enrichment=self._run_ai_enrichment,
            ai_sentence_scope=self.selected_ai_sentence_scope(),
            output_selected=output_selected,
            rich_export_fields=tuple(fields) if mode != "anki_only" and (json_selected or media_requested) else None,
            rich_export_policy=RichExportPolicy(
                json_scope="selected_fields" if json_selected else "full_provenance",
                media_policy=(
                    "available"
                    if media_requested and self.media_policy_combo.currentData() == "available"
                    else "require_all"
                ),
            ),
        )

    @property
    def is_ai_checkpoint(self) -> bool:
        return self._context.stage == "ai_interrupted"

    def decision(self) -> PostCurationHandoffDecision | None:
        """Return the confirmed handoff decision, or None if cancelled."""
        return self._decision
