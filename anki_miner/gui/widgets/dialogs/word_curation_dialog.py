"""Dialog for curating words before card creation."""

from __future__ import annotations

import contextlib
import dataclasses
import html
import logging
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cached_property, partial
from itertools import chain
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from PyQt6.QtGui import QPainter

    from anki_miner.gui.widgets.subtitle_player_widget import SubtitlePlayerWidget
    from anki_miner.models.reading import ImageRef, ReadingUnit
    from anki_miner.services.reading.word_families import WordFamilyRow
    from anki_miner.services.reading.word_family_resource import CachedWordFamilyIndex

from PyQt6.QtCore import (
    QByteArray,
    QItemSelectionModel,
    QModelIndex,
    QPoint,
    QSignalBlocker,
    QSize,
    Qt,
    QTimer,
    QUrl,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QMouseEvent,
    QPalette,
    QPixmap,
    QShowEvent,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QBoxLayout,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPlainTextEdit,
    QSplitter,
    QStyle,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from anki_miner.gui.resources.styles import SPACING
from anki_miner.gui.utils import session_state
from anki_miner.gui.utils.content_text import (
    ContentCellDelegate,
    apply_content_direction,
    apply_content_font,
    content_cell_font,
    content_phrase_wrap,
)
from anki_miner.gui.utils.fonts import JAPANESE_BODY, make_scaled_font
from anki_miner.gui.utils.key_bindings import display_text, resolve_bindings
from anki_miner.gui.utils.keyboard_shortcuts import (
    disown_default_buttons,
    primary_action_display,
    primary_action_shortcut,
    scoped_shortcut,
)
from anki_miner.gui.utils.qt_helpers import (
    COPY_ROLE,
    SORT_ROLE,
    CellRole,
    add_min_max_buttons,
    configure_data_view,
    fit_window_minimum,
    install_copy_rows,
    make_table_item,
    update_table_item,
)
from anki_miner.gui.utils.run_off_thread import join_tracked_workers, run_off_thread
from anki_miner.gui.widgets.audio_clip_editor import MAX_CLIP_SECONDS, AudioClipEditor
from anki_miner.gui.widgets.base import ScreenIssue, ScreenIssueHost, VerticalScrollArea
from anki_miner.gui.widgets.base.sizing import metric_row_height
from anki_miner.gui.widgets.clip_audio_player import ClipAudioPlayer
from anki_miner.gui.widgets.dialogs._corpus_filters import CorpusBounds, CorpusEvidence, CorpusFilterBar
from anki_miner.gui.widgets.dialogs.sentence_edit_dialog import SentenceEditDialog
from anki_miner.gui.widgets.enhanced import ModernButton
from anki_miner.gui.widgets.page_image_view import PageImageView, load_page_qimage
from anki_miner.gui.workers.base_worker import SingleCallWorker
from anki_miner.languages.profile import ContentTextStyle, SentenceRules
from anki_miner.languages.registry import get_profile
from anki_miner.models import SentenceEdit, TokenizedWord
from anki_miner.models.curation import (
    CandidateEdit,
    CurationDecisions,
    CurationItem,
    OccurrenceChoice,
    StudySentenceChoice,
    build_curation_decisions,
    candidate_supports_known,
    format_cue_timestamp,
    resolve_candidate,
    study_suggestion,
)
from anki_miner.models.learning_candidate import (
    STUDY_INFERRED_SPELLING_FLAG,
    STUDY_NEEDS_REVIEW_FLAG,
    CandidateOccurrence,
    LearningCandidate,
)
from anki_miner.services.cue_merge import auto_line_expansion, merge_budget_seconds
from anki_miner.services.dictionary.preview_html import PREVIEW_CSS, to_preview_html
from anki_miner.services.media_extractor import resolve_screenshot_time
from anki_miner.services.mining_sessions import decode_draft_word, encode_draft_word
from anki_miner.services.offline_phrases import OFFLINE_PHRASE_FLAG
from anki_miner.services.reading.source_quality import (
    has_detached_german_complement,
    has_impossible_case_share,
    repeated_german_clause_marker,
)
from anki_miner.services.secondary_subtitles import SecondaryCues
from anki_miner.services.sentence_edit import generated_example_word
from anki_miner.services.word_filter import MergedLineWindow, find_cue_index, merge_cue_window
from anki_miner.utils.audio_track_detector import JAPANESE_LANGUAGE_CODES, TitleLanguage
from anki_miner.utils.i18n import tr_format
from anki_miner.utils.mpv_loader import mpv_available

logger = logging.getLogger(__name__)

# Decoded-page LRU cap. A full-res manga page is ~13-22 MB as RGBA, so cap 4
# bounds the cache at ~90 MB worst case — a deliberate memory/simplicity
# tradeoff (vs. downscale-on-load + box rescale); consecutive words usually
# share a page, so 4 pages of backtrack covers real navigation.
_SENTENCE_PAGE_SIZE = 50
_PAGE_CACHE_CAP = 4
_PAGE_CACHE_MAX_BYTES = 64 * 1024 * 1024

#: The secondary-language line; hidden unless the run has a second track.
TRANSLATION_COLUMN = 9

#: Whether the run's audio sources have pronunciation audio for the word;
#: hidden unless the run mines expression audio.
AUDIO_COLUMN = 10

#: Where the word sits in what is being mined: a HH:MM:SS timestamp on a video
#: run, the reading unit's own page/chapter label otherwise. Always shown — the
#: stamp covers every mining path (Issue #129).
POSITION_COLUMN = 11

#: Candidate-aware columns appended only when ``LearningCandidate`` records are
#: present, keeping legacy word-only tables at 12 columns.
KIND_COLUMN = 12
MEANING_COLUMN = 13
METHOD_COLUMN = 14
_LEGACY_COLUMN_COUNT = 12
_CANDIDATE_COLUMN_COUNT = 15

_SUBTITLE_SUFFIXES = frozenset({".srt", ".ass", ".ssa", ".vtt", ".txt", ".lrc"})

#: Data columns hidden when every row's cell is empty or "-" (A07): Reading (3),
#: Freq. Rank (5) and Unknowns in line (7). A new user with no frequency list
#: saw a whole column of "-". Gated like Audio: force-hidden, and left out of
#: the header menu, so an empty column can neither show nor be "lost".
_EMPTY_GATED_COLUMNS = (3, 5, 7)

#: The two prose columns, and the least width one gets before the table scrolls
#: sideways: a dozen characters of a Japanese line.

#: "Form in text": the raw surface as it appeared.
_FORM_COLUMN = 2

#: Columns a first-time user starts without (D5). Form in text is folded into
#: the Word column (grey, only when it differs); the two sentence signals are a
#: header-menu click away, and whatever the user chooses is saved.
_DEFAULT_HIDDEN_COLUMNS = (_FORM_COLUMN, 7, 8)

#: Item role on a Word cell holding the text form to show after the word, or ""
#: when it matches. Above SORT_ROLE/COPY_ROLE (UserRole + 1/+2).
_FORM_ROLE = Qt.ItemDataRole.UserRole + 4
# A displayed/copied excerpt and the original full cue are both searchable.
_MEDIA_CUE_ROLE = Qt.ItemDataRole.UserRole + 5

#: Table column : side column, as stretch factors. Also the ratio the split
#: opens at, so the first frame and every resize after it agree.
_MAIN_SPLIT_STRETCH = (3, 2)


class _WordFormDelegate(ContentCellDelegate):
    """Paint the text form in grey after the mined word, when they differ (D5).

    Only while the Form in text column is hidden: with it shown, the same
    words would be on screen twice. The cell's text, sort key and copy value
    stay the mined form; this is paint only.

    Lays out like every content cell (:class:`ContentCellDelegate`): in an rtl
    run the word takes the right edge and its form follows it to the left.
    """

    def __init__(self, table: QTableWidget, style: Callable[[], ContentTextStyle]) -> None:
        super().__init__(table, style)
        self._table = table

    def _form(self, index: QModelIndex) -> str:
        if not self._table.isColumnHidden(_FORM_COLUMN):
            return ""
        form = index.data(_FORM_ROLE)
        return form if isinstance(form, str) else ""

    def paint(self, painter: QPainter | None, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        form = self._form(index)
        if not form or painter is None:
            super().paint(painter, option, index)
            return
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        word = opt.text or ""
        opt.text = ""
        widget = opt.widget
        style = widget.style() if widget is not None else QApplication.style()
        if style is None:
            super().paint(painter, option, index)
            return
        # Background, selection and focus exactly as every other cell.
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget)
        # The same inset Qt gives item text, so this word lines up with the
        # plain rows above and below it.
        margin = style.pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin, None, widget) + 1
        text_rect = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, opt, widget).adjusted(
            margin, 0, -margin, 0
        )
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        metrics = QFontMetrics(opt.font)
        flags = int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        rtl = opt.direction == Qt.LayoutDirection.RightToLeft
        advance = metrics.horizontalAdvance(word + " ")
        painter.save()
        # AlignLeft is the LEADING edge: on an rtl painter Qt mirrors it and lays
        # each run out right to left, so the word sits on the right and its form
        # follows it leftwards. Pinned both ways: an ltr word in a right-to-left
        # UI would otherwise take the painter's (chrome) direction and land on
        # the right while `rest` still starts from the left.
        painter.setLayoutDirection(opt.direction)
        painter.setFont(opt.font)
        painter.setPen(opt.palette.color(QPalette.ColorRole.HighlightedText if selected else QPalette.ColorRole.Text))
        painter.drawText(text_rect, flags, word)
        rest = text_rect.adjusted(0, 0, -advance, 0) if rtl else text_rect.adjusted(advance, 0, 0, 0)
        grey = QPalette.ColorRole.HighlightedText if selected else QPalette.ColorRole.PlaceholderText
        painter.setPen(opt.palette.color(grey))
        painter.drawText(rest, flags, metrics.elidedText(form, Qt.TextElideMode.ElideRight, max(0, rest.width())))
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:  # noqa: N802 - Qt override
        hint = super().sizeHint(option, index)
        form = self._form(index)
        if form:
            opt = QStyleOptionViewItem(option)
            self.initStyleOption(opt, index)
            hint.setWidth(hint.width() + QFontMetrics(opt.font).horizontalAdvance(" " + form))
        return hint


@dataclass(frozen=True)
class CurationMediaContext:
    """Media context for the word curation dialog's preview panes.

    Video mining: carries the video source and pre-parsed subtitle entries so
    the dialog can seek to the correct frame when the user focuses a word row.

    Manga mining: carries ``page_units`` — the reading document's units keyed
    by ``unit.index`` (== ``int(word.start_time)``) — so the dialog can show
    the focused word's page image with its mokuro block highlighted.
    """

    video_file: Path | None
    subtitle_entries: list[tuple[float, float, str]]  # parsed, offset-zeroed
    offset: float = 0.0
    audio_track_override: int | None = None
    #: Mining-language audio-track codes for the player's auto-selection. A
    #: defaulted field, like ``audio_track_override``: the dialog is built
    #: without a config, so the construction sites pass the profile's value.
    audio_track_codes: frozenset[str] = JAPANESE_LANGUAGE_CODES
    #: The same language's track-title names (``registry.audio_title_language``),
    #: so the player picks the track extraction picks. None reads tags only.
    audio_track_titles: TitleLanguage | None = None
    page_units: Mapping[int, ReadingUnit] | None = None  # manga: unit.index -> ReadingUnit
    #: ``config.audio_padding`` — what the default clip window widens the
    #: subtitle line by on each side. Carried here rather than handed to the
    #: dialog separately: this is already the frozen carrier for media facts,
    #: built where the config is in scope. The audio clip strip needs it to
    #: show the user the window that would be cut without an edit.
    audio_padding: float = 0.3
    #: ``config.screenshot_animated`` — whether this run mines animated
    #: screenshots. Carried for the same reason as ``audio_padding``: the
    #: dialog is built without a config. The frame-pick buttons hide when it is
    #: True, because an animated screenshot's window comes from the audio clip
    #: (which the strip already edits), not from a single instant.
    screenshot_animated: bool = False
    #: ``config.screenshot_offset`` — how far after the line's start the static
    #: screenshot is grabbed. Carried for the same reason as ``audio_padding``:
    #: the dialog is built without a config. The preview parks on the frame this
    #: resolves to, so what the pane shows is the frame the card gets.
    screenshot_offset: float = 1.0
    #: The mining language's sentence rules when the full-sentence merge is on
    #: (``config.merge_incomplete_cues``), else None. One field carries both
    #: facts: a sentence pick re-runs ``auto_line_expansion`` for the cue it
    #: chose whenever the run's merge is on, and nothing else here needs a flag
    #: of its own. The run's i+N refusal (a merge that would take the line
    #: past N unknown words) is not repeated for a line the user picked.
    auto_merge_rules: SentenceRules | None = None
    # Secondary-language track (F7): raw cues parsed at a ZERO offset like
    # subtitle_entries, plus the offset the run was started with. Empty on
    # every path but Video -> Single with the feature on. Feeds the player's
    # second strip and the Translation column; the card text comes from the
    # processor, which runs the same SecondaryCues.match over the same cues.
    secondary_entries: list[tuple[float, float, str]] = dataclasses.field(default_factory=list)
    secondary_offset: float = 0.0
    #: Season curation (batch tab): resolves another episode's video to its own
    #: media context so the player can follow cross-episode word focus. Pure
    #: and thread-safe over a snapshot (never the live worker) — the dialog
    #: calls it off the GUI thread. ``None`` (every single-episode caller)
    #: keeps the player pinned to ``video_file``.
    context_resolver: Callable[[Path], CurationMediaContext | None] | None = None
    #: Reading → Anki Deck: ``page_units`` are the deck's cards, each with its
    #: own picture, not a volume's pages, so the picture pane's notices speak
    #: of a card. Set by the one construction site that knows the run's source.
    page_units_are_cards: bool = False
    #: ``config.crop_manga_to_text`` (F-11): the page view outlines the part of
    #: the page a manga card keeps. Carried for the same reason as
    #: ``audio_padding``: the dialog is built without a config.
    crop_manga_to_text: bool = False

    @cached_property
    def secondary_cues(self) -> SecondaryCues:
        """``secondary_entries`` sorted once for the Translation column's per-row lookups."""
        return SecondaryCues(self.secondary_entries)


def auto_translation_of(processor: object | None, video: Path | None) -> list[tuple[float, float, str]]:
    """The translation cues the run picked itself for ``video`` (F-04), or [].

    ``processor`` is a worker's ``curation_processor``. Anything that is not a
    real pick (no processor, a stand-in without the method, a mock's return
    value) reads as no pick, so a test double never paints a Translation column.
    """
    lookup = getattr(processor, "auto_translation_entries", None)
    if video is None or not callable(lookup):
        return []
    entries = lookup(video)
    return entries if isinstance(entries, list) else []


def with_auto_translation(
    context: CurationMediaContext | None,
    entries: list[tuple[float, float, str]],
    chosen: Path | None,
) -> CurationMediaContext | None:
    """``context`` carrying the run's auto-picked translation when the user chose no file (F-04).

    A chosen file (``chosen``) always wins. The picked track sits on the
    video's own timeline, so it carries offset 0.0, as the processor attaches
    it; the column and the cards then agree by construction.
    """
    if context is None or chosen is not None or not entries:
        return context
    return dataclasses.replace(context, secondary_entries=list(entries), secondary_offset=0.0)


def _format_candidate_provenance(candidate: LearningCandidate) -> str:
    """Build a compact read-only provenance summary for a candidate."""
    parts = [f"method: {candidate.extraction_method}"]
    if OFFLINE_PHRASE_FLAG in candidate.review_flags:
        parts.append("offline dictionary + dependency parse")
    if candidate.episode:
        parts.append(f"episode: {candidate.episode}")
    elif candidate.source:
        parts.append(f"source: {candidate.source}")
    if candidate.sentence_id:
        parts.append(f"sentence: {candidate.sentence_id}")
    if candidate.cue_start is not None:
        start_stamp = format_cue_timestamp(candidate.cue_start)
        if candidate.cue_end is not None:
            parts.append(f"cue: {start_stamp}–{format_cue_timestamp(candidate.cue_end)}")
        else:
            parts.append(f"cue: {start_stamp}")
    return " · ".join(parts)


class _EditableSentenceLabel(QLabel):
    edit_requested = pyqtSignal()

    def mouseDoubleClickEvent(self, event: QMouseEvent | None) -> None:
        if event is not None and event.button() == Qt.MouseButton.LeftButton:
            self.edit_requested.emit()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)


class _StudySentenceEditor(QDialog):
    """Common review editor; callers retain ownership of their draft edits."""

    def __init__(
        self,
        *,
        source: str,
        sentence: str,
        content_style: ContentTextStyle,
        offer_study_sentence: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Edit study sentence") if offer_study_sentence else self.tr("Edit learning fields"))
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.resize(600, 300)

        self._layout = QVBoxLayout(self)
        self._layout.setSpacing(SPACING.sm)
        self.study_sentence_edit = QPlainTextEdit(sentence, self)
        self.study_sentence_edit.setAccessibleName(self.tr("Study sentence"))
        self.study_sentence_edit.setTabChangesFocus(True)
        self.study_sentence_edit.setMinimumHeight(72)
        self.study_sentence_edit.setMaximumHeight(128)
        apply_content_font(self.study_sentence_edit, content_style, role=JAPANESE_BODY)
        apply_content_direction(self.study_sentence_edit, content_style)
        if offer_study_sentence:
            label = QLabel(self.tr("Study sentence"))
            label.setBuddy(self.study_sentence_edit)
            self._layout.addWidget(label)
            self._layout.addWidget(self.study_sentence_edit, 1)
        else:
            self.study_sentence_edit.hide()

        source_label = QLabel(self.tr("Original source (read-only)"))
        self.source_sentence_view = QPlainTextEdit(source, self)
        self.source_sentence_view.setReadOnly(True)
        self.source_sentence_view.setAccessibleName(self.tr("Original source"))
        self.source_sentence_view.setMaximumHeight(98)
        apply_content_font(self.source_sentence_view, content_style, role=JAPANESE_BODY)
        apply_content_direction(self.source_sentence_view, content_style)
        source_label.setBuddy(self.source_sentence_view)
        self._layout.addWidget(source_label)
        self._layout.addWidget(self.source_sentence_view, 1)

        self._actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self._actions.accepted.connect(self.accept)
        self._actions.rejected.connect(self.reject)
        self._layout.addWidget(self._actions)
        disown_default_buttons(self)
        primary_action_shortcut(self, self.accept)
        if offer_study_sentence:
            self.focus_example()

    def focus_example(self) -> None:
        self.study_sentence_edit.setFocus()
        self.study_sentence_edit.selectAll()


class _CandidateEditDialog(_StudySentenceEditor):
    """Window-modal editor for a candidate's learning fields with immutable evidence."""

    def __init__(
        self,
        base: LearningCandidate,
        effective: LearningCandidate,
        *,
        content_style: ContentTextStyle,
        prior_study_edit: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        offer_study_sentence = effective.extraction_method in ("ai", "both")
        super().__init__(
            source=effective.source_sentence or "",
            sentence=effective.study_sentence or effective.source_sentence or "",
            content_style=content_style,
            offer_study_sentence=offer_study_sentence,
            parent=parent,
        )
        self._base = base
        self._prior_study_edit = prior_study_edit
        self._initial_study_text = effective.study_sentence or ""
        self._offer_study_sentence = offer_study_sentence
        self.resize(600, 620)

        evidence_lines = [tr_format(self.tr("Surface: %1"), effective.surface or "-")]
        evidence_lines.append(_format_candidate_provenance(effective))
        if effective.source_spans:
            spans_text = ", ".join(f"[{start}:{end}]" for start, end in effective.source_spans)
            evidence_lines.append(tr_format(self.tr("Evidence spans: %1"), spans_text))
        evidence_label = QLabel("\n".join(evidence_lines), self)
        evidence_label.setObjectName("helper-text")
        evidence_label.setWordWrap(True)
        evidence_label.setTextFormat(Qt.TextFormat.PlainText)
        apply_content_font(evidence_label, content_style, role=JAPANESE_BODY)
        self._layout.insertWidget(self._layout.indexOf(self._actions), evidence_label)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(SPACING.xs)

        self.expression_edit = QLineEdit()
        self.expression_edit.setPlaceholderText(self.tr("Canonical expression"))
        form.addRow(self.tr("Expression:"), self.expression_edit)

        self.meaning_edit = QPlainTextEdit()
        self.meaning_edit.setPlaceholderText(self.tr("Meaning / definition"))
        self.meaning_edit.setTabChangesFocus(True)
        self.meaning_edit.setMaximumHeight(max(64, self.fontMetrics().lineSpacing() * 4))
        form.addRow(self.tr("Meaning:"), self.meaning_edit)

        self.pattern_edit = QLineEdit()
        self.pattern_edit.setPlaceholderText(self.tr("Grammar pattern (optional)"))
        form.addRow(self.tr("Pattern:"), self.pattern_edit)

        self.example_edit = QLineEdit()
        self.example_edit.setPlaceholderText(self.tr("Example sentence (optional)"))
        form.addRow(self.tr("Example:"), self.example_edit)
        self.use_example_checkbox = QCheckBox(self.tr("Use this study example in the card's Sentence field"), self)
        if self._offer_study_sentence:
            self.use_example_checkbox.setToolTip(
                self.tr(
                    "Keep the original sentence as evidence. Original sentence audio, image, and translation "
                    "will not be attached to a different study sentence on the card."
                )
            )
            self._layout.insertWidget(self._layout.indexOf(self.study_sentence_edit) + 1, self.use_example_checkbox)
            self.study_sentence_edit.textChanged.connect(self._use_edited_sentence)
        else:
            self.use_example_checkbox.hide()

        self.cefr_edit = QLineEdit()
        self.cefr_edit.setPlaceholderText(self.tr("CEFR (optional)"))
        form.addRow(self.tr("CEFR:"), self.cefr_edit)

        self.reason_edit = QLineEdit()
        self.reason_edit.setPlaceholderText(self.tr("Learning reason (optional)"))
        form.addRow(self.tr("Reason:"), self.reason_edit)

        self._layout.insertLayout(self._layout.indexOf(self._actions), form)
        reset_btn = self._actions.addButton(QDialogButtonBox.StandardButton.Reset)
        if reset_btn is not None:
            reset_btn.clicked.connect(self._reset_to_base)
        self._populate_from(effective)
        disown_default_buttons(self)
        if self._offer_study_sentence:
            self.focus_example()
        else:
            self.expression_edit.setFocus()
            self.expression_edit.selectAll()

    def _populate_from(self, candidate: LearningCandidate) -> None:
        self.expression_edit.setText(candidate.canonical_expression)
        self.meaning_edit.setPlainText(candidate.definition or "")
        self.pattern_edit.setText(candidate.grammar_pattern or "")
        self.example_edit.setText(candidate.example or "")
        with QSignalBlocker(self.study_sentence_edit):
            self.study_sentence_edit.setPlainText(candidate.study_sentence or candidate.source_sentence or "")
        self.use_example_checkbox.setEnabled(bool(self.study_sentence_edit.toPlainText().strip()))
        self.use_example_checkbox.setChecked(self._offer_study_sentence and bool(candidate.study_sentence))
        self.cefr_edit.setText(candidate.cefr or "")
        self.reason_edit.setText(candidate.reason or "")

    def _use_edited_sentence(self) -> None:
        has_example = bool(self.study_sentence_edit.toPlainText().strip())
        self.use_example_checkbox.setEnabled(has_example)
        self.use_example_checkbox.setChecked(has_example)

    def _reset_to_base(self) -> None:
        self._populate_from(self._base)

    def result_edit(self) -> CandidateEdit:
        """Return the staged ``CandidateEdit`` built from the editor inputs."""
        study_text = self.study_sentence_edit.toPlainText().strip() if self.use_example_checkbox.isChecked() else ""
        return CandidateEdit(
            canonical_expression=self.expression_edit.text(),
            definition=self.meaning_edit.toPlainText(),
            grammar_pattern=self.pattern_edit.text(),
            example=(self.example_edit.text() if self.example_edit.text() != (self._base.example or "") else None),
            study_sentence=(
                (study_text if study_text != self._initial_study_text else self._prior_study_edit)
                if self._offer_study_sentence
                else None
            ),
            cefr=self.cefr_edit.text(),
            reason=self.reason_edit.text(),
        )


@dataclass
class _PreparedNativeSentences:
    # Occurrence lists are assembled before opening the curator. Retain the
    # source reference, not a second snapshot of the underlying words.
    source: Sequence[TokenizedWord]
    source_count: int
    recommended: TokenizedWord | None
    generated: TokenizedWord | None
    candidates: Sequence[TokenizedWord]
    multi_episode: bool
    chosen: TokenizedWord
    selected: int


@dataclass(frozen=True)
class ExamplePickerResult:
    """Optional alternatives for the original native word, never an automatic pick."""

    recommended: TokenizedWord | None = None
    generated: TokenizedWord | None = None
    issue: str | None = None
    originals_sampled: bool = False
    generated_i_plus_one_unverified: bool = False


@dataclass(frozen=True)
class _WordFamilyLoadResult:
    snapshot: CachedWordFamilyIndex | None = None
    groups: tuple[WordFamilyRow, ...] = ()
    issue: Literal["missing", "invalid"] | None = None
    can_fallback: bool = False


@dataclass(frozen=True)
class EnrichmentReview:
    """Row annotations for the final mixed selected-word/AI review."""

    needing_example: frozenset[int]
    no_discovery: frozenset[int]
    enriched: Mapping[int, LearningCandidate]


class WordCurationDialog(ScreenIssueHost, QDialog):
    """Dialog for selecting which words to include in card creation.

    Shows a table of words with checkboxes. Users search/filter, include or
    exclude in bulk, and confirm. It is a primary interactive surface, not a
    confirmation step: the app automates the mining mechanics, and a user
    frequently picks the words by hand, so every bulk verb names and counts its
    own target and a counter states position/included/shown.

    When ``media_context`` is supplied and its video file exists, an embedded
    ``SubtitlePlayerWidget`` is shown in the right pane so the user can preview
    the scene for each word. When it carries ``page_units`` (manga mining), a
    ``PageImageView`` shows the focused word's manga page with its mokuro
    block highlighted. When ``lookup_fn`` is supplied, a ``QTextBrowser``
    below shows offline dictionary entries for the focused word.
    All panes are optional and backward-compatible; existing callers that pass
    only ``words`` receive the same pure-table behaviour as before.
    """

    def __init__(
        self,
        words: Sequence[CurationItem],
        parent=None,
        *,
        candidates: Sequence[LearningCandidate] | None = None,
        commit_known_callback: Callable[[set[str]], int] | None = None,
        media_context: CurationMediaContext | None = None,
        lookup_fn: Callable[..., list[tuple[str, str]]] | None = None,
        content_style: ContentTextStyle | None = None,
        parse_sentence_fn: Callable[[str], list[TokenizedWord]] | None = None,
        expression_audio_fetch_fn: Callable[[TokenizedWord, Callable[[], bool] | None], bool] | None = None,
        key_bindings: Mapping[str, str] | None = None,
        example_suggestion_fn: Callable[[TokenizedWord, Callable[[], bool] | None], ExamplePickerResult] | None = None,
        word_family_index_path: Callable[[], Path] | None = None,
        timed_source_language: str | None = None,
        source_language: str | None = None,
        enrichment_review: EnrichmentReview | None = None,
        study_suggestions_allowed: bool = True,
        expect_enrichment_translation: bool = False,
        defer_table_population: bool = False,
    ):
        super().__init__(parent)
        items: list[CurationItem] = list(words)
        if candidates:
            items.extend(candidates)
        self._words: list[CurationItem] = items
        self._enrichment_review = enrichment_review
        self._study_suggestions_allowed = study_suggestions_allowed
        self._expect_enrichment_translation = enrichment_review is not None and expect_enrichment_translation
        self._show_enrichment_details = False
        self._native_study_choices: dict[int, StudySentenceChoice] = {}
        self._native_study_edits: dict[int, str] = {}
        self._study_list_index: int | None = None
        self._study_options: tuple[tuple[StudySentenceChoice, str, str], ...] = ()
        self._displayed_sentence_index: int | None = None
        self._has_learning_candidates = enrichment_review is not None or any(
            isinstance(item, LearningCandidate) for item in items
        )
        self._word_family_index_path = word_family_index_path if not self._has_learning_candidates else None
        self._word_family_column: int | None = None
        self._word_family_sort: tuple[int, Qt.SortOrder] | None = None
        self._word_family_export_order: dict[int, int] = {}
        self._word_family_input_order: tuple[int, ...] = ()
        self._word_family_index: CachedWordFamilyIndex | None = None
        self._word_family_rows: tuple[WordFamilyRow, ...] | None = None
        # Expressions, readings and sentences are mined content: face and
        # soft-wrap both come from the mining language's profile. None keeps
        # today's Japanese face and BudouX phrase wrapping.
        self._content_style = content_style or get_profile("ja").content_style
        # The content style is fixed for this dialog; Qt copies the QFont value
        # into each item. Constructing it again for every cell is unnecessary.
        self._table_content_font = content_cell_font(self._content_style)
        self._corpus_evidence = {
            index: CorpusEvidence.from_word(word) for index, word in enumerate(items) if isinstance(word, TokenizedWord)
        }
        self._corpus_outside: set[int] = set()
        self._explicit_corpus_includes: set[int] = set()
        self._has_corpus_levels = any(evidence.levels for evidence in self._corpus_evidence.values())
        self._has_corpus_ranks = any(evidence.rank is not None for evidence in self._corpus_evidence.values())
        self._corpus_level_column: int | None = None
        self.corpus_filters: CorpusFilterBar | None = None
        # Keys from Settings -> Keyboard (config.key_bindings, overrides only),
        # resolved ONCE: the curator is rebuilt for every queue item, so a
        # rebinding applies from the next one and an open window keeps the keys
        # it was built with.
        self._keys = resolve_bindings(key_bindings or {})
        # Known Words are STAGED, not written (D34-B). Add to Known Words marks
        # rows "Known · pending"; only a successful Confirm calls this callback,
        # and it is called ON A WORKER THREAD. Cancel, Esc, the window X, the
        # tab's Cancel button, run teardown and app shutdown all discard the
        # stage, so no exit that abandons the review leaves a durable trace.
        # This reverses the immediate write documented against Issue #42.
        self._commit_known_callback = commit_known_callback
        self._pending_known_forms: set[str] = set()
        # Check state each row carried before it was staged known, keyed by the
        # ORIGINAL word index (col-0 UserRole) so it survives a re-sort.
        # Unstaging restores what the user had rather than assuming Checked: a
        # row they deliberately excluded and then marked known must not come
        # back included.
        self._known_prior_check: dict[int, Qt.CheckState] = {}
        # Stale-guard for the commit: cancel() silences a worker only if it wins
        # the race against an already-queued result signal, so every callback
        # also checks its generation. Bumped by force_reject and by teardown.
        self._known_commit_gen = 0
        self._known_commit_running = False
        self._known_commit_worker: SingleCallWorker | None = None
        self._media_context = media_context
        self._lookup_fn = lookup_fn
        self._timed_source_language = timed_source_language
        self._media_enrichment_view = timed_source_language is not None and enrichment_review is not None
        self._source_language = source_language or timed_source_language

        # Determine whether each optional pane should be shown.
        ctx = media_context
        self._show_player = ctx is not None and ctx.video_file is not None and ctx.video_file.exists()
        # Season curation (context_resolver set): the episode the player is
        # currently showing, a cache of resolved per-episode contexts, and a
        # generation counter guarding off-thread resolves. The cache holds
        # plain subtitle-entry tuples for at most a season's worth of episodes
        # — a few hundred KB — so unlike the page-image cache it needs no LRU.
        self._displayed_media_video: Path | None = ctx.video_file if ctx is not None else None
        self._media_ctx_cache: dict[Path, CurationMediaContext] = {}
        if ctx is not None and ctx.video_file is not None:
            self._media_ctx_cache[ctx.video_file] = ctx
        self._show_dict = lookup_fn is not None
        # Expression-audio availability (FUTURE_IDEAS item 4). The parameter is
        # the run's own chained fetcher — the tab, not the window, drives it —
        # so only its presence is kept: it is None exactly when the run maps no
        # expression-audio field, which is the Audio column's gate.
        self._has_expression_audio = expression_audio_fetch_fn is not None and any(
            isinstance(item, TokenizedWord) for item in self._words
        )
        self._empty_columns: frozenset[int] = frozenset()  # filled by _populate_table (A07)
        # The user's own hidden/shown choice for each gated column (A07, Audio), which
        # done() puts back before saving the header, so a per-run gate hide is
        # never remembered as the user's arrangement.
        self._pre_gate_hidden: dict[int, bool] = {}
        # Manga page pane: gated on page_units exactly like the player gates
        # on video_file. Cache holds converted QPixmaps (GUI-thread only);
        # _page_request_gen is the stale-guard for off-thread loads and
        # _closing blocks any dispatch once teardown has run (see _stop_player).
        self._page_units = ctx.page_units if ctx is not None else None
        self._show_image = bool(self._page_units)
        self._units_are_cards = ctx is not None and ctx.page_units_are_cards
        # Anki-deck runs: units carry their card's own clip, played from a
        # button under the picture (the player pane seeks one source by time,
        # which a clip-per-card deck does not have).
        self._clip_audio: ClipAudioPlayer | None = None
        if self._page_units and any(u.audio_ref for u in self._page_units.values()) and mpv_available():
            self._clip_audio = ClipAudioPlayer()
            # Last-resort release, the player pane's twin (_build_player_pane): a
            # window destroyed without finishing never reaches _stop_player. The
            # handler stays Qt-free (release is pure python-mpv) and holds the
            # player, never the dialog. Nothing is needed for an __init__ that
            # raises: the core is built on the first play, so it has none yet.
            clip_audio = self._clip_audio
            self.destroyed.connect(lambda *_: clip_audio.release())
        self._focused_unit_index: int | None = None
        self._page_cache: OrderedDict[ImageRef, tuple[QPixmap, int]] = OrderedDict()
        self._page_request_gen = 0
        self._closing = False
        # Sentence picker: shown when at least one word has alternative example
        # sentences (it appears on >= 2 subtitle lines). The chosen variant per
        # word index lives in self._chosen; get_selected_words falls back to the
        # original word when the user never picks an alternative.
        self._example_suggestion_fn = example_suggestion_fn
        self._example_results: dict[int, tuple[TokenizedWord, ExamplePickerResult]] = {}
        self._example_request_index: int | None = None
        self._example_worker: SingleCallWorker | None = None
        self._example_cancelling = False
        self._has_candidates = example_suggestion_fn is not None or any(
            (enrichment_review is None and isinstance(item, TokenizedWord) and len(item.sentence_candidates) > 1)
            or (
                isinstance(item, LearningCandidate)
                and (len(item.occurrences) > 1 or any(occ.learning_alternatives for occ in item.occurrences))
            )
            for item in self._words
        )
        self._chosen: dict[int, TokenizedWord] = {}
        self._complete_source_options: dict[int, TokenizedWord | None] = {}
        self._complete_cue_lookup: OrderedDict[
            tuple[int, float], tuple[list[tuple[float, float, str]], dict[tuple[float, str], int | None]]
        ] = OrderedDict()
        self._chosen_occurrences: dict[int, OccurrenceChoice] = {}
        self._candidate_occurrence_choices: list[OccurrenceChoice] | None = None
        self._candidate_edits: dict[int, CandidateEdit] = {}
        self._candidate_study_choices: dict[int, StudySentenceChoice] = {}
        self._prefer_study_examples = study_suggestions_allowed
        self._candidate_editor: _CandidateEditDialog | None = None
        self._native_study_editor: _StudySentenceEditor | None = None
        # Per-word audio clip windows the user edited, keyed by original word
        # index exactly like _chosen. Applied in get_selected_words; empty for
        # every run where nobody touched the strip, which is the common case.
        self._clip_overrides: dict[int, tuple[float, float]] = {}
        # The word the audio clip strip is currently showing, so an edit lands
        # on the right index no matter how the table has been sorted.
        self._clip_index: int | None = None
        # Per-word subtitle-line expansion (prev_count, next_count), keyed by
        # original word index exactly like _chosen/_clip_overrides (Issue
        # #120). Stamped onto the selection as TokenizedWord.line_expansion;
        # the processor materializes the merged sentence/timings.
        # Seeded from the words themselves: the automatic cue merge
        # (config.merge_incomplete_cues) arrives as exactly this intent, and
        # the row must open on it — otherwise Reset could not undo it and any
        # other per-row edit would silently wipe it in get_selected_words.
        self._line_expansions: dict[int, tuple[int, int]] = {
            index: item.line_expansion
            for index, item in enumerate(self._words)
            if isinstance(item, TokenizedWord) and item.line_expansion != (0, 0)
        }
        # Season curation: sentence picks whose automatic merge could not be
        # re-derived because their episode's cues had not loaded yet, by
        # original word index. The episode's landing restamps them (an edited
        # word waits until its edit is reset); a new pick or an explicit
        # +line/Reset drops the index.
        self._unstamped_picks: set[int] = set()
        # Per-word screenshot frames the user picked off the player, keyed by
        # original word index exactly like _clip_overrides. Stamped onto the
        # selection as TokenizedWord.screenshot_override; empty for every run
        # where nobody clicked, which is the common case.
        self._screenshot_overrides: dict[int, float] = {}
        # Per-word "edit word and sentence" results, keyed by original word
        # index exactly like the other overrides. The value is the parsed token
        # the user picked in the editor (its ``sentence`` is the normalised
        # edited text, its span the word) — the row repaints from it and
        # get_selected_words stamps its text + span as SentenceEdit intent.
        # Absent without a parser: the curator is unchanged for every run that
        # cannot offer the editor.
        self._parse_sentence_fn = parse_sentence_fn
        self._sentence_edits: dict[int, TokenizedWord] = {}
        self._sentence_editor: SentenceEditDialog | None = None
        # Context for the candidate list while a row is focused: the focused
        # word's index + its candidate variants. Guards programmatic
        # repopulation from being mistaken for a user pick.
        self._candidate_list_index: int | None = None
        self._candidate_list_words: Sequence[TokenizedWord | CandidateOccurrence] = ()
        self._prepared_native_sentences: OrderedDict[int, _PreparedNativeSentences] = OrderedDict()
        self._candidate_page_start = 0
        self._candidate_selected_index = 0
        self._candidate_multi_episode = False
        self._populating_candidates = False

        # Lookup result cache keyed by (term, scope_lemma, pos) (empty results are
        # cached too). scope_lemma (see _scope_lemma) is part of the key, not
        # just an input: two curator rows can share a mined_form but differ in
        # lemma (kana front ゆう from 言う vs from 結う — upstream dedups by
        # lemma, word_filter.py, so both survive as distinct rows), and a
        # term-only key would serve one row's lemma-scoped entry to the
        # other — the exact wrong-homograph pane bug Rule A' exists to fix.
        # The token's POS is keyed for the same reason: it ranks the rows
        # (a wty verb opens on its verb row), and a picked sentence can carry
        # another POS than the row's first one. The miss-only fallback-term
        # retry is always unscoped and unranked, so it caches under
        # (fallback_term, None, None). The fetch itself runs off the GUI
        # thread: at most one request is in flight, the newest queued request
        # replaces any older one, and every callback is checked against
        # _lookup_gen so a fast scroll can never paint an entry the user has
        # already scrolled past.
        self._lookup_cache: dict[tuple[str, str | None, str | None], list[tuple[str, str]]] = {}
        self._lookup_gen = 0
        self._lookup_inflight = False
        self._pending_lookup: tuple[str, str | None, str | None] | None = None
        # F-10: per-word "use this dictionary on the card" picks, keyed by
        # original word index like the other overrides. The value keeps the card
        # front the pick was made for: a sentence pick or edit that changes the
        # front makes it lapse in get_selected_words, so no explicit drop is
        # needed. Empty for every run where nobody clicked.
        self._dictionary_picks: dict[int, tuple[str, str]] = {}
        # The word index the dictionary pane describes, and what it last painted
        # (term, entries), so a pick link can repaint without a new lookup.
        self._definition_index: int | None = None
        self._shown_definition: tuple[str, list[tuple[str, str]]] | None = None

        # Debounce timer for row-focus changes (avoid hammering lookup on arrow-key scroll).
        self._focus_timer = QTimer(self)
        self._focus_timer.setSingleShot(True)
        self._focus_timer.setInterval(120)
        self._focus_timer.timeout.connect(self._on_focus_timer_fired)
        self._pending_word: CurationItem | None = None
        self._pending_index: int | None = None
        self._preview_request_gen = 0

        # What _refresh_summary last counted. A row move changes neither, and
        # sorting only reorders, so _on_row_focus_changed reads them as they are.
        self._visible_count = 0
        self._included_count = 0
        #: Each word's Audio cell by original index, refilled by every populate;
        #: a cell moves with its row when the table is sorted.
        self._audio_cells: dict[int, QTableWidgetItem] = {}

        # Debounce search keystrokes so a fast typist doesn't run setRowHidden
        # N times for N characters typed.  150 ms keeps typing latency invisible.
        self._search_debounce_timer = QTimer(self)
        self._search_debounce_timer.setSingleShot(True)
        self._search_debounce_timer.setInterval(150)
        self._search_debounce_timer.timeout.connect(self._apply_search)

        # Layout state (D: remembered between queue items). The side key names
        # the pane composition, so a manga curator never restores a video
        # curator's sizes; a table-only dialog composes none and saves none.
        self._split_ratios_applied = False
        self._main_split_restored = False
        self._side_split_restored = False
        self._layout_state_saved = False
        self._table_population_pending = defer_table_population
        self._table_population_cursor = 0
        self._population_ready: Callable[[], None] | None = None
        self._population_error: Callable[[Exception], None] | None = None
        self._population_timer = QTimer(self)
        self._population_timer.setSingleShot(True)
        self._population_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._population_timer.timeout.connect(self._populate_table_slice)
        self._side_key = ""
        self._side_stretch: list[int] = []
        # A raise anywhere below leaves the caller with `dialog = None` and no
        # way to release the player it already built: there is no dialog to
        # close, so `finished` never fires, and the half-built window stays
        # parented to the tab with a live mpv core decoding inside it. The
        # release is idempotent, so the normal path pays nothing.
        try:
            self._setup_ui()
            if not defer_table_population:
                self._populate_table()
                self._finish_table_controls()
            # Connected FIRST, deliberately: MiningTabBase connects its curation
            # resolver to the same signal afterwards, and Qt runs direct connections
            # in connection order, so the mpv core / page decode / dictionary workers
            # are always released before the tab reads the selection and schedules
            # this window for deletion. Do not reorder these two connections.
            self.finished.connect(self._stop_player)
            add_min_max_buttons(self)
            self._configure_as_owned_window()
            # Last, because both calls above go through setWindowFlag, which resets
            # a window's geometry on some platforms.
            if not defer_table_population:
                self._restore_ready_table_layout()
        except BaseException:
            # getattr twice: the player may not exist yet (the raise came before
            # the pane was built, or there is no player pane at all), and a test
            # stub may not carry release. Never let this cleanup replace the
            # exception the caller has to see.
            release = getattr(getattr(self, "player_widget", None), "release", None)
            if release is not None:
                try:
                    release()
                except Exception:
                    logger.warning("player_widget.release() failed during __init__ cleanup", exc_info=True)
            raise

    def _finish_table_controls(self) -> None:
        self._refresh_summary()
        # The toolbar verbs measure with their real labels.
        self._fit_toolbar_to_screen()

    def _restore_ready_table_layout(self) -> None:
        self._restore_layout_state()
        # Open on the first word after restoring the header's sort.
        self._focus_first_row()

    def prepare_table(
        self,
        ready: Callable[[], None],
        failed: Callable[[Exception], None],
    ) -> None:
        """Fill a large table on the GUI thread without monopolizing its event loop.

        The mining tab keeps the dialog hidden until ready; draft restoration,
        audio probes, and selection actions never see partially inserted rows.
        """
        self._population_ready = ready
        self._population_error = failed
        self._begin_table_population()
        self._population_timer.start(0)

    def _populate_table_slice(self) -> None:
        # Keep each slice short, with an explicit positive delay so paint,
        # timer, and cancellation events can run between slices.
        if not self._table_population_pending:
            return
        try:
            stop_at = perf_counter() + 0.008
            while self._table_population_cursor < len(self._words):
                row = self._table_population_cursor
                self._populate_table_row(row, self._words[row])
                self._table_population_cursor += 1
                if perf_counter() >= stop_at:
                    break
            if self._table_population_cursor < len(self._words):
                self._population_timer.start(0)
                return
            self._finish_table_population()
            self._finish_table_controls()
            self._restore_ready_table_layout()
            ready = self._population_ready
            self._table_population_pending = False
            if ready is not None:
                ready()
        except Exception as exc:  # noqa: BLE001 - async UI callback must release the parked mining worker.
            if self._population_error is not None:
                self._population_error(exc)
        finally:
            if not self._population_timer.isActive():
                self._population_ready = None
                self._population_error = None

    def _configure_as_owned_window(self) -> None:
        """Present the curator as a non-modal window owned by its tab (D33).

        Word curation is a primary interactive surface, not a confirmation step:
        the mining item waits for the user's decision, but the rest of Anki
        Miner must stay usable while they read, search and preview. A parented
        ``QDialog`` is already a non-modal top-level window; these two calls
        state that contract explicitly so a later ``setModal(True)`` cannot
        quietly take it away.

        The remaining half is the caller's: ``MiningTabBase`` shows this window
        with ``show()``. ``exec()`` would force application modality back on
        regardless of anything set here.
        """
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowModality(Qt.WindowModality.NonModal)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        self.setWindowTitle(
            self.tr("AI Enrichment") if self._enrichment_review is not None else self.tr("Word Curation")
        )
        # The width floor is the toolbar row's own minimum, which the layout
        # enforces on its own. The row spans the dialog: a longer locale widens
        # the window instead of starving the media column, which is what it did
        # while the row lived inside the left splitter pane. No explicit
        # minimum width: on a window it REPLACES the layout's minimum instead
        # of flooring it, so a flat 900 let the window shrink below the row and
        # cut "Add to Known Words" off at the right edge (Z.5).
        # Capped at the work area: a floor taller than the screen is a trap
        # (Zoom 125% on a 768px screen leaves about 580px).
        screen = self.screen() or QApplication.primaryScreen()
        available = screen.availableGeometry().size() if screen is not None else QSize(0, 600)
        self.setMinimumHeight(fit_window_minimum(QSize(0, 600), available).height())
        has_right_pane = (
            self._show_player
            or self._show_image
            or self._show_dict
            or self._has_candidates
            or self._timed_source_language is not None
            or self._has_learning_candidates
        )
        if has_right_pane:
            # Taller than it used to be, and for a stated reason: a side column
            # holding a 16:9 frame, a picker and a dictionary entry wants about
            # 720px before anything has to scroll. Clamped, so the gain is only
            # taken where the screen has it.
            self._resize_within_screen(1500, 860)
        else:
            self._resize_within_screen(1100, 700)

        # Vertical room is what a short screen runs out of first: at 1366x768
        # every side pane sat at its floor, so the margins are md, not lg, and
        # there is no title row (the window title already names the screen).
        layout = QVBoxLayout()
        layout.setSpacing(SPACING.sm)
        layout.setContentsMargins(SPACING.md, SPACING.md, SPACING.md, SPACING.md)

        # The filter/bulk toolbar spans the whole dialog rather than living in
        # the left splitter pane. Its row cannot shrink -- a 200px search field,
        # four full-text verbs and the counter measured a 1254px floor -- and a
        # QSplitter honours a child's minimumSizeHint absolutely, so inside the
        # pane it pinned the media column at its own ~200px minimum at every
        # window size. The floor is font-sized, not screen-sized, which is why
        # maximising never widened the media column. Keep this row out here.
        layout.addLayout(self._build_toolbar_row())
        if self._corpus_evidence and getattr(self, "_enrichment_review", None) is None:
            self.corpus_filters = CorpusFilterBar(
                has_levels=self._has_corpus_levels,
                has_ranks=self._has_corpus_ranks,
                parent=self,
            )
            self.corpus_filters.changed.connect(self._apply_search)
            layout.addWidget(self.corpus_filters)

        # Build the left pane (table + key hints)
        left_pane = self._build_left_pane()

        if has_right_pane:
            # Horizontal splitter: left = word table, right = player/page + sentences + dict
            self._main_splitter = QSplitter(Qt.Orientation.Horizontal)
            self._main_splitter.addWidget(left_pane)
            self._main_splitter.addWidget(self._build_right_pane())
            # The ratio is a decision, not a leftover: the table reads wide and
            # the side column has to hold a legible video frame and a
            # dictionary entry. Stretch factors are what survive a resize --
            # the previous setSizes([700, 800]) said nothing about growth, and
            # said it about a 1500px window the dialog no longer opens at.
            self._main_splitter.setStretchFactor(0, _MAIN_SPLIT_STRETCH[0])
            self._main_splitter.setStretchFactor(1, _MAIN_SPLIT_STRETCH[1])
            self._main_splitter.setChildrenCollapsible(False)
            self._main_splitter.setHandleWidth(SPACING.md)
            layout.addWidget(self._main_splitter, 1)
        else:
            layout.addWidget(left_pane, 1)
            layout.addWidget(self._build_source_quality_label())

        # Footer (outside the splitter — always visible): the counter beside the
        # verb it counts for. It never elides: it is the only statement of
        # position/included/shown on the screen (D32).
        self.word_count_label = QLabel()
        self.word_count_label.setFont(self._make_font(12, QFont.Weight.Medium))
        footer_layout = QHBoxLayout()
        footer_layout.addWidget(self.word_count_label)
        footer_layout.addStretch()

        self.cancel_button = ModernButton(self.tr("Cancel"), variant="secondary")
        # Reject cancels the worker and breaks the queue, while Confirm with
        # nothing ticked skips only this item (_mining_tab_base._resolve_curation).
        # The two verbs are indistinguishable from the outside without this (A8-22).
        self.cancel_button.setToolTip(self.tr("Cancels the whole run, not just this item."))
        self.cancel_button.clicked.connect(self.reject)
        self.cancel_button.setMinimumWidth(100)
        footer_layout.addWidget(self.cancel_button)

        self.confirm_button = ModernButton(self.tr("Confirm Selection"), variant="primary")
        self.confirm_button.clicked.connect(self.accept)
        self.confirm_button.setMinimumWidth(140)
        footer_layout.addWidget(self.confirm_button)

        layout.addLayout(footer_layout)
        self.setLayout(layout)
        # A failed Known Words write is recoverable — the user retries Confirm or
        # cancels — so it belongs in a banner, never a modal.
        self.install_issue_banner(layout)
        self._disown_default_button()
        self._setup_shortcuts()

    def _disown_default_button(self) -> None:
        """Leave this dialog with no default button at all.

        Delegates to the shared D49 primitive, which also re-strips the flags on
        every show — Qt re-promotes a default button from its own show handlers.
        Confirmation is Ctrl+Return instead (see :meth:`_setup_shortcuts`); every
        button here stays reachable by mouse and by Space.
        """
        disown_default_buttons(self)

    def _build_toolbar_row(self) -> QHBoxLayout:
        """Build the search field and the bulk verbs, full dialog width.

        One row wherever it fits; on a narrower screen
        :meth:`_fit_toolbar_to_screen` moves the verbs onto a row of their own.
        """
        controls_layout = QHBoxLayout()
        self._toolbar_row = controls_layout
        controls_layout.setSpacing(SPACING.sm)

        search_label = QLabel(self.tr("Search:"))
        controls_layout.addWidget(search_label)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText(self.tr("Filter by any field..."))
        self.search_input.textChanged.connect(self._on_search_changed)
        # The field takes a share of the row's surplus instead of demanding a
        # flat 200px. This row IS the dialog's width floor, and everything else
        # in it -- the label, the four verbs -- is text, so the floor tracks the
        # rendered face: 815px here, 991px on a CI runner whose 'Sans Serif'
        # resolves ~20% wider, which put the whole curator past a 1024px screen
        # without a line of layout changing. A flat 200 was the one part of that
        # floor answering to nothing, so it is measured through the font too and
        # the field grows with the window instead.
        # The cap keeps a filter box from spanning half a maximised window once
        # it is allowed to grow at all.
        self.search_input.setMinimumWidth(self.fontMetrics().height() * 5)
        self.search_input.setMaximumWidth(self.fontMetrics().height() * 16)
        controls_layout.addWidget(self.search_input, 1)

        controls_layout.addSpacing(16)

        # Three bulk verbs, each with ONE fixed target named in its own label and
        # counted live by _refresh_bulk_labels. Nothing here changes meaning with
        # the selection, so no tooltip is needed to disambiguate — and the
        # "Exclude highlighted" verb is the include/exclude key (S by default),
        # which is on the hint line.
        self.select_all_button = ModernButton(variant="secondary")
        self.select_all_button.clicked.connect(self._select_all)
        controls_layout.addWidget(self.select_all_button)

        self.deselect_all_button = ModernButton(variant="secondary")
        self.deselect_all_button.clicked.connect(self._deselect_all)
        controls_layout.addWidget(self.deselect_all_button)

        self.include_highlighted_button = ModernButton(variant="secondary")
        self.include_highlighted_button.clicked.connect(self._include_highlighted)
        controls_layout.addWidget(self.include_highlighted_button)

        # Stage rows for the local known/ignore list, or take the mark back off
        # them. Acts on the highlighted rows, or the current row when nothing is
        # highlighted — deliberately NOT all visible rows, to avoid ignoring the
        # whole list by accident.
        #
        # This is the one verb in the row that changes meaning with the
        # selection, and it has to: an undo the user cannot see is not an undo.
        # _refresh_known_button re-derives the label and tooltip on every
        # selection change, so the button always names the click it is about to
        # perform instead of leaving the user to infer it.
        self.add_known_button = ModernButton(variant="secondary")
        self.add_known_button.clicked.connect(self._on_add_to_known)
        # The width is pinned to the wider of the two faces, measured through the
        # rendered button. This row IS the dialog's width floor (see the search
        # field above), so a label that flips must not reflow the toolbar under
        # the user's cursor halfway through a review.
        widest = 0
        for label in self._known_button_labels():
            self.add_known_button.setText(label)
            widest = max(widest, self.add_known_button.sizeHint().width())
        self.add_known_button.setMinimumWidth(widest)
        # The table does not exist yet — this row is built before
        # _build_left_pane — so the real label comes from the _refresh_summary in
        # the constructor tail. Seed the add face rather than leaving whichever
        # one the measuring loop set last.
        self.add_known_button.setText(self._known_button_labels()[0])
        # Nowhere to commit means the verb would silently stage marks that can
        # never be written, so it is a dead control rather than a lie.
        self.add_known_button.setEnabled(
            self._commit_known_callback is not None and any(candidate_supports_known(item) for item in self._words)
        )
        controls_layout.addWidget(self.add_known_button)

        controls_layout.addStretch()
        return controls_layout

    def _build_left_pane(self) -> QWidget:
        """Build the left pane: the word table and the key hints beneath it."""
        container = QWidget()
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(SPACING.sm)

        # Table
        self.table = QTableWidget()
        if self._has_learning_candidates:
            self.table.setColumnCount(_CANDIDATE_COLUMN_COUNT)
            self.table.setHorizontalHeaderLabels(
                [
                    "",
                    self.tr("Word / Expression"),
                    self.tr("Form in text"),
                    self.tr("Reading"),
                    self.tr("Sentence / cue") if self._media_enrichment_view else self.tr("Sentence"),
                    self.tr("Freq. Rank"),
                    self.tr("Occurrences"),
                    self.tr("Unknowns in line"),
                    self.tr("Source length") if self._media_enrichment_view else self.tr("Sentence length"),
                    self.tr("Cue translation") if self._media_enrichment_view else self.tr("Translation"),
                    self.tr("Audio"),
                    self.tr("Cue start") if self._media_enrichment_view else self.tr("Position"),
                    self.tr("Kind"),
                    self.tr("Meaning"),
                    self.tr("Source / Status") if self._enrichment_review is not None else self.tr("Source / Flags"),
                ]
            )
            kind_header = self.table.horizontalHeaderItem(KIND_COLUMN)
            if kind_header is not None:
                kind_header.setToolTip(self.tr("Candidate kind (word, phrase, or grammar)."))
            meaning_header = self.table.horizontalHeaderItem(MEANING_COLUMN)
            if meaning_header is not None:
                meaning_header.setToolTip(self.tr("Candidate meaning or grammar pattern."))
            method_header = self.table.horizontalHeaderItem(METHOD_COLUMN)
            if method_header is not None:
                method_header.setToolTip(
                    self.tr("Selected word or AI discovery, with example and discovery status.")
                    if self._enrichment_review is not None
                    else self.tr("Extraction method (native, ai, both) and any review flags.")
                )
        else:
            self.table.setColumnCount(_LEGACY_COLUMN_COUNT)
            self.table.setHorizontalHeaderLabels(
                [
                    "",
                    self.tr("Word (mined)"),
                    self.tr("Form in text"),
                    self.tr("Reading"),
                    self.tr("Sentence"),
                    self.tr("Freq. Rank"),
                    self.tr("Occurrences"),
                    self.tr("Unknowns in line"),
                    self.tr("Sentence length"),
                    self.tr("Translation"),
                    self.tr("Audio"),
                    self.tr("Position"),
                ]
            )
        if self._has_corpus_levels:
            self._corpus_level_column = self.table.columnCount()
            self.table.insertColumn(self._corpus_level_column)
            label = QTableWidgetItem(self.tr("CEFR"))
            label.setToolTip(self.tr("Explicit levels from the loaded corpus; hover a value for its source."))
            self.table.setHorizontalHeaderItem(self._corpus_level_column, label)
        # Occurrences and the Sentences picker count different things, and a user
        # who reads the first as "example sentences I can pick" reports the gap as
        # a bug. Occurrences counts every appearance, including several on one
        # line; the picker offers one option per line, minus the lines whose
        # inflection would change the card's Word.
        occurrences_header = self.table.horizontalHeaderItem(6)
        if occurrences_header is not None:
            occurrences_header.setToolTip(
                self.tr(
                    "How many times this word appears in the text being mined.\n\n"
                    "The “Sentences” picker usually lists fewer: one option per line, "
                    "and only lines whose form matches the card’s Word."
                )
            )
        # The two sentence signals. They are columns rather than filters
        # deliberately: the i+1 and sentence-length filters answer the same
        # questions by DROPPING words, and sorting keeps every word minable.
        unknowns_header = self.table.horizontalHeaderItem(7)
        if unknowns_header is not None:
            unknowns_header.setToolTip(
                self.tr(
                    "How many words you do not know yet appear on this word’s own "
                    "line.\n\n"
                    "Sort ascending to put i+1 lines first — the ones whose only "
                    "unknown word is this one. “-” means the line could not be counted."
                )
            )
        length_header = self.table.horizontalHeaderItem(8)
        if length_header is not None:
            length_header.setToolTip(
                self.tr("Characters in the original text, not just the preview excerpt.")
                if self._media_enrichment_view
                else self.tr("Characters in the example sentence. Sort ascending for the shortest.")
            )
        translation_header = self.table.horizontalHeaderItem(TRANSLATION_COLUMN)
        if translation_header is not None:
            translation_header.setToolTip(
                self.tr(
                    "Translation of the full source cue, not the excerpt. A translation of a study edit is labeled separately."
                )
                if self._media_enrichment_view
                else self.tr(
                    "The secondary-language subtitle line for this sentence. It follows a sentence pick or a +line."
                )
            )
        audio_header = self.table.horizontalHeaderItem(AUDIO_COLUMN)
        if audio_header is not None:
            audio_header.setToolTip(
                self.tr(
                    "Whether your audio sources have pronunciation audio for this word.\n\n"
                    "✓ found, ✗ not found, - not checked yet. Words are checked while this "
                    "window is open, so a word you keep already has its audio ready. The "
                    "check never changes which words you can mine."
                )
            )
        position_header = self.table.horizontalHeaderItem(POSITION_COLUMN)
        if position_header is not None:
            position_header.setToolTip(
                self.tr("Start of the original subtitle cue, not the exact excerpt or a padded audio clip.")
                if self._media_enrichment_view
                else self.tr(
                    "Where this word appears in what you are mining: a timestamp for "
                    "video, a page or chapter for reading.\n\n"
                    "Sort by it to work through a long recording in order — then "
                    "highlight the rows up to where you stopped and include those."
                )
            )

        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.table.setSortingEnabled(True)

        self._apply_header_resize_modes()
        # Mined content lays out in the mining language's direction (an Arabic
        # sentence is a right-to-left paragraph): the columns that carry
        # content_cell_font. Translation is the second track's language and
        # stays as it is. The style is fixed for this window's life.
        style = self._content_style
        content_cells = ContentCellDelegate(self.table, lambda: style)
        for column in (_FORM_COLUMN, 3, 4):
            self.table.setItemDelegateForColumn(column, content_cells)
        # D5: the Word column shows the text form in grey when it differs.
        self.table.setItemDelegateForColumn(1, _WordFormDelegate(self.table, lambda: style))
        # The Translation column is meaningful only for a run with a second
        # track: forced hidden otherwise, and kept out of the header menu, so
        # an empty column never shows and cannot be "lost" by hiding it. Its
        # visibility is never taken from the saved header state (see
        # _restore_layout_state) -- a run with a track always shows it.
        self._has_translations = bool(
            self._expect_enrichment_translation
            or (self._media_context is not None and self._media_context.secondary_entries)
            or any(
                isinstance(item, LearningCandidate)
                and (
                    item.study_translations
                    or item.sentence_translation
                    or any(occ.sentence_translation for occ in item.occurrences)
                )
                or (
                    self._enrichment_review is not None
                    and isinstance(item, TokenizedWord)
                    and (item.sentence_translation or item.study_translation_for(item.study_sentence))
                )
                for item in self._words
            )
        )
        self._apply_translation_column_gate()
        self._apply_audio_column_gate()
        header_view = self.table.horizontalHeader()
        if header_view:
            # Columns are the user's to arrange: drag to reorder, right-click to
            # hide the ones this learner never reads. Indices stay LOGICAL, so
            # every item(row, N) below is untouched by either.
            header_view.setSectionsMovable(True)
            header_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            header_view.customContextMenuRequested.connect(self._on_header_context_menu)

        self._apply_data_surface()
        install_copy_rows(self.table)

        self.table.itemChanged.connect(self._on_item_changed)

        # Row-focus wiring — independent of checkbox state. Always connected: the
        # target/position summary exists even on a plain table-only dialog, and
        # _on_row_focus_changed is what keeps it truthful.
        #
        # BOTH signals are needed, and neither implies the other:
        #   * currentCellChanged is the cursor. It fires even when the selection
        #     does not change — including when the cursor is cleared while a
        #     modifier is held, because Qt derives the selection command from
        #     QGuiApplication::keyboardModifiers().
        #   * itemSelectionChanged is the highlight, which the "Include
        #     highlighted (N)" count reads and which can change without the
        #     cursor moving (Ctrl+Click).
        self.table.currentCellChanged.connect(lambda *_: self._on_row_focus_changed())
        self.table.itemSelectionChanged.connect(self._on_row_focus_changed)
        if header_view:
            # Sorting relocates the focused word without changing the selection,
            # so itemSelectionChanged alone would leave a stale "Word N of M".
            header_view.sortIndicatorChanged.connect(lambda *_: self._refresh_summary())

        # Right-click context menu (always present; useful for #43)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_table_context_menu)
        # Double-click opens the sentence editor for that row (no-op without a
        # parser); the checkbox column is excluded, see _on_cell_double_clicked.
        self.table.cellDoubleClicked.connect(self._on_cell_double_clicked)

        # Nothing between the table and the hint line. A detail strip used to sit
        # here restating the focused row's mined form, reading and sentence
        # (decision D45-B); all three are already columns 1, 3 and 4, so it cost
        # ~90px of the one pane the screen is actually for. The untruncated
        # sentence it alone showed stays reachable on the cell's own tooltip,
        # right-click → Copy sentence, and the Sentences pane.
        vbox.addWidget(self.table, 1)
        vbox.addWidget(self._build_key_hints())
        if self._word_family_index_path is not None:
            self.word_family_toggle = QCheckBox(self.tr("Group by word family"))
            self.word_family_toggle.setAccessibleDescription(
                self.tr("Group the review using a local German lexicon. Card order and selection stay unchanged.")
            )
            self.word_family_toggle.toggled.connect(self._toggle_word_families)
            self.word_family_status = QLabel()
            self.word_family_status.setTextFormat(Qt.TextFormat.PlainText)
            self.word_family_status.setWordWrap(True)
            self.word_family_status.hide()
            self.word_family_bundled_button = ModernButton(self.tr("Use bundled index"), variant="secondary")
            self.word_family_bundled_button.clicked.connect(lambda: self._load_word_families(bundled=True))
            self.word_family_bundled_button.hide()
            controls = QHBoxLayout()
            controls.addWidget(self.word_family_toggle)
            controls.addWidget(self.word_family_status, 1)
            controls.addWidget(self.word_family_bundled_button)
            vbox.insertLayout(0, controls)
        return container

    def _build_key_hints(self) -> QLabel:
        """One quiet line naming the keys this screen answers to."""
        # "visible" is the word the bulk buttons use, because Ctrl+A/Ctrl+D ARE
        # those buttons: _select_all/_deselect_all act on every visible row, not
        # on the focused one. A bare "include/exclude" read as a per-row verb and
        # went outright false once Search narrowed the list. Keep the two in step.
        #
        # One literal tr() per action: pylupdate6 extracts only a literal
        # argument, so the template can never be built or passed through a
        # helper. An unbound action is left out rather than printed keyless.
        pieces: list[str] = []
        if key := self._key_text("curator.toggle_include"):
            pieces.append(tr_format(self.tr("%1 include/exclude"), key))
        # An Anki-deck run's key plays the focused card's own clip.
        if (self._playback_available() or self._clip_audio is not None) and (
            key := self._key_text("curator.play_pause")
        ):
            pieces.append(tr_format(self.tr("%1 play/pause"), key))
        if key := self._key_text("curator.mark_known"):
            pieces.append(tr_format(self.tr("%1 mark known"), key))
        if key := self._key_text("curator.include_visible"):
            pieces.append(tr_format(self.tr("%1 include visible"), key))
        if key := self._key_text("curator.exclude_visible"):
            pieces.append(tr_format(self.tr("%1 exclude visible"), key))
        if key := self._key_text("curator.next_word"):
            pieces.append(tr_format(self.tr("%1 next word"), key))
        if key := self._key_text("curator.previous_word"):
            pieces.append(tr_format(self.tr("%1 previous word"), key))
        pieces.append(tr_format(self.tr("%1 confirm"), primary_action_display()))
        self.key_hint_label = QLabel(" · ".join(pieces))
        self.key_hint_label.setObjectName("curator-key-hints")
        self.key_hint_label.setFont(self._make_font(11))
        # Wraps because an unwrapped QLabel demands its full text width as a
        # MINIMUM -- 581px measured for the player variant, and more in a longer
        # locale. Inside a splitter pane that is a hard floor on the pane, which
        # is the same defect that kept the media column at 200px.
        self.key_hint_label.setWordWrap(True)
        return self.key_hint_label

    def _key_text(self, action_id: str) -> str:
        """The key bound to ``action_id`` as the user reads it; "" when unbound."""
        return display_text(self._keys[action_id])

    def showEvent(self, a0: QShowEvent | None) -> None:  # noqa: N802 - Qt override
        """Set the opening split ratios once, against real geometry.

        Not from ``_setup_ui``: a splitter that has never been laid out reports
        zero width, so a ratio computed there divides nothing. First show is
        the earliest moment the numbers mean anything, and doing it once leaves
        every later drag alone.
        """
        super().showEvent(a0)
        if self._split_ratios_applied:
            return
        self._split_ratios_applied = True
        if not self._main_split_restored:
            self._apply_main_split_ratio()
        if not self._side_split_restored:
            self._apply_side_split_ratio()

    def _apply_main_split_ratio(self) -> None:
        """Open the split at the same ratio the stretch factors defend.

        Sized from the splitter's own width rather than from a pair of
        constants: ``setSizes([700, 800])`` described a window this dialog does
        not open at, and its numbers survived nothing. Anything the layout
        cannot honour (a pane's minimum) is clamped by Qt, which is intended.
        """
        if not hasattr(self, "_main_splitter"):
            return
        left, right = _MAIN_SPLIT_STRETCH
        usable = self._main_splitter.width()
        self._main_splitter.setSizes([usable * left // (left + right), usable * right // (left + right)])

    # ------------------------------------------------------------------
    # Remembered window and split positions
    # ------------------------------------------------------------------

    def _restore_layout_state(self) -> None:
        """Re-apply the window size and split positions from the last review.

        The curator is rebuilt for every item in a mining queue, so without
        this a user who widens the video column widens it again per word.

        Order matters: geometry first, because the split blobs are pixel sizes
        and Qt clamps them to the window they land in.
        """
        geometry, main_split, side_split = session_state.load_curator_layout(self._side_key)
        if geometry is not None and self.restoreGeometry(geometry) and not self._is_on_a_live_screen():
            # restoreGeometry relocates a window whose screen is GONE, but not
            # one whose screen merely shrank, so a rect saved on a larger
            # monitor can land entirely off the current one.
            self._apply_default_geometry()
        self._main_split_restored = self._restore_split(getattr(self, "_main_splitter", None), main_split)
        self._side_split_restored = self._restore_split(getattr(self, "_side_splitter", None), side_split)
        # Columns last, and only here: _populate_table has already run, and
        # restoreState re-sorts, which needs real rows to sort.
        columns = session_state.load_curator_columns_for(self.table.columnCount())
        header_view = self.table.horizontalHeader()
        restored = columns is not None and header_view is not None and header_view.restoreState(columns)
        legacy_modes = (
            restored
            and header_view is not None
            and any(
                header_view.sectionResizeMode(column) != QHeaderView.ResizeMode.Interactive
                for column in range(1, self.table.columnCount())
            )
        )
        if restored:
            self._apply_header_resize_modes()
            if legacy_modes:
                self._apply_default_column_widths()
        else:
            # D5: no saved arrangement yet, so start from the calmer default;
            # the header menu brings any column back and the choice is saved.
            for column in _DEFAULT_HIDDEN_COLUMNS:
                self.table.setColumnHidden(column, True)
            self._apply_default_column_widths()
        # Read before the gates run. Without a saved state the table still
        # carries _populate_table's gate hide, so the intent is the D5 default.
        self._pre_gate_hidden = {
            column: self.table.isColumnHidden(column) if restored else column in _DEFAULT_HIDDEN_COLUMNS
            for column in self._gated_columns()
        }
        self._apply_translation_column_gate()
        self._apply_audio_column_gate()
        self._apply_empty_column_gate()

    def _is_on_a_live_screen(self) -> bool:
        """True when the window's centre sits on a screen that exists."""
        return QApplication.screenAt(self.frameGeometry().center()) is not None

    def _fit_toolbar_to_screen(self) -> None:
        """Keep the toolbar whole on a screen narrower than its one row (Z.5).

        The row is this window's width floor. Where the screen has the room it
        stays one row and the window floor follows it. Where it does not (French,
        Indonesian, Russian or Vietnamese on 1024px) the four verbs move onto a
        row of their own under Search; only if even that is wider than the
        screen is the floor capped there, cutting the row's right end.

        Measured after polishing: before the first show the children are
        unstyled and the layout's cached sizes stale (655px against a real 930
        on English), which is how the cap this replaced never fired.
        """
        screen = self.screen() or QApplication.primaryScreen()
        layout = self.layout()
        if screen is None or layout is None:
            return
        available = screen.availableGeometry().width()
        self.ensurePolished()
        if self._layout_floor(layout) > available:
            self._stack_toolbar_verbs()
            if self._layout_floor(layout) > available:
                self.setMinimumWidth(available)

    @staticmethod
    def _layout_floor(layout: QLayout) -> int:
        """The layout's minimum width, re-measured rather than read from its cache.

        ``invalidate`` only, never ``activate``: activating a window's layout
        before the first show sets the window's minimum to the one-row floor and
        grows the window to it, and stacking afterwards lowers the minimum
        without ever shrinking the width back.
        """
        layout.invalidate()
        return layout.totalMinimumSize().width()

    def _stack_toolbar_verbs(self) -> None:
        """Move the four verbs off the Search row onto a row of their own."""
        layout = self.layout()
        if not isinstance(layout, QBoxLayout):
            return
        verbs_row = QHBoxLayout()
        verbs_row.setSpacing(SPACING.sm)
        for button in (
            self.select_all_button,
            self.deselect_all_button,
            self.include_highlighted_button,
            self.add_known_button,
        ):
            self._toolbar_row.removeWidget(button)
            verbs_row.addWidget(button)
        verbs_row.addStretch()
        layout.insertLayout(layout.indexOf(self._toolbar_row) + 1, verbs_row)

    def _apply_default_geometry(self) -> None:
        """Shrink to fit the current screen. Position is left to Qt."""
        self._resize_within_screen(self.width(), self.height())

    def _resize_within_screen(self, width: int, height: int) -> None:
        """Resize, but never to more than the screen can show.

        The curator opened at a flat 1500x760 whatever it was opening on, so a
        1366x768 laptop got a window taller than its own desktop with the
        Confirm button under the taskbar.
        """
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(width, available.width())
            height = min(height, available.height())
        self.resize(width, height)

    def _restore_split(self, splitter: QSplitter | None, blob: QByteArray | None) -> bool:
        """Restore ``splitter`` from ``blob``; answer whether it took.

        ``restoreState`` carries ``childrenCollapsible`` and the stretch
        factors along with the sizes, so a blob written before those were set
        would quietly undo them -- they are re-applied afterwards, always.

        A restored size below a pane's own minimum is rejected wholesale rather
        than clamped: the point of the blob is a layout the user chose, and a
        half-honoured one is not that. The collapsed Sentences pane is the
        exception, the one pane allowed to collapse: the user chose that too.
        """
        if splitter is None or blob is None:
            return False
        if not splitter.restoreState(blob) or len(splitter.sizes()) != splitter.count():
            self._reassert_split_policy(splitter)
            return False
        for index, size in enumerate(splitter.sizes()):
            pane = splitter.widget(index)
            if pane is None or (size == 0 and pane is getattr(self, "sentence_pane", None)):
                continue
            floor = pane.minimumSizeHint()
            if size < (floor.height() if splitter.orientation() == Qt.Orientation.Vertical else floor.width()):
                self._reassert_split_policy(splitter)
                return False
        self._reassert_split_policy(splitter)
        return True

    def _reassert_split_policy(self, splitter: QSplitter) -> None:
        """Re-apply what ``restoreState`` is allowed to have overwritten."""
        splitter.setChildrenCollapsible(False)
        if splitter is getattr(self, "_main_splitter", None):
            splitter.setStretchFactor(0, _MAIN_SPLIT_STRETCH[0])
            splitter.setStretchFactor(1, _MAIN_SPLIT_STRETCH[1])
            # restoreState carries the handle width too, from before the gutter.
            splitter.setHandleWidth(SPACING.md)
        elif splitter is getattr(self, "_side_splitter", None):
            for index, stretch in enumerate(self._side_stretch):
                splitter.setStretchFactor(index, stretch)

    def done(self, a0: int) -> None:  # noqa: D102 - Qt override, documented below
        # Every exit funnels through QDialog::done -- accept, reject, Esc, the
        # window X and force_reject -- and it runs while the window is still
        # visible, so the geometry read here is the one the user is looking at.
        # `finished` would be too late (it fires after hide) and its connection
        # order is frozen by the teardown contract in __init__.
        #
        # Suppressed rather than trusted: a mining queue item is waiting on
        # this dialog closing, and remembering a splitter position is not worth
        # holding it open for.
        if self._table_population_pending:
            # Do not publish a partial selection or save an uninitialized
            # layout on a cancel/teardown while the hidden table is filling.
            if a0 == QDialog.DialogCode.Accepted:
                return
            self._population_timer.stop()
            self._population_ready = None
            self._population_error = None
        elif not self._layout_state_saved:
            self._layout_state_saved = True
            main = getattr(self, "_main_splitter", None)
            side = getattr(self, "_side_splitter", None)
            with contextlib.suppress(Exception):
                self._leave_word_family_view()
                session_state.save_curator_layout(
                    self.saveGeometry(),
                    main.saveState() if main is not None else None,
                    side.saveState() if side is not None else None,
                    side_key=self._side_key,
                )
                header_view = self.table.horizontalHeader()
                if header_view:
                    # Save the user's arrangement, not this run's A07 or Audio
                    # gate: a column empty today may hold data next run, and the
                    # next run may mine expression audio.
                    for column, hidden in self._pre_gate_hidden.items():
                        self.table.setColumnHidden(column, hidden)
                    try:
                        session_state.save_curator_columns(header_view.saveState(), self.table.columnCount())
                    finally:
                        self._apply_audio_column_gate()
                        self._apply_empty_column_gate()
        super().done(a0)

    def _apply_header_resize_modes(self) -> None:
        """Pin each column's resize mode.

        Called on build and again after restoring a saved header state:
        ``QHeaderView.saveState()`` carries resize modes, so a blob written by
        an older arrangement could otherwise lock columns to ``ResizeToContents``
        or ``Stretch``. Column 0 auto-fits the check indicator and transient
        "Known · pending" label; every data column is ``Interactive`` so users
        can drag any header divider and horizontal scrolling handles overflow.
        """
        header_view = self.table.horizontalHeader()
        if not header_view:
            return
        header_view.setStretchLastSection(False)
        header_view.setMinimumSectionSize(max(36, self.fontMetrics().height() * 2))
        header_view.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for column in range(1, self.table.columnCount()):
            header_view.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)

    def _default_column_width(self, column: int) -> int:
        """Return a sensible initial pixel width for data *column*."""
        header_view = self.table.horizontalHeader()
        header_hint = header_view.sectionSizeHint(column) + 12 if header_view is not None else 80
        em = max(8, self.fontMetrics().horizontalAdvance("M"))
        bounds: dict[int, tuple[int, int]] = {
            1: (12, 22),  # Word / Expression
            2: (9, 18),  # Form in text
            3: (7, 16),  # Reading
            4: (20, 32),  # Sentence
            5: (0, 14),  # Freq. Rank
            6: (0, 14),  # Occurrences
            7: (0, 14),  # Unknowns in line
            8: (0, 14),  # Sentence length
            TRANSLATION_COLUMN: (16, 28),
            AUDIO_COLUMN: (0, 10),
            POSITION_COLUMN: (7, 14),
            KIND_COLUMN: (6, 11),
            MEANING_COLUMN: (16, 26),
            METHOD_COLUMN: (9, 16),
        }
        min_em, max_em = bounds.get(column, (8, 20))
        min_w = min_em * em
        max_w = max_em * em

        content_w = 0
        sample_rows = min(self.table.rowCount(), 40)
        if sample_rows > 0:
            default_metrics = self.table.fontMetrics()
            content_metrics = QFontMetrics(content_cell_font(self._content_style))
            pad = 2 * self.fontMetrics().height()
            for row in range(sample_rows):
                cell = self.table.item(row, column)
                if cell is None:
                    continue
                metrics = content_metrics if column in (1, 2, 3, 4) else default_metrics
                width = metrics.horizontalAdvance(cell.text())
                if column == 1:
                    form = cell.data(_FORM_ROLE)
                    if isinstance(form, str) and form:
                        width += metrics.horizontalAdvance(" " + form)
                content_w = max(content_w, width + pad)

        return max(min_w, header_hint, min(content_w, max_w))

    def _apply_default_column_widths(self) -> None:
        """Apply sensible starting widths to every data column."""
        header_view = self.table.horizontalHeader()
        if not header_view:
            return
        for column in range(1, self.table.columnCount()):
            header_view.resizeSection(column, self._default_column_width(column))

    def _column_menu_actions(self) -> dict[int, QAction]:
        """One checkable action per hideable column, keyed by LOGICAL index.

        Column 0 is deliberately absent: it carries the row's check state and
        its original-word index, so hiding it would leave the dialog with no
        way to include or exclude a word. Factored out of the menu so the
        behaviour is testable without exec'ing one.
        """
        actions: dict[int, QAction] = {}
        for column in range(1, self.table.columnCount()):
            if column == self._word_family_column:
                continue
            if column == TRANSLATION_COLUMN and not self._has_translations:
                continue
            if column == AUDIO_COLUMN and not self._has_expression_audio:
                continue
            if column in self._empty_columns:
                continue
            header_item = self.table.horizontalHeaderItem(column)
            action = QAction(header_item.text() if header_item is not None else str(column), self)
            action.setCheckable(True)
            action.setChecked(not self.table.isColumnHidden(column))
            action.toggled.connect(partial(self._set_column_shown, column))
            actions[column] = action
        return actions

    def _set_column_shown(self, column: int, shown: bool) -> None:
        self.table.setColumnHidden(column, not shown)

    def _on_header_context_menu(self, pos: QPoint) -> None:
        header_view = self.table.horizontalHeader()
        if not header_view:
            return
        menu = QMenu(self)
        # The actions are parented to the dialog rather than the menu, so a
        # toggle survives the exec that raised it.
        for action in self._column_menu_actions().values():
            menu.addAction(action)
        menu.addSeparator()
        reset = menu.addAction(self.tr("Reset columns"))
        if reset is not None:
            reset.triggered.connect(self._reset_columns)
        menu.exec(header_view.mapToGlobal(pos))

    def _reset_columns(self) -> None:
        """Put the columns back to the first-run arrangement (D5).

        Logical order, every column shown but the D5 defaults, then this run's
        gates. The recovery path for an arrangement the user cannot undo by
        hand: a hidden column has no header section left to right-click.
        """
        header_view = self.table.horizontalHeader()
        for column in range(self.table.columnCount()):
            self.table.setColumnHidden(column, column in _DEFAULT_HIDDEN_COLUMNS)
            if header_view:
                header_view.moveSection(header_view.visualIndex(column), column)
        # The intent _restore_layout_state records for a first run, so the save
        # in done() writes the D5 default rather than this run's gate.
        self._pre_gate_hidden = {column: column in _DEFAULT_HIDDEN_COLUMNS for column in self._gated_columns()}
        self._apply_header_resize_modes()
        self._apply_default_column_widths()
        self._apply_translation_column_gate()
        self._apply_audio_column_gate()
        self._apply_empty_column_gate()

    def _gated_columns(self) -> tuple[int, ...]:
        """The columns a one-directional gate force-hides this run, whose saved state done() keeps."""
        audio = () if self._has_expression_audio else (AUDIO_COLUMN,)
        return (*self._empty_columns, *audio)

    def _apply_translation_column_gate(self) -> None:
        self.table.setColumnHidden(TRANSLATION_COLUMN, not self._has_translations)

    def _apply_audio_column_gate(self) -> None:
        """Force the Audio column hidden for a run that mines no expression audio.

        One-directional, unlike :meth:`_apply_translation_column_gate`: an
        active Audio column is the user's to hide from the header menu, and
        that choice has to survive the saved header state, so this only ever
        hides. Its own hide is never saved: done() puts back ``_pre_gate_hidden``.
        """
        if not self._has_expression_audio:
            self.table.setColumnHidden(AUDIO_COLUMN, True)

    def _all_empty_columns(self) -> frozenset[int]:
        """The gated data columns whose every cell is empty or "-" (A07)."""
        empty: set[int] = set()
        for column in _EMPTY_GATED_COLUMNS:
            cell_texts = []
            for table_row in range(self.table.rowCount()):
                cell = self.table.item(table_row, column)
                cell_texts.append(cell.text().strip() if cell is not None else "")
            if cell_texts and all(cell_text in ("", "-") for cell_text in cell_texts):
                empty.add(column)
        return frozenset(empty)

    def _apply_empty_column_gate(self) -> None:
        """Force-hide a data column with nothing in it (A07). One-directional, like Audio."""
        for column in self._empty_columns:
            self.table.setColumnHidden(column, True)

    def _build_right_pane(self) -> QWidget:
        """Build the right pane from whichever optional sub-panes are enabled.

        Stacks (top→bottom) the player or page image, the Sentences pane, and
        the definition browser — the Sentences pane always, the others only
        when enabled, so the list is one to three panes long. Always returns a
        container, never a bare sub-pane: the panes are shared widgets
        (``SubtitlePlayerWidget`` is also the subtitle viewer's,
        ``PageImageView`` carries its own minimum), and a wrapper is what lets
        this screen size its own column without reaching into them.

        Stretch and minimum height ride the tuple rather than the position,
        because the composition varies: manga is image + sentences +
        dictionary, and positional factors would hand the dictionary another
        pane's.
        """
        # (name, widget, stretch, minimum height). The names compose the key a
        # saved side-column position is stored under -- see save_curator_layout.
        panes: list[tuple[str, QWidget, int, int]] = []
        row = metric_row_height(self)

        if self._show_player:
            # The audio clip strip rides WITH the player rather than beside it:
            # it edits the clip the player previews, and a splitter pane of its
            # own would give a collapsed one-line disclosure a draggable handle
            # and a share of the column. Wrapping also keeps the pane named
            # "player", so every side-split layout saved before this feature
            # existed still restores (see _side_key below).
            #
            # _build_player_pane is the SOLE construction site and is what sets
            # self.player_widget — hence pane first, stretch read off it after.
            # Building a player here too left a second one parented to the
            # dialog with no layout: Qt painted it at (0, 0) over the header and
            # _stop_player, which releases only self.player_widget, left its mpv
            # core decoding after the dialog was gone.
            pane = self._build_player_pane()
            # Stretch 3: the frame is the reason this column exists, and its
            # own 16:9 floor keeps it honest when the window is short. With no
            # video surface (preview off) the pane is transport controls and a
            # one-line notice, so it must not keep hogging the column — but the
            # pane STAYS, and so does _side_key, which is what lets every saved
            # splitter layout restore unchanged either way.
            # getattr: tests substitute a bare QWidget for the player, and a
            # stub with no surface to report should keep the normal layout.
            stretch = 3 if getattr(self.player_widget, "video_surface_available", True) else 1
            if self._playback_available():
                panes.append(("player", pane, stretch, 0))
            else:
                compact_height = pane.sizeHint().height()
                pane.setMaximumHeight(compact_height)
                panes.append(("player", pane, 0, compact_height))

        if self._show_image:
            # Mutually exclusive with the player in practice (manga has no
            # video), but the panes-list pattern composes either way.
            self.page_image_view = PageImageView()
            self.page_image_view.set_crop_preview(bool(self._media_context and self._media_context.crop_manga_to_text))
            image_pane: QWidget = self.page_image_view
            if self._clip_audio is not None:
                # Same pane name either way, so _side_key and every saved
                # splitter layout stay put.
                image_pane = QWidget()
                image_box = QVBoxLayout(image_pane)
                image_box.setContentsMargins(0, 0, 0, 0)
                image_box.setSpacing(SPACING.xs)
                image_box.addWidget(self.page_image_view, 1)
                self.play_clip_button = ModernButton(self.tr("Play card audio"), variant="ghost")
                self.play_clip_button.setToolTip(self.tr("Play this card's own sentence audio from the deck."))
                self.play_clip_button.setEnabled(False)
                # A click must not take focus from the table: every key but
                # confirm is scoped to it, so a focused button would leave them
                # dead. The play/pause key plays the clip, and the hint line names it.
                self.play_clip_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                self.play_clip_button.clicked.connect(self._play_focused_clip)
                play_row = QHBoxLayout()
                play_row.addWidget(self.play_clip_button)
                play_row.addStretch(1)
                image_box.addLayout(play_row)
            panes.append(("image", image_pane, 3, 0))

        # Always, not only when some word has alternatives: the pane's top is
        # where a word's sentence reads in full (the table cell cuts it at 47
        # characters), merged lines and edits included. Stretch 0: extra height
        # belongs to the frame and the definition. The minimum is the title and
        # two lines of sentence, each measured on its own label: the sentence
        # is in the content face, whose lines run taller than the interface
        # rows `row` measures. The run that has candidates opens three list
        # rows taller (see _apply_side_split_ratio). The one pane that
        # collapses: the column can do without it, never without the others.
        sentence_pane = self._build_sentence_pane()
        sentence_minimum = (
            self.sentence_pane_label.sizeHint().height()
            + SPACING.xs
            + 2 * self.chosen_sentence_label.fontMetrics().lineSpacing()
            + SPACING.xs
            + self.study_example_button.sizeHint().height()
        )
        opening = sentence_minimum + (3 * row if self._has_candidates else 0)
        if self._has_candidates:
            # The explicit minimum REPLACES the pane's layout minimum, so it
            # has to count the list too: without it a short window crushed the
            # list to one row or a sliver, and the second sentence could not
            # be reached at all (a 1366x768 laptop).
            sentence_minimum += SPACING.xs + self._two_candidate_rows()
        self._sentence_pane_opening = max(opening, sentence_minimum)
        panes.append(("sentences", sentence_pane, 0, sentence_minimum))

        if self._show_dict or self._has_learning_candidates:
            self.definition_view = QTextBrowser()
            self.definition_view.setObjectName("curator-definition")
            self.definition_view.setReadOnly(True)
            self.definition_view.setOpenExternalLinks(False)
            # F-10: the pane's own links pick a dictionary; nothing in it navigates.
            self.definition_view.setOpenLinks(False)
            self.definition_view.anchorClicked.connect(self._on_definition_anchor)
            # Glossary markup is authored for a browser; Qt's rich-text engine
            # implements a small CSS subset, so the card's stylesheet is inert here
            # and the pane rendered raw. See services/dictionary/preview_html.py for
            # what Qt does and does not support. Must precede every setHtml().
            document = self.definition_view.document()
            if document is not None:
                document.setDefaultStyleSheet(PREVIEW_CSS)
                # The inset is the text's, not the frame's: padding on the view
                # moved its scroll bar in from the edge along with the text.
                document.setDocumentMargin(SPACING.sm)
            panes.append(("dict", self.definition_view, 2, 4 * row))

        self._side_key = "+".join(name for name, _, _, _ in panes)

        container = QWidget()
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(0)

        if len(panes) == 1:
            vbox.addWidget(panes[0][1])
            return container

        self._side_splitter = QSplitter(Qt.Orientation.Vertical)
        self._side_stretch = [stretch for _, _, stretch, _ in panes]
        for index, (name, widget, stretch, minimum) in enumerate(panes):
            if minimum:
                widget.setMinimumHeight(minimum)
            self._side_splitter.addWidget(widget)
            self._side_splitter.setStretchFactor(index, stretch)
            # Stated for every pane, not only the one that collapses: an unset
            # pane does follow setChildrenCollapsible(False) below, but
            # isCollapsible() still reports it True.
            self._side_splitter.setCollapsible(index, name == "sentences")
        self._side_splitter.setChildrenCollapsible(False)
        # The column scrolls rather than squeezing a pane below its floor: on a
        # window shorter than the floors together (Zoom 125% on a 768px screen,
        # a 1080p laptop at 150%) Qt otherwise shrank the video and crushed the
        # sentence list over its own handle. The splitter fills the viewport
        # whenever it fits, so the handles behave as before; the scroll area
        # asks for the column's full width, so the width floor survives.
        scroll = VerticalScrollArea()
        scroll.setObjectName("curator-side-scroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Every curator key but confirm is scoped to the panes; a focusable
        # scroller would take arrow keys and Space for itself.
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setWidget(self._side_splitter)
        if viewport := scroll.viewport():
            # Named so the stylesheet can stop it painting the window-background
            # colour inside the surface-coloured dialog.
            viewport.setObjectName("curator-side-scroll-viewport")
        self._side_scroll = scroll
        vbox.addWidget(scroll)
        return container

    def _two_candidate_rows(self) -> int:
        """The candidate list's height at two rows: the least that still offers a choice.

        Measured on a probe row in the content font the real rows get, through
        the list's own delegate and sheet, then removed. Signals are blocked so
        the probe can never read as a pick.
        """
        self.sentence_list.ensurePolished()
        self.sentence_list.blockSignals(True)
        try:
            probe = QListWidgetItem("x")
            probe.setFont(content_cell_font(self._content_style))
            self.sentence_list.addItem(probe)
            row = self.sentence_list.sizeHintForRow(0)
            self.sentence_list.clear()
        finally:
            self.sentence_list.blockSignals(False)
        return 2 * row + 2 * self.sentence_list.frameWidth()

    def _apply_side_split_ratio(self) -> None:
        """Open the side column at the ratio its stretch factors defend.

        Stretch factors govern a *resize*; the first frame comes from each
        pane's own sizeHint, and a ``QListWidget`` asks for more than the video
        frame it sits under. So the opening sizes are stated: a stretch-0 pane
        opens at its minimum (the Sentences pane at its own opening height,
        which leaves room for the candidate list in a run that has one) and
        the rest share what is left by weight.
        """
        if not hasattr(self, "_side_splitter"):
            return
        fixed: dict[int, int] = {}
        for index, stretch in enumerate(self._side_stretch):
            pane = self._side_splitter.widget(index)
            if stretch == 0 and pane is not None:
                fixed[index] = self._sentence_pane_opening if pane is self.sentence_pane else pane.minimumHeight()
        weights = sum(self._side_stretch)
        spare = max(self._side_splitter.height() - sum(fixed.values()), 0)
        self._side_splitter.setSizes(
            [
                fixed.get(index, spare * stretch // weights if weights else 0)
                for index, stretch in enumerate(self._side_stretch)
            ]
        )

    def _build_player_pane(self) -> QWidget:
        """Build the player pane: the video frame plus the audio clip strip.

        The strip is one row — a slider and a play button — and stays open: it
        is small enough that a disclosure only cost a click and hid it.
        """
        self.player_widget = self._create_player_widget()
        # Last-resort release: `finished -> _stop_player` covers every path the
        # user can take, but not a dialog deleted without ever finishing (a tab
        # destroyed outside the shutdown flow) nor an `__init__` that raises
        # after this line. Either leaves a live mpv core whose event thread
        # keeps firing observe_property callbacks into a dead widget.
        #
        # SAFETY CONSTRAINT — the handler must stay Qt-free. By the time
        # `destroyed` is emitted, ~QWidget has ALREADY deleted the children, so
        # a Qt call on the player here is a call on a deleted C++ object. It is
        # safe only because `release()`/`_teardown_player` touches no Qt on this
        # path: the GL render context was already freed by the
        # `aboutToBeDestroyed` net in mpv_video_widget (so `detach()` early-
        # returns instead of calling makeCurrent), and `terminate_mpv_player` is
        # pure python-mpv. Keep it that way; do not grow this into a teardown.
        #
        # The closure captures the WIDGET's own bound method, never `self` — a
        # lambda holding the dialog would keep the object it is meant to be
        # cleaning up after alive. `release()` is idempotent, so a normal
        # `finished` release makes this a free no-op.
        #
        # getattr for the same reason the stretch factor above uses it: tests
        # substitute a bare QWidget for the player. It also keeps the handler
        # total — an exception raised out of a `destroyed` slot reaches the app
        # excepthook mid-destruction, which is strictly worse than the leak.
        release = getattr(self.player_widget, "release", None)
        if release is not None:
            self.destroyed.connect(lambda *_: release())
        self.clip_editor = AudioClipEditor()
        self.clip_editor.clip_changed.connect(self._on_clip_changed)
        self.clip_editor.clip_reset.connect(self._on_clip_reset)
        self.clip_editor.play_requested.connect(self._on_clip_play_requested)
        self.clip_editor.stop_requested.connect(self._on_clip_stop_requested)
        self.clip_editor.start_here_requested.connect(lambda: self._set_clip_edge_at_playhead(out=False))
        self.clip_editor.end_here_requested.connect(lambda: self._set_clip_edge_at_playhead(out=True))
        # The player owns the stop: it fires range_finished when the clip ends
        # AND when anything else takes playback over, so the button cannot be
        # left showing "playing" after a Space press moved the user elsewhere.
        # getattr for the same reason the stretch factor above uses it: tests
        # substitute a bare QWidget for the player.
        range_finished = getattr(self.player_widget, "range_finished", None)
        if range_finished is not None:
            range_finished.connect(lambda: self.clip_editor.set_playing(False))
        # Without libmpv there is nothing to play and no playhead to read; the
        # slider still trims. getattr for the same bare-QWidget test stubs.
        if not getattr(self.player_widget, "backend_available", True):
            for button in (
                self.clip_editor.play_button,
                self.clip_editor.start_here_button,
                self.clip_editor.end_here_button,
            ):
                button.setEnabled(False)
        # Nothing focused yet; the first row-focus seeds it.
        self.clip_editor.clear_word()

        # Named because the Space play/pause shortcut hangs off THIS container,
        # not off self.player_widget: the clip strip and the expansion buttons
        # below are the player's siblings, so a shortcut scoped to the player
        # never reached them and a focused button ate Space instead (#120).
        self.player_pane = QWidget()
        container = self.player_pane
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(0, 0, 0, 0)
        # xxs, not xs: on a 768px screen this pane's rows are what left the
        # sentence list and the dictionary at their floors.
        vbox.setSpacing(SPACING.xxs)
        vbox.addWidget(self.player_widget, 1)
        if not self._playback_available():
            self.player_widget.hide()
            # Manual trimming and subtitle expansion do not require a player.
            for control in (
                self.clip_editor.play_button,
                self.clip_editor.start_here_button,
                self.clip_editor.end_here_button,
            ):
                control.hide()
            self.playback_unavailable_label = QLabel(
                self.tr(
                    "Playback unavailable: libmpv could not be loaded. Sentence selection and clip trimming still work."
                )
            )
            self.playback_unavailable_label.setWordWrap(True)
            vbox.addWidget(self.playback_unavailable_label)
        vbox.addWidget(self.clip_editor)
        # The line expansion and the frame pick share ONE row: each used to have
        # its own, and the second row was the height a 768px screen did not
        # have. The cost is width: the row is this pane's width floor (a
        # button row's width is a hard floor on a splitter pane), about 380px,
        # and about 600 while both Reset buttons show.
        actions_row = QHBoxLayout()
        actions_row.setContentsMargins(0, 0, 0, 0)
        actions_row.setSpacing(SPACING.xs)
        # Prev/next subtitle-line expansion (Issue #120). Inside this pane on
        # purpose: a new top-level pane would change _side_key and orphan every
        # saved splitter layout. Entry-less contexts (manga, reading) never
        # build these buttons.
        if self._media_context is not None and self._media_context.subtitle_entries:
            self.expand_prev_button = ModernButton(self.tr("+ Previous line"), variant="ghost")
            self.expand_next_button = ModernButton(self.tr("+ Next line"), variant="ghost")
            self.expand_reset_button = ModernButton(self.tr("Reset lines"), variant="ghost")
            self.expand_prev_button.setToolTip(
                tr_format(
                    self.tr(
                        "Merge the previous subtitle line into this word's sentence and media clip. "
                        "Disabled when there is no earlier line or the combined clip would exceed %1 seconds."
                    ),
                    int(MAX_CLIP_SECONDS),
                )
            )
            self.expand_next_button.setToolTip(
                tr_format(
                    self.tr(
                        "Merge the next subtitle line into this word's sentence and media clip. "
                        "Disabled when there is no later line or the combined clip would exceed %1 seconds."
                    ),
                    int(MAX_CLIP_SECONDS),
                )
            )
            self.expand_reset_button.setToolTip(
                self.tr("Restore this word's original single-line sentence and clip window.")
            )
            self.expand_prev_button.clicked.connect(lambda: self._on_expand_line(-1))
            self.expand_next_button.clicked.connect(lambda: self._on_expand_line(1))
            self.expand_reset_button.clicked.connect(self._on_expand_reset)
            for expand_button in (self.expand_prev_button, self.expand_next_button, self.expand_reset_button):
                expand_button.setEnabled(False)
                actions_row.addWidget(expand_button)
            self.expand_reset_button.hide()  # A08: shown only while there is an expansion to undo
        # Screenshot frame pick. Gated on an actual picture — an animated
        # screenshot's window comes from the audio clip, and a preview-disabled
        # (audio-only) player has no frame to grab.
        surface = getattr(self.player_widget, "video_surface_available", True)
        animated = self._media_context is not None and self._media_context.screenshot_animated
        if self._show_player and surface and not animated:
            if actions_row.count():
                # Two groups, not five peers: the gap says which reset is whose.
                actions_row.addSpacing(SPACING.md)
            self.use_frame_button = ModernButton(self.tr("Use current frame"), variant="ghost")
            self.frame_reset_button = ModernButton(self.tr("Reset frame"), variant="ghost")
            self.use_frame_button.setToolTip(
                self.tr(
                    "Take this word's screenshot from the frame the player is showing, "
                    "instead of the configured offset from the line's start."
                )
            )
            self.frame_reset_button.setToolTip(self.tr("Restore this word's default screenshot frame."))
            self.use_frame_button.clicked.connect(self._on_use_current_frame)
            self.frame_reset_button.clicked.connect(self._on_frame_reset)
            for frame_button in (self.use_frame_button, self.frame_reset_button):
                frame_button.setEnabled(False)
                actions_row.addWidget(frame_button)
            self.frame_reset_button.hide()  # A08: shown only while a frame is picked
        if actions_row.count():
            actions_row.addStretch(1)
            vbox.addLayout(actions_row)
        return container

    # ------------------------------------------------------------------
    # Audio clip strip
    # ------------------------------------------------------------------

    def _seed_clip_editor(self, word: TokenizedWord | None, idx: int | None) -> None:
        """Point the audio clip strip at ``word`` (or nothing when None)."""
        if not hasattr(self, "clip_editor"):
            return
        self._clip_index = idx
        if word is None or idx is None or self._is_generated_example(word):
            self._clip_index = None
            self.clip_editor.clear_word()
            return
        assert self._media_context is not None  # the strip exists only with one
        start, end = word.start_time, word.end_time
        window = self._expanded_window(word, idx)
        if window is not None:
            # Line expansion active: the strip edits the merged window.
            start, end = window.start, window.end
        self.clip_editor.set_word(
            start,
            end,
            self._media_context.audio_padding,
            self._clip_overrides.get(idx),
        )

    def _on_clip_changed(self, start: float, end: float) -> None:
        if self._clip_index is not None:
            self._clip_overrides[self._clip_index] = (start, end)

    def _on_clip_reset(self) -> None:
        if self._clip_index is not None:
            self._clip_overrides.pop(self._clip_index, None)

    def _playback_available(self) -> bool:
        return bool(self._show_player and getattr(getattr(self, "player_widget", None), "backend_available", True))

    def _on_clip_play_requested(self, start: float, end: float) -> None:
        if not self._playback_available() or not hasattr(self, "player_widget"):
            return
        if not self._chosen_episode_displayed():
            # Season curation: the source swap for the chosen episode is still
            # in flight — playing now would audition this clip window against
            # the previous episode's video.
            self.clip_editor.set_playing(False)
            return
        self.clip_editor.set_playing(True)
        self.player_widget.play_range(start, end)

    def _on_clip_stop_requested(self) -> None:
        if self._show_player and hasattr(self, "player_widget"):
            self.player_widget.pause()  # cancels the range, which resets the button

    def _set_clip_edge_at_playhead(self, *, out: bool) -> None:
        """Put the focused word's clip start (or, with ``out``, its end) at the playhead.

        The strip's start-here/end-here buttons and their keys. The edit goes
        through clip_changed -> _on_clip_changed like a drag, so it lands in
        _clip_overrides with no channel of its own.

        Never pauses, unlike the frame pick: an end is set while listening, and
        the press must not stop the line the user is timing it against. The
        player's ``current_seconds`` is mpv's own position, read now, not the
        last slider tick.
        """
        word, idx = self._pending_word, self._pending_index
        if (
            not self._playback_available()
            or word is None
            or idx is None
            or not hasattr(self, "clip_editor")
            or not hasattr(self, "player_widget")
        ):
            return
        if not self.clip_editor.start_here_button.isEnabled():
            # The keys are gated as the clicks are: no playhead without libmpv.
            return
        if idx != self._clip_index:
            # Inside the row-focus debounce: the strip (whose clip_changed
            # writes to _clip_index) and the playhead still belong to the word
            # the cursor left.
            return
        if not self._chosen_episode_displayed():
            # Season curation: the source swap for the chosen episode is still
            # in flight, so the playhead is in the PREVIOUS one.
            return
        self.clip_editor.set_edge(float(self.player_widget.current_seconds), out=out)

    def _reset_clip(self) -> None:
        """The reset-clip key: the slider's double-click, for the focused word only.

        clip_reset drops _clip_index's override, which inside the row-focus
        debounce is still the word the cursor left.
        """
        if self._clip_index == self._pending_index:
            self.clip_editor.reset()

    # ------------------------------------------------------------------
    # Prev/next subtitle-line expansion (Issue #120)
    # ------------------------------------------------------------------

    def _expansion_entries(self, chosen: TokenizedWord) -> tuple[list[tuple[float, float, str]], float] | None:
        """``(cue entries, offset)`` for the chosen variant's episode, or None.

        Season curation: a variant from another episode resolves through
        ``_media_ctx_cache``; a miss (the context swap is still in flight)
        disables the buttons until ``_apply_media_context`` lands and
        refreshes them.
        """
        ctx = self._media_context
        if ctx is None or self._is_generated_example(chosen):
            return None
        video = chosen.video_file or ctx.video_file
        active = ctx if video is None or ctx.video_file == video else self._media_ctx_cache.get(video)
        if active is None or not active.subtitle_entries:
            return None
        return active.subtitle_entries, active.offset

    def _expanded_window(self, chosen: TokenizedWord, idx: int | None) -> MergedLineWindow | None:
        """``idx``'s active expansion as a VIDEO-timeline window, or None when
        inactive or unresolvable (no entries yet, cue unmatched)."""
        if idx is None:
            return None
        expansion = self._line_expansions.get(idx, (0, 0))
        if expansion == (0, 0):
            return None
        resolved = self._expansion_entries(chosen)
        if resolved is None:
            return None
        entries, offset = resolved
        cue = find_cue_index(entries, chosen.start_time, chosen.sentence, offset=offset)
        if cue is None:
            return None
        window = merge_cue_window(entries, cue, *expansion)
        # Entries are raw-timeline (the context parser zeroes the offset);
        # word timings are raw+offset, with the same max(0, ...) clamp.
        return MergedLineWindow(
            start=max(0.0, window.start + offset),
            end=max(0.0, window.end + offset),
            text=window.text,
            prefix_len=window.prefix_len,
        )

    def _restamp_auto_expansion(self, chosen: TokenizedWord, idx: int) -> None:
        """Re-derive the automatic cue merge for a freshly picked sentence.

        The pick moved the word to another cue, so the run's stamp died with it
        (``_swap_word_to_line`` clears the intent). Re-running the same pure
        rule here is what keeps a picked sentence as complete as the default
        one; with the setting off there is nothing to re-derive.
        """
        ctx = self._media_context
        if ctx is None or ctx.auto_merge_rules is None:
            return
        self._unstamped_picks.discard(idx)
        resolved = self._expansion_entries(chosen)
        if resolved is None:
            if chosen.video_file is not None and chosen.video_file not in self._media_ctx_cache:
                self._unstamped_picks.add(idx)
            return
        entries, offset = resolved
        cue = find_cue_index(entries, chosen.start_time, chosen.sentence, offset=offset)
        if cue is None:
            return
        expansion = auto_line_expansion(
            entries,
            cue,
            ctx.auto_merge_rules,
            max_seconds=merge_budget_seconds(ctx.audio_padding),
        )
        if expansion != (0, 0):
            self._line_expansions[idx] = expansion

    def _on_expand_line(self, direction: int) -> None:
        word, idx = self._pending_word, self._pending_index
        if not isinstance(word, TokenizedWord) or idx is None:
            return
        chosen = self._chosen.get(idx, word)
        self._unstamped_picks.discard(idx)
        prev_count, next_count = self._line_expansions.get(idx, (0, 0))
        if direction < 0:
            prev_count += 1
        else:
            next_count += 1
        self._line_expansions[idx] = (prev_count, next_count)
        self._apply_expansion(chosen, idx, snap=direction < 0)

    def _on_expand_reset(self) -> None:
        word, idx = self._pending_word, self._pending_index
        if not isinstance(word, TokenizedWord) or idx is None:
            return
        self._unstamped_picks.discard(idx)
        self._line_expansions.pop(idx, None)
        self._apply_expansion(self._chosen.get(idx, word), idx, snap=True)

    def _apply_expansion(
        self,
        chosen: TokenizedWord,
        idx: int,
        *,
        snap: bool,
        keep_clip_override: bool = False,
    ) -> None:
        """Reseed the clip strip, repaint the sentence, and optionally seek.

        Manual line add/reset uses the new default clip. Completing the same
        occurrence explicitly keeps the user's existing absolute trim.
        """
        if not keep_clip_override:
            self._clip_overrides.pop(idx, None)
        # The shown text changes under a sentence edit; +line is disabled while
        # one exists (see _refresh_expansion_buttons), so this is the Reset path.
        self._sentence_edits.pop(idx, None)
        self._refresh_example_context(idx)
        self._seed_clip_editor(chosen, idx)
        self._apply_pick_to_row(idx, self._shown_line(idx))
        self._refresh_expansion_buttons()
        if snap:
            window = self._expanded_window(chosen, idx)
            start = window.start if window is not None else chosen.start_time
            video = chosen.video_file
            frame = self._screenshot_instant(chosen, idx, window)
            # Defer: clicked handlers run mid-event — see _on_candidate_chosen.
            self._defer_scene_preview(start, video, frame_time=frame)

    def _refresh_expansion_buttons(self) -> None:
        """Recompute the three expansion buttons' enabled states.

        A direction disables when no cue exists that way or when the would-be
        merged window plus audio padding would exceed the clip strip's
        MAX_CLIP_SECONDS — the single guardrail against merging across a long
        cue gap. Enforced only here, at stamp time: the processor materializes
        the stamped counts verbatim, so what the preview promised is what the
        card gets. Reset shows only while this word has an expansion: a visible
        reset means an edit is in effect (A08).
        """
        if not hasattr(self, "expand_prev_button"):
            return
        word, idx = self._pending_word, self._pending_index
        prev_ok = next_ok = reset_ok = False
        if isinstance(word, TokenizedWord) and idx is not None and self._media_context is not None:
            reset_ok = self._line_expansions.get(idx, (0, 0)) != (0, 0)
            chosen = self._chosen.get(idx, word)
            resolved = self._expansion_entries(chosen)
            if resolved is not None:
                entries, offset = resolved
                cue = find_cue_index(entries, chosen.start_time, chosen.sentence, offset=offset)
                if cue is not None:
                    prev_count, next_count = self._line_expansions.get(idx, (0, 0))
                    padding = self._media_context.audio_padding
                    budget = merge_budget_seconds(padding)
                    if cue - (prev_count + 1) >= 0:
                        window = merge_cue_window(entries, cue, prev_count + 1, next_count)
                        prev_ok = window.end - window.start <= budget
                    if cue + next_count + 1 < len(entries):
                        window = merge_cue_window(entries, cue, prev_count, next_count + 1)
                        next_ok = window.end - window.start <= budget
        if idx is not None and idx in self._sentence_edits:
            # An edit is written against the shown text; merging a neighbour
            # would leave the card saying one thing and the clip another.
            prev_ok = next_ok = False
        self.expand_prev_button.setEnabled(prev_ok)
        self.expand_next_button.setEnabled(next_ok)
        self.expand_reset_button.setEnabled(reset_ok)
        self.expand_reset_button.setVisible(reset_ok)

    # ------------------------------------------------------------------
    # Screenshot frame pick
    # ------------------------------------------------------------------

    def _on_use_current_frame(self) -> None:
        """Stamp the frame the player is showing as this word's screenshot frame."""
        word, idx = self._pending_word, self._pending_index
        if not isinstance(word, TokenizedWord) or idx is None or not hasattr(self, "player_widget"):
            return
        if not self._chosen_episode_displayed():
            # Season curation: the source swap for the chosen episode is still
            # in flight, so the frame on screen belongs to the PREVIOUS one.
            return
        # Pause BEFORE reading, never after: the stamped instant has to be the
        # frame that stays on screen, or the only confirmation the user gets is
        # of a frame the picture has already left behind. Picking out of a
        # running playback is the normal gesture, and a reaction-time frame or
        # two is then correctable with the player's frame steppers.
        self.player_widget.pause()
        self._screenshot_overrides[idx] = max(0.0, float(self.player_widget.current_seconds))
        self._refresh_frame_buttons()

    def _on_frame_reset(self) -> None:
        word, idx = self._pending_word, self._pending_index
        if not isinstance(word, TokenizedWord) or idx is None:
            return
        self._screenshot_overrides.pop(idx, None)
        self._refresh_frame_buttons()
        # The word is unpicked again, so the preview has to move back to its
        # computed frame or the pane shows one thing and the card gets another.
        # Deferred for the reason _on_candidate_chosen documents: this runs
        # inside a clicked handler, where an in-event seek does not reliably
        # present the new frame.
        chosen = self._chosen.get(idx, word)
        window = self._expanded_window(chosen, idx)
        start = chosen.start_time if window is None else window.start
        video = chosen.video_file
        frame = self._screenshot_instant(chosen, idx, window)
        self._defer_scene_preview(start, video, frame_time=frame)

    def _refresh_frame_buttons(self) -> None:
        """Recompute the frame buttons' enabled states and the reset tooltip.

        Picking needs a focused word whose own episode is the one on screen;
        resetting needs a live override — the same "a visible reset means an
        edit is in effect (A08)" convention the expansion row uses. The tooltip names
        the stamped second, the only visible confirmation the click landed.
        """
        if not hasattr(self, "use_frame_button"):
            return
        word, idx = self._pending_word, self._pending_index
        picked = None if idx is None else self._screenshot_overrides.get(idx)
        self.use_frame_button.setEnabled(
            isinstance(word, TokenizedWord) and idx is not None and self._chosen_episode_displayed()
        )
        self.frame_reset_button.setEnabled(picked is not None)
        self.frame_reset_button.setVisible(picked is not None)
        self.frame_reset_button.setToolTip(
            self.tr("Restore this word's default screenshot frame.")
            if picked is None
            else tr_format(self.tr("Restore this word's default screenshot frame (now %1 s)."), f"{picked:.2f}")
        )

    def _screenshot_instant(self, chosen: TokenizedWord, idx: int | None, window: MergedLineWindow | None) -> float:
        """The second the card's screenshot will be grabbed at, for the preview.

        The preview used to park on the line's start while extraction grabbed
        ``screenshot_offset`` seconds later, so the frame on screen and the frame
        on the card were never the same picture. Both branches route through
        ``media_extractor.resolve_screenshot_time`` — the extraction phase's own
        resolver — rather than restating the rule here, and the merged window is
        what is measured when a line expansion is active, because
        ``expand_word_lines`` rewrites the word's timings to that window before
        extraction ever sees it.
        """
        ctx = self._media_context
        if ctx is None:
            return chosen.start_time
        start = chosen.start_time if window is None else window.start
        end = chosen.end_time if window is None else window.end
        picked = None if idx is None else self._screenshot_overrides.get(idx)
        stamped = chosen if picked is None else dataclasses.replace(chosen, screenshot_override=picked)
        return resolve_screenshot_time(stamped, start, max(0.0, end - start), ctx.screenshot_offset)

    def _build_sentence_pane(self) -> QWidget:
        """Build the "Sentences" pane: title, the chosen sentence, candidate list.

        The chosen sentence is the focused word's, in full: what its card will
        carry, widened by any line expansion and replaced by any edit (see
        :meth:`_refresh_chosen_sentence`). The list below it is repopulated on
        row focus with the focused word's candidate sentences and shows only
        for a word that has two or more; selecting one rewrites which
        sentence/scene gets mined.

        The title counts every available example. Large sets are paged so
        focusing on a frequent word need not lay out every sentence at once.
        """
        # Named because the player keys hang off THIS container: one
        # install covers the list, and the pane exists whenever the side
        # column does (see _install_pane_keys).
        self.sentence_pane = QWidget()
        container = self.sentence_pane
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(SPACING.xs)

        self.sentence_pane_label = QLabel(self.tr("Sentences"))
        self.sentence_pane_label.setFont(self._make_font(12, QFont.Weight.Medium))
        vbox.addWidget(self.sentence_pane_label)
        self.study_example_button = ModernButton(self.tr("Edit sentence"), variant="secondary")
        self.study_example_button.setToolTip(self.tr("Edit the selected sentence. You can also double-click it."))
        self.study_example_button.setEnabled(False)
        self.study_example_button.clicked.connect(self._edit_focused_study_example)
        if self._enrichment_review is not None or any(
            isinstance(item, LearningCandidate) and item.extraction_method in ("ai", "both") for item in self._words
        ):
            self.prefer_study_examples_checkbox = QCheckBox(self.tr("Prefer suggested study examples"))
            self.prefer_study_examples_checkbox.setToolTip(
                self.tr(
                    "Uncheck to show and use original source sentences by default. Explicit choices and manual edits stay unchanged."
                )
            )
            self.prefer_study_examples_checkbox.setChecked(self._prefer_study_examples)
            self.prefer_study_examples_checkbox.toggled.connect(self._change_study_default)
            self.prefer_study_examples_checkbox.setVisible(
                self._study_suggestions_allowed and self._enrichment_review is not None
            )
            vbox.addWidget(self.prefer_study_examples_checkbox)
            self.study_review_label = QLabel(self.tr("Needs review: no safe study example was found. Original kept."))
            self.study_review_label.setWordWrap(True)
            self.study_review_label.hide()
            vbox.addWidget(self.study_review_label)
        if self._example_suggestion_fn is not None:
            self.recommend_example_button = ModernButton(self.tr("Recommend example"), variant="secondary")
            example_help = self.tr(
                "Send the selected word and its example sentences to your configured AI provider. "
                "Nothing is replaced unless you choose a sentence."
            )
            self.recommend_example_button.setToolTip(example_help)
            self.recommend_example_button.setAccessibleDescription(example_help)
            self.recommend_example_button.setEnabled(False)
            self.recommend_example_button.clicked.connect(self._recommend_example)
            vbox.addWidget(self.recommend_example_button)
            self.example_status_label = QLabel()
            self.example_status_label.setWordWrap(True)
            self.example_status_label.hide()
            vbox.addWidget(self.example_status_label)

        # Plain text: a subtitle line is data, and "<i>" in one must print as
        # typed. No focus, ever: every curator key but confirm is scoped to the
        # table. Content face and direction, as the list rows below have --
        # but through apply_content_font, not setFont: on a widget the app
        # sheet's QWidget font rule beats setFont, which only item fonts escape.
        self.chosen_sentence_label = _EditableSentenceLabel()
        self.chosen_sentence_label.edit_requested.connect(self._edit_displayed_sentence)
        self.chosen_sentence_label.setToolTip(self.tr("Double-click to edit the selected sentence."))
        self.chosen_sentence_label.setTextFormat(Qt.TextFormat.PlainText)
        self.chosen_sentence_label.setWordWrap(True)
        self.chosen_sentence_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.chosen_sentence_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        apply_content_font(self.chosen_sentence_label, self._content_style, role=JAPANESE_BODY)
        if self._media_enrichment_view:
            self.media_excerpt_label = QLabel()
            self.media_excerpt_label.setTextFormat(Qt.TextFormat.PlainText)
            self.media_excerpt_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.media_excerpt_label.setWordWrap(True)
            self.media_excerpt_label.hide()
            vbox.addWidget(self.media_excerpt_label)
            self.media_timing_label = QLabel()
            self.media_timing_label.setTextFormat(Qt.TextFormat.PlainText)
            self.media_timing_label.setWordWrap(True)
            self.media_timing_label.hide()
            vbox.addWidget(self.media_timing_label)
        vbox.insertWidget(1, self.chosen_sentence_label)
        vbox.insertWidget(2, self.study_example_button)
        vbox.addWidget(self._build_source_quality_label())
        if self._timed_source_language is not None and self._enrichment_review is None:
            self.timed_source_context_label = QLabel()
            self.timed_source_context_label.setTextFormat(Qt.TextFormat.PlainText)
            self.timed_source_context_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.timed_source_context_label.setWordWrap(True)
            self.timed_source_context_label.setToolTip(self.tr("Showing an exact excerpt does not change clip timing."))
            self.timed_source_context_label.hide()
            vbox.addWidget(self.timed_source_context_label)
            self.complete_example_button = ModernButton(self.tr("Use a complete example"), variant="secondary")
            self.complete_example_button.setToolTip(
                self.tr("Switch to the first complete source occurrence for this word, including its clip timing.")
            )
            self.complete_example_button.clicked.connect(self._choose_complete_source_option)
            self.complete_example_button.hide()
            vbox.addWidget(self.complete_example_button)

        if hasattr(self, "prefer_study_examples_checkbox"):
            self.study_choice_list = QListWidget()
            self.study_choice_list.setAccessibleName(self.tr("Study sentence for this row"))
            self.study_choice_list.setToolTip(self.tr("Choose the study sentence. Double-click to edit it."))
            self.study_choice_list.setWordWrap(True)
            configure_data_view(self.study_choice_list)
            apply_content_direction(self.study_choice_list, self._content_style)
            install_copy_rows(self.study_choice_list)
            self.study_choice_list.currentRowChanged.connect(self._select_candidate_study)
            self.study_choice_list.itemDoubleClicked.connect(self._edit_study_list_item)
            self.study_choice_list.hide()
            vbox.addWidget(self.study_choice_list, 1)
        self.sentence_list = QListWidget()
        self.sentence_list.setWordWrap(True)
        # Same surface as the word table beside it (D42). Candidates stay in
        # occurrence order, so sorting is not enabled; copy lifts the sentence.
        configure_data_view(self.sentence_list)
        # Every row is a mined sentence: the list flips whole for an rtl
        # language, like the subtitle viewer's line list (S21).
        apply_content_direction(self.sentence_list, self._content_style)
        # The gutter stays reserved: candidate counts swing per focused word, and
        # a scrollbar that comes and goes changes the viewport width, re-wrapping
        # every word-wrapped row left/right on each focus change.
        self.sentence_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        install_copy_rows(self.sentence_list)
        self.sentence_list.setToolTip(self.tr("Pick which sentence gets mined for this word."))
        self.sentence_list.currentRowChanged.connect(self._on_candidate_chosen)
        self.sentence_list.itemDoubleClicked.connect(self._edit_source_list_item)
        vbox.addWidget(self.sentence_list, 1)
        # Until a focused word offers a choice (_populate_candidate_list).
        self.sentence_list.hide()
        self.sentence_pager = QWidget()
        pager_layout = QHBoxLayout(self.sentence_pager)
        pager_layout.setContentsMargins(0, 0, 0, 0)
        self.sentence_previous_page = ModernButton(self.tr("Previous"), variant="secondary")
        self.sentence_previous_page.setAccessibleName(self.tr("Previous page of sentences"))
        self.sentence_previous_page.clicked.connect(lambda: self._navigate_sentence_page(-1))
        self.sentence_next_page = ModernButton(self.tr("Next"), variant="secondary")
        self.sentence_next_page.setAccessibleName(self.tr("Next page of sentences"))
        self.sentence_next_page.clicked.connect(lambda: self._navigate_sentence_page(1))
        self.sentence_page_range = QLabel()
        pager_layout.addWidget(self.sentence_previous_page)
        pager_layout.addWidget(self.sentence_page_range, 1)
        pager_layout.addWidget(self.sentence_next_page)
        vbox.addWidget(self.sentence_pager)
        self.sentence_pager.hide()
        # Takes the height the hidden list leaves, which the two labels above
        # would otherwise share out and drift apart in; a shown list's stretch
        # outranks it.
        vbox.addStretch()
        return container

    def _build_source_quality_label(self) -> QLabel:
        self.source_quality_label = QLabel(
            self.tr(
                "Needs review: the percentage of cases is outside 0–100%. Check the source before using this sentence."
            )
        )
        self.source_quality_label.setWordWrap(True)
        self.source_quality_label.hide()
        return self.source_quality_label

    def _refresh_chosen_sentence(self) -> None:
        """Show the focused word's sentence in full at the top of the Sentences pane.

        Ordinarily what the card will carry: the edit, else the pick widened
        by any line expansion (:meth:`_shown_line`). An interactive media
        preview may display a complete excerpt and its unchanged source cue.
        Called from every
        place that text changes -- row focus, :meth:`_apply_pick_to_row` (a
        candidate pick, a line expansion or its reset, an edit or its reset)
        and :meth:`_repaint_expanded_rows` -- and always paints the FOCUSED
        word, whichever row the change was made on. Empty with nothing focused.
        """
        if not hasattr(self, "source_quality_label"):
            return
        chosen_label = getattr(self, "chosen_sentence_label", None)
        idx = self._pending_index
        self.source_quality_label.hide()
        if chosen_label is not None:
            self._displayed_sentence_index = idx
        timing_label = getattr(self, "media_timing_label", None)
        if timing_label is not None:
            timing_label.hide()
        excerpt_label = getattr(self, "media_excerpt_label", None)
        if excerpt_label is not None:
            excerpt_label.hide()
        context_label = getattr(self, "timed_source_context_label", None)
        complete_button = getattr(self, "complete_example_button", None)
        if complete_button is not None:
            complete_button.hide()
        if context_label is not None:
            context_label.hide()
        if idx is None or not (0 <= idx < len(self._words)):
            if chosen_label is not None:
                chosen_label.clear()
            return
        item = self._words[idx]
        if isinstance(item, LearningCandidate):
            effective = self._effective_candidate(idx)
            sentence = effective.study_sentence or effective.source_sentence or ""
            excerpt = self._media_review_excerpt(effective, sentence)
            is_source = not effective.study_sentence
            raw_cue = self._candidate_full_cue(effective)
            start, end = effective.cue_start, effective.cue_end
            verified_clip = self._verified_candidate_clip(effective) if timing_label is not None else ""
        else:
            edit = self._sentence_edits.get(idx)
            shown = edit if edit is not None else self._shown_line(idx)
            preview = self._timed_example_preview(shown, idx)
            sentence = self.tr("No complete example yet") if preview is None else preview
            excerpt = None if edit is not None else self._media_review_excerpt(shown, sentence)
            is_source = edit is None and shown.sentence_edit is None and sentence == shown.sentence
            raw_cue = item.sentence
            start, end = item.start_time, item.end_time
            verified_clip = self._manual_clip_text(shown.clip_override) if timing_label is not None else ""
            if preview is None and complete_button is not None:
                option = self._complete_example_option(idx, item)
                if option is not None:
                    _, expansion = option
                    complete_button.setText(
                        self.tr("Use complete example from nearby cues")
                        if expansion
                        else self.tr("Use a complete example")
                    )
                    complete_button.setToolTip(
                        self.tr("Join the original subtitle cues. A manual trim is kept only for the same occurrence.")
                        if expansion
                        else self.tr("Switch to the complete source occurrence and its clip.")
                    )
                    complete_button.show()
                    if expansion:
                        sentence = self.tr("This cue is incomplete. A complete example spans adjacent subtitle cues.")
            if context_label is not None and preview != shown.sentence:
                context_label.setText(tr_format(self.tr("Source context (original cue): %1"), shown.sentence))
                context_label.show()
        if timing_label is not None and (summary := self._cue_range_text(start, end)):
            timing_label.setText(summary + ("\n" + verified_clip if verified_clip else ""))
            timing_label.show()
        if excerpt_label is not None and excerpt:
            excerpt_label.setText(tr_format(self.tr("Exact excerpt (preview only; clip unchanged): %1"), excerpt))
            excerpt_label.show()
        if chosen_label is not None:
            text = (
                self._full_cue_context(raw_cue) if self._media_enrichment_view and raw_cue and is_source else sentence
            )
            chosen_label.setText(content_phrase_wrap(text, self._content_style))
        notices = []
        if has_impossible_case_share(sentence, self._source_language):
            notices.append(
                self.tr(
                    "Needs review: the percentage of cases is outside 0-100%. Check the source before using this sentence."
                )
            )
        if self._media_enrichment_view and (repeated := repeated_german_clause_marker(raw_cue, self._source_language)):
            notices.append(
                tr_format(
                    self.tr('Check the original audio: the full subtitle cue repeats "%1".'),
                    repeated,
                )
            )
        if (
            self._media_enrichment_view
            and excerpt
            and has_detached_german_complement(raw_cue, excerpt, self._source_language)
        ):
            notices.append(self.tr("Needs context: the next part of the subtitle cue may complete this thought."))
        if notices:
            self.source_quality_label.setText("\n".join(notices))
            self.source_quality_label.show()

    @staticmethod
    def _precise_timestamp(seconds: float) -> str:
        whole, millis = divmod(round(seconds * 1000), 1000)
        return f"{format_cue_timestamp(whole)}.{millis:03d}"

    def _cue_range_text(self, start: float | None, end: float | None) -> str:
        if start is None or end is None or not isfinite(start) or not isfinite(end) or not 0 <= start < end:
            return ""
        return tr_format(
            self.tr("Source cue: %1 to %2 (%3 s, before audio padding)"),
            self._precise_timestamp(start),
            self._precise_timestamp(end),
            f"{end - start:.2f}",
        )

    @staticmethod
    def _candidate_full_cue(candidate: LearningCandidate) -> str:
        from anki_miner.models.learning_candidate import representative_occurrence

        occurrence = representative_occurrence(candidate)
        if occurrence is not None and occurrence.sentence_audio_original is not None:
            return occurrence.sentence_audio_original[0]
        return candidate.source_sentence or ""

    def _manual_clip_text(self, window: tuple[float, float] | None) -> str:
        if window is None:
            return ""
        start, end = window
        if not isfinite(start) or not isfinite(end) or not 0 <= start < end:
            return ""
        return tr_format(
            self.tr("Manual audio clip: %1 to %2"),
            self._precise_timestamp(start),
            self._precise_timestamp(end),
        )

    def _verified_candidate_clip(self, candidate: LearningCandidate) -> str:
        from anki_miner.models.learning_candidate import representative_occurrence
        from anki_miner.services.sentence_audio import audio_source_stamp, candidate_with_current_audio

        occurrence = representative_occurrence(candidate)
        if (
            occurrence is None
            or occurrence.sentence_audio_window is None
            or candidate.study_sentence
            or candidate.audio_ref
            or occurrence.audio_ref
            or "ai_generated_example" in candidate.review_flags
            or (candidate.video_file is not None and candidate.video_file != occurrence.video_file)
        ):
            return ""
        if candidate_with_current_audio(candidate, audio_source_stamp, allow_precise=True) is not candidate:
            return ""
        start, end = occurrence.sentence_audio_window
        if not isfinite(start) or not isfinite(end) or not 0 <= start < end:
            return ""
        return tr_format(
            self.tr("Verified sentence audio: %1 to %2"),
            self._precise_timestamp(start),
            self._precise_timestamp(end),
        )

    def _media_review_excerpt(self, item: CurationItem, sentence: str) -> str | None:
        from anki_miner.services.enrichment.example_selection import timed_source_preview
        from anki_miner.services.enrichment.schemas import tokenize_whitespace
        from anki_miner.services.reading.example_sentence import usable_source_sentence_span

        language = self._timed_source_language
        if not self._media_enrichment_view or language is None:
            return None
        if isinstance(item, LearningCandidate):
            if item.study_sentence or sentence != item.source_sentence or len(sentence) > 1000 or not item.source_spans:
                return None
            tokens = tokenize_whitespace(sentence)
            if any(not 0 <= start <= end < len(tokens) for start, end in item.source_spans):
                return None
            left = min(start for start, _ in item.source_spans)
            right = max(end for _, end in item.source_spans)
            span = usable_source_sentence_span(sentence, tokens[left].start, tokens[right].end + 1, language)
            excerpt = sentence[slice(*span)] if span else None
        else:
            if item.sentence_edit is not None or sentence != item.sentence:
                return None
            excerpt = timed_source_preview(item, language)
        return excerpt if excerpt and excerpt != sentence else None

    def _full_cue_context(self, sentence: str) -> str:
        return tr_format(self.tr("Full source cue: %1"), sentence)

    def _excerpt_tooltip(self, excerpt: str, source: str) -> str:
        return tr_format(self.tr("Exact excerpt: %1"), excerpt) + "\n\n" + self._full_cue_context(source)

    def _complete_source_option(self, idx: int, word: TokenizedWord) -> TokenizedWord | None:
        language = self._timed_source_language
        if language is None or self._enrichment_review is not None:
            return None
        if idx not in self._complete_source_options:
            from anki_miner.services.enrichment.example_selection import timed_source_preview

            self._complete_source_options[idx] = next(
                (
                    candidate
                    for candidate in word.sentence_candidates
                    if candidate.mined_form == word.mined_form and timed_source_preview(candidate, language) is not None
                ),
                None,
            )
        return self._complete_source_options[idx]

    def _complete_example_option(
        self,
        idx: int,
        word: TokenizedWord,
    ) -> tuple[TokenizedWord, tuple[int, int] | None] | None:
        # The effective selection includes staged edits, but the original
        # occurrence list does not. Do not recover from it over a manual edit.
        if idx in self._sentence_edits:
            return None
        original = self._complete_source_option(idx, word)
        if original is not None:
            return original, None
        language = self._timed_source_language
        context = self._media_context
        if language is None or context is None or self._enrichment_review is not None:
            return None
        from anki_miner.services.enrichment.example_selection import complete_timed_cue_expansion

        selected = self._chosen.get(idx, word)
        for candidate in chain((selected,), word.sentence_candidates):
            if candidate.mined_form != word.mined_form:
                continue
            resolved = self._expansion_entries(candidate)
            if resolved is None:
                continue
            entries, offset = resolved
            key = (id(entries), offset)
            cached = self._complete_cue_lookup.get(key)
            if cached is None:
                indices: dict[tuple[float, str], int | None] = {}
                for cue_index, (start, _end, text) in enumerate(entries):
                    # The materializer identifies a cue by start and text;
                    # if those are ambiguous, a matching end cannot rescue it.
                    cue = (round(max(0.0, start + offset), 3), text)
                    indices[cue] = None if cue in indices else cue_index
                cached = (entries, indices)
                self._complete_cue_lookup[key] = cached
                if len(self._complete_cue_lookup) > 4:
                    self._complete_cue_lookup.popitem(last=False)
            else:
                self._complete_cue_lookup.move_to_end(key)
            position = cached[1].get((round(candidate.start_time, 3), candidate.sentence))
            if position is None or round(max(0.0, entries[position][1] + offset), 3) != round(candidate.end_time, 3):
                continue
            expansion = complete_timed_cue_expansion(
                candidate,
                entries,
                position,
                language,
                audio_padding=context.audio_padding,
            )
            if expansion is not None:
                return candidate, expansion
        return None

    def _choose_complete_source_option(self) -> None:
        word, idx = self._focused_word()
        if not isinstance(word, TokenizedWord) or idx is None or idx != self._displayed_sentence_index:
            return
        result = self._complete_example_option(idx, word)
        if result is None:
            return
        option, expansion = result
        if expansion is not None and self._same_pick(option, self._chosen.get(idx, word)):
            self._line_expansions[idx] = expansion
            self._unstamped_picks.discard(idx)
            self._apply_expansion(option, idx, snap=True, keep_clip_override=True)
            return
        if self._candidate_list_index != idx:
            self._populate_candidate_list(word, idx)
        target = next(
            (
                position
                for position, candidate in enumerate(self._candidate_list_words)
                if isinstance(candidate, TokenizedWord) and self._same_pick(candidate, option)
            ),
            None,
        )
        if target is not None:
            page = target // _SENTENCE_PAGE_SIZE * _SENTENCE_PAGE_SIZE
            if page != self._candidate_page_start:
                self._paint_candidate_page(page)
            # A single alternative has no list widget item. Apply the model
            # choice explicitly; the visible list is only a selection mirror.
            with QSignalBlocker(self.sentence_list):
                self.sentence_list.setCurrentRow(target - page)
                if (item := self.sentence_list.currentItem()) is not None:
                    self.sentence_list.scrollToItem(item)
            self._apply_candidate_choice(idx, target, line_expansion=expansion)

    def _effective_candidate(self, idx: int) -> LearningCandidate:
        """Return ``idx``'s ``LearningCandidate`` with staged edits and chosen occurrence."""
        item = self._words[idx]
        assert isinstance(item, LearningCandidate)
        return resolve_candidate(
            item,
            edit=self._candidate_edits.get(idx),
            occurrence_index=self._chosen_occurrences.get(idx),
            study_choice=self._candidate_study_choice(idx),
        )

    def _candidate_study_choice(self, idx: int) -> StudySentenceChoice | None:
        choice = self._candidate_study_choices.get(idx)
        if choice is not None and (self._study_suggestions_allowed or choice != "suggested"):
            return choice
        if self._prefer_study_examples:
            return None
        item = self._words[idx]
        if not isinstance(item, LearningCandidate):
            return None
        edit = self._candidate_edits.get(idx)
        if (edit is not None and edit.study_sentence is not None) or (
            item.study_sentence and item.study_sentence_source in {None, "manual"}
        ):
            return None
        if study_suggestion(item, self._chosen_occurrences.get(idx))[0]:
            return "original"
        return None

    def _set_study_options(
        self,
        idx: int | None,
        options: tuple[tuple[StudySentenceChoice, str, str], ...],
        selected: StudySentenceChoice = "original",
    ) -> None:
        widget = self.study_choice_list
        with QSignalBlocker(widget):
            if options != self._study_options or idx != self._study_list_index:
                widget.clear()
                font = content_cell_font(self._content_style)
                for key, label, sentence in options:
                    text = tr_format(self.tr("%1: %2"), label, sentence)
                    item = QListWidgetItem(content_phrase_wrap(text, self._content_style))
                    item.setData(Qt.ItemDataRole.UserRole, key)
                    item.setData(COPY_ROLE, sentence)
                    item.setToolTip(text)
                    item.setFont(font)
                    widget.addItem(item)
                self._study_options = options
                self._study_list_index = idx
            widget.setCurrentRow(next((i for i, option in enumerate(options) if option[0] == selected), 0))
        widget.setVisible(len(options) > 1)

    def _refresh_candidate_study_control(self) -> None:
        if not hasattr(self, "study_choice_list"):
            return
        word, idx = self._focused_word()
        present = idx is not None and isinstance(word, LearningCandidate) and word.extraction_method in ("ai", "both")
        self.prefer_study_examples_checkbox.setVisible(
            self._study_suggestions_allowed and (present or self._enrichment_review is not None)
        )
        self.study_review_label.hide()
        if self._enrichment_review is not None and idx is not None and isinstance(word, TokenizedWord):
            self._refresh_native_study_control(idx, word)
            return
        if not present or idx is None or not isinstance(word, LearningCandidate):
            self._set_study_options(None, ())
            return
        effective = self._effective_candidate(idx)
        suggestion, suggestion_source, draft = (
            study_suggestion(word, self._chosen_occurrences.get(idx))
            if self._study_suggestions_allowed
            else (None, None, False)
        )
        edit = self._candidate_edits.get(idx)
        manual = (
            edit.study_sentence
            if edit is not None and edit.study_sentence is not None
            else (effective.manual_study_sentence or word.manual_study_sentence)
        )
        options: list[tuple[StudySentenceChoice, str, str]] = [
            ("original", self.tr("Original source"), effective.source_sentence or ""),
        ]
        if suggestion:
            if suggestion_source == "source_excerpt":
                label = self.tr("Clean source excerpt")
            else:
                label = self.tr("AI draft (needs review)") if draft else self.tr("AI study example")
            options.append(("suggested", label, suggestion))
        if manual:
            options.append(("manual", self.tr("Edited study sentence"), manual))
        selected: StudySentenceChoice = (
            "suggested"
            if effective.study_sentence_source in {"ai", "source_excerpt"}
            else "manual" if effective.study_sentence_source == "manual" else "original"
        )
        self._set_study_options(idx, tuple(options), selected)
        if not self._study_suggestions_allowed:
            return
        if STUDY_INFERRED_SPELLING_FLAG in effective.review_flags and suggestion:
            if effective.study_sentence:
                self.study_review_label.setText(
                    self.tr("Needs review: verify the inferred spelling in this study example.")
                )
            else:
                self.study_review_label.setText(
                    self.tr("Original kept. The suggested spelling is inferred and needs review.")
                )
            self.study_review_label.show()
        elif STUDY_NEEDS_REVIEW_FLAG in effective.review_flags:
            if effective.study_sentence:
                self.study_review_label.setText(self.tr("Needs review: verify this study example against the source."))
            elif suggestion:
                self.study_review_label.setText(self.tr("Needs review: verify the original source sentence."))
            else:
                self.study_review_label.setText(
                    self.tr("Needs review: no safe study example was found. Original kept.")
                )
            self.study_review_label.show()
        elif (
            suggestion is None
            and not effective.study_sentence
            and (
                word.study_sentence_source in {"ai", "source_excerpt"}
                or any(option.study_example for occ in word.occurrences for option in occ.learning_options())
            )
        ):
            self.study_review_label.setText(self.tr("This occurrence has no compatible study example. Original kept."))
            self.study_review_label.show()

    def _native_prefers_original(self, idx: int) -> bool:
        choice = self._native_study_choices.get(idx)
        if not self._study_suggestions_allowed:
            return choice != "manual"
        return choice == "original" if choice is not None else not self._prefer_study_examples

    def _native_study_sentence(self, idx: int, word: TokenizedWord) -> str | None:
        if self._native_study_choices.get(idx) == "manual":
            return self._native_study_edits.get(idx)
        if (
            not self._study_suggestions_allowed
            and word.study_sentence_source == "manual"
            and self._native_study_choices.get(idx) != "original"
        ):
            return word.study_sentence
        return None if self._native_prefers_original(idx) else word.study_sentence

    def _refresh_native_study_control(self, idx: int, word: TokenizedWord) -> None:
        """Show card-text choices while keeping the confirmed source occurrence fixed."""
        assert self._enrichment_review is not None
        options: list[tuple[StudySentenceChoice, str, str]] = [("original", self.tr("Original source"), word.sentence)]
        if self._study_suggestions_allowed and word.study_sentence and word.study_sentence != word.sentence:
            if word.study_sentence_needs_review:
                label = self.tr("AI draft (needs review)")
            elif word.study_sentence_source == "ai":
                label = self.tr("AI study example")
            else:
                label = self.tr("Clean source excerpt")
            options.append(("suggested", label, word.study_sentence))
        if manual := self._native_study_edits.get(idx):
            options.append(("manual", self.tr("Edited study sentence"), manual))
        selected: StudySentenceChoice = (
            "manual"
            if self._native_study_choices.get(idx) == "manual"
            else "original" if self._native_prefers_original(idx) or len(options) == 1 else "suggested"
        )
        self._set_study_options(idx, tuple(options), selected)
        if selected == "suggested" and word.study_sentence_needs_review:
            self.study_review_label.setText(self.tr("Needs review: AI draft. Check it against the original."))
            self.study_review_label.show()
        elif (
            self._study_suggestions_allowed
            and selected == "original"
            and idx in self._enrichment_review.needing_example
        ):
            self.study_review_label.setText(self.tr("Needs example: no usable replacement was found. Original kept."))
            self.study_review_label.show()

    def _select_candidate_study(self, position: int) -> None:
        word, idx = self._focused_word()
        if idx is None or idx != self._study_list_index or not 0 <= position < len(self._study_options):
            return
        choice = self._study_options[position][0]
        if isinstance(word, TokenizedWord) and self._enrichment_review is not None:
            self._native_study_choices[idx] = choice
            self._apply_pick_to_row(idx, word)
        elif isinstance(word, LearningCandidate):
            self._candidate_study_choices[idx] = choice
            self._repaint_candidate_row(idx)
            self._refresh_candidate_definition(idx)

    def _change_study_default(self, preferred: bool) -> None:
        if not self._study_suggestions_allowed:
            return
        self._prefer_study_examples = preferred
        sorting = self.table.isSortingEnabled()
        with QSignalBlocker(self.table):
            self.table.setSortingEnabled(False)
            try:
                for row in range(self.table.rowCount()):
                    idx = self._index_for_row(row)
                    if idx is None:
                        continue
                    word = self._words[idx]
                    if isinstance(word, LearningCandidate):
                        self._write_candidate_row(row, idx)
                    elif (
                        self._enrichment_review is not None
                        and idx not in self._native_study_choices
                        and word.study_sentence
                        and word.study_sentence != word.sentence
                    ):
                        self._write_pick_cells(row, idx, word)
            finally:
                if sorting:
                    self.table.setSortingEnabled(True)
                    self._apply_data_surface()
        self._refresh_summary()
        self._refresh_chosen_sentence()
        self._refresh_candidate_study_control()
        if self._definition_index is not None and isinstance(self._words[self._definition_index], LearningCandidate):
            self._refresh_candidate_definition(self._definition_index)

    def _candidate_is_self_rendered(self, candidate: LearningCandidate) -> bool:
        """Whether *candidate* renders in the selected-item view instead of offline dict lookup."""
        return (
            candidate.kind in ("phrase", "grammar")
            or (candidate.extraction_method == "ai" and bool(candidate.definition))
            or not self._show_dict
        )

    def _refresh_candidate_definition(self, idx: int, *, effective: LearningCandidate | None = None) -> None:
        """Render or look up the selected-item view when *idx* is its active candidate."""
        if self._definition_index != idx or not hasattr(self, "definition_view"):
            return
        resolved = effective if effective is not None else self._effective_candidate(idx)
        if self._candidate_is_self_rendered(resolved):
            self._render_candidate_definition(resolved)
        else:
            self._lookup_and_render(resolved.canonical_expression, None, resolved.pos or None)

    def _apply_candidate_edit(self, idx: int, edit: CandidateEdit) -> None:
        """Stage *edit* on candidate *idx* and refresh row + selected-item view."""
        if not (0 <= idx < len(self._words)):
            return
        item = self._words[idx]
        if not isinstance(item, LearningCandidate):
            return
        baseline = resolve_candidate(item, occurrence_index=self._chosen_occurrences.get(idx))
        previous = self._candidate_edits.get(idx)
        if edit.study_sentence != (previous.study_sentence if previous else None):
            self._candidate_study_choices.pop(idx, None)
        if edit.is_empty_for(baseline):
            self._candidate_edits.pop(idx, None)
        else:
            self._candidate_edits[idx] = edit
        self._repaint_candidate_row(idx)
        self._refresh_candidate_definition(idx)

    def _reset_candidate_edit(self, idx: int) -> None:
        """Discard staged learning-field edits for candidate *idx*."""
        if self._candidate_edits.pop(idx, None) is None:
            return
        item = self._words[idx]
        self._candidate_study_choices.pop(idx, None)
        self._repaint_candidate_row(idx)
        if isinstance(item, LearningCandidate):
            self._refresh_candidate_definition(idx)

    def _on_candidate_editor_finished(self, idx: int, editor: _CandidateEditDialog, code: int) -> None:
        if self._candidate_editor is editor:
            self._candidate_editor = None
        edit = editor.result_edit() if code == QDialog.DialogCode.Accepted else None
        editor.deleteLater()
        if edit is None or self._closing:
            return
        self._apply_candidate_edit(idx, edit)

    def _candidate_video_file(self, candidate: LearningCandidate) -> Path | None:
        """Resolve a candidate's video path for scene preview without passing subtitle files."""
        ctx = self._media_context
        if candidate.video_file is not None:
            if ctx is not None and ctx.video_file == candidate.video_file:
                return ctx.video_file
            if candidate.video_file in self._media_ctx_cache or (ctx is not None and ctx.context_resolver is not None):
                return candidate.video_file
        if candidate.source:
            source_path = Path(candidate.source)
            if (
                ctx is not None
                and ctx.video_file is not None
                and (candidate.source == str(ctx.video_file) or source_path.name == ctx.video_file.name)
            ):
                return ctx.video_file
            if source_path in self._media_ctx_cache:
                return source_path
            if (
                ctx is not None
                and ctx.context_resolver is not None
                and source_path.suffix.lower() not in _SUBTITLE_SUFFIXES
                and source_path.exists()
            ):
                return source_path
        return ctx.video_file if ctx is not None else None

    def _candidate_review_notices(self, candidate: LearningCandidate) -> tuple[str, ...]:
        """Only show diagnostics that call for a reviewer decision."""
        flags = candidate.review_flags
        notices = []
        if OFFLINE_PHRASE_FLAG in flags:
            notices.append(self.tr("Offline dictionary phrase suggestion. Check its meaning in the original context."))
        if STUDY_INFERRED_SPELLING_FLAG in flags:
            notices.append(self.tr("Check the inferred spelling against the original."))
        if STUDY_NEEDS_REVIEW_FLAG in flags:
            notices.append(self.tr("Check the study example against the original."))
        if "target_only_in_example" in flags:
            notices.append(self.tr("The selected word appears only in the example, not in the pattern itself."))
        if "source_determiner_differs" in flags:
            notices.append(
                self.tr("The expression changes a determiner from the subtitle. Check the original against the audio.")
            )
        if "ungrounded_expression" in flags:
            notices.append(self.tr("Check that the original supports this expression."))
        if "missing_meaning" in flags and not candidate.definition:
            notices.append(self.tr("Add a meaning for this expression."))
        if flags.intersection(
            {
                "partial_result",
                "invalid_item",
                "invalid_items",
                "excess_items",
                "disallowed_category",
                "invalid_json",
                "invalid_response",
                "invalid_sentence_record",
                "duplicate_sentence_id",
                "missing_response",
                "off_target_patterns",
                "excess_sentence_records",
                "unknown_sentence_id",
                "unexpected_response_fields",
            }
        ):
            notices.append(self.tr("Enrichment was incomplete. Some findings may be missing or were rejected."))
        if flags.intersection({"connection_error", "provider_error", "cancelled", "cache_unavailable"}):
            notices.append(self.tr("Enrichment was interrupted or could not finish. Check Details."))
        return tuple(notices)

    def _render_candidate_definition(self, candidate: LearningCandidate) -> None:
        """Render a candidate's meaning and read-only source evidence in the selected-item view."""
        if self._closing or not hasattr(self, "definition_view"):
            return
        # A previous native row can still have an offline lookup in flight.
        self._lookup_gen += 1
        self._pending_lookup = None
        header = f"<b>{html.escape(candidate.canonical_expression)}</b> <i>({html.escape(candidate.kind)})</i>"
        if candidate.cefr:
            header += f" · <b>CEFR:</b> {html.escape(candidate.cefr)}"
        parts = [f"<p>{header}</p>"]

        has_meaning = False
        if candidate.definition:
            parts.append(f"<p>{html.escape(candidate.definition)}</p>")
            has_meaning = True
        if candidate.grammar_pattern:
            parts.append(f"<p><b>Pattern:</b> {html.escape(candidate.grammar_pattern)}</p>")
            has_meaning = True
        if candidate.study_sentence:
            if candidate.study_sentence_source == "ai":
                label = html.escape(self.tr("AI study example (used on card)"))
            elif candidate.study_sentence_source == "source_excerpt":
                label = html.escape(self.tr("Clean source excerpt (used on card)"))
            else:
                label = html.escape(self.tr("Study sentence (used on card)"))
            parts.append(f"<p><b>{label}:</b> {html.escape(candidate.study_sentence)}</p>")
            has_meaning = True
        elif candidate.example:
            parts.append(f"<p><b>Example:</b> {html.escape(candidate.example)}</p>")
            has_meaning = True
        if candidate.reason:
            parts.append(f"<p><b>Reason:</b> {html.escape(candidate.reason)}</p>")
            has_meaning = True
        if not has_meaning:
            parts.append(f'<p style="color:gray">{html.escape(self.tr("No candidate definition provided."))}</p>')

        evidence_rows: list[str] = []
        if candidate.surface:
            evidence_rows.append(f"<b>Surface:</b> {html.escape(candidate.surface)}")
        if candidate.source_sentence:
            label = self.tr("Full source cue") if self._media_enrichment_view else self.tr("Source sentence")
            evidence_rows.append(f"<b>{html.escape(label)}:</b> {html.escape(candidate.source_sentence)}")
        if candidate.study_sentence and candidate.sentence_translation:
            label = html.escape(self.tr("Source translation"))
            evidence_rows.append(f"<b>{label}:</b> {html.escape(candidate.sentence_translation)}")
        in_review = self._enrichment_review is not None
        if not in_review or self._show_enrichment_details:
            evidence_rows.append(f"<b>Source:</b> {html.escape(_format_candidate_provenance(candidate))}")
            if candidate.review_flags:
                flags_text = ", ".join(sorted(candidate.review_flags))
                label = html.escape(self.tr("Diagnostics")) if in_review else "Flags"
                evidence_rows.append(f"<b>{label}:</b> {html.escape(flags_text)}")
        if in_review:
            for notice in self._candidate_review_notices(candidate):
                parts.append(f'<p><b>{html.escape(self.tr("Needs review"))}:</b> {html.escape(notice)}</p>')
        if evidence_rows:
            parts.append("<hr>" + "<br>".join(f'<span style="color:gray">{row}</span>' for row in evidence_rows))
        if in_review:
            detail_label = self.tr("Hide details") if self._show_enrichment_details else self.tr("Show details")
            parts.append(f'<p><a href="am-review:details">{html.escape(detail_label)}</a></p>')

        self._shown_definition = (candidate.canonical_expression, [])
        self.definition_view.setHtml("".join(parts))

    def _render_native_summary(self, word: TokenizedWord) -> None:
        """Render a native word summary when no offline dictionary is configured."""
        if self._closing or not hasattr(self, "definition_view"):
            return
        parts = [f"<p><b>{html.escape(word.mined_form)}</b> <i>(word)</i></p>"]
        if word.sentence:
            parts.append(f'<p style="color:gray">{html.escape(word.sentence)}</p>')
        parts.append(f'<p style="color:gray">{html.escape(self.tr("No offline dictionary configured."))}</p>')
        self._shown_definition = (word.mined_form, [])
        self.definition_view.setHtml("".join(parts))

    def _create_player_widget(self) -> SubtitlePlayerWidget:
        """Instantiate and configure the SubtitlePlayerWidget."""
        # Import here to keep the module importable in headless test environments
        # where the player backend may need patching.
        from anki_miner.gui.widgets.subtitle_player_widget import SubtitlePlayerWidget

        # Subtitles over the picture, as in Anki Miner for Android: the strips
        # under the video would take their reserved lines from the pane's height.
        widget = SubtitlePlayerWidget(self, content_style=self._content_style, subtitle_overlay=True)
        # Remembered across curators: a queue rebuilds one per episode, and a
        # series with burned-in subtitles wants them off every time. Connected
        # after the restore, so opening the curator writes nothing.
        widget.subtitles_button.setChecked(session_state.load_curator_subtitles_shown())
        widget.subtitles_button.toggled.connect(session_state.save_curator_subtitles_shown)
        ctx = self._media_context
        assert ctx is not None  # guarded by self._show_player
        widget.audio_track_codes = ctx.audio_track_codes
        widget.audio_track_titles = ctx.audio_track_titles
        # Offset is passed to set_source for subtitle overlay alignment only.
        # Seek calls use raw word.start_time (video timeline); see _on_focus_timer_fired.
        widget.set_source(
            ctx.video_file,  # type: ignore[arg-type]  # existence checked in _setup_ui
            ctx.subtitle_entries,
            ctx.offset,
            audio_track_override=ctx.audio_track_override,
            secondary_entries=ctx.secondary_entries,
            secondary_offset=ctx.secondary_offset,
        )
        return widget

    # ------------------------------------------------------------------
    # Keyboard shortcuts
    # ------------------------------------------------------------------

    def _install_pane_keys(self, widget: QWidget) -> None:
        """Install every widget-scoped PLAYER key on ``widget``: play/pause (Space
        unless rebound), play just this clip, the two frame steps, starting
        or ending the clip at the playhead, and subtitles on/off.

        ``WidgetWithChildrenShortcut`` so they only fire when ``widget`` (or one of
        its children) has focus — never the Search box. Installed on the table and
        on each preview pane the user clicks into (the player PANE, the Sentences
        pane, and the dictionary), so the keys keep reaching the player after
        focus leaves the table. A window-scoped shortcut can't be used: it would
        swallow the key typed in the Search box (Issue #55). One helper for every
        player key, so the install sites can only ever move together; a new
        player key is one more line here.

        For the player it must be the pane container, never ``self.player_widget``:
        the clip strip and the prev/next line buttons are the player's siblings, and
        a ``QPushButton`` that holds focus activates on Space unless a shortcut in
        scope claims the key first (#120). Never install on both — two matching
        WidgetWithChildren shortcuts in one ancestry chain fire
        ``activatedAmbiguously`` and nothing happens at all. The same holds for
        any key installed here AND anywhere else in a pane's ancestry, which is
        why the table-scoped keys in _setup_shortcuts are a separate set.
        """
        self._bind("curator.play_pause", widget, self._toggle_play_pause)
        self._bind("curator.play_clip", widget, self._play_clip)
        self._bind("curator.frame_back", widget, lambda: self._step_frame(-1))
        self._bind("curator.frame_forward", widget, lambda: self._step_frame(1))
        self._bind("curator.clip_start_here", widget, lambda: self._set_clip_edge_at_playhead(out=False))
        self._bind("curator.clip_end_here", widget, lambda: self._set_clip_edge_at_playhead(out=True))
        self._bind("curator.toggle_subtitles", widget, self._toggle_subtitles)

    def _setup_shortcuts(self) -> None:
        """Install the curator's keys from ``self._keys`` (Settings -> Keyboard).

        Every key but confirm is scoped to the table (WidgetWithChildren), so
        none fires from the Search box: a window-scoped letter would stage words
        while the user types (Issue #55). The player keys are the ones installed
        on more than one pane; see _install_pane_keys. An unbound action
        installs nothing. The arrow keys stay the table's own navigation and
        cannot be rebound (key_bindings reserves them).
        """
        # The player keys (Issue #55), on the table and on each interactive
        # preview pane: focus leaves the table the moment a sentence or scene
        # is clicked, so the table alone isn't enough.
        self._install_pane_keys(self.table)
        if self._show_player and hasattr(self, "player_pane"):
            # The PANE, not self.player_widget. Installing on both would put two
            # WidgetWithChildren shortcuts for one key in one ancestry chain,
            # which Qt resolves as activatedAmbiguously — neither fires.
            self._install_pane_keys(self.player_pane)
        if hasattr(self, "sentence_pane"):
            # The pane, not its list: one install per ancestry chain.
            self._install_pane_keys(self.sentence_pane)
        if self._show_dict and hasattr(self, "definition_view"):
            self._install_pane_keys(self.definition_view)

        # Toggle the highlighted rows (or the current row when none). Moved off
        # Space, which became play/pause (Issue #55).
        self._bind("curator.toggle_include", self.table, self._toggle_selected_rows)
        # The same verbs as the "Include/Exclude visible" buttons, so the two can
        # never disagree. Table-scoped so Ctrl+A still selects text in Search.
        self._bind("curator.include_visible", self.table, self._select_all)
        self._bind("curator.exclude_visible", self.table, self._deselect_all)
        # The "Add to Known Words" button's verb, which already decides the
        # direction and no-ops without a commit callback.
        self._bind("curator.mark_known", self.table, self._on_add_to_known)
        # Open the sentence editor for the focused word (F2 is Qt's edit key).
        self._bind("curator.edit_sentence", self.table, self._edit_focused_word)
        # What the arrow keys do, for a user who wants it on a left-hand key.
        self._bind("curator.next_word", self.table, lambda: self._move_focus(1))
        self._bind("curator.previous_word", self.table, lambda: self._move_focus(-1))
        # The preview panes' own buttons, by keyboard. Each key clicks its
        # button, so it is gated exactly as the click is: a disabled button
        # ignores click(), and a hidden reset button is a disabled one. A
        # control this run never built (manga, reading, an Anki deck, no
        # player or no picture) gets no key at all.
        if hasattr(self, "expand_prev_button"):
            self._bind("curator.expand_previous", self.table, self.expand_prev_button.click)
            self._bind("curator.expand_next", self.table, self.expand_next_button.click)
            self._bind("curator.reset_lines", self.table, self.expand_reset_button.click)
        if hasattr(self, "use_frame_button"):
            self._bind("curator.use_frame", self.table, self.use_frame_button.click)
            self._bind("curator.reset_frame", self.table, self.frame_reset_button.click)
        if hasattr(self, "clip_editor"):
            # The slider's double-click.
            self._bind("curator.reset_clip", self.table, self._reset_clip)
        # What a click on the neighbouring row of the sentence picker does.
        self._bind("curator.previous_sentence", self.table, lambda: self._step_sentence(-1))
        self._bind("curator.next_sentence", self.table, lambda: self._step_sentence(1))

        # Ctrl+Return (and the keypad's Ctrl+Enter): confirm the selection.
        # Fixed, not remappable. A bare Return can NOT be used here: this dialog
        # owns a Search field, and a Japanese input method commits a composition
        # with Return — the old window-scoped Return shortcut turned "accept this
        # kana" into "accept the entire review". Scoped to the dialog so it also
        # works from Search.
        primary_action_shortcut(self, self.accept)

    def _bind(self, action_id: str, owner: QWidget, slot: Callable[[], None]) -> None:
        """Scope ``action_id``'s key to ``owner``; nothing when the action is unbound."""
        key = self._keys[action_id]
        if not key.isEmpty():
            scoped_shortcut(owner, key, slot)

    def _move_focus(self, step: int) -> None:
        """Move the cursor ``step`` visible rows down (negative: up), as the arrow keys do.

        The selection flags are explicit because ``setCurrentCell`` derives them
        from the modifiers held at the time: with a Ctrl-bound key it would
        toggle rows into the highlight instead of moving it. Stops at either end
        like the arrows; with no focused row it starts at the first (or last)
        visible one.
        """
        rows = self._visible_rows()
        model = self.table.model()
        selection = self.table.selectionModel()
        if not rows or model is None or selection is None:
            return
        current = self.table.currentRow()
        if current in rows:
            position = rows.index(current) + step
            if not 0 <= position < len(rows):
                return
            target = rows[position]
        else:
            target = rows[0] if step > 0 else rows[-1]
        index = model.index(target, max(self.table.currentColumn(), 0))
        selection.setCurrentIndex(
            index,
            QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
        )
        self.table.scrollTo(index)

    def _focus_first_row(self) -> None:
        """Put the cursor and the highlight on the first visible word (A06).

        The same explicit selection flags :meth:`_move_focus` uses, never
        ``setCurrentCell``, whose flags follow whatever modifier keys happen to
        be held. Column 1 (the word), not the checkbox column.
        """
        rows = self._visible_rows()
        model = self.table.model()
        selection = self.table.selectionModel()
        if not rows or model is None or selection is None:
            return
        selection.setCurrentIndex(
            model.index(rows[0], 1),
            QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
        )

    def _toggle_play_pause(self) -> None:
        """The play/pause key: toggle player play/pause (no-op when the player pane is hidden,
        or while a season-curation source swap is still in flight). On an Anki-deck run it
        plays the focused card's own clip instead."""
        if self._playback_available() and hasattr(self, "player_widget") and self._chosen_episode_displayed():
            self.player_widget.toggle_play_pause()
        elif self._clip_audio is not None:
            self._play_focused_clip()

    def _play_clip(self) -> None:
        """The play-clip key: what the clip strip's play button does — play the
        trimmed window and stop, or stop a running preview. Unlike play/pause,
        which plays on from the line's start. On an Anki-deck run it plays the
        focused card's own clip, as play/pause does there."""
        if self._playback_available() and hasattr(self, "clip_editor"):
            self.clip_editor.toggle_play()
        elif self._clip_audio is not None:
            self._play_focused_clip()

    def _toggle_subtitles(self) -> None:
        """The subtitles key: the player's CC button, which exists only while the
        cue is drawn over a picture. getattr: tests substitute a bare QWidget
        for the player."""
        button = getattr(getattr(self, "player_widget", None), "subtitles_button", None)
        if button is not None and not button.isHidden():
            button.toggle()

    def _step_frame(self, direction: int) -> None:
        """The frame-step keys: the player's own steppers, which exist only with
        a picture. Gated like play/pause on the chosen episode being the one
        displayed (season curation)."""
        if (
            self._show_player
            and hasattr(self, "player_widget")
            and self.player_widget.video_surface_available
            and self._chosen_episode_displayed()
        ):
            self.player_widget.step_frame(direction)

    def _step_sentence(self, step: int) -> None:
        """Pick the sentence ``step`` rows away in the picker, as a click on it would.

        ``setCurrentRow`` fires ``currentRowChanged`` -> ``_on_candidate_chosen``,
        the click's own path. Stops at either end; nothing to pick from when the
        word has one sentence (the list is then empty and disabled). Nothing
        inside the row-focus debounce either: the list still holds the word the
        cursor left, and a pick there would drop that word's edits.
        """
        if not hasattr(self, "sentence_list") or self._candidate_list_index != self._pending_index:
            return
        if len(self._candidate_list_words) <= 1:
            return
        # Browsing changes only the visible page. Step from the actual pick
        # even when that page has no selected widget row.
        target = self._candidate_selected_index + step
        if 0 <= target < len(self._candidate_list_words):
            page_start = target // _SENTENCE_PAGE_SIZE * _SENTENCE_PAGE_SIZE
            if page_start != self._candidate_page_start:
                self._paint_candidate_page(page_start)
            self.sentence_list.setCurrentRow(target - page_start)

    # ------------------------------------------------------------------
    # Table helpers
    # ------------------------------------------------------------------

    def _make_font(self, size: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
        # Thin wrapper over the shared scale-aware helper so this dialog's
        # header/count labels track the global UI font scale. Computed at
        # construction; the dialog is modal and recreated each open, so it
        # picks up the current scale on next open (no live re-scaling needed).
        return make_scaled_font(size, weight)

    def _apply_data_surface(self) -> None:
        """(Re-)apply the shared data-surface configuration to the word table.

        Called a second time after each populate because re-enabling sorting
        resets the vertical header's resize mode to Interactive, which drops the
        shared Fixed row height.
        """
        configure_data_view(self.table, number_columns=(5, 6, 7, 8, POSITION_COLUMN))
        audio_header = self.table.horizontalHeaderItem(AUDIO_COLUMN)
        if audio_header is not None:
            audio_header.setTextAlignment(Qt.AlignmentFlag.AlignCenter)  # over its centred marks

    def _populate_table(self) -> None:
        """Synchronously fill smaller tables and stand-alone dialogs."""
        self._begin_table_population()
        for row, item in enumerate(self._words):
            self._populate_table_row(row, item)
        self._finish_table_population()

    def _begin_table_population(self) -> None:
        self.table.setSortingEnabled(False)
        self.table.blockSignals(True)
        self.table.setRowCount(len(self._words))
        self._audio_cells = {}

    def _populate_table_row(self, row: int, item: CurationItem) -> None:
        check_item = make_table_item("", CellRole.STATE)
        check_item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        initial_state = (
            Qt.CheckState.Unchecked
            if isinstance(item, LearningCandidate)
            and (
                item.curation_state == "rejected"
                or (item.curation_state == "pending" and OFFLINE_PHRASE_FLAG in item.review_flags)
            )
            else Qt.CheckState.Checked
        )
        check_item.setCheckState(initial_state)
        check_item.setData(Qt.ItemDataRole.UserRole, row)  # Store original index
        self.table.setItem(row, 0, check_item)

        if isinstance(item, LearningCandidate):
            self._populate_candidate_row(row, row, item)
        else:
            self._populate_word_row(row, row, item)

    def _finish_table_population(self) -> None:
        self.table.blockSignals(False)
        self.table.setSortingEnabled(True)

        # Re-apply AFTER sorting is re-enabled: re-enabling sorting resets the
        # vertical-header resize mode to Interactive, which drops the shared
        # Fixed row height. Re-applying here keeps it in effect.
        self._apply_data_surface()

        # A07: decided once, on the rows as they arrive.
        self._empty_columns = self._all_empty_columns()
        self._apply_empty_column_gate()

    def _populate_word_row(self, row: int, idx: int, word: TokenizedWord) -> None:
        """Populate one table row for a native ``TokenizedWord``."""
        shown = self._shown_line(idx)
        for column, text, tooltip, copy_text in self._pick_cell_values(word, shown, idx):
            self.table.setItem(
                row,
                column,
                self._make_readonly_item(text, tooltip=tooltip, copy_text=copy_text, japanese=True),
            )
        self._stamp_word_form(row, shown)
        self._stamp_media_cue(row, word.sentence)

        self._write_corpus_cells(row, idx, self._corpus_evidence[idx])

        occ = word.occurrence_count
        self.table.setItem(
            row,
            6,
            self._make_readonly_item(str(occ), role=CellRole.NUMBER, sort_value=float(occ)),
        )

        for column, text, sort_value in self._signal_cell_values(shown, original=word):
            self.table.setItem(
                row,
                column,
                self._make_readonly_item(text, role=CellRole.NUMBER, sort_value=sort_value),
            )

        for column, text, tooltip, copy_text in self._translation_cell_values(idx):
            self.table.setItem(row, column, self._make_readonly_item(text, tooltip=tooltip, copy_text=copy_text))

        text, sort_value, tooltip = self._audio_cell_value(word.expression_audio_available)
        audio_cell = self._make_readonly_item(text, role=CellRole.STATE, sort_value=sort_value, tooltip=tooltip)
        self.table.setItem(row, AUDIO_COLUMN, audio_cell)
        self._audio_cells[idx] = audio_cell

        for column, text, sort_value, episode in self._position_cell_values(word, shown):
            self.table.setItem(
                row,
                column,
                self._make_readonly_item(text, role=CellRole.NUMBER, sort_value=sort_value, tooltip=episode),
            )

        if self._has_learning_candidates:
            self.table.setItem(row, KIND_COLUMN, self._make_readonly_item("word", tooltip=self.tr("Native word")))
            method, details = self._native_enrichment_status(idx, word)
            matched = self._enrichment_review.enriched.get(idx) if self._enrichment_review is not None else None
            meaning = (matched.definition or matched.grammar_pattern or "-") if matched is not None else "-"
            self.table.setItem(row, MEANING_COLUMN, self._make_readonly_item(meaning, tooltip=meaning))
            self.table.setItem(row, METHOD_COLUMN, self._make_readonly_item(method, tooltip=details))

    def _populate_candidate_row(self, row: int, idx: int, candidate: LearningCandidate) -> None:
        """Populate one table row for a ``LearningCandidate``."""
        effective = self._effective_candidate(idx)
        n_occurrences = len(candidate.occurrences)
        for column, text, tooltip, copy_text in self._candidate_pick_cell_values(effective, n_occurrences):
            self.table.setItem(
                row,
                column,
                self._make_readonly_item(text, tooltip=tooltip, copy_text=copy_text, japanese=True),
            )
        self._stamp_candidate_form(row, effective)
        self._stamp_media_cue(row, effective.source_sentence or "")

        rank = effective.frequency_rank if effective.kind == "word" else None
        self.table.setItem(
            row,
            5,
            self._make_readonly_item(
                "-" if rank is None else str(rank),
                role=CellRole.NUMBER,
                sort_value=float("inf") if rank is None else float(rank),
            ),
        )

        occ_count = n_occurrences if n_occurrences > 0 else (1 if effective.source_sentence else 0)
        self.table.setItem(
            row,
            6,
            self._make_readonly_item(str(occ_count), role=CellRole.NUMBER, sort_value=float(occ_count)),
        )

        sentence_len = self._review_sentence_length(effective.source_sentence, effective.study_sentence)
        self.table.setItem(row, 7, self._make_readonly_item("-", role=CellRole.NUMBER, sort_value=float("inf")))
        self.table.setItem(
            row,
            8,
            self._make_readonly_item(str(sentence_len), role=CellRole.NUMBER, sort_value=float(sentence_len)),
        )

        for column, text, tooltip, copy_text in self._translation_cell_values(idx):
            self.table.setItem(row, column, self._make_readonly_item(text, tooltip=tooltip, copy_text=copy_text))

        self.table.setItem(
            row,
            AUDIO_COLUMN,
            self._make_readonly_item(
                "-",
                role=CellRole.STATE,
                sort_value=float("inf"),
                tooltip=self.tr("Not applicable for phrase or candidate rows"),
            ),
        )

        pos_label, pos_sort, pos_tip = self._candidate_position_value(effective)
        self.table.setItem(
            row,
            POSITION_COLUMN,
            self._make_readonly_item(pos_label, role=CellRole.NUMBER, sort_value=pos_sort, tooltip=pos_tip),
        )

        for column, text, tooltip, copy_text in self._candidate_extra_cell_values(effective):
            self.table.setItem(row, column, self._make_readonly_item(text, tooltip=tooltip, copy_text=copy_text))

    def _candidate_pick_cell_values(
        self, candidate: LearningCandidate, n_occurrences: int
    ) -> tuple[tuple[int, str, str, str], ...]:
        sentence = candidate.study_sentence or candidate.source_sentence or ""
        excerpt = self._media_review_excerpt(candidate, sentence)
        if candidate.study_sentence:
            tooltip = self.tr("Study sentence") + ": " + sentence
        elif excerpt:
            tooltip = self._excerpt_tooltip(excerpt, sentence)
        elif self._media_enrichment_view and sentence:
            original = self._candidate_full_cue(candidate)
            tooltip = (
                self._excerpt_tooltip(sentence, original) if sentence != original else self._full_cue_context(original)
            )
        else:
            tooltip = self._sentence_tooltip(sentence, n_occurrences)
        surface = candidate.surface or candidate.canonical_expression
        return (
            (1, candidate.canonical_expression, candidate.canonical_expression, candidate.canonical_expression),
            (2, surface, surface, surface),
            (3, "", "", ""),
            (
                4,
                (
                    (f"{excerpt}  ({n_occurrences})" if n_occurrences > 1 else excerpt)
                    if excerpt
                    else self._sentence_display(sentence, n_occurrences)
                ),
                tooltip,
                sentence,
            ),
        )

    def _candidate_position_value(self, candidate: LearningCandidate) -> tuple[str, float, str | None]:
        start = candidate.cue_start
        timestamp = format_cue_timestamp(start) if start is not None and isfinite(start) else ""
        tip = candidate.episode or candidate.source
        if self._media_enrichment_view and (summary := self._cue_range_text(start, candidate.cue_end)):
            tip = "\n".join(part for part in (summary, tip) if part)
        if timestamp and candidate.cue_start is not None:
            return timestamp, float(candidate.cue_start), tip
        if self._enrichment_review is not None:
            # Show the document, not the opaque provider/selection identifier.
            label = candidate.episode or (Path(candidate.source).name if candidate.source else "")
        else:
            label = candidate.sentence_id or candidate.episode or ""
        return label or "-", float("inf"), tip

    def _native_enrichment_status(self, idx: int, word: TokenizedWord) -> tuple[str, str]:
        review = self._enrichment_review
        if review is None:
            return "native", self.tr("Native morphological extraction")
        status = [self.tr("Selected word")]
        if self._native_study_choices.get(idx) == "manual":
            status.append(self.tr("Edited study sentence"))
        elif idx in review.needing_example:
            status.append(self.tr("Needs example"))
        elif word.study_sentence and word.study_sentence_source == "ai" and not self._native_prefers_original(idx):
            status.append(
                self.tr("Needs review") if word.study_sentence_needs_review else self.tr("Repaired study example")
            )
        if idx in review.enriched:
            status.append(self.tr("Pattern found"))
        elif idx in review.no_discovery:
            status.append(self.tr("No pattern found"))
        return " · ".join(status), "\n".join(status)

    def _candidate_extra_cell_values(self, candidate: LearningCandidate) -> tuple[tuple[int, str, str, str], ...]:
        kind_tip_parts = [f"Kind: {candidate.kind}"]
        if candidate.cefr:
            kind_tip_parts.append(f"CEFR: {candidate.cefr}")
        kind_tip = "\n".join(kind_tip_parts)

        meaning_full = candidate.definition or candidate.grammar_pattern or ""
        meaning_display = meaning_full if len(meaning_full) <= 45 else meaning_full[:42] + "..."
        if not meaning_display:
            meaning_display = "-"

        flags = sorted(candidate.review_flags)
        if OFFLINE_PHRASE_FLAG in candidate.review_flags:
            method_display = self.tr("Offline phrase")
            method_tip_lines = [method_display, *self._candidate_review_notices(candidate)]
        elif self._enrichment_review is not None:
            label = self.tr("AI discovery")
            notices = self._candidate_review_notices(candidate)
            method_display = f"{label} · {self.tr('Needs review')}" if notices else label
            method_tip_lines = [method_display, *notices]
        else:
            method_display = f"{candidate.extraction_method} · ⚑ {len(flags)}" if flags else candidate.extraction_method
            method_tip_lines = [f"Method: {candidate.extraction_method}"]
            if candidate.source:
                method_tip_lines.append(f"Source: {candidate.source}")
            if flags:
                method_tip_lines.append(f"Flags: {', '.join(flags)}")
        method_tip = "\n".join(method_tip_lines)

        return (
            (KIND_COLUMN, candidate.kind, kind_tip, candidate.kind),
            (MEANING_COLUMN, meaning_display, meaning_full or "-", meaning_full),
            (METHOD_COLUMN, method_display, method_tip, method_display),
        )

    def _stamp_candidate_form(self, row: int, candidate: LearningCandidate) -> None:
        cell = self.table.item(row, 1)
        if cell is not None:
            surface = candidate.surface
            cell.setData(_FORM_ROLE, surface if surface and surface != candidate.canonical_expression else "")

    def _repaint_candidate_row(self, idx: int) -> None:
        """Repaint ``idx``'s row from staged ``CandidateEdit`` / occurrence choice."""
        item = self._words[idx]
        if not isinstance(item, LearningCandidate):
            return
        row = self._visual_row_for_index(idx)
        if row is None:
            return
        sorting = self.table.isSortingEnabled()
        with QSignalBlocker(self.table):
            self.table.setSortingEnabled(False)
            try:
                self._write_candidate_row(row, idx)
            finally:
                if sorting:
                    self.table.setSortingEnabled(True)
                    self._apply_data_surface()
        self._refresh_summary()
        self._refresh_chosen_sentence()

    def _write_candidate_row(self, row: int, idx: int) -> None:
        """Shared repaint body while sorting and change notifications are suspended."""
        item = self._words[idx]
        assert isinstance(item, LearningCandidate)
        effective = self._effective_candidate(idx)
        n_occurrences = len(item.occurrences)
        for column, text, tooltip, copy_text in self._candidate_pick_cell_values(effective, n_occurrences):
            cell = self.table.item(row, column)
            if cell is not None:
                update_table_item(cell, text, tooltip=tooltip, copy_text=copy_text)
        self._stamp_candidate_form(row, effective)
        self._stamp_media_cue(row, effective.source_sentence or "")
        sentence_len = self._review_sentence_length(effective.source_sentence, effective.study_sentence)
        len_cell = self.table.item(row, 8)
        if len_cell is not None:
            update_table_item(len_cell, str(sentence_len), sort_value=float(sentence_len))
        for column, text, tooltip, copy_text in self._translation_cell_values(idx):
            cell = self.table.item(row, column)
            if cell is not None:
                update_table_item(cell, text, tooltip=tooltip, copy_text=copy_text)
        pos_label, pos_sort, pos_tip = self._candidate_position_value(effective)
        pos_cell = self.table.item(row, POSITION_COLUMN)
        if pos_cell is not None:
            update_table_item(pos_cell, pos_label, sort_value=pos_sort, tooltip=pos_tip)
        for column, text, tooltip, copy_text in self._candidate_extra_cell_values(effective):
            cell = self.table.item(row, column)
            if cell is not None:
                update_table_item(cell, text, tooltip=tooltip, copy_text=copy_text)

    def _make_readonly_item(
        self,
        text: str,
        *,
        role: CellRole = CellRole.TEXT,
        sort_value: float | str | None = None,
        tooltip: str | None = None,
        copy_text: str | None = None,
        japanese: bool = False,
    ) -> QTableWidgetItem:
        """Build a non-editable cell on the shared data-surface contract.

        ``japanese`` gives the cell the mined language's face and nothing else:
        an item font carrying no size resolves against the view's own, so kanji
        take Japanese rather than Chinese glyph shapes while the row stays
        exactly as tall as the shared data-surface rule made it. No cell may pin
        a size — the density is what makes this table scannable.
        """
        item = make_table_item(text, role, sort_value=sort_value, copy_text=copy_text, tooltip=tooltip)
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        if japanese:
            item.setFont(self._table_content_font)
        return item

    def _write_corpus_cells(self, row: int, idx: int, evidence: CorpusEvidence) -> None:
        """Show and filter on the same local values, never an AI estimate."""
        self._corpus_evidence[idx] = evidence
        rank = evidence.rank
        unknown = self.tr("Unknown")
        rank_text = str(rank) if rank is not None else unknown if self._has_corpus_ranks else "-"
        rank_tip = ", ".join(evidence.rank_sources) or self.tr("Corpus source unknown")
        rank_sort = float("inf") if rank is None else float(rank)
        rank_cell = self.table.item(row, 5)
        if rank_cell is None:
            self.table.setItem(
                row,
                5,
                self._make_readonly_item(rank_text, role=CellRole.NUMBER, sort_value=rank_sort, tooltip=rank_tip),
            )
        else:
            update_table_item(rank_cell, rank_text, sort_value=rank_sort, tooltip=rank_tip)

        column = self._corpus_level_column
        if column is not None:
            level_text = evidence.level_label or unknown
            level_tip = "\n".join(f"{level}: {source}" for level, source in evidence.levels) or self.tr(
                "No explicit CEFR label from the loaded corpus."
            )
            level_cell = self.table.item(row, column)
            if level_cell is None:
                self.table.setItem(row, column, self._make_readonly_item(level_text, tooltip=level_tip))
            else:
                update_table_item(level_cell, level_text, tooltip=level_tip)

    def _review_sentence_length(self, source: str | None, study: str | None) -> int:
        """Count what the relevant column header describes, never the display excerpt."""
        return len((source if self._media_enrichment_view else study or source) or "")

    def _signal_cell_values(
        self, chosen: TokenizedWord, *, original: TokenizedWord | None = None
    ) -> tuple[tuple[int, str, float], ...]:
        """``(column, text, sort_value)`` for the two sentence-signal columns.

        Both describe the sentence, so both move with the picked variant --
        which is why they are one spec shared by :meth:`_populate_table` and
        :meth:`_apply_pick_to_row`, the way :meth:`_pick_cell_values` is for the
        columns beside them. They are not part of that spec because these two
        sort numerically and it carries no sort key.

        ``line_unknown_count`` 0 means "not computed", so it prints "-" and
        sorts last exactly like an unranked Freq. Rank: a 0 sorting above a real
        1 would read as better-than-i+1.

        A line-expanded row keeps its own line's unknown count -- the merged
        text spans cues whose lemma sets this dialog never sees -- while the
        length follows the pick, except in Media Enrichment where the
        column explicitly measures the source cue before any study edit.
        """
        unknowns = chosen.line_unknown_count
        length = self._review_sentence_length((original or chosen).sentence, chosen.sentence)
        return (
            (7, "-" if unknowns <= 0 else str(unknowns), float("inf") if unknowns <= 0 else float(unknowns)),
            (8, str(length), float(length)),
        )

    def _position_cell_values(
        self, word: TokenizedWord, chosen: TokenizedWord
    ) -> tuple[tuple[int, str, float, str | None], ...]:
        """``(column, text, sort_value, tooltip)`` for the Position column.

        One spec for :meth:`_populate_table` and :meth:`_apply_pick_to_row`, like
        :meth:`_signal_cell_values` beside it — a sentence PICK is another line
        and therefore another position, so the cell has to move with it.

        Falls back to ``word`` when ``chosen`` carries no label. That is the
        sentence EDIT path: the editor hands back a freshly parsed token the
        processor never stamped, and an edit does not move the word off its own
        cue, so blanking the cell would lose the one fact this column exists to
        show. (Unlike Freq. Rank, which legitimately prints "-" there.)

        The tooltip names the episode on a season row, where one table pools
        several videos and a bare timestamp is ambiguous. The sort key stays the
        raw seconds: across episodes that groups "the first five minutes of
        every episode", which is the only thing a cross-episode time sort can
        mean, and the tooltip is what tells the rows apart.

        An unstamped word — the plain-ctor path, with no run behind it — prints
        "-" and carries ``inf`` so it sorts last ascending, exactly like an
        unranked Freq. Rank.
        """
        source = chosen if chosen.position_label else word
        label = source.position_label
        video = source.video_file
        tooltip = video.name if video is not None else None
        if self._media_enrichment_view and (summary := self._cue_range_text(word.start_time, word.end_time)):
            label = format_cue_timestamp(word.start_time)
            tooltip = "\n".join(part for part in (summary, tooltip) if part)
            source = word
        return (
            (
                POSITION_COLUMN,
                label or "-",
                float(source.start_time) if label else float("inf"),
                tooltip,
            ),
        )

    def _audio_cell_value(self, state: bool | None) -> tuple[str, float, str]:
        """``(text, sort_value, tooltip)`` for one Audio cell.

        A bare triple, NOT the ``(column, …)`` tuple-of-tuples the neighbouring
        specs use: those cover several columns each, this covers exactly one,
        and reusing the shape here would put a four-field tuple next to
        :meth:`_translation_cell_values`' four-field tuple with the third and
        fourth fields meaning different things.

        One spec shared by :meth:`_populate_table` and
        :meth:`set_expression_audio_state`, so a cell the prefetch repaints
        cannot drift from one the initial probe painted.

        Three states, one glyph each, sorted found-first ascending; an unknown
        carries ``inf`` so it sits last exactly like an unranked Freq. Rank. A
        glyph says nothing on its own, so every cell also carries the sentence
        the header tooltip abbreviates.
        """
        if state is True:
            return ("✓", 0.0, self.tr("Pronunciation audio found"))
        if state is False:
            return ("✗", 1.0, self.tr("No pronunciation audio found"))
        return ("-", float("inf"), self.tr("Not checked yet"))

    def _enrichment_translation_cell(
        self,
        text: str,
        *,
        is_cue: bool = False,
        is_study: bool = False,
    ) -> tuple[tuple[int, str, str, str], ...]:
        if not text.strip() and self._expect_enrichment_translation:
            tooltip = (
                self.tr("No translation is available for the full source cue.")
                if is_cue
                else self.tr("No translation is available for this exact example.")
            )
            return ((TRANSLATION_COLUMN, self.tr("Not translated"), tooltip, ""),)
        displayed = text
        tooltip = tr_format(self.tr("Full source cue translation: %1"), text) if is_cue and text else text
        if self._media_enrichment_view and is_study and text:
            displayed = tr_format(self.tr("Study: %1"), text)
            tooltip = tr_format(self.tr("Study sentence translation: %1"), text)
        return ((TRANSLATION_COLUMN, self._sentence_display(displayed, 1), tooltip, text),)

    def _audio_state(self, idx: int) -> bool | None:
        """The Audio cell's state for ``idx``: unknown once an edit mines another word.

        The probe and the prefetch both checked the original word.
        """
        word = self._words[idx]
        if not isinstance(word, TokenizedWord):
            return None
        edit = self._sentence_edits.get(idx)
        if edit is not None and edit.mined_form != word.mined_form:
            return None
        return word.expression_audio_available

    def _translation_cell_values(self, idx: int) -> tuple[tuple[int, str, str, str], ...]:
        """``(column, text, tooltip, copy_text)`` for the Translation column.

        Computed from the media context's secondary cues with the same
        ``SecondaryCues.match`` the processor stamps onto the card, over the
        window the row currently shows: the chosen sentence variant, widened
        by any active line expansion. Reads the chosen variant off ``_chosen``
        rather than taking it as an argument because ``_apply_expansion``
        repaints through a display copy whose sentence is already merged, and
        the cue lookup needs the real one. Empty text when the run has no
        second track, which is also when the column is hidden.

        Season curation: the variant's own episode's track, resolved like
        ``_expansion_entries``; an episode not resolved yet shows an empty cell
        until ``_repaint_translation_cells`` runs for it.
        """
        item = self._words[idx]
        if isinstance(item, LearningCandidate):
            effective = self._effective_candidate(idx)
            if effective.study_sentence and effective.study_sentence != effective.source_sentence:
                return self._enrichment_translation_cell(effective.study_translation or "", is_study=True)
            if effective.sentence_translation:
                return self._enrichment_translation_cell(
                    effective.sentence_translation,
                    is_cue=self._media_enrichment_view,
                )
            ctx = self._media_context
            if ctx is None or not self._has_translations or effective.cue_start is None or effective.cue_end is None:
                return self._enrichment_translation_cell("")
            video = self._candidate_video_file(effective)
            active = ctx if video is None or ctx.video_file == video else self._media_ctx_cache.get(video)
            if active is None or not active.secondary_entries:
                return self._enrichment_translation_cell("")
            text = active.secondary_cues.match(effective.cue_start, effective.cue_end, offset=active.secondary_offset)
            return self._enrichment_translation_cell(text, is_cue=self._media_enrichment_view)

        if self._enrichment_review is not None:
            # A source translation must never be shown as the translation of
            # a different (possibly AI-generated) study sentence.
            study = self._native_study_sentence(idx, item)
            use_study = bool(study and study != item.sentence)
            text = item.study_translation_for(study) if use_study else item.sentence_translation
            return self._enrichment_translation_cell(
                text, is_cue=self._media_enrichment_view and not use_study, is_study=use_study
            )
        ctx = self._media_context
        if ctx is None or not self._has_translations:
            return ((TRANSLATION_COLUMN, "", "", ""),)
        chosen = self._chosen.get(idx, item)
        if self._is_generated_example(chosen):
            return ((TRANSLATION_COLUMN, "", "", ""),)
        video = chosen.video_file or ctx.video_file
        active = ctx if video is None or ctx.video_file == video else self._media_ctx_cache.get(video)
        if active is None or not active.secondary_entries:
            return ((TRANSLATION_COLUMN, "", "", ""),)
        window = self._expanded_window(chosen, idx)
        start, end = (window.start, window.end) if window is not None else (chosen.start_time, chosen.end_time)
        text = active.secondary_cues.match(start, end, offset=active.secondary_offset)
        return ((TRANSLATION_COLUMN, self._sentence_display(text, 1), text, text),)

    def _timed_example_preview(self, word: TokenizedWord, idx: int) -> str | None:
        if self._enrichment_review is not None:
            return self._native_study_sentence(idx, word) or word.sentence
        language = self._timed_source_language
        if (
            language is None
            or word.example_is_generated
            or word.sentence_edit is not None
            or idx in self._sentence_edits
            or self._line_expansions.get(idx, (0, 0)) != (0, 0)
        ):
            # Never reinterpret explicit edits/merged cue windows. They stay
            # under the user's control on the original curator path.
            return word.sentence
        from anki_miner.services.enrichment.example_selection import timed_source_preview

        return timed_source_preview(word, language)

    def _pick_cell_values(
        self, word: TokenizedWord, chosen: TokenizedWord, idx: int
    ) -> tuple[tuple[int, str, str, str], ...]:
        """``(column, text, tooltip, copy_text)`` for every cell the pick decides.

        The single source of the row's display formulas: :meth:`_populate_table`
        builds cells from it and :meth:`_apply_pick_to_row` repaints cells from
        it, so the two can't drift.

        ``word`` is the primary occurrence — it owns ``sentence_candidates``, so
        the "(N)" badge is counted off it. ``chosen`` is the variant the user
        picked under "Sentences" (``word`` itself until they pick one), and every
        value the row prints comes off it: ``_swap_word_to_line`` rebuilds
        ``surface`` per candidate line, and for surface-mined POS (nouns)
        ``mined_form`` IS the surface, so both move with the pick.

        Column 3 prints ``expression_reading`` (the card's reading) and falls
        back to ``reading``; it follows the chosen variant like columns 1, 2 and
        4 so the row never goes half stale (Issue #108).
        """
        shown_reading = chosen.expression_reading or chosen.reading
        locked_source = self._enrichment_review is not None
        has_locked_alternatives = locked_source and len(word.sentence_candidates) > 1
        n_candidates = 0 if locked_source else len(word.sentence_candidates)
        preview = self._timed_example_preview(chosen, idx)
        excerpt = self._media_review_excerpt(chosen, preview) if preview and idx not in self._sentence_edits else None
        if preview is None:
            display = self.tr("No complete example yet")
        else:
            display = excerpt or self._sentence_display(preview, n_candidates)
        if excerpt:
            tooltip = self._excerpt_tooltip(excerpt, chosen.sentence)
        elif self._media_enrichment_view and preview == chosen.sentence and preview:
            tooltip = self._full_cue_context(chosen.sentence)
        else:
            tooltip = (
                self._sentence_tooltip(chosen.sentence, n_candidates)
                if preview == chosen.sentence
                else tr_format(self.tr("Source context (original cue): %1"), chosen.sentence)
            )
        if has_locked_alternatives:
            tooltip += "\n\n" + self.tr("Choose a different source in Word Curation before running AI Enrichment.")
        return (
            # Word (mined) — what becomes the Anki Expression (source-orthography
            # dictionary form for verbs/adjectives, surface for nouns).
            (1, chosen.mined_form, chosen.mined_form, chosen.mined_form),
            # Form in text — the raw surface as it appeared.
            (2, chosen.surface, chosen.surface, chosen.surface),
            # Reading: the one the card will carry (folded, overridden
            # expression_reading), else the token's own for languages that set
            # none (A14). The raw token reading of an inflected form (キ for
            # 来た) is not what the card shows.
            (3, shown_reading, shown_reading, shown_reading),
            # Sentence, truncated for the cell but copied and hovered in full.
            # A trailing "(N)" flags words with N alternative example sentences.
            (
                4,
                display,
                tooltip,
                (preview or chosen.sentence) if locked_source else chosen.sentence,
            ),
        )

    def _stamp_media_cue(self, row: int, source: str) -> None:
        if self._media_enrichment_view and (cell := self.table.item(row, 4)) is not None:
            cell.setData(_MEDIA_CUE_ROLE, source)

    def _stamp_word_form(self, row: int, chosen: TokenizedWord) -> None:
        """Give the Word cell the text form the delegate shows when it differs (D5)."""
        cell = self.table.item(row, 1)
        if cell is not None:
            cell.setData(_FORM_ROLE, chosen.surface if chosen.surface != chosen.mined_form else "")

    @staticmethod
    def _sentence_display(sentence: str, n_candidates: int) -> str:
        """Truncated sentence for the table cell, with a candidate-count badge."""
        display = sentence if len(sentence) <= 50 else sentence[:47] + "..."
        return f"{display}  ({n_candidates})" if n_candidates > 1 else display

    def _sentence_tooltip(self, sentence: str, n_candidates: int) -> str:
        """Full sentence tooltip, hinting at the picker when alternatives exist."""
        if n_candidates > 1:
            return tr_format(
                self.tr("%1\n\n(%2 example sentences to pick from — focus the row, then choose one under “Sentences”)"),
                sentence,
                n_candidates,
            )
        return sentence

    # ------------------------------------------------------------------
    # Signal handlers — checkboxes and search
    # ------------------------------------------------------------------

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        """Called when any table item changes (e.g. checkbox toggled)."""
        if item.column() == 0:
            self._remember_corpus_selection(item)
            self._refresh_summary()

    def _remember_corpus_selection(self, item: QTableWidgetItem) -> None:
        index = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(index, int) and index in self._corpus_evidence:
            if item.checkState() == Qt.CheckState.Checked:
                self._explicit_corpus_includes.add(index)
            else:
                self._explicit_corpus_includes.discard(index)

    def _corpus_selection_eligible(self, index: int) -> bool:
        return index not in self._corpus_outside or index in self._explicit_corpus_includes

    def _on_search_changed(self, _text: str) -> None:
        """Restart the debounce timer on each keystroke.

        The actual row-visibility update runs in :meth:`_apply_search` after
        the 150 ms single-shot timer fires, so rapid typing collapses into one
        pass over the table instead of one per character.
        """
        self._search_debounce_timer.start()

    def _toggle_word_families(self, checked: bool) -> None:
        if not checked:
            self._leave_word_family_view()
            self.word_family_status.hide()
            self.word_family_bundled_button.hide()
            return
        self._load_word_families()

    def _load_word_families(self, *, bundled: bool = False) -> None:
        rows = self._word_family_input_rows()
        order = tuple(index for index, _ in rows)
        index_path = self._word_family_index_path
        if index_path is None:
            return
        with QSignalBlocker(self.word_family_toggle):
            self.word_family_toggle.setChecked(True)
        self.word_family_toggle.setEnabled(False)
        self.word_family_bundled_button.hide()
        self._show_word_family_status(self.tr("Loading local German word families…"))
        cached = self._word_family_index
        cached_groups = self._word_family_rows if order == self._word_family_input_order else None

        def load_and_group() -> _WordFamilyLoadResult:
            from anki_miner.services.reading.word_families import group_word_families
            from anki_miner.services.reading.word_family_resource import (
                bundled_german_word_family_index_path,
                load_local_word_family_index,
            )

            bundle = bundled_german_word_family_index_path()
            path = None
            try:
                path = bundle if bundled else index_path()
                snapshot = load_local_word_family_index(path, cached)
            except FileNotFoundError:
                return _WordFamilyLoadResult(issue="missing", can_fallback=path is not None and path != bundle)
            except (OSError, ValueError):
                logger.warning("Cannot read the local German word-family index", exc_info=True)
                return _WordFamilyLoadResult(issue="invalid", can_fallback=path is not None and path != bundle)
            groups = (
                cached_groups
                if snapshot is cached and cached_groups is not None
                else group_word_families(rows, snapshot.index)
            )
            return _WordFamilyLoadResult(snapshot, groups)

        def on_done(result: object) -> None:
            if self._closing:
                return
            assert isinstance(result, _WordFamilyLoadResult)
            self.word_family_toggle.setEnabled(True)
            if result.issue is not None:
                status = (
                    self.tr("No local German word-family index found. See the Wortfamilien setup guide.")
                    if result.issue == "missing"
                    else self.tr("The local word-family index could not be read. Check the Wortfamilien setup guide.")
                )
                self._word_families_unavailable(status)
                self.word_family_bundled_button.setVisible(result.can_fallback)
                return
            self._word_family_index = result.snapshot
            # The normal header can still be sorted while the worker runs.
            # Use that final order for both families and unanchored rows.
            if order != tuple(idx for idx, _ in self._word_family_input_rows()):
                self._word_family_rows = None
                self._load_word_families(bundled=bundled)
                return
            self._word_family_input_order = order
            self._word_family_rows = result.groups
            self._apply_word_family_view(result.groups, bundled=bundled)

        def on_error(message: str) -> None:
            if self._closing:
                return
            logger.warning("Cannot load German word families: %s", message)
            self.word_family_toggle.setEnabled(True)
            self._word_families_unavailable(
                self.tr("The local word-family index could not be read. Check the Wortfamilien setup guide.")
            )

        run_off_thread(self, load_and_group, on_done, on_error)

    def _word_family_input_rows(self) -> tuple[tuple[int, TokenizedWord], ...]:
        # Iterate all table rows, not just the rows visible under Search.
        rows: list[tuple[int, TokenizedWord]] = []
        for row in range(self.table.rowCount()):
            index = self._index_for_row(row)
            if index is not None and isinstance(word := self._words[index], TokenizedWord):
                rows.append((index, word))
        return tuple(rows)

    def _show_word_family_status(self, message: str) -> None:
        self.word_family_status.setText(message)
        self.word_family_status.show()

    def _word_families_unavailable(self, message: str) -> None:
        self.word_family_toggle.setChecked(False)
        self._show_word_family_status(message)

    def _apply_word_family_view(self, ordered: tuple[WordFamilyRow, ...], *, bundled: bool = False) -> None:
        if not any(result.kind != "ungrouped" for result in ordered):
            self._word_families_unavailable(
                self.tr("The bundled index found no supported word families in this review.")
                if bundled
                else self.tr("No supported word families in this review.")
            )
            return
        header = self.table.horizontalHeader()
        assert header is not None
        self._word_family_sort = (header.sortIndicatorSection(), header.sortIndicatorOrder())
        self._word_family_column = column = self.table.columnCount()
        ranks = {result.row_index: (rank, result) for rank, result in enumerate(ordered)}
        focus_index = self._index_for_row(self.table.currentRow())
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        try:
            self.table.insertColumn(column)
            self.table.setHorizontalHeaderItem(column, QTableWidgetItem(self.tr("Word family")))
            for row in range(self.table.rowCount()):
                index = self._index_for_row(row)
                if index is None:
                    continue
                self._word_family_export_order[index] = row
                rank, result = ranks.get(index, (len(ranks) + row, None))
                text, tooltip = self._word_family_cell(result)
                self.table.setItem(row, column, self._make_readonly_item(text, tooltip=tooltip, sort_value=rank))
            header.moveSection(header.visualIndex(column), header.visualIndex(1) + 1)
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
            header.resizeSection(column, self.fontMetrics().horizontalAdvance(self.tr("Form-related only")) * 2)
            # Keep ordinary sorting one click away (uncheck the option).
            # While grouped, only the backend's stable row order applies.
            header.setSectionsClickable(False)
            # setSortingEnabled(True) sorts by this indicator; sortItems()
            # here would perform the same Python-backed sort twice.
            header.setSortIndicator(column, Qt.SortOrder.AscendingOrder)
        finally:
            self.table.setSortingEnabled(True)
            self.table.blockSignals(False)
        self._apply_data_surface()
        self._apply_search()
        self._scroll_to_word_family_focus(focus_index)
        self._show_word_family_status(
            self.tr("Using the bundled index. Selection and card order are unchanged.")
            if bundled
            else self.tr("Based on originally mined words. Selection and card order are unchanged.")
        )

    def _word_family_cell(self, result: WordFamilyRow | None) -> tuple[str, str]:
        if result is None or result.kind == "ungrouped":
            text = self.tr("Ungrouped")
        else:
            kind = {
                "base": self.tr("Base"),
                "relative": self.tr("Related word"),
                "compound": self.tr("Compound"),
                "form_related": self.tr("Form-related only"),
            }[result.kind]
            text = tr_format(self.tr("%1 — %2"), result.family_label, kind) if result.family_label else kind
        tooltip = [text]
        if result is not None:
            if result.explanation:
                tooltip.append(result.explanation)
            tooltip.extend(result.sources)
            if result.source_example:
                example = tr_format(self.tr("Source example: %1"), " ".join(result.source_example.split()))
                text = tr_format(self.tr("%1 — %2"), text, example)
                tooltip.append(example)
        return text, "<br>".join(html.escape(line) for line in tooltip)

    def _leave_word_family_view(self) -> None:
        column, sort = self._word_family_column, self._word_family_sort
        if column is None or sort is None:
            return
        focus_index = self._index_for_row(self.table.currentRow())
        from_family_column = self.table.currentColumn() == column
        header = self.table.horizontalHeader()
        assert header is not None
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        try:
            # Restore the previous row sequence before applying the normal sort:
            # equal keys otherwise inherit the temporary grouped order.
            for row in range(self.table.rowCount()):
                item, index = self.table.item(row, column), self._index_for_row(row)
                if item is not None and index is not None:
                    item.setData(SORT_ROLE, self._word_family_export_order[index])
            self.table.sortItems(column, Qt.SortOrder.AscendingOrder)
            self.table.removeColumn(column)
            header.setSortIndicator(*sort)
            header.setSectionsClickable(True)
            if from_family_column and focus_index is not None:
                focus_row = self._visual_row_for_index(focus_index)
                if focus_row is not None:
                    self.table.setCurrentCell(focus_row, 1, QItemSelectionModel.SelectionFlag.NoUpdate)
        finally:
            self.table.setSortingEnabled(True)
            self.table.blockSignals(False)
        self._word_family_column = None
        self._word_family_sort = None
        self._word_family_export_order.clear()
        self._apply_data_surface()
        self._apply_search()
        self._scroll_to_word_family_focus(focus_index)

    def _scroll_to_word_family_focus(self, index: int | None) -> None:
        if index is None:
            return
        row = self._visual_row_for_index(index)
        if row is not None and not self.table.isRowHidden(row):
            anchor = self.table.item(row, 1)
            if anchor is not None:
                self.table.scrollToItem(anchor, QAbstractItemView.ScrollHint.EnsureVisible)

    def _apply_search(self) -> None:
        """Filter visible rows based on the current search input text.

        Reads :attr:`search_input` directly (not the signal argument) so this
        method can be called both by the debounce timer and directly in tests.
        """
        text = self.search_input.text()
        text_lower = text.lower()
        bounds = self.corpus_filters.bounds() if self.corpus_filters is not None else CorpusBounds()
        self._corpus_outside = (
            {index for index, evidence in self._corpus_evidence.items() if not bounds.accepts(evidence)}
            if bounds.active
            else set()
        )
        # Resolve the columns once; read full COPY_ROLE text for truncated cells.
        columns = (
            (
                (1, 2, 3, 4)
                + ((TRANSLATION_COLUMN,) if self._has_translations else ())
                + ((KIND_COLUMN, MEANING_COLUMN, METHOD_COLUMN) if self._has_learning_candidates else ())
                + ((self._corpus_level_column,) if self._corpus_level_column is not None else ())
            )
            if text_lower
            else ()
        )
        visible_rows: list[int] = []
        for row in range(self.table.rowCount()):
            eligible = True
            if self._corpus_outside:
                check = self.table.item(row, 0)
                index = check.data(Qt.ItemDataRole.UserRole) if check is not None else None
                eligible = not (isinstance(index, int) and index in self._corpus_outside)
            visible = eligible and not text_lower
            if eligible and text_lower:
                for col in columns:
                    cell = self.table.item(row, col)
                    value = (
                        cell.data(COPY_ROLE)
                        if cell and col in (4, TRANSLATION_COLUMN, MEANING_COLUMN)
                        else cell.text() if cell else ""
                    )
                    if text_lower in str(value).lower():
                        visible = True
                        break
                    if (
                        col == 4
                        and self._media_enrichment_view
                        and cell is not None
                        and text_lower in str(cell.data(_MEDIA_CUE_ROLE) or "").lower()
                    ):
                        visible = True
                        break
            if self.table.isRowHidden(row) == visible:
                self.table.setRowHidden(row, not visible)
            if visible:
                visible_rows.append(row)

        if self._enrichment_review is not None:
            current = self.table.currentRow()
            if current < 0 or self.table.isRowHidden(current):
                if not visible_rows:
                    with QSignalBlocker(self.table):
                        self.table.setCurrentCell(-1, -1)
                    self._clear_enrichment_focus()
                else:
                    # Move only the cursor. Refresh once from the same visibility
                    # snapshot rather than rescanning through the cursor signal.
                    with QSignalBlocker(self.table):
                        self.table.setCurrentCell(visible_rows[0], 1, QItemSelectionModel.SelectionFlag.NoUpdate)
                    self._on_row_focus_changed(visible_rows=visible_rows)
                    return

        self._refresh_summary(visible_rows)

    def _clear_enrichment_focus(self) -> None:
        """Invalidate the old panes and any queued lookup when no result is visible."""
        self._focus_timer.stop()
        self._pending_word = None
        self._pending_index = None
        self._candidate_list_index = None
        self._definition_index = None
        self._preview_request_gen += 1
        self._lookup_gen += 1
        self._pending_lookup = None
        self._shown_definition = None
        self._refresh_chosen_sentence()
        self.sentence_list.hide()
        self.sentence_pager.hide()
        self._set_sentence_pane_count(0)
        if hasattr(self, "definition_view"):
            self.definition_view.clear()

    # ------------------------------------------------------------------
    # Signal handlers — row focus → player + dictionary
    # ------------------------------------------------------------------

    def _on_row_focus_changed(self, *, visible_rows: list[int] | None = None) -> None:
        """Handle a cursor or highlight change — refresh the summary, debounce the panes.

        The target/position summary is pure string work, so it updates immediately:
        on the app's most keyboard-driven screen it must answer the arrow key, not
        the debounce timer. Only the expensive panes (player seek, page decode,
        dictionary lookup) go through the timer.

        MUST NOT read or write checkbox state; checkbox changes are handled by
        _on_item_changed (itemChanged signal) and kept independent.
        """
        self._refresh_summary_text()

        word, original_index = self._focused_word()
        if word is None or original_index is None:
            # Nothing focused: leave the timer alone rather than debouncing a
            # seek/lookup for a row that isn't there.
            return
        if original_index == self._pending_index:
            # Another cell of the same word's row (its include box, its
            # sentence): the panes already show it, or a pending tick will. A
            # re-run would re-seek and pause, stopping playback and losing a
            # hand-stepped frame.
            return

        self._pending_word = word
        self._pending_index = original_index
        self._preview_request_gen += 1
        # (Re)start the debounce timer — rapid arrow-key scrolling only fires once.
        self._focus_timer.start()

    def _focused_word(self) -> tuple[CurationItem | None, int | None]:
        """The word under the cursor and its original index, or ``(None, None)``.

        Resolves through :meth:`_index_for_row` (the col-0 ``UserRole`` index)
        because the table is sortable, so the visual row is not the word's index.
        """
        row = self.table.currentRow()
        if self._enrichment_review is not None and row >= 0 and self.table.isRowHidden(row):
            return None, None
        original_index = self._index_for_row(row)
        if original_index is None:
            return None, None
        return self._words[original_index], original_index

    # ------------------------------------------------------------------
    # Edit word and sentence
    # ------------------------------------------------------------------

    @property
    def _can_edit_sentences(self) -> bool:
        return self._parse_sentence_fn is not None and not self._closing

    def _index_for_row(self, row: int) -> int | None:
        """The original word index behind a visual row, or ``None``."""
        if row < 0:
            return None
        check_item = self.table.item(row, 0)
        if check_item is None:
            return None
        original_index = check_item.data(Qt.ItemDataRole.UserRole)
        if original_index is None or not (0 <= original_index < len(self._words)):
            return None
        return int(original_index)

    def _shown_word(self, idx: int) -> TokenizedWord:
        """What the row prints: the edit, else the sentence pick, else the word."""
        item = self._words[idx]
        assert isinstance(item, TokenizedWord)
        edit = self._sentence_edits.get(idx)
        return edit if edit is not None else self._chosen.get(idx, item)

    def _shown_line(self, idx: int) -> TokenizedWord:
        """The pick widened by any active line expansion — the editor's seed.

        Offsets shift by the merged prefix so the editor's nearest-start
        preselection lands on the same word; the card front match usually
        wins first anyway.
        """
        item = self._words[idx]
        assert isinstance(item, TokenizedWord)
        chosen = self._chosen.get(idx, item)
        window = self._expanded_window(chosen, idx)
        if window is None:
            return chosen
        shift = window.prefix_len
        return dataclasses.replace(
            chosen,
            sentence=window.text,
            surface_start=chosen.surface_start + shift if chosen.surface_start >= 0 else -1,
            surface_end=chosen.surface_end + shift if chosen.surface_end >= 0 else -1,
            highlight_end=chosen.highlight_end + shift if chosen.highlight_end >= 0 else -1,
        )

    def _edit_focused_word(self) -> None:
        _word, idx = self._focused_word()
        if idx is not None:
            self._edit_word(idx)

    def _on_cell_double_clicked(self, row: int, column: int) -> None:
        # Column 0 is the checkbox: its first click already toggled the row, and
        # a second toggle is what the user asked for, not an editor.
        if column == 0:
            return
        idx = self._index_for_row(row)
        if idx is not None:
            self._edit_word(idx, focus_example=column == 4)

    def _edit_focused_study_example(self) -> None:
        _word, idx = self._focused_word()
        if idx is not None:
            self._edit_word(idx, focus_example=True)

    def _edit_displayed_sentence(self) -> None:
        if self._focused_word()[1] == self._displayed_sentence_index:
            self._edit_focused_study_example()

    def _edit_source_list_item(self, item: QListWidgetItem) -> None:
        if self._focused_word()[1] != self._candidate_list_index:
            return
        if self.sentence_list.currentItem() is not item:
            self.sentence_list.setCurrentItem(item)
        self._edit_focused_study_example()

    def _edit_study_list_item(self, item: QListWidgetItem) -> None:
        if self._focused_word()[1] != self._study_list_index:
            return
        if self.study_choice_list.currentItem() is not item:
            self.study_choice_list.setCurrentItem(item)
        self._edit_focused_study_example()

    def _edit_native_study_sentence(self, idx: int, item: TokenizedWord) -> None:
        seed = self._native_study_sentence(idx, item) or item.sentence
        editor = _StudySentenceEditor(
            source=item.sentence,
            sentence=seed,
            content_style=self._content_style,
            parent=self,
        )
        self._native_study_editor = editor
        editor.finished.connect(partial(self._finish_native_study_edit, idx, seed, editor))
        editor.open()

    def _finish_native_study_edit(self, idx: int, seed: str, editor: _StudySentenceEditor, code: int) -> None:
        if self._native_study_editor is editor:
            self._native_study_editor = None
        text = editor.study_sentence_edit.toPlainText().strip()
        editor.deleteLater()
        if self._closing or code != QDialog.DialogCode.Accepted or not text or text == seed.strip():
            return
        word = self._words[idx]
        assert isinstance(word, TokenizedWord)
        self._native_study_edits[idx] = text
        self._native_study_choices[idx] = "manual"
        self._apply_pick_to_row(idx, word)

    def _edit_word(self, idx: int, *, focus_example: bool = False) -> None:
        """Open the sentence editor for native words, or learning-field editor for candidates."""
        if self._closing or self._candidate_editor or self._sentence_editor or self._native_study_editor:
            return
        item = self._words[idx]
        if isinstance(item, LearningCandidate):
            editor = _CandidateEditDialog(
                resolve_candidate(item, occurrence_index=self._chosen_occurrences.get(idx)),
                self._effective_candidate(idx),
                content_style=self._content_style,
                prior_study_edit=(self._candidate_edits[idx].study_sentence if idx in self._candidate_edits else None),
                parent=self,
            )
            self._candidate_editor = editor
            editor.finished.connect(partial(self._on_candidate_editor_finished, idx, editor))
            editor.open()
            if focus_example and item.extraction_method in ("ai", "both"):
                editor.focus_example()
            return
        if self._enrichment_review is not None:
            self._edit_native_study_sentence(idx, item)
            return
        parse_sentence = self._parse_sentence_fn
        if parse_sentence is None:
            return
        seed = self._sentence_edits.get(idx)
        if seed is None:
            seed = self._shown_line(idx)
        chosen = self._chosen.get(idx, item)

        def parse_example(text: str) -> list[TokenizedWord]:
            tokens = parse_sentence(text)
            if not self._is_generated_example(chosen):
                return tokens
            return [variant for token in tokens if (variant := generated_example_word(chosen, [token])) is not None]

        sentence_editor = SentenceEditDialog(
            seed, parse_fn=parse_example, content_style=self._content_style, parent=self
        )
        self._sentence_editor = sentence_editor
        sentence_editor.finished.connect(partial(self._on_sentence_editor_finished, idx, sentence_editor))
        sentence_editor.open()

    def _on_sentence_editor_finished(self, idx: int, editor: SentenceEditDialog, code: int) -> None:
        if self._sentence_editor is editor:
            self._sentence_editor = None
        token = editor.result_word() if code == QDialog.DialogCode.Accepted else None
        editor.deleteLater()
        if token is None or self._closing:
            return
        self._apply_sentence_edit(idx, token)

    def _apply_sentence_edit(self, idx: int, token: TokenizedWord) -> None:
        self._sentence_edits[idx] = token
        self._apply_pick_to_row(idx, token)
        row = self._visual_row_for_index(idx)
        if row is not None:
            rank_cell = self.table.item(row, 5)
            if rank_cell is not None:
                rank_cell.setToolTip(self.tr("Frequency is looked up again for the edited word when the card is made."))
        self._refresh_definition(token, idx)
        self._refresh_expansion_buttons()
        orig = self._words[idx]
        assert isinstance(orig, TokenizedWord)
        self._refresh_example_context(idx)
        logger.info("curator: sentence edit staged for word %d: %r -> %r", idx, orig.mined_form, token.mined_form)

    def _reset_sentence_edit(self, idx: int) -> None:
        """Drop the edit and repaint the row from the pick (widened by any expansion)."""
        if self._sentence_edits.pop(idx, None) is None:
            return
        orig = self._words[idx]
        assert isinstance(orig, TokenizedWord)

        if idx in self._unstamped_picks:
            # The pick's episode may have landed while the edit held its merge back.
            chosen = self._chosen[idx]
            self._restamp_auto_expansion(chosen, idx)
            if idx == self._clip_index:
                self._seed_clip_editor(chosen, idx)
        self._apply_pick_to_row(idx, self._shown_line(idx))
        self._refresh_definition(self._chosen.get(idx, orig), idx)
        self._refresh_expansion_buttons()
        self._refresh_example_context(idx)

    def _on_focus_timer_fired(self) -> None:
        """Debounced handler: refresh sentence picker, seek player, look up definition."""
        word = self._pending_word
        idx = self._pending_index
        if word is None or idx is None:
            return

        if isinstance(word, LearningCandidate):
            effective = self._effective_candidate(idx)
            self._refresh_chosen_sentence()
            if self._has_candidates:
                self._populate_candidate_list(word, idx)
            if effective.cue_start is not None:
                self._preview_scene(effective.cue_start, self._candidate_video_file(effective))
            self._seed_clip_editor(None, None)
            self._definition_index = idx
            self._refresh_candidate_definition(idx, effective=effective)
            self._refresh_expansion_buttons()
            self._refresh_frame_buttons()
            return

        # Sentences pane: the focused word's sentence in full, and its
        # candidate sentences (a run where no word has two keeps the list
        # hidden). Done first so seeking uses the chosen candidate's timing below.
        self._refresh_chosen_sentence()
        if self._has_candidates:
            self._populate_candidate_list(word, idx)

        # The scene to preview follows the user's pick (defaults to the word).
        chosen = self._chosen.get(idx, word)

        # Player pane: seek to the chosen sentence's offset-adjusted video position
        # and pause (show the frame without autoplaying). start_time is already
        # raw+offset from the mining parse; ctx.offset only aligns the subtitle
        # overlay — see the set_source call in _create_player_widget. This handler
        # already runs from the debounce timer (outside any active event handler),
        # so the seek can be issued directly — see _on_candidate_chosen. An
        # active line expansion previews its merged window's start instead.
        window = self._expanded_window(chosen, idx)
        if self._is_generated_example(chosen):
            self._clear_generated_example_preview()
        else:
            self._preview_scene(
                window.start if window is not None else chosen.start_time,
                chosen.video_file,
                frame_time=self._screenshot_instant(chosen, idx, window),
            )

        # Audio clip strip: the CHOSEN variant's window, for the same reason the
        # dictionary follows the pick — the strip edits the clip this row will
        # actually mine.
        self._seed_clip_editor(chosen, idx)

        # Dictionary pane: the CHOSEN variant, not the primary — for surface-mined
        # POS (nouns) the pick moves mined_form, so a word-keyed pane showed the
        # first occurrence's entry after the user picked another (Issue #108).
        # An edited row shows the edited word's entry, for the same reason.
        self._refresh_definition(self._sentence_edits.get(idx, chosen), idx)

        # Line-expansion and frame-pick buttons follow the focused word.
        self._refresh_expansion_buttons()
        self._refresh_frame_buttons()

    def _refresh_definition(self, word: TokenizedWord, idx: int | None = None) -> None:
        """Point the definition pane at ``word``'s card front.

        Looks up by ``mined_form`` (the card-front spelling, the same primary key
        Phase 4 uses) with a miss-only lemma retry — unidic's canonical lemma
        collapses kanji variants (殺る → 遣る), so a lemma-keyed pane showed the
        wrong homograph's entry. The token's part of speech ranks the rows, as
        it does on the card.

        Called from the focus debounce and, directly, from the sentence pick.
        The pick does not need a debounce of its own: :meth:`_lookup_and_render`
        already keeps one request in flight with only the newest queued behind
        it, and paints only the generation that is still current — so holding a
        key down in the picker cannot pile up or paint a superseded entry.

        ``idx`` is the original word index the pane now describes; its
        dictionary pick (F-10) is shown and changed against it.
        """
        self._definition_index = idx
        if not hasattr(self, "definition_view"):
            return
        matched = (
            self._enrichment_review.enriched.get(idx)
            if self._enrichment_review is not None and idx is not None
            else None
        )
        if matched is not None:
            # Show finding details, not a second implied study choice.
            self._render_candidate_definition(dataclasses.replace(matched, study_sentence=None, example=None))
        elif self._show_dict:
            self._lookup_and_render(word.mined_form, word.lemma, word.pos or None)
        else:
            self._render_native_summary(word)

    def _lookup_and_render(self, term: str, fallback_term: str | None = None, pos: str | None = None) -> None:
        """Show definition entries for ``term``, fetching them off the GUI thread.

        ``lookup_fn`` reaches a SQLite index (and, in the worst case, a chain of
        them), so it cannot run here: this is the app's most keyboard-driven
        screen, and a query on the GUI thread stalls the arrow key that asked
        for it. The 120 ms focus debounce already collapses a scroll into one
        request; this adds the two guarantees a debounce cannot give —

        * at most one request in flight, with only the NEWEST queued behind it,
          so holding the down arrow never queues a backlog of dead lookups;
        * a generation stamp on every request, so a result that arrives after
          the user has moved on is cached but never painted.

        ``fallback_term`` (the token's lemma) does double duty. First, it
        SCOPES the primary ``term`` lookup (Rule A′): when it differs from
        ``term``, it is threaded to ``lookup_fn`` as the lemma so a kana front
        (mined_form ゆう, lemma 言う) keeps its own lexeme's entry instead of
        every same-reading homograph (有/夕/結う) — matching the card's own
        ``get_definitions_batch(lemma_context=...)`` scope, so the pane beside
        the card agrees with it. Second, it is the MISS-only retry: unidic's
        canonical lemma collapses kanji variants (殺る → 遣る), so on a ``term``
        miss it is looked up as its own (unscoped) term. Both terms are
        fetched inside the one background job, keeping both off the GUI
        thread.

        ``pos`` (the token's part of speech) ranks the rows of ``term``'s own
        lookup, matching the card's ``get_definitions_batch(pos_context=...)``
        rank: a wty verb's pane opens on the verb row its card opens on. The
        miss-only retry stays unranked, as the card's miss ladder is.
        """
        if self._closing or not self._show_dict:
            return

        # Bump on EVERY request, cache hit included: a newer request must
        # supersede whatever is in flight, or a slower earlier miss would repaint
        # over the row the user is actually looking at.
        self._lookup_gen += 1

        entries = self._cached_entries(term, fallback_term, pos)
        if entries is not None:
            self._pending_lookup = None
            self._render_definitions(term, entries)
            return

        if self._lookup_inflight:
            self._pending_lookup = (term, fallback_term, pos)
            return

        self._dispatch_lookup(term, fallback_term, pos, self._lookup_gen)

    @staticmethod
    def _scope_lemma(term: str, fallback_term: str | None) -> str | None:
        """The Rule A′ scope for ``term``'s own lookup: ``fallback_term`` (the
        token's lemma) when it differs from ``term``, else ``None`` — the
        non-empty convention every lemma-threading call site in this codebase
        shares, so a word whose mined_form already IS its lemma passes
        ``lookup_fn`` no lemma, exactly as before. Also a ``_lookup_cache``
        key discriminant (see its declaration in ``__init__``).
        """
        return fallback_term if fallback_term and fallback_term != term else None

    def _cached_entries(self, term: str, fallback_term: str | None, pos: str | None) -> list[tuple[str, str]] | None:
        """Entries resolvable from the cache alone, or ``None`` if a fetch is needed.

        An empty list is a real answer (a cached miss), which is why the
        "unresolved" signal is ``None`` rather than falsiness.
        """
        key = (term, self._scope_lemma(term, fallback_term), pos)
        if key not in self._lookup_cache:
            return None
        entries = self._lookup_cache[key]
        if entries or not fallback_term or fallback_term == term:
            return entries
        fallback_key = (fallback_term, None, None)
        if fallback_key not in self._lookup_cache:
            return None
        return self._lookup_cache[fallback_key]

    def _dispatch_lookup(self, term: str, fallback_term: str | None, pos: str | None, gen: int) -> None:
        """Run the (possibly two-term) query on a worker thread."""
        lookup_fn = self._lookup_fn
        assert lookup_fn is not None  # guarded by self._show_dict
        self._lookup_inflight = True

        def work() -> dict[tuple[str, str | None, str | None], list[tuple[str, str]]]:
            scope_lemma = self._scope_lemma(term, fallback_term)
            key = (term, scope_lemma, pos)
            # Lemma and POS are each passed only when set: a bare term stays lookup_fn(term).
            args = (term, scope_lemma) if scope_lemma else (term,)
            fetched = {key: lookup_fn(*args, pos=pos) if pos else lookup_fn(*args)}
            if not fetched[key] and fallback_term and fallback_term != term:
                fetched[(fallback_term, None, None)] = lookup_fn(fallback_term)
            return fetched

        run_off_thread(
            self,
            work,
            lambda fetched: self._on_lookup_done(gen, term, fallback_term, pos, fetched),
            lambda message: self._on_lookup_failed(gen, term, message),
        )

    def _on_lookup_done(
        self,
        gen: int,
        term: str,
        fallback_term: str | None,
        pos: str | None,
        fetched: object,
    ) -> None:
        """GUI-thread landing point for a completed lookup."""
        # _closing is the teardown gate: reject before mutating state; gen staleness alone must still clear/drain below.
        is_gen_current = gen == self._lookup_gen
        if self._closing:
            return
        self._lookup_inflight = False
        # Cache even a superseded result: it was a correct answer for its term,
        # and scrolling back to that row must not re-query.
        if isinstance(fetched, dict):
            self._lookup_cache.update(fetched)
        if is_gen_current:
            self._render_definitions(term, self._cached_entries(term, fallback_term, pos) or [])
        self._drain_pending_lookup()

    def _on_lookup_failed(self, gen: int, term: str, message: str) -> None:
        """GUI-thread landing point for a failed lookup."""
        self._lookup_inflight = False
        logger.warning("definition lookup failed for %s: %s", term, message)
        if gen == self._lookup_gen:
            self._render_definitions(term, [])
        self._drain_pending_lookup()

    def _drain_pending_lookup(self) -> None:
        """Start the newest request that arrived while one was in flight."""
        pending = self._pending_lookup
        self._pending_lookup = None
        if pending is not None and not self._closing:
            self._lookup_and_render(*pending)

    def _render_definitions(self, term: str, entries: list[tuple[str, str]]) -> None:
        """Paint ``entries`` into the definition pane (GUI thread only)."""
        if self._closing or not hasattr(self, "definition_view"):
            return
        self._shown_definition = (term, entries)
        if not entries:
            escaped = html.escape(term)
            self.definition_view.setHtml(f'<p style="color:gray">No offline dictionary entry for <b>{escaped}</b></p>')
            return

        self.definition_view.setHtml(self._definition_html(term, entries))

    def _definition_html(self, term: str, entries: list[tuple[str, str]]) -> str:
        """The pane body: with two or more dictionaries, each group gets its pick line (F-10).

        ``entries`` arrive grouped by dictionary in chain order
        (``lookup_all_offline``: each provider's exact hit, then its ladder
        hits), so grouping by name keeps their order. One dictionary has
        nothing to choose between and renders exactly as before.
        """
        names = list(dict.fromkeys(name for name, _html in entries))
        if len(names) < 2 or self._definition_index is None:
            return to_preview_html(entries)
        pick = self._dictionary_picks.get(self._definition_index)
        picked = pick[1] if pick is not None and pick[0] == term else None
        parts: list[str] = []
        for position, name in enumerate(names):
            parts.append(self._pick_line(position, on_card=name == picked))
            parts.append(to_preview_html([entry for entry in entries if entry[0] == name]))
        return "".join(parts)

    def _pick_line(self, position: int, *, on_card: bool) -> str:
        """The link above one dictionary's entries: choose it, or (when chosen) go back."""
        if on_card:
            used = html.escape(self.tr("Used on the card"))
            back = html.escape(self.tr("Back to the first match"))
            return f'<p><i>{used}</i> · <a href="am-dict:clear">{back}</a></p>'
        use = html.escape(self.tr("Use this dictionary on the card"))
        return f'<p><a href="am-dict:{position}">{use}</a></p>'

    def _on_definition_anchor(self, url: QUrl) -> None:
        """Handle the definition pane's local review and dictionary actions."""
        idx, shown = self._definition_index, self._shown_definition
        if self._enrichment_review is not None:
            word, focused_index = self._focused_word()
            if idx is None or idx != focused_index:
                return
            if url.scheme() == "am-review" and url.path() == "details":
                self._show_enrichment_details = not self._show_enrichment_details
                if isinstance(word, LearningCandidate):
                    self._refresh_candidate_definition(idx)
                elif isinstance(word, TokenizedWord):
                    self._refresh_definition(word, idx)
                return
        if url.scheme() != "am-dict" or idx is None or shown is None:
            return
        term, entries = shown
        target = url.path()
        if target == "clear":
            self._dictionary_picks.pop(idx, None)
        else:
            names = list(dict.fromkeys(name for name, _html in entries))
            if not target.isdigit() or int(target) >= len(names):
                return
            self._dictionary_picks[idx] = (term, names[int(target)])
        logger.info("curator: dictionary pick for word %d (%r): %s", idx, term, self._dictionary_picks.get(idx))
        self._render_definitions(term, entries)

    @staticmethod
    def _is_generated_example(word: TokenizedWord) -> bool:
        return bool(getattr(word, "example_is_generated", False))

    def _example_target(self) -> tuple[TokenizedWord | None, int | None]:
        word, idx = self._focused_word()
        if not isinstance(word, TokenizedWord) or idx is None or self._closing:
            return None, None
        row = self.table.currentRow()
        check = self.table.item(row, 0)
        if self.table.isRowHidden(row) or check is None or check.checkState() != Qt.CheckState.Checked:
            return None, None
        return self._shown_word(idx), idx

    def _example_result(self, idx: int) -> ExamplePickerResult | None:
        stored = self._example_results.get(idx)
        if stored is None:
            return None
        anchor, result = stored
        shown = self._shown_word(idx)
        return result if shown is anchor or shown is result.recommended or shown is result.generated else None

    def _refresh_example_context(self, idx: int, *, repaint: bool = False) -> None:
        if self._example_suggestion_fn is None:
            return
        stale = idx in self._example_results and self._example_result(idx) is None
        if stale:
            self._example_results.pop(idx)
        word, focused_index = self._focused_word()
        if (repaint or stale) and focused_index == idx and self._pending_index == idx and word is not None:
            self._populate_candidate_list(word, idx)
        self._refresh_example_control()

    def _refresh_example_control(self) -> None:
        focused, focused_idx = self._focused_word()
        study_target = isinstance(focused, LearningCandidate) and focused.extraction_method in ("ai", "both")
        if hasattr(self, "study_example_button"):
            editable = isinstance(focused, LearningCandidate) or (
                focused_idx is not None
                and isinstance(focused, TokenizedWord)
                and (self._enrichment_review is not None or self._can_edit_sentences)
            )
            self.study_example_button.setEnabled(editable and not self._closing)
        if not hasattr(self, "recommend_example_button"):
            return
        word, idx = self._example_target()
        result = self._example_result(idx) if idx is not None else None
        busy = self._example_request_index is not None
        self.recommend_example_button.setVisible(not study_target or busy)
        message = ""
        if busy:
            message = (
                self.tr("Cancelling recommendation…")
                if self._example_cancelling
                else self.tr("Looking for an example…")
            )
        elif result is not None:
            if result.issue == "disabled":
                message = self.tr("Enable AI enrichment and Recommend example in Settings.")
            elif result.issue == "settings":
                message = self.tr("Check the AI enrichment provider, URL, model, and saved key in Settings.")
            elif result.issue == "provider":
                message = self.tr("The AI provider could not complete the request. Check Settings or try again.")
            elif result.issue == "invalid":
                message = self.tr("The AI reply did not pass the example checks. Try again or choose an original.")
            elif word is not None and result.recommended is not None and self._same_pick(word, result.recommended):
                message = self.tr("The current example is recommended.")
            elif result.recommended is not None or result.generated is not None:
                message = self.tr("Choose an example from the list to use it.")
                if result.generated is not None and result.originals_sampled:
                    message += " " + self.tr("The AI compared a sample of originals; you can still browse all of them.")
                if result.generated_i_plus_one_unverified:
                    message += " " + self.tr("The AI example was not checked against your known words (i+1).")
            else:
                message = self.tr("No example recommended. Choose an original or try again.")
        retryable = result is None or (result.recommended is None and result.generated is None)
        self.recommend_example_button.setText(
            self.tr("Cancel recommendation") if busy else self.tr("Recommend example")
        )
        self.recommend_example_button.setEnabled(
            not self._example_cancelling
            if busy
            else word is not None and not self._is_generated_example(word) and retryable
        )
        self.example_status_label.setText(message)
        self.example_status_label.setVisible(bool(message))

    def _recommend_example(self) -> None:
        if self._example_request_index is not None:
            if self._example_worker is not None:
                self._example_cancelling = True
                self._example_worker.cancel()
                self._refresh_example_control()
            return
        word, idx = self._example_target()
        suggest = self._example_suggestion_fn
        if suggest is None or word is None or idx is None or self._is_generated_example(word):
            return
        existing = self._example_result(idx)
        if existing is not None and (existing.recommended is not None or existing.generated is not None):
            return
        base = self._words[idx]
        assert isinstance(base, TokenizedWord)
        request_word = word
        if word is not base:
            source = self._chosen.get(idx, base)
            request_word = dataclasses.replace(
                word,
                sentence_candidates=base.sentence_candidates,
                position_label=source.position_label,
                start_time=source.start_time,
                end_time=source.end_time,
                duration=source.duration,
                video_file=source.video_file,
            )
        self._example_request_index = idx
        self._example_results.pop(idx, None)
        self._refresh_example_control()

        def apply(value: object) -> None:
            if self._closing or self._example_cancelling or self._shown_word(idx) is not word:
                return
            if not isinstance(value, ExamplePickerResult):
                value = ExamplePickerResult(issue="invalid")
            recommended, generated = value.recommended, value.generated
            if recommended is not None and (
                recommended.mined_form != word.mined_form or self._is_generated_example(recommended)
            ):
                recommended = None
            if generated is not None and (
                recommended is not None
                or generated.mined_form != word.mined_form
                or not self._is_generated_example(generated)
                or not generated.sentence.strip()
                or generated.sentence.strip() == word.sentence.strip()
            ):
                generated = None
            self._example_results[idx] = (
                word,
                dataclasses.replace(value, recommended=recommended, generated=generated),
            )
            self._refresh_example_context(idx, repaint=True)

        def failed(_message: str) -> None:
            apply(ExamplePickerResult(issue="provider"))

        def finished() -> None:
            if not self._closing:
                self._example_request_index = None
                self._example_worker = None
                self._example_cancelling = False
                self._refresh_example_control()

        self._example_worker = run_off_thread(
            self, partial(suggest, request_word), apply, failed, pass_cancel_check=True, on_finished=finished
        )

    def _populate_candidate_list(self, word: CurationItem, idx: int) -> None:
        """Resolve the whole candidate order without constructing every list item."""
        if not hasattr(self, "sentence_list"):
            return
        self._candidate_list_index = idx
        selected = 0
        self._candidate_occurrence_choices = None
        if isinstance(word, LearningCandidate):
            occurrences = word.occurrences
            choice = self._chosen_occurrences.get(idx, 0)
            if any(occ.learning_alternatives for occ in occurrences):
                choices: list[OccurrenceChoice] = []
                previews: list[CandidateOccurrence] = []
                for index, occ in enumerate(occurrences):
                    if occ.learning_alternatives:
                        for variant, learning in enumerate(occ.learning_options()):
                            choices.append((index, variant))
                            previews.append(dataclasses.replace(occ, learning=learning))
                    else:
                        choices.append(index)
                        previews.append(occ)
                if isinstance(choice, int) and choice not in choices:
                    choice = (choice, 0)
                selected = choices.index(choice) if choice in choices else 0
                self._candidate_occurrence_choices = choices
                self._candidate_list_words = previews
            else:
                selected = choice if isinstance(choice, int) and 0 <= choice < len(occurrences) else 0
                self._candidate_list_words = occurrences
            self._candidate_multi_episode = self._has_multiple_sources(
                self._occurrence_source(occ) for occ in occurrences
            )
        elif self._enrichment_review is not None:
            # Native source selection was confirmed before AI. Changing it
            # here would disconnect a finding from the occurrence it used.
            self._candidate_list_words = ()
            self._candidate_multi_episode = False
        else:
            prepared = self._prepare_native_sentences(word, idx)
            self._candidate_list_words = prepared.candidates
            self._candidate_multi_episode = prepared.multi_episode
            selected = prepared.selected

        self._candidate_selected_index = selected
        self._set_sentence_pane_count(len(self._candidate_list_words))
        self._paint_candidate_page(selected // _SENTENCE_PAGE_SIZE * _SENTENCE_PAGE_SIZE)

    def _prepare_native_sentences(self, word: TokenizedWord, idx: int) -> _PreparedNativeSentences:
        source = word.sentence_candidates
        chosen = self._chosen.get(idx, word)
        recommendation = self._example_result(idx)
        recommended = (
            recommendation.recommended if recommendation is not None and idx not in self._sentence_edits else None
        )
        generated = recommendation.generated if recommendation is not None else None
        cached = self._prepared_native_sentences.get(idx)
        if (
            cached is not None
            and cached.source is source
            and cached.source_count == len(source)
            and cached.recommended is recommended
            and cached.generated is generated
            and cached.chosen is chosen
        ):
            self._prepared_native_sentences.move_to_end(idx)
            return cached

        candidates = source
        if self._example_suggestion_fn is not None:
            # A recommendation reorders the list, not the selection. Combine
            # original/recommendation exclusion in one pass over the source.
            front = word.mined_form
            candidates = [
                candidate
                for candidate in source
                if candidate.mined_form == front
                and not self._same_pick(candidate, word)
                and (recommended is None or not self._same_pick(candidate, recommended))
            ]
            if recommended is not None:
                candidates.insert(0, recommended)
                if not self._same_pick(word, recommended):
                    candidates.insert(1, word)
            else:
                candidates.insert(0, word)
            if generated is not None:
                candidates.append(generated)
        selected = 0
        for i, candidate in enumerate(candidates):
            if self._same_pick(candidate, chosen):
                selected = i
        prepared = _PreparedNativeSentences(
            source,
            len(source),
            recommended,
            generated,
            candidates,
            self._has_multiple_sources(c.video_file for c in candidates),
            chosen,
            selected,
        )
        self._prepared_native_sentences.pop(idx, None)
        if len(source) > _SENTENCE_PAGE_SIZE:
            # Only keep the last four large native lists. Common short
            # lists are cheaper to rebuild and must not evict large ones.
            self._prepared_native_sentences[idx] = prepared
            if len(self._prepared_native_sentences) > 4:
                self._prepared_native_sentences.popitem(last=False)
        return prepared

    @staticmethod
    def _occurrence_source(occurrence: CandidateOccurrence) -> str:
        return occurrence.episode or (Path(occurrence.source).stem if occurrence.source else "")

    @staticmethod
    def _has_multiple_sources(sources: Iterable[Path | str | None]) -> bool:
        first = None
        for source in sources:
            if source:
                if first is not None and first != source:
                    return True
                first = source
        return False

    def _candidate_item_text(
        self,
        candidate: TokenizedWord | CandidateOccurrence,
        word: CurationItem,
        recommendation: ExamplePickerResult,
        idx: int,
    ) -> tuple[str, str]:
        """Display and copy strings for a single option."""
        if isinstance(candidate, CandidateOccurrence):
            sentence = candidate.source_sentence or ""
            label = self._occurrence_source(candidate)
            text = f"[{label}] {sentence}" if self._candidate_multi_episode and label else sentence
            copy_text = text
            learning = candidate.learning
            if candidate.learning_alternatives and learning is not None:
                details = " / ".join(part for part in (learning.definition, learning.grammar_pattern) if part)
                meaning = f"{details} ({learning.category})" if details else learning.category
                text = f"{text} | {meaning}"
            if has_impossible_case_share(sentence, self._source_language):
                text = tr_format(self.tr("Needs source review: %1"), text)
            return text, copy_text

        text = candidate.sentence
        if self._candidate_multi_episode and candidate.video_file is not None:
            text = f"[{candidate.video_file.stem}] {text}"
        copy_text = text
        preview = self._timed_example_preview(candidate, idx)
        if preview is None:
            text = tr_format(self.tr("Source context only: %1"), text)
        elif preview != candidate.sentence:
            text = tr_format(self.tr("Exact cue excerpt: %1"), preview)
        elif self._is_generated_example(candidate):
            text = tr_format(self.tr("AI-generated: %1"), text)
        elif self._example_suggestion_fn is not None and isinstance(word, TokenizedWord):
            if candidate.position_label and not self._candidate_multi_episode:
                text = f"[{candidate.position_label}] {text}"
            is_original = self._same_pick(candidate, word)
            is_recommended = recommendation.recommended is not None and self._same_pick(
                candidate, recommendation.recommended
            )
            if is_original and is_recommended:
                text = tr_format(self.tr("Recommended original: %1"), text)
            elif is_recommended:
                text = tr_format(self.tr("Recommended: %1"), text)
            elif is_original:
                text = tr_format(self.tr("Original: %1"), text)
        if has_impossible_case_share(candidate.sentence if preview is None else preview, self._source_language):
            text = tr_format(self.tr("Needs source review: %1"), text)
        return text, copy_text

    def _navigate_sentence_page(self, step: int) -> None:
        if self._candidate_list_index != self._pending_index:
            return
        start = self._candidate_page_start + step * _SENTENCE_PAGE_SIZE
        if 0 <= start < len(self._candidate_list_words):
            self._paint_candidate_page(start)

    def _paint_candidate_page(self, start: int) -> None:
        """Build one page; browsing must not trigger the selection/preview path."""
        candidates = self._candidate_list_words
        count = len(candidates)
        end = min(start + _SENTENCE_PAGE_SIZE, count)
        self._candidate_page_start = start
        previous_block = self.sentence_list.blockSignals(True)
        self._populating_candidates = True
        try:
            self.sentence_list.clear()
            idx = self._candidate_list_index
            if count > 1 and idx is not None:
                word = self._words[idx]
                recommendation = self._example_result(idx) or ExamplePickerResult()
                font = content_cell_font(self._content_style)
                for candidate in candidates[start:end]:
                    text, copy_text = self._candidate_item_text(candidate, word, recommendation, idx)
                    list_item = QListWidgetItem(content_phrase_wrap(text, self._content_style))
                    list_item.setToolTip(text)
                    # COPY_ROLE excludes the decoration and phrase wrap marks.
                    list_item.setData(COPY_ROLE, copy_text)
                    list_item.setFont(font)
                    self.sentence_list.addItem(list_item)
                if start <= self._candidate_selected_index < end:
                    self.sentence_list.setCurrentRow(self._candidate_selected_index - start)
                else:
                    self.sentence_list.scrollToTop()
            self.sentence_list.setVisible(count > 1)
            self.sentence_pager.setVisible(count > _SENTENCE_PAGE_SIZE)
            if count > _SENTENCE_PAGE_SIZE:
                self.sentence_page_range.setText(tr_format(self.tr("%1–%2 of %3"), start + 1, end, count))
                self.sentence_previous_page.setEnabled(start > 0)
                self.sentence_next_page.setEnabled(end < count)
        finally:
            self._populating_candidates = False
            self.sentence_list.blockSignals(previous_block)

    def _set_sentence_pane_count(self, count: int) -> None:
        """Title the picker with how many lines it is offering (blank when off)."""
        if not hasattr(self, "sentence_pane_label"):
            return
        if count > 1:
            self.sentence_pane_label.setText(tr_format(self.tr("Sentences (%1)"), count))
        else:
            self.sentence_pane_label.setText(self.tr("Sentences"))

    @staticmethod
    def _same_pick(a: TokenizedWord, b: TokenizedWord) -> bool:
        """Whether two variants refer to the same example line.

        Sentence + timing + episode: season curation can hold identical lines
        at identical timestamps in different episodes (OP/ED lyrics), and the
        episode is what tells them apart.
        """
        return (
            a.sentence == b.sentence
            and a.start_time == b.start_time
            and a.video_file == b.video_file
            and WordCurationDialog._is_generated_example(a) == WordCurationDialog._is_generated_example(b)
        )

    def _on_candidate_chosen(self, list_row: int) -> None:
        """Apply the user's sentence/occurrence pick: record it, refresh row, seek scene."""
        if self._populating_candidates or list_row < 0:
            return
        idx = self._candidate_list_index
        if idx is None or idx != self._pending_index or not (0 <= list_row < self.sentence_list.count()):
            return
        self._apply_candidate_choice(idx, self._candidate_page_start + list_row)

    def _apply_candidate_choice(
        self,
        idx: int,
        selected_index: int,
        *,
        line_expansion: tuple[int, int] | None = None,
    ) -> None:
        chosen = self._candidate_list_words[selected_index]
        self._candidate_selected_index = selected_index
        if isinstance(chosen, CandidateOccurrence):
            item = self._words[idx]
            if not isinstance(item, LearningCandidate):
                return
            choices = self._candidate_occurrence_choices
            self._chosen_occurrences[idx] = choices[selected_index] if choices is not None else selected_index
            self._repaint_candidate_row(idx)
            effective = self._effective_candidate(idx)
            self._definition_index = idx
            self._refresh_candidate_definition(idx, effective=effective)
            if chosen.cue_start is not None:
                start_time = chosen.cue_start
                chosen_video = self._candidate_video_file(effective)
                self._defer_scene_preview(start_time, chosen_video)
            return

        self._chosen[idx] = chosen
        prepared = self._prepared_native_sentences.get(idx)
        if prepared is not None and prepared.candidates is self._candidate_list_words:
            prepared.chosen = chosen
            prepared.selected = selected_index

        # A clip window was measured against the OLD line's timings, so the pick
        # invalidates it: dropping the override and reseeding from the new
        # variant's default is the only reading that cannot mine a window
        # belonging to a different scene. A line expansion was counted against
        # the old cue for the same reason, so it dies with the pick too — and so
        # does a picked screenshot frame, chosen while looking at the old scene.
        self._clip_overrides.pop(idx, None)
        self._line_expansions.pop(idx, None)
        if line_expansion is not None:
            self._unstamped_picks.discard(idx)
            self._line_expansions[idx] = line_expansion
        elif not self._is_generated_example(chosen):
            self._restamp_auto_expansion(chosen, idx)
        self._screenshot_overrides.pop(idx, None)
        # And a sentence edit, written against the old line's text.
        self._sentence_edits.pop(idx, None)
        self._refresh_example_context(idx)
        self._seed_clip_editor(chosen, idx)

        # Everything that describes the occurrence follows the pick, not just the
        # sentence: the mined word, the form in the subtitle, what a row copy
        # yields (the COPY_ROLE payload, Issue #95 on the row-copy path), and the
        # definition beside it (Issue #108).
        self._apply_pick_to_row(idx, self._shown_line(idx))
        self._refresh_definition(chosen, idx)
        self._refresh_expansion_buttons()
        self._refresh_frame_buttons()
        if self._is_generated_example(chosen):
            self._clear_generated_example_preview()
            return

        # Preview the chosen scene. Defer the seek to the next event-loop tick:
        # this handler runs synchronously inside the list's currentRowChanged
        # emission (mid mouse-press), and an in-event setPosition+pause doesn't
        # reliably present the new frame — it took a couple of clicks to land.
        # The word-focus path already seeks from a (debounce) timer, i.e. outside
        # any active event handler; deferring here makes the two paths identical.
        # From the re-derived merge's start when one landed, as the ± buttons do.
        window = self._expanded_window(chosen, idx)
        start_time = chosen.start_time if window is None else window.start
        chosen_video = chosen.video_file
        frame_time = self._screenshot_instant(chosen, idx, window)
        self._defer_scene_preview(start_time, chosen_video, frame_time=frame_time)

    def set_expression_audio_state(self, index: int, found: bool) -> None:
        """Repaint one row's Audio cell from the background prefetch (GUI thread).

        ``index`` is the ORIGINAL word index (the col-0 ``UserRole``), not a
        visual row: the table is sortable, so the row moves. The cell comes from
        ``_audio_cells``, not a search down the table: there is one answer per
        word, and a novel has thousands. The word itself is
        stamped too, so a later repaint of the row cannot disagree with the cell.

        Connected across threads to the prefetch worker, therefore delivered
        queued on the GUI thread. Qt drops a queued delivery to a destroyed
        receiver; ``_closing`` covers the window between teardown starting and
        the deferred delete.

        No sorting suspension, unlike :meth:`_apply_pick_to_row`: that method
        writes several cells and has to pin the row across the batch, while
        this writes one. Qt re-sorts off ``dataChanged`` only when the changed
        column is the sort column, so a row moves here exactly when the user
        asked for that by sorting on Audio.
        """
        if self._closing or not (0 <= index < len(self._words)):
            return
        item_obj = self._words[index]
        if not isinstance(item_obj, TokenizedWord):
            return
        item_obj.expression_audio_available = found
        cell = self._audio_cells.get(index)
        if cell is not None:
            text, sort_value, tooltip = self._audio_cell_value(self._audio_state(index))
            update_table_item(cell, text, sort_value=sort_value, tooltip=tooltip)

    def _write_pick_cells(self, row: int, idx: int, chosen: TokenizedWord) -> None:
        """Write every pick-dependent cell of visual ``row`` from ``chosen``.

        The caller has already suspended sorting and blocked the table's
        signals (see :meth:`_apply_pick_to_row` for why both are load-bearing).
        """
        word = self._words[idx]
        if not isinstance(word, TokenizedWord):
            return
        for column, text, tooltip, copy_text in self._pick_cell_values(word, chosen, idx):
            item = self.table.item(row, column)
            if item is not None:
                update_table_item(item, text, tooltip=tooltip, copy_text=copy_text)
        self._stamp_word_form(row, chosen)
        self._stamp_media_cue(row, word.sentence)
        if self._enrichment_review is not None:
            cell = self.table.item(row, METHOD_COLUMN)
            if cell is not None:
                method, details = self._native_enrichment_status(idx, word)
                update_table_item(cell, method, tooltip=details)
        # The sort indicator may sit on a signal column too, and these describe
        # the sentence the pick just changed.
        for column, text, sort_value in self._signal_cell_values(chosen, original=word):
            item = self.table.item(row, column)
            if item is not None:
                update_table_item(item, text, sort_value=sort_value)
        for column, text, tooltip, copy_text in self._translation_cell_values(idx):
            item = self.table.item(row, column)
            if item is not None:
                update_table_item(item, text, tooltip=tooltip, copy_text=copy_text)
        audio_item = self.table.item(row, AUDIO_COLUMN)
        if audio_item is not None:
            text, sort_value, audio_tooltip = self._audio_cell_value(self._audio_state(idx))
            update_table_item(audio_item, text, sort_value=sort_value, tooltip=audio_tooltip)
        # A candidate variant inherits the primary's rank, so this is a
        # no-op for a sentence pick; an edited row's token has none yet.
        self._write_corpus_cells(row, idx, CorpusEvidence.from_word(chosen))
        for column, text, sort_value, episode in self._position_cell_values(self._chosen.get(idx, word), chosen):
            item = self.table.item(row, column)
            if item is not None:
                update_table_item(item, text, sort_value=sort_value, tooltip=episode)

    def _apply_pick_to_row(self, idx: int, chosen: TokenizedWord) -> None:
        """Repaint every pick-dependent cell of ``idx``'s row from ``chosen``.

        The row is found by original index, not by position: the table is
        sortable, so the visual row is not ``idx``.

        Sorting is SUSPENDED for the batch, not merely signal-blocked, and that
        is load-bearing. Blocking the table's signals does not stop the re-sort —
        ``ensureSorted`` runs off the *model's* ``dataChanged`` — so if the sort
        indicator sits on one of these columns, the first of the four writes
        moves the row and the remaining three land on whatever word slid into the
        old position. Suspending sorting pins the row for the batch and re-sorts
        once, on the final values.

        The signal block is released only AFTER sorting is restored: the
        relocation's ``currentCellChanged`` would otherwise restart the focus
        debounce, whose handler clears and rebuilds the very ``sentence_list``
        the user is standing in. The two things the block costs us — scroll
        visibility and the position counter — are restored explicitly below.

        Note the search filter is deliberately NOT re-run: ``_apply_search``
        reads these same columns, so re-running it would hide or reveal rows
        under the user mid-pick. A momentarily stale filter self-corrects on the
        next keystroke; a row vanishing under the cursor does not.
        """
        row = self._visual_row_for_index(idx)
        if row is None:
            return
        sorting = self.table.isSortingEnabled()
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        try:
            self._write_pick_cells(row, idx, chosen)
        finally:
            if sorting:
                self.table.setSortingEnabled(True)
                # Re-enabling sorting resets the vertical header's resize mode to
                # Interactive, which drops the shared Fixed row height — same
                # reason _populate_table re-applies it after its own toggle.
                self._apply_data_surface()
            self.table.blockSignals(False)

        # The re-sort may have moved the row. Qt remaps persistent indexes, so
        # the cursor is still on this word; only the scroll position and the
        # counter need catching up, their signals having been swallowed above.
        moved_to = self._visual_row_for_index(idx)
        if moved_to is not None and moved_to != row:
            anchor = self.table.item(moved_to, 0)
            if anchor is not None:
                self.table.scrollToItem(anchor, QAbstractItemView.ScrollHint.EnsureVisible)
        self._refresh_summary()
        # The pane's full sentence is the one display the cells above cut short.
        self._refresh_chosen_sentence()

    def _defer_scene_preview(
        self, start_time: float, video_file: Path | None, *, frame_time: float | None = None
    ) -> None:
        """Seek after the UI event, but only if this request is still current."""
        self._preview_request_gen += 1
        generation = self._preview_request_gen

        def preview_if_current() -> None:
            if generation == self._preview_request_gen:
                self._preview_scene(start_time, video_file, frame_time=frame_time)

        QTimer.singleShot(0, preview_if_current)

    def _preview_scene(
        self, start_time: float, video_file: Path | None = None, *, frame_time: float | None = None
    ) -> None:
        """Preview the scene for ``start_time``: seek the player / show the page.

        The single funnel for both the debounced focus path and the sentence
        candidate pick path — for manga, ``int(start_time)`` is the reading
        unit index (the parser stamps ``start_time = float(unit.index)``).

        ``frame_time`` is the instant the player parks on: the frame the card's
        screenshot will be grabbed at (:meth:`_screenshot_instant`). A separate
        keyword rather than a pre-adjusted ``start_time`` ON PURPOSE — the page
        path below reads ``int(start_time)`` as a unit index, not a time, so no
        screenshot arithmetic may ever reach it. A caller that omits it parks on
        ``start_time``, which is the old behaviour, never a broken page index.

        ``video_file`` is the chosen variant's episode (season curation): when
        it differs from the displayed one the player source is swapped first.
        ``_ensure_player_source`` returning False means an off-thread context
        resolve is in flight and will re-fire this preview itself.
        """
        if self._closing:
            return
        # A previous pick may have queued a seek (or started a source resolve)
        # before the generated example replaced it. Never revive that preview.
        word, idx = self._pending_word, self._pending_index
        if (
            isinstance(word, TokenizedWord)
            and idx is not None
            and self._is_generated_example(self._chosen.get(idx, word))
        ):
            return
        if self._show_player and hasattr(self, "player_widget"):
            if self._ensure_player_source(video_file):
                self.player_widget.seek_seconds(start_time if frame_time is None else frame_time)
                self.player_widget.pause()
                # Parked on the card's frame, but Play hears the line from its start.
                self.player_widget.set_play_from(start_time)
                if self._playback_available():
                    self.player_widget.show()
            else:
                # The episode the cursor left must not play on until the swap
                # lands: the play/pause key is gated off until then.
                self.player_widget.pause()
        if self._show_image:
            self._focused_unit_index = int(start_time)
            if self._clip_audio is not None:
                # A new card: the previous card's line stops, and Play follows
                # this card's own clip (disabled when it has none).
                self._clip_audio.stop()
                self.play_clip_button.setEnabled(self._focused_clip() is not None)
            self._request_page_image(int(start_time))

    def _clear_generated_example_preview(self) -> None:
        """A fabricated sentence has no reading-unit audio or video scene."""
        self._preview_request_gen += 1
        if self._show_player and hasattr(self, "player_widget"):
            self.player_widget.pause()
            self.player_widget.hide()
        self._focused_unit_index = None
        if self._clip_audio is not None:
            self._clip_audio.stop()
            self.play_clip_button.setEnabled(False)

    def _focused_clip(self) -> Path | None:
        """The focused card's own audio file (Anki-deck runs), if it is on disk."""
        if self._focused_unit_index is None or self._page_units is None:
            return None
        unit = self._page_units.get(self._focused_unit_index)
        clip = unit.audio_ref if unit is not None else None
        return clip if clip is not None and clip.is_file() else None

    def _play_focused_clip(self) -> None:
        """Play the focused card's own clip from its start."""
        clip = self._focused_clip()
        if self._closing or self._clip_audio is None or clip is None:
            return
        self._clip_audio.play(clip)

    def _ensure_player_source(self, video_file: Path | None) -> bool:
        """Point the player at ``video_file``'s episode (season curation).

        True → the player already shows (or is now synchronously loading) the
        right episode; the caller may seek immediately, because
        ``seek_seconds`` self-defers a pre-file-loaded seek via its pending-
        seek mechanism. False → an off-thread resolve is in flight; its
        callback re-fires the preview. Single-episode dialogs (no resolver)
        always return True.
        """
        ctx = self._media_context
        if video_file is None or ctx is None or ctx.context_resolver is None:
            return True
        if video_file == self._displayed_media_video:
            return True
        cached = self._media_ctx_cache.get(video_file)
        if cached is not None:
            self._apply_media_context(cached)
            return True
        resolver = ctx.context_resolver

        def on_done(result: object) -> None:
            new_ctx = result if isinstance(result, CurationMediaContext) else None
            # A second resolve of the same episode (dispatched before the first
            # landed) has nothing to add, and its re-seek would stop playback.
            if self._closing or video_file in self._media_ctx_cache:
                return
            if new_ctx is None:
                # Table-only degradation for this word: keep the current
                # episode showing rather than blocking curation on media.
                logger.warning("Season curation: no media context for %s", video_file.name)
                return
            # Cached and booked even when the user has moved on: the restamp of
            # a pick from this episode runs only here. The player swap and the
            # preview follow the FOCUSED word, not the order resolves land in.
            self._media_ctx_cache[video_file] = new_ctx
            word, idx = self._pending_word, self._pending_index
            chosen = self._chosen.get(idx, word) if isinstance(word, TokenizedWord) and idx is not None else None
            focused_here = chosen is not None and chosen.video_file == video_file
            if focused_here:
                self._apply_media_context(new_ctx)
            # The column shows as soon as any episode of the season has a
            # translation track, not only the first. Owner ruling of 2026-11-13.
            if new_ctx.secondary_entries and not self._has_translations:
                self._has_translations = True
                self._apply_translation_column_gate()
            self._repaint_translation_cells(video_file)
            # Not an edited pick: the edit was written against the unmerged line.
            for pick in [
                i
                for i in self._unstamped_picks
                if i not in self._sentence_edits
                and isinstance(self._words[i], TokenizedWord)
                and self._chosen.get(i, self._words[i]).video_file == video_file
            ]:
                self._restamp_auto_expansion(self._chosen[pick], pick)
            self._repaint_expanded_rows(video_file)
            if focused_here and chosen is not None and idx is not None:
                # Re-fire the preview for the still-focused word.
                window = self._expanded_window(chosen, idx)
                self._preview_scene(
                    chosen.start_time if window is None else window.start,
                    video_file,
                    frame_time=self._screenshot_instant(chosen, idx, window),
                )

        def on_error(message: str) -> None:
            logger.warning(
                "Season curation: media context build failed for %s: %s",
                video_file.name,
                message,
            )

        run_off_thread(self, lambda: resolver(video_file), on_done, on_error)
        return False

    def _apply_media_context(self, ctx: CurationMediaContext) -> None:
        """Swap the player to ``ctx``'s episode (source + subtitle overlay)."""
        self.player_widget.set_source(
            ctx.video_file,  # type: ignore[arg-type]  # resolver never maps to None videos
            ctx.subtitle_entries,
            ctx.offset,
            audio_track_override=ctx.audio_track_override,
            secondary_entries=ctx.secondary_entries,
            secondary_offset=ctx.secondary_offset,
        )
        self._displayed_media_video = ctx.video_file
        self._refresh_chosen_sentence()
        # The landed context may make the focused word's neighbors resolvable,
        # and it decides whether the frame on screen is the focused word's.
        self._refresh_expansion_buttons()
        self._refresh_frame_buttons()

    def _repaint_translation_cells(self, video_file: Path) -> None:
        """Paint ``video_file``'s rows' Translation cells from its own track, now that it landed.

        Until then ``_translation_cell_values`` leaves them empty rather than
        matching another episode's cues at the same timestamps.
        """
        if not self._has_translations:
            return
        sorting = self.table.isSortingEnabled()
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        try:
            for row in range(self.table.rowCount()):
                anchor = self.table.item(row, 0)
                if anchor is None:
                    continue
                idx = anchor.data(Qt.ItemDataRole.UserRole)
                entry = self._words[idx]
                if isinstance(entry, LearningCandidate):
                    if self._candidate_video_file(self._effective_candidate(idx)) != video_file:
                        continue
                elif self._chosen.get(idx, entry).video_file != video_file:
                    continue
                for column, text, tooltip, copy_text in self._translation_cell_values(idx):
                    item = self.table.item(row, column)
                    if item is not None:
                        update_table_item(item, text, tooltip=tooltip, copy_text=copy_text)
        finally:
            if sorting:
                self.table.setSortingEnabled(True)
                self._apply_data_surface()
            self.table.blockSignals(False)

    def _repaint_expanded_rows(self, video_file: Path) -> None:
        """Show ``video_file``'s merged rows now that its cues have landed.

        Season curation resolves each episode's media context lazily, and
        ``_expansion_entries`` has no cues for an unresolved one — so a row
        carrying the automatic merge's stamp paints its FRAGMENT until the
        context arrives, while ``get_selected_words`` still ships the stamp.
        This is the first moment the two can be made to agree; the focused row
        also reseeds the clip strip and the Sentences pane's full sentence,
        both shown from the same fragment.
        """
        targets = [
            idx
            for idx in range(len(self._words))
            if self._line_expansions.get(idx, (0, 0)) != (0, 0)
            and isinstance(self._words[idx], TokenizedWord)
            and self._chosen.get(idx, self._words[idx]).video_file == video_file
        ]
        if not targets:
            return
        # One original-index -> visual-row map and ONE sort suspension for the
        # whole episode: _apply_pick_to_row's per-call suspension re-sorts the
        # entire table each time, which made a season-sized table freeze for
        # seconds when an episode with many merged rows landed.
        rows: dict[int, int] = {}
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None:
                rows[item.data(Qt.ItemDataRole.UserRole)] = row
        sorting = self.table.isSortingEnabled()
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        try:
            for idx in targets:
                visual = rows.get(idx)
                if visual is not None:
                    self._write_pick_cells(visual, idx, self._sentence_edits.get(idx) or self._shown_line(idx))
        finally:
            if sorting:
                self.table.setSortingEnabled(True)
                self._apply_data_surface()
            self.table.blockSignals(False)
        pending = self._pending_index
        if pending in targets:
            # The re-sort may have moved the focused row; its scroll signal was
            # swallowed above. The clip strip was seeded from the fragment.
            moved_to = self._visual_row_for_index(pending)
            anchor = self.table.item(moved_to, 0) if moved_to is not None else None
            if anchor is not None:
                self.table.scrollToItem(anchor, QAbstractItemView.ScrollHint.EnsureVisible)
            pending_item = self._words[pending]
            if isinstance(pending_item, TokenizedWord):
                self._seed_clip_editor(self._chosen.get(pending, pending_item), pending)
            self._refresh_chosen_sentence()
        self._refresh_summary()

    def _chosen_episode_displayed(self) -> bool:
        """Whether the player shows the focused word's episode.

        Always True for single-episode dialogs. Season curation gates the
        clip audition and Space play on this: while a source swap is still in
        flight, playing would audition the chosen clip window against the
        PREVIOUS episode's video.
        """
        word, idx = self._pending_word, self._pending_index
        if word is None or idx is None:
            return True
        if isinstance(word, LearningCandidate):
            video = self._candidate_video_file(self._effective_candidate(idx))
            return video is None or video == self._displayed_media_video
        chosen = self._chosen.get(idx, word)
        return not self._is_generated_example(chosen) and (
            chosen.video_file is None or chosen.video_file == self._displayed_media_video
        )

    def _request_page_image(self, unit_index: int) -> None:
        """Show the page image (with block highlight) for ``unit_index``.

        Loads off-thread with a generation-counter stale-guard; decoded pages
        are LRU-cached so consecutive words on one page render instantly.
        """
        if self._closing or not hasattr(self, "page_image_view"):
            return
        # Bump on EVERY request (hit or miss): a newer request must supersede
        # any in-flight load, otherwise a cache hit could be clobbered by a
        # slower earlier miss that still carries the current generation.
        self._page_request_gen += 1
        gen = self._page_request_gen

        assert self._page_units is not None  # guarded by self._show_image
        unit = self._page_units.get(unit_index)
        if unit is None or unit.image_ref is None:
            caption = unit.location_label if unit is not None else ""
            missing = (
                self.tr("This card has no picture") if self._units_are_cards else self.tr("No page image for this word")
            )
            self.page_image_view.show_message(missing, caption)
            return
        ref = unit.image_ref
        box = unit.block_box
        caption = unit.location_label

        cached = self._page_cache.get(ref)
        if cached is not None:
            self._page_cache.move_to_end(ref)
            pixmap, _byte_count = cached
            self.page_image_view.show_page(pixmap, box, caption)
            return

        def on_done(image: object) -> None:
            # Gen check FIRST: it reads only a plain Python attribute, so a
            # late result after dialog teardown returns before touching any
            # Qt object (teardown bumps the generation).
            if gen != self._page_request_gen:
                return
            assert isinstance(image, QImage)
            pixmap = QPixmap.fromImage(image)
            self._page_cache[ref] = (pixmap, image.sizeInBytes())
            while (
                len(self._page_cache) > _PAGE_CACHE_CAP
                or sum(byte_count for _, byte_count in self._page_cache.values()) > _PAGE_CACHE_MAX_BYTES
            ):
                self._page_cache.popitem(last=False)
            self.page_image_view.show_page(pixmap, box, caption)

        def on_error(message: str) -> None:
            if gen != self._page_request_gen:
                return
            logger.warning("page image load failed for %s: %s", ref, message)
            failed = (
                self.tr("Could not load this card's picture")
                if self._units_are_cards
                else self.tr("Could not load page image")
            )
            self.page_image_view.show_message(failed, caption)

        # QImage decodes off-thread (thread-safe); QPixmap conversion happens
        # in on_done on the GUI thread (QPixmap is GUI-thread-only).
        run_off_thread(self, lambda: load_page_qimage(ref), on_done, on_error)

    def _visual_row_for_index(self, idx: int) -> int | None:
        """Find the table row whose col-0 UserRole holds original word index ``idx``."""
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == idx:
                return row
        return None

    def _stop_player(self) -> None:
        """Release preview resources when the dialog closes (any exit path).

        ``release`` (not ``stop``) so an in-flight ffprobe probe is joined: Qt
        does not forward the dialog's close to the child player widget, so a
        still-running probe worker would otherwise outlive it.

        Teardown ordering is load-bearing: the dialog is deleteLater()'d right
        after exec() returns, and destroying a running QThread child aborts the
        process. ``_closing`` is set FIRST so a pending ``_focus_timer`` tick or
        the uncancelable ``QTimer.singleShot(0)`` from ``_on_candidate_chosen``
        — either can fire after this drain but before the deferred delete — can
        no longer dispatch a fresh worker onto the dying dialog
        (``_request_page_image`` and ``_lookup_and_render`` early-return on it).

        The drain is UNCONDITIONAL. It used to run only for the manga-image
        pane, which was correct while that pane owned the only background work;
        dictionary lookups are dispatched the same way now, and a dialog with no
        tracked worker at all just drains an empty set.
        """
        self._closing = True
        editor = self._sentence_editor
        if editor is not None:
            # Window-modal child; it must not outlive the curator it edits for.
            self._sentence_editor = None
            editor.reject()
        candidate_editor = self._candidate_editor
        if candidate_editor is not None:
            self._candidate_editor = None
            candidate_editor.reject()
        if self._native_study_editor is not None:
            self._native_study_editor.reject()
        self._focus_timer.stop()
        self._search_debounce_timer.stop()
        # Late results are dropped before touching any widget: every callback
        # checks its generation (a plain Python attribute) first.
        self._page_request_gen += 1
        self._lookup_gen += 1
        self._known_commit_gen += 1
        self._known_commit_running = False
        self._cancel_known_commit_worker()
        self._pending_lookup = None
        laggards = join_tracked_workers(self, timeout_ms=200)
        for worker in laggards:
            # Neither a PIL decode nor a dictionary query is cancelable mid-call;
            # detach laggards so the dialog's destruction never destroys a
            # running QThread. Detached workers finish harmlessly and the global
            # off-thread registry still reaps them at app close.
            worker.setParent(None)
        if self._show_player and hasattr(self, "player_widget"):
            self.player_widget.release()
        if self._clip_audio is not None:
            self._clip_audio.release()

    # ------------------------------------------------------------------
    # Right-click context menu (#43)
    # ------------------------------------------------------------------

    def _on_table_context_menu(self, pos: QPoint) -> None:
        """Show a context menu with copy actions for the focused row."""
        original_index = self._index_for_row(self.table.rowAt(pos.y()))
        if original_index is None:
            return

        item_entry = self._words[original_index]
        is_candidate = isinstance(item_entry, LearningCandidate)

        menu = QMenu(self)
        # Copy verbs stay first: their positions are a contract the picker
        # tests drive the menu by. The edit verbs follow a separator.
        copy_word_action = menu.addAction(self.tr("Copy word"))
        copy_sentence_action = menu.addAction(self.tr("Copy sentence"))
        menu.addSeparator()
        edit_label = self.tr("Edit learning fields…") if is_candidate else self.tr("Edit word and sentence…")
        edit_action = menu.addAction(edit_label)
        if edit_action is not None:
            # Display-only shortcut hint: the table's own edit binding does the
            # work, and a live QAction shortcut would be a second key in the
            # same chain.
            edit_action.setShortcut(self._keys["curator.edit_sentence"])
            edit_action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
            edit_action.setEnabled(
                not self._closing and (is_candidate or self._enrichment_review is not None or self._can_edit_sentences)
            )
        reset_label = self.tr("Reset learning fields") if is_candidate else self.tr("Reset word and sentence")
        reset_action = menu.addAction(reset_label)
        if reset_action is not None:
            reset_action.setEnabled(original_index in (self._candidate_edits if is_candidate else self._sentence_edits))

        vp = self.table.viewport()
        if vp is None:
            return
        action = menu.exec(vp.mapToGlobal(pos))
        if action is None:
            return
        if action == edit_action:
            self._edit_word(original_index)
            return
        if action == reset_action:
            if is_candidate:
                self._reset_candidate_edit(original_index)
            else:
                self._reset_sentence_edit(original_index)
            return
        clipboard = QApplication.clipboard()
        if clipboard is None:
            return
        if is_candidate:
            effective = self._effective_candidate(original_index)
            if action == copy_word_action:
                clipboard.setText(effective.canonical_expression)
            elif action == copy_sentence_action:
                sentence = effective.study_sentence or effective.source_sentence or ""
                clipboard.setText(sentence)
            return
        # BOTH copies read what the row shows: the edit, else the user's sentence
        # pick, else the default — the same resolution as get_selected_words.
        # Resolving it for the sentence alone is what left the menu handing back
        # the primary occurrence's word (Issue #95 on the sentence, then the same
        # leak on the word): for surface-mined POS (nouns) _swap_word_to_line
        # rebuilds surface per candidate line, and mined_form IS the surface, so
        # the pick moves column 1 too — see _pick_cell_values.
        shown = self._shown_word(original_index)
        if action == copy_word_action:
            # mined_form, not lemma: it is what column 1 shows and what becomes
            # the card front. unidic's lemma collapses kanji variants (想う→思う,
            # こと→事), so copying it handed back a different word than the one
            # being mined (Issue #107).
            clipboard.setText(shown.mined_form)
        elif action == copy_sentence_action:
            text = (
                self._timed_example_preview(shown, original_index)
                if self._enrichment_review is not None
                else shown.sentence
            )
            clipboard.setText(text or shown.sentence)

    # ------------------------------------------------------------------
    # Bulk-action helpers
    # ------------------------------------------------------------------

    def _visible_rows(self) -> list[int]:
        """Rows the search filter is currently showing, in visual order."""
        return [row for row in range(self.table.rowCount()) if not self.table.isRowHidden(row)]

    def _highlighted_rows(self) -> list[int]:
        """Visible rows in the table's selection (Ctrl/Shift+Click), in visual order."""
        selection_model = self.table.selectionModel()
        if selection_model is None:
            return []
        return sorted(
            {index.row() for index in selection_model.selectedRows() if not self.table.isRowHidden(index.row())}
        )

    def _select_all(self) -> None:
        """Include every visible row (decision D32).

        There is no longer a target *mode*. This verb, its exclude twin and
        :meth:`_include_highlighted` each own one fixed set, named and counted on
        their own button. The rule they replace — "highlighted rows if 2+, else
        all visible" — meant highlighting a single word and pressing a bulk
        button silently acted on the whole filtered list, and nothing on screen
        said which had happened.
        """
        self._set_check_state(self._visible_rows(), Qt.CheckState.Checked)

    def _deselect_all(self) -> None:
        """Exclude every visible row."""
        self._set_check_state(self._visible_rows(), Qt.CheckState.Unchecked)

    def _include_highlighted(self) -> None:
        """Include exactly the highlighted rows.

        The mirror verb — exclude the highlight — is the include/exclude key (S
        by default), which toggles it; with every row checked by default, that
        IS the exclude gesture, so a fourth button would only restate it.
        """
        self._set_check_state(self._highlighted_rows(), Qt.CheckState.Checked)

    def _set_check_state(self, rows: list[int], state: Qt.CheckState) -> None:
        self.table.blockSignals(True)
        for row in rows:
            item = self.table.item(row, 0)
            if item and self._is_checkable(item):
                item.setCheckState(state)
                self._remember_corpus_selection(item)
        self.table.blockSignals(False)
        self._refresh_summary()

    @staticmethod
    def _is_checkable(item: QTableWidgetItem) -> bool:
        """Whether a checkbox item still accepts toggling.

        Rows added to the known/ignore list have their checkable flag stripped so
        bulk actions and the include/exclude key can't re-include them (Issue #42).
        """
        return bool(item.flags() & Qt.ItemFlag.ItemIsUserCheckable)

    def _toggle_selected_rows(self) -> None:
        """Toggle checkboxes for highlighted rows, or the current row when none.

        If any target row is unchecked, all flip to Checked; otherwise all flip
        to Unchecked. Falls back to the focused row when the selection is empty
        so the include/exclude key on a single-cursor view still toggles that one row
        (Space is now play/pause — Issue #55).
        """
        rows = self._highlighted_rows()
        if not rows:
            current = self.table.currentRow()
            if current < 0 or self.table.isRowHidden(current):
                return
            rows = [current]

        items = [item for row in rows if (item := self.table.item(row, 0)) is not None and self._is_checkable(item)]
        if not items:
            return
        any_unchecked = any(item.checkState() != Qt.CheckState.Checked for item in items)
        new_state = Qt.CheckState.Checked if any_unchecked else Qt.CheckState.Unchecked

        self.table.blockSignals(True)
        for item in items:
            item.setCheckState(new_state)
            self._remember_corpus_selection(item)
        self.table.blockSignals(False)
        self._refresh_summary()

    _toggle_current_row = _toggle_selected_rows

    def _known_target_rows(self) -> list[int]:
        """Rows for "Add to Known Words": highlighted rows, else the current row.

        Unlike :meth:`_target_rows`, this never falls back to every visible row —
        ignoring an entire filtered list with one click would be too easy to
        trigger by accident.
        """
        highlighted = self._highlighted_rows()
        if highlighted:
            return highlighted
        current = self.table.currentRow()
        if current >= 0 and not self.table.isRowHidden(current):
            return [current]
        return []

    def _row_supports_known(self, row: int) -> bool:
        """Whether ``row`` may be staged into the word-only known-words database."""
        idx = self._index_for_row(row)
        return idx is not None and candidate_supports_known(self._words[idx])

    def _on_add_to_known(self) -> None:
        """Stage the target rows for the local known/ignore list, or unstage them (D34-B).

        Writes NOTHING in either direction. Staged rows are marked
        "Known · pending", greyed and excluded from this run; :meth:`accept`
        commits the stage, and every other exit throws it away with the rest of
        the review. The previous behaviour wrote immediately, so a Cancel that
        abandoned the run still excluded those words from every future one.

        The direction is decided by the target rows, not by a mode. Any row
        still active means "add", and a mixed selection stages the rest — the
        additive reading of a button whose label says Add. Only when EVERY
        target row is already staged does the click take the mark back, which is
        the moment the label flips (:meth:`_refresh_known_button` mirrors this
        rule; if the two drift the button lies about what it does).

        Undo has to live here because Cancel is not one: it discards the whole
        review, and MiningTabBase reads a rejected curator as "stop the run".
        """
        if self._commit_known_callback is None or self._known_commit_running:
            return
        targets = [row for row in self._known_target_rows() if self._row_supports_known(row)]
        active = [row for row in targets if self._row_is_active(row)]
        if active:
            self._stage_rows_known(active)
        elif targets:
            self._unstage_rows_known(targets)

    def _stage_rows_known(self, rows: list[int]) -> None:
        """Mark rows Known · pending and re-derive the stage."""
        self.table.blockSignals(True)
        for row in rows:
            self._mark_row_known(row)
        self.table.blockSignals(False)
        self._recompute_pending_known()
        self._refresh_summary()

    def _unstage_rows_known(self, rows: list[int]) -> None:
        """Take the Known · pending mark back off rows and re-derive the stage."""
        self.table.blockSignals(True)
        for row in rows:
            self._unmark_row_known(row)
        self.table.blockSignals(False)
        self._recompute_pending_known()
        self._refresh_summary()

    def pending_known_forms(self) -> set[str]:
        """Mined forms staged for the known list but not yet written."""
        return set(self._pending_known_forms)

    # ------------------------------------------------------------------
    # Confirm / Cancel — the Known Words stage commits here, or nowhere
    # ------------------------------------------------------------------

    def accept(self) -> None:
        """Commit the staged Known Words, then release the card selection (D34-B).

        With nothing staged this is the plain dialog accept. With a stage, the
        write happens FIRST and the dialog stays open until it succeeds: the
        selection must never reach the pipeline on the back of a write that
        failed, or the user would get cards for words they just declared known
        and lose the marks at the same time.
        """
        if self._table_population_pending or self._known_commit_running:
            return  # don't accept a partial review or repeat a known-word commit
        forms = set(self._pending_known_forms)
        if not forms or self._commit_known_callback is None:
            super().accept()
            return
        self._begin_known_commit(forms)

    def reject(self) -> None:
        """Discard the staged marks along with the rest of the review.

        Blocked only while a commit is in flight, where the answer is neither
        "kept" nor "discarded" yet. Shutdown reaches past this through
        :meth:`force_reject`.
        """
        if self._known_commit_running:
            return
        super().reject()

    def closeEvent(self, a0: QCloseEvent | None) -> None:  # noqa: N802 - Qt override
        """Refuse the window X while a Known Words commit is in flight."""
        if self._known_commit_running:
            if a0 is not None:
                a0.ignore()
            return
        super().closeEvent(a0)

    def force_reject(self) -> None:
        """Reject even mid-commit — the forced path for teardown and shutdown.

        A write already running may still land (it is a single sqlite
        transaction with no cancellation point), but the review is abandoned
        and no card selection is released. Bumping the generation is what stops
        a late success from calling ``accept`` on a dialog nobody is waiting on.
        """
        self._known_commit_gen += 1
        self._known_commit_running = False
        self._cancel_known_commit_worker()
        self._set_decision_enabled(True)
        super().reject()

    def _cancel_known_commit_worker(self) -> None:
        """Silence the commit worker if it has not emitted yet. Detach is teardown's job."""
        worker = self._known_commit_worker
        self._known_commit_worker = None
        if worker is not None:
            with contextlib.suppress(RuntimeError):
                worker.cancel()

    def _set_decision_enabled(self, enabled: bool) -> None:
        """Enable/disable every control that would resolve or extend the review."""
        for button in (self.confirm_button, self.cancel_button):
            button.setEnabled(enabled)
        if enabled:
            self._refresh_known_button()
        else:
            self.add_known_button.setEnabled(False)

    def _begin_known_commit(self, forms: set[str]) -> None:
        """Write the staged forms off the GUI thread; accept only on success."""
        callback = self._commit_known_callback
        if callback is None:  # pragma: no cover - guarded by the caller
            return
        self.clear_screen_issue()
        self._known_commit_gen += 1
        self._known_commit_running = True
        self._set_decision_enabled(False)
        gen = self._known_commit_gen
        self._known_commit_worker = run_off_thread(
            self,
            lambda: callback(forms),
            partial(self._on_known_commit_done, gen),
            partial(self._on_known_commit_failed, gen),
        )

    def _on_known_commit_done(self, gen: int, _result: object) -> None:
        if gen != self._known_commit_gen or self._closing:
            return
        self._known_commit_worker = None
        self._known_commit_running = False
        self._pending_known_forms.clear()
        super().accept()

    def _on_known_commit_failed(self, gen: int, message: str) -> None:
        if gen != self._known_commit_gen or self._closing:
            return
        self._known_commit_worker = None
        self._known_commit_running = False
        self._set_decision_enabled(True)
        logger.error("Known Words commit failed, review left open: %s", message)
        self.show_screen_issue(
            ScreenIssue(
                summary=self.tr("Known Words could not be saved, so no cards were created. Confirm again to retry."),
                details=message,
            )
        )

    def _row_is_active(self, row: int) -> bool:
        """Whether a row hasn't already been marked known (checkbox still toggles)."""
        item = self.table.item(row, 0)
        return item is not None and self._is_checkable(item)

    def _mark_row_known(self, row: int) -> None:
        """Mark a row staged-known: labelled, struck through, grey, unchecked, locked."""
        check_item = self.table.item(row, 0)
        if check_item:
            # Remembered BEFORE the uncheck, so _unmark_row_known can put back
            # what the user chose instead of a default.
            self._known_prior_check[check_item.data(Qt.ItemDataRole.UserRole)] = check_item.checkState()
            check_item.setCheckState(Qt.CheckState.Unchecked)
            # Strip the checkable flag so bulk actions / the include/exclude key can't re-include it.
            check_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            # "pending" is the whole point: nothing has been written yet, and
            # Cancel will discard this. The include column is ResizeToContents,
            # so it widens to fit the label and shrinks back without it.
            check_item.setText(self.tr("Known · pending"))
        grey = QColor(128, 128, 128)
        for col in range(1, self.table.columnCount()):
            item = self.table.item(row, col)
            if item:
                font = item.font()
                font.setStrikeOut(True)
                item.setFont(font)
                item.setForeground(grey)

    def _unmark_row_known(self, row: int) -> None:
        """Undo :meth:`_mark_row_known` — the row rejoins the review.

        The exact inverse, cell for cell. The checkable flag comes back, so the
        bulk verbs and the include/exclude key can reach the row again; the "Known · pending"
        label goes, and column 0's ResizeToContents rule shrinks the column back
        on its own.

        The foreground is CLEARED rather than repainted a colour.
        ``make_table_item`` never sets one, so an empty ForegroundRole is the
        state a fresh row is in — and a hard-coded black would survive a theme
        change into an unreadable cell.
        """
        check_item = self.table.item(row, 0)
        if check_item:
            check_item.setFlags(
                Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            )
            check_item.setText("")
            prior = self._known_prior_check.pop(check_item.data(Qt.ItemDataRole.UserRole), Qt.CheckState.Checked)
            check_item.setCheckState(prior)
        for col in range(1, self.table.columnCount()):
            item = self.table.item(row, col)
            if item:
                font = item.font()
                font.setStrikeOut(False)
                item.setFont(font)
                item.setData(Qt.ItemDataRole.ForegroundRole, None)

    def _recompute_pending_known(self) -> None:
        """Re-derive the stage from the table, which is its single source of truth.

        Stripping the checkable flag is what MAKES a row staged, so the marked
        rows ARE the stage. Re-reading them is cheaper to keep correct than
        reference-counting forms, and it means two rows printing the same mined
        form cannot have one unstage silently clear both.
        """
        forms: set[str] = set()
        for row in range(self.table.rowCount()):
            check_item = self.table.item(row, 0)
            if check_item is None or self._is_checkable(check_item):
                continue
            if not self._row_supports_known(row):
                continue
            word_item = self.table.item(row, 1)  # "Word (mined)" column
            if word_item:
                forms.add(word_item.text())
        self._pending_known_forms = forms

    def _refresh_summary(self, visible_rows: list[int] | None = None) -> None:
        """Re-derive everything on screen that describes the current state.

        Called after every sort, filter and checkbox change, because the
        bulk-button labels and the counter are the only places the user can read
        what a bulk action is about to do. A cursor or highlight move takes
        :meth:`_refresh_summary_text` alone: recounting a whole novel's words on
        each arrow key lags.
        """
        visible = self._visible_rows() if visible_rows is None else visible_rows
        self._visible_count = len(visible)
        self._included_count = sum(
            1
            for row in range(self.table.rowCount())
            if (item := self.table.item(row, 0))
            and item.checkState() == Qt.CheckState.Checked
            and (not self._corpus_outside or self._corpus_selection_eligible(item.data(Qt.ItemDataRole.UserRole)))
        )
        self._refresh_summary_text()

    def _refresh_summary_text(self) -> None:
        """Restate position and highlight using the counts already taken."""
        self._refresh_bulk_labels(self._visible_count)
        self._update_word_count()
        self._refresh_example_control()
        self._refresh_candidate_study_control()

    def _refresh_bulk_labels(self, visible: int) -> None:
        """Put each bulk verb's own live count on its own button."""
        highlighted = len(self._highlighted_rows())
        for button, text in (
            (self.select_all_button, tr_format(self.tr("Include visible (%1)"), visible)),
            (self.deselect_all_button, tr_format(self.tr("Exclude visible (%1)"), visible)),
            (self.include_highlighted_button, tr_format(self.tr("Include highlighted (%1)"), highlighted)),
        ):
            button.setText(text)
            button.setAccessibleName(text)
        # A verb with an empty target is a dead control, not a silent no-op.
        self.include_highlighted_button.setEnabled(highlighted > 0)
        self._refresh_known_button()

    def _known_button_labels(self) -> tuple[str, str]:
        """The Known Words verb's two faces: ``(stage, unstage)``.

        One place, because the width pin in :meth:`_build_toolbar_row` measures
        both and :meth:`_refresh_known_button` picks between them.
        """
        return (self.tr("Add to Known Words"), self.tr("Remove from Known Words"))

    def _refresh_known_button(self) -> None:
        """Name the click this button is about to perform, for the current target.

        Mirrors :meth:`_on_add_to_known`'s rule exactly — any active target row
        means "add", every target already staged means "remove". The label is
        the only statement of which of the two a click will do, so the two rules
        are written to be read together.
        """
        add_label, remove_label = self._known_button_labels()
        raw_targets = self._known_target_rows()
        targets = [row for row in raw_targets if self._row_supports_known(row)]
        removing = bool(targets) and not any(self._row_is_active(row) for row in targets)
        if removing:
            self.add_known_button.setText(remove_label)
            self.add_known_button.setToolTip(
                self.tr("Take the Known · pending mark back off the highlighted rows and return them to this review.")
            )
        else:
            self.add_known_button.setText(add_label)
            self.add_known_button.setToolTip(
                self.tr("Mark highlighted rows Known · pending. Confirm saves them; Cancel discards them.")
            )
        can_mark = (
            self._commit_known_callback is not None
            and not self._known_commit_running
            and (bool(targets) if raw_targets else any(candidate_supports_known(item) for item in self._words))
        )
        self.add_known_button.setEnabled(can_mark)
        self.add_known_button.setAccessibleName(self.add_known_button.text())

    def _update_word_count(self) -> None:
        """Update the counter line: position, included total, filtered total."""
        included = self._included_count
        total = len(self._words)
        shown = self._visible_count
        current = self.table.currentRow()
        if current >= 0 and not self.table.isRowHidden(current):
            position = current + 1
            if shown != self.table.rowCount():
                position = sum(not self.table.isRowHidden(row) for row in range(position))
            template = (
                self.tr("Item %1 of %2 · %3 included · %4 shown of %5")
                if self._has_learning_candidates
                else self.tr("Word %1 of %2 · %3 included · %4 shown of %5")
            )
            text = tr_format(
                template,
                position,
                shown,
                included,
                shown,
                total,
            )
        else:
            text = tr_format(self.tr("%1 included · %2 shown of %3"), included, shown, total)
        self.word_count_label.setText(text)

    def _resolved_word(self, original_index: int) -> TokenizedWord:
        """Return ``original_index``'s ``TokenizedWord`` with all curator edits applied."""
        base = self._words[original_index]
        assert isinstance(base, TokenizedWord)
        if self._enrichment_review is not None:
            # Keep the confirmed occurrence and all native mining choices.
            manual = self._native_study_edits.get(original_index)
            if manual and self._native_study_choices.get(original_index) == "manual":
                return dataclasses.replace(
                    base,
                    study_sentence=manual,
                    study_sentence_source="manual",
                    study_sentence_needs_review=False,
                    study_translation_pair=base.study_translation_pair if base.study_translation_for(manual) else None,
                )
            if (
                base.study_sentence
                and base.study_sentence != base.sentence
                and self._native_study_sentence(
                    original_index,
                    base,
                )
                is None
            ):
                return dataclasses.replace(
                    base,
                    study_sentence=None,
                    study_sentence_source="original",
                    study_sentence_needs_review=False,
                    study_translation_pair=None,
                )
            return base
        word = self._chosen.get(original_index, base)
        override = self._clip_overrides.get(original_index)
        expansion = self._line_expansions.get(original_index, (0, 0))
        frame = self._screenshot_overrides.get(original_index)
        edited = self._sentence_edits.get(original_index)
        # F-10: stamped only for the card front it was made for (an
        # edit or a sentence pick that changed the front lapses it).
        front = edited.mined_form if edited is not None else word.mined_form
        pick = self._dictionary_picks.get(original_index)
        dictionary = pick[1] if pick is not None and pick[0] == front else ""
        if self._is_generated_example(word):
            return dataclasses.replace(
                edited or word,
                clip_override=None,
                line_expansion=(0, 0),
                screenshot_override=None,
                sentence_edit=None,
                dictionary_pick=dictionary or word.dictionary_pick,
            )
        # `expansion != word.line_expansion` rather than `!= (0, 0)`:
        # a word may ARRIVE stamped (the automatic cue merge), and
        # Reset has to be able to write the (0, 0) back over it.
        if (
            override is not None
            or expansion != word.line_expansion
            or frame is not None
            or edited is not None
            or dictionary
        ):
            word = dataclasses.replace(
                word,
                clip_override=override if override is not None else word.clip_override,
                line_expansion=expansion,
                screenshot_override=frame if frame is not None else word.screenshot_override,
                # Intent, not the token: the processor re-tokenises the
                # text after line expansions and re-ranks the result.
                sentence_edit=(
                    SentenceEdit(edited.sentence, edited.surface_start, edited.surface_end)
                    if edited is not None
                    else word.sentence_edit
                ),
                dictionary_pick=dictionary or word.dictionary_pick,
            )
        return word

    def native_session_draft(self) -> dict[str, object]:
        """Capture native review intent, without committing known words or delivery."""
        checked: dict[str, bool] = {}
        implicit_checks: list[int] = []
        for row in range(self.table.rowCount()):
            cell = self.table.item(row, 0)
            if cell is None:
                continue
            idx = cell.data(Qt.ItemDataRole.UserRole)
            if type(idx) is not int:
                continue
            # A staged Known Words action remains intentionally unsaved.
            # Keep the checkbox as it was before that temporary mark.
            state = self._known_prior_check.get(idx, cell.checkState())
            raw_checked = state == Qt.CheckState.Checked
            checked[str(idx)] = raw_checked and self._corpus_selection_eligible(idx)
            if raw_checked and not checked[str(idx)]:
                implicit_checks.append(idx)

        payload: dict[str, object] = {
            "checked": checked,
            "chosen": {str(idx): encode_draft_word(word) for idx, word in self._chosen.items()},
            "edits": {str(idx): encode_draft_word(word) for idx, word in self._sentence_edits.items()},
            "clips": {str(idx): clip for idx, clip in self._clip_overrides.items()},
            "expansions": {str(idx): span for idx, span in self._line_expansions.items()},
            "frames": {str(idx): frame for idx, frame in self._screenshot_overrides.items()},
            "dictionaries": {str(idx): choice for idx, choice in self._dictionary_picks.items()},
            "prefer_study": self._prefer_study_examples,
            "native_study": {str(idx): choice for idx, choice in self._native_study_choices.items()},
            "native_study_edits": {str(idx): text for idx, text in self._native_study_edits.items()},
        }

        if self.corpus_filters is not None:
            payload["corpus"] = {
                "bounds": self.corpus_filters.bounds().to_draft(),
                "explicit_includes": sorted(self._explicit_corpus_includes),
                # Keep the effective "checked" map compatible with earlier
                # builds. These rows had not been unchecked by the user.
                "implicit_checks": sorted(implicit_checks),
            }
        return payload

    def _restore_corpus_draft(self, payload: Mapping[str, Any], checked: dict[int, bool]) -> bool:
        bar = self.corpus_filters
        corpus = payload.get("corpus")
        if bar is None or not isinstance(corpus, dict):
            return False
        bounds = CorpusBounds.from_draft(corpus.get("bounds"))
        explicit = corpus.get("explicit_includes")
        implicit = corpus.get("implicit_checks")
        if bounds is None or not isinstance(explicit, list) or not isinstance(implicit, list):
            return False
        if not bar.restore_bounds(bounds):
            return False
        self._explicit_corpus_includes = {
            idx for idx in explicit if type(idx) is int and idx in self._corpus_evidence and checked.get(idx) is True
        }
        for idx in implicit:
            if (
                type(idx) is int
                and idx in self._corpus_evidence
                and checked.get(idx) is False
                and not bounds.accepts(self._corpus_evidence[idx])
            ):
                checked[idx] = True
        return True

    def restore_native_session_draft(self, payload: Mapping[str, Any]) -> None:
        """Restore after the caller has verified the exact ordered source rows."""
        count = len(self._words)

        def rows(name: str) -> Iterable[tuple[int, Any]]:
            values = payload.get(name)
            if isinstance(values, dict):
                for key, value in values.items():
                    if isinstance(key, str) and key.isascii() and key.isdecimal() and len(key) <= 10:
                        idx = int(key)
                        if 0 <= idx < count:
                            yield idx, value

        for target, name in ((self._chosen, "chosen"), (self._sentence_edits, "edits")):
            for idx, value in rows(name):
                decoded_word = decode_draft_word(value)
                if decoded_word is not None:
                    target[idx] = decoded_word

        for idx, value in rows("clips"):
            if isinstance(value, list) and len(value) == 2 and all(type(v) in (float, int) for v in value):
                low, high = map(float, value)
                if 0 <= low < high < float("inf"):
                    self._clip_overrides[idx] = (low, high)
        for idx, value in rows("expansions"):
            if isinstance(value, list) and len(value) == 2 and all(type(v) is int and v >= 0 for v in value):
                self._line_expansions[idx] = (value[0], value[1])
        for idx, value in rows("frames"):
            if type(value) in (float, int) and 0 <= value < float("inf"):
                self._screenshot_overrides[idx] = float(value)
        for idx, value in rows("dictionaries"):
            if isinstance(value, list) and len(value) == 2 and all(isinstance(v, str) for v in value):
                self._dictionary_picks[idx] = (value[0], value[1])

        preferred = payload.get("prefer_study") if self._study_suggestions_allowed else None
        preference_changed = isinstance(preferred, bool) and preferred != self._prefer_study_examples
        if isinstance(preferred, bool):
            self._prefer_study_examples = preferred
            checkbox = getattr(self, "prefer_study_examples_checkbox", None)
            if checkbox is not None:
                with QSignalBlocker(checkbox):
                    checkbox.setChecked(preferred)
        if self._enrichment_review is not None:
            for idx, text in rows("native_study_edits"):
                if isinstance(self._words[idx], TokenizedWord) and isinstance(text, str) and text.strip():
                    self._native_study_edits[idx] = text.strip()
            for idx, choice in rows("native_study"):
                word = self._words[idx]
                if not isinstance(word, TokenizedWord):
                    continue
                if choice in ("original", "suggested") and (word.study_sentence or idx in self._native_study_edits):
                    self._native_study_choices[idx] = choice
                elif choice == "manual" and idx in self._native_study_edits:
                    self._native_study_choices[idx] = "manual"

        checked = {idx: state for idx, state in rows("checked") if type(state) is bool}
        if "checked" not in payload:
            # Earlier native drafts saved only exclusions. Preserve those
            # choices without guessing any checkbox they did not store.
            excluded = payload.get("excluded")
            if isinstance(excluded, list):
                checked = {idx: False for idx in excluded if type(idx) is int}
        corpus_restored = self._restore_corpus_draft(payload, checked)
        dirty = self._chosen.keys() | self._sentence_edits.keys() | self._line_expansions.keys()
        sorting = self.table.isSortingEnabled()
        with QSignalBlocker(self.table):
            self.table.setSortingEnabled(False)
            try:
                for row in range(self.table.rowCount()):
                    cell = self.table.item(row, 0)
                    if cell is None:
                        continue
                    idx = cell.data(Qt.ItemDataRole.UserRole)
                    if not isinstance(idx, int) or not (0 <= idx < count):
                        continue
                    if idx in checked and self._is_checkable(cell):
                        cell.setCheckState(Qt.CheckState.Checked if checked[idx] else Qt.CheckState.Unchecked)
                    word = self._words[idx]
                    if isinstance(word, LearningCandidate):
                        if preference_changed:
                            self._write_candidate_row(row, idx)
                    elif (
                        idx in dirty
                        or idx in self._native_study_choices
                        or (
                            preference_changed
                            and self._enrichment_review is not None
                            and word.study_sentence
                            and word.study_sentence != word.sentence
                        )
                    ):
                        self._write_pick_cells(row, idx, self._shown_word(idx))
            finally:
                if sorting:
                    self.table.setSortingEnabled(True)
                    self._apply_data_surface()
        if corpus_restored:
            self._apply_search()
            focused_row = self.table.currentRow()
            if focused_row < 0 or self.table.isRowHidden(focused_row):
                self._focus_first_row()
        else:
            self._refresh_summary()
        self._refresh_chosen_sentence()
        self._refresh_candidate_study_control()

    def enrichment_session_draft(self) -> dict[str, object]:
        """Save decisions only, never provider results, from a mixed review."""
        payload = self.native_session_draft()
        payload.update(
            candidate_edits={str(idx): asdict(edit) for idx, edit in self._candidate_edits.items()},
            candidate_occurrences={str(idx): pick for idx, pick in self._chosen_occurrences.items()},
            candidate_study={str(idx): choice for idx, choice in self._candidate_study_choices.items()},
        )
        return payload

    def restore_enrichment_session_draft(self, payload: Mapping[str, Any]) -> None:
        """Restore matched decisions while retaining all rebuilt evidence."""
        self.restore_native_session_draft(payload)

        def rows(name: str) -> Iterable[tuple[int, Any]]:
            values = payload.get(name)
            if isinstance(values, dict):
                for key, value in values.items():
                    if isinstance(key, str) and key.isascii() and key.isdecimal() and len(key) <= 10:
                        idx = int(key)
                        if 0 <= idx < len(self._words):
                            yield idx, value

        for idx, value in rows("candidate_edits"):
            if (
                isinstance(self._words[idx], LearningCandidate)
                and isinstance(value, dict)
                and all(text is None or isinstance(text, str) for text in value.values())
            ):
                try:
                    self._candidate_edits[idx] = CandidateEdit(**value)
                except TypeError:
                    continue
        for idx, value in rows("candidate_occurrences"):
            candidate = self._words[idx]
            if not isinstance(candidate, LearningCandidate):
                continue
            if type(value) is int and 0 <= value < len(candidate.occurrences):
                self._chosen_occurrences[idx] = value
            elif isinstance(value, list) and len(value) == 2 and all(type(part) is int for part in value):
                occurrence, interpretation = value
                if 0 <= occurrence < len(candidate.occurrences) and (
                    0 <= interpretation < len(candidate.occurrences[occurrence].learning_options())
                ):
                    self._chosen_occurrences[idx] = (occurrence, interpretation)
        for idx, value in rows("candidate_study"):
            if isinstance(self._words[idx], LearningCandidate) and value in ("original", "suggested", "manual"):
                self._candidate_study_choices[idx] = value
        dirty = self._candidate_edits.keys() | self._chosen_occurrences.keys() | self._candidate_study_choices.keys()
        if not dirty:
            return
        sorting = self.table.isSortingEnabled()
        with QSignalBlocker(self.table):
            self.table.setSortingEnabled(False)
            try:
                for row in range(self.table.rowCount()):
                    row_index = self._index_for_row(row)
                    if row_index is not None and row_index in dirty:
                        self._write_candidate_row(row, row_index)
            finally:
                if sorting:
                    self.table.setSortingEnabled(True)
                    self._apply_data_surface()
        self._refresh_summary()
        self._refresh_chosen_sentence()
        self._refresh_candidate_study_control()

    def candidate_edits(self) -> dict[int, CandidateEdit]:
        """Return a shallow copy of staged candidate edits keyed by original item index."""
        return dict(self._candidate_edits)

    def get_curation_decisions(self, *, include_native_words_in_candidates: bool = False) -> CurationDecisions:
        """Return the shared accept/reject/edit decisions for every curated row."""
        ordered_items: list[tuple[int, CurationItem, bool]] = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is None:
                continue
            original_index = item.data(Qt.ItemDataRole.UserRole)
            if original_index is None or not (0 <= original_index < len(self._words)):
                continue
            entry = self._words[original_index]
            is_accepted = item.checkState() == Qt.CheckState.Checked and self._corpus_selection_eligible(original_index)
            resolved: CurationItem = (
                entry if isinstance(entry, LearningCandidate) else self._resolved_word(original_index)
            )
            ordered_items.append((original_index, resolved, is_accepted))
        if self._word_family_export_order:
            ordered_items.sort(key=lambda item: self._word_family_export_order[item[0]])
        return build_curation_decisions(
            ordered_items,
            candidate_edits=self._candidate_edits,
            chosen_occurrences=self._chosen_occurrences,
            study_choices={
                idx: choice
                for idx, item in enumerate(self._words)
                if isinstance(item, LearningCandidate) and (choice := self._candidate_study_choice(idx)) is not None
            },
            pending_known_forms=self._pending_known_forms,
            include_native_words_in_candidates=include_native_words_in_candidates,
        )

    def get_curated_candidates(self, *, include_native_words: bool = False) -> list[LearningCandidate]:
        """Return all ``LearningCandidate`` records with final ``curation_state`` and edits."""
        return self.get_curation_decisions(include_native_words_in_candidates=include_native_words).candidates

    def get_selected_words(self) -> list[CurationItem]:
        """Return checked words and accepted ``LearningCandidate`` records in row order.

        Falls back to the original item when no alternative sentence/occurrence
        or field edit was applied. Rejected items are excluded without marking
        them known.
        """
        return self.get_curation_decisions().accepted
