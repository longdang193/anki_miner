"""Local corpus evidence and visibility filters for the shared word curator."""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtGui import QFocusEvent, QIntValidator, QKeyEvent
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QLineEdit, QWidget

from anki_miner.config.config import AI_INDIVIDUAL_CEFR_LEVELS
from anki_miner.models import TokenizedWord
from anki_miner.services.frequency.storage import CATEGORICAL_RANK

LEVELS = AI_INDIVIDUAL_CEFR_LEVELS
_LEVEL_INDEX = {level: index for index, level in enumerate(LEVELS, 1)}


@dataclass(frozen=True)
class CorpusEvidence:
    """Only ranks and explicit categorical CEFR labels already indexed locally."""

    levels: tuple[tuple[str, str], ...] = ()
    rank: int | None = None
    rank_sources: tuple[str, ...] = ()

    @classmethod
    def from_word(cls, word: TokenizedWord) -> CorpusEvidence:
        read_rank = word.frequency_rank
        rank = read_rank if read_rank is not None and 0 < read_rank < CATEGORICAL_RANK else None
        levels: list[tuple[str, str]] = []
        sources: list[str] = []
        for source, value, label in word.frequency_sources:
            if value == CATEGORICAL_RANK and label:
                level = label.strip().upper()
                if level in _LEVEL_INDEX:
                    levels.append((level, source))
            elif rank is not None and value == rank:
                sources.append(source)
        return cls(tuple(dict.fromkeys(levels)), rank, tuple(dict.fromkeys(sources)))

    @property
    def level_label(self) -> str:
        present = {level for level, _source in self.levels}
        return " / ".join(level for level in LEVELS if level in present)


@dataclass(frozen=True)
class CorpusBounds:
    min_level: int = 0
    max_level: int = 0
    min_rank: int = 0
    max_rank: int = 0

    def to_draft(self) -> list[int]:
        return [self.min_level, self.max_level, self.min_rank, self.max_rank]

    @classmethod
    def from_draft(cls, value: object) -> CorpusBounds | None:
        if not isinstance(value, list) or len(value) != 4 or any(type(item) is not int for item in value):
            return None
        min_level, max_level, min_rank, max_rank = value
        if not (
            0 <= min_level <= (max_level or len(LEVELS)) <= len(LEVELS)
            and 0 <= min_rank <= (max_rank or CATEGORICAL_RANK - 1) < CATEGORICAL_RANK
        ):
            return None
        return cls(min_level, max_level, min_rank, max_rank)

    @property
    def active(self) -> bool:
        return bool(self.min_level or self.max_level or self.min_rank or self.max_rank)

    def accepts(self, evidence: CorpusEvidence) -> bool:
        if (self.min_level or self.max_level) and not any(
            self.min_level <= _LEVEL_INDEX[level] <= (self.max_level or len(LEVELS))
            for level, _source in evidence.levels
        ):
            return False
        return not (self.min_rank or self.max_rank) or (
            evidence.rank is not None and self.min_rank <= evidence.rank <= (self.max_rank or CATEGORICAL_RANK - 1)
        )


class _RankEdit(QLineEdit):
    """Optional numeric bound; commit on Enter or when leaving the field."""

    value_changed = pyqtSignal(int)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._value = 0
        self._rank_validator = QIntValidator(0, CATEGORICAL_RANK - 1, self)
        self.setValidator(self._rank_validator)

    def value(self) -> int:
        return self._value

    def setValue(self, value: int) -> None:
        value = min(max(value, 0), CATEGORICAL_RANK - 1)
        self.setText(str(value) if value else "")
        if self._value != value:
            self._value = value
            self.value_changed.emit(value)

    def _commit(self) -> None:
        text = self.text()
        value, valid = self._rank_validator.locale().toInt(text)
        if not text:
            self.setValue(0)
        elif valid and 0 <= value < CATEGORICAL_RANK:
            self.setValue(value)
        else:
            self.setValue(self._value)

    def focusOutEvent(self, event: QFocusEvent | None) -> None:  # noqa: N802 - Qt override
        self._commit()
        super().focusOutEvent(event)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:  # noqa: N802 - Qt override
        if (
            event is not None
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and not event.modifiers() & Qt.KeyboardModifier.ControlModifier
        ):
            self._commit()
            event.accept()
            return
        super().keyPressEvent(event)


class CorpusFilterBar(QWidget):
    """Filter offered rows without touching inclusion or the mining configuration."""

    changed = pyqtSignal()

    def __init__(self, *, has_levels: bool, has_ranks: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel(self.tr("CEFR level:"), self))
        self.level_min = self._level_box(self.tr("Minimum CEFR level"), has_levels)
        self.level_max = self._level_box(self.tr("Maximum CEFR level"), has_levels)
        row.addWidget(self.level_min)
        row.addWidget(QLabel(self.tr("to"), self))
        row.addWidget(self.level_max)
        row.addSpacing(12)
        row.addWidget(QLabel(self.tr("Frequency rank:"), self))
        self.rank_min = self._rank_box(self.tr("Minimum frequency rank"), has_ranks)
        self.rank_max = self._rank_box(self.tr("Maximum frequency rank"), has_ranks)
        row.addWidget(self.rank_min)
        row.addWidget(QLabel(self.tr("to"), self))
        row.addWidget(self.rank_max)
        row.addStretch(1)

        self.level_min.currentIndexChanged.connect(self._level_min_changed)
        self.level_max.currentIndexChanged.connect(self._level_max_changed)
        self.rank_min.value_changed.connect(self._rank_min_changed)
        self.rank_max.value_changed.connect(self._rank_max_changed)

    def _level_box(self, name: str, enabled: bool) -> QComboBox:
        box = QComboBox(self)
        box.setAccessibleName(name)
        box.addItem(self.tr("Any"), 0)
        for level in LEVELS:
            box.addItem(level, _LEVEL_INDEX[level])
        box.setEnabled(enabled)
        box.setToolTip(
            self.tr("Match any explicit CEFR level from loaded corpus data.")
            if enabled
            else self.tr("No explicit CEFR labels are available for these words.")
        )
        return box

    def _rank_box(self, name: str, enabled: bool) -> _RankEdit:
        box = _RankEdit(self)
        box.setAccessibleName(name)
        box.setPlaceholderText(self.tr("Any"))
        box.setEnabled(enabled)
        box.setToolTip(
            self.tr("Type a rank, or leave blank for Any. Rank 1 is the most common.")
            if enabled
            else self.tr("No numeric corpus ranks are available for these words.")
        )
        return box

    def bounds(self) -> CorpusBounds:
        return CorpusBounds(
            self.level_min.currentIndex(), self.level_max.currentIndex(), self.rank_min.value(), self.rank_max.value()
        )

    def restore_bounds(self, bounds: CorpusBounds) -> bool:
        """Restore persisted filters without firing a search per field."""
        if (bounds.min_level or bounds.max_level) and not self.level_min.isEnabled():
            return False
        if (bounds.min_rank or bounds.max_rank) and not self.rank_min.isEnabled():
            return False
        with (
            QSignalBlocker(self.level_min),
            QSignalBlocker(self.level_max),
            QSignalBlocker(self.rank_min),
            QSignalBlocker(self.rank_max),
        ):
            self.level_min.setCurrentIndex(bounds.min_level)
            self.level_max.setCurrentIndex(bounds.max_level)
            self.rank_min.setValue(bounds.min_rank)
            self.rank_max.setValue(bounds.max_rank)
        return True

    def _level_min_changed(self, minimum: int) -> None:
        maximum = self.level_max.currentIndex()
        if maximum and minimum > maximum:
            with QSignalBlocker(self.level_max):
                self.level_max.setCurrentIndex(minimum)
        self.changed.emit()

    def _level_max_changed(self, maximum: int) -> None:
        if maximum and self.level_min.currentIndex() > maximum:
            with QSignalBlocker(self.level_min):
                self.level_min.setCurrentIndex(maximum)
        self.changed.emit()

    def _rank_min_changed(self, minimum: int) -> None:
        maximum = self.rank_max.value()
        if maximum and minimum > maximum:
            with QSignalBlocker(self.rank_max):
                self.rank_max.setValue(minimum)
        self.changed.emit()

    def _rank_max_changed(self, maximum: int) -> None:
        if maximum and self.rank_min.value() > maximum:
            with QSignalBlocker(self.rank_min):
                self.rank_min.setValue(maximum)
        self.changed.emit()
