"""User-facing controls for work reused when a media job is started again."""

from __future__ import annotations

from PyQt6.QtWidgets import QCheckBox, QLabel, QVBoxLayout, QWidget

from anki_miner.config import AnkiMinerConfig
from anki_miner.services.media_mining_sessions import MediaMiningSession


class MediaSessionOptions(QWidget):
    def __init__(self, config: AnkiMinerConfig, *, transcribes: bool = False, interactive: bool = True) -> None:
        super().__init__()
        self._transcribes = transcribes
        self._interactive = interactive
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.reuse_checkbox = QCheckBox(self.tr("Reuse saved mining work"))
        self.reuse_checkbox.setChecked(True)
        self.reuse_checkbox.setToolTip(
            self.tr(
                "Matching subtitle mining results and unfinished review choices are kept locally. "
                "Clear this box to start over for this run."
            )
        )
        self.status = QLabel()
        self.status.setObjectName("helper-text")
        self.status.setWordWrap(True)
        layout.addWidget(self.reuse_checkbox)
        layout.addWidget(self.status)
        self.update_status(config)

    def update_status(self, config: AnkiMinerConfig, *, interactive: bool | None = None) -> None:
        if interactive is not None:
            self._interactive = interactive
        if not config.ai_enabled:
            ai = self.tr("AI enrichment: Off.")
        elif self._interactive:
            ai = self.tr("AI enrichment: Available; starting it sends selected text to the configured provider.")
        else:
            ai = self.tr("AI enrichment: On; unattended mining can send text to the configured provider.")
        if self._transcribes:
            transcription = self.tr("Transcription: Local when selected or used as a fallback.")
        else:
            transcription = self.tr("Transcription: Off; this workflow uses supplied subtitles.")
        self.status.setText(f"{transcription} {ai}")

    def new_job(self, config: AnkiMinerConfig) -> MediaMiningSession:
        return MediaMiningSession(config, start_fresh=not self.reuse_checkbox.isChecked())
