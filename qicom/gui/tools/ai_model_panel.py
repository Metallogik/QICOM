"""Whether the AI segmentation can run here, and the button that makes it so.

The model is not part of QICOM: this panel states what would be downloaded,
from where, how large it is and under which licence, before a button starts
it (qicom.segmentation.ai.weights). Nothing else in the tool downloads.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGroupBox, QLabel, QPushButton, QVBoxLayout, QWidget

from qicom.cancellation import ComputationCancelled
from qicom.gui.error_reporting import explained_error
from qicom.gui.tools.job_dialog import ProgressCallback, run_job
from qicom.i18n import translator
from qicom.segmentation.ai import weights
from qicom.verified_download import DownloadCancelled


def _megabytes(size: int) -> str:
    return f"{size / 1e6:.0f}"


def _download(*, progress_callback: ProgressCallback, should_cancel: Callable[[], bool]) -> None:
    try:
        weights.download_model(on_progress=progress_callback, should_cancel=should_cancel)
    except DownloadCancelled as cancelled:
        raise ComputationCancelled from cancelled


class AiModelPanel(QGroupBox):
    """The model's state, and its download on request."""

    state_changed = Signal()
    error_occurred = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._downloading = False
        self._text = QLabel()
        self._text.setWordWrap(True)
        self._text.setOpenExternalLinks(True)
        self._text.setTextFormat(Qt.TextFormat.RichText)
        self.download_button = QPushButton()
        self.download_button.setMinimumHeight(34)
        self.download_button.clicked.connect(self.download)
        layout = QVBoxLayout(self)
        layout.addWidget(self._text)
        layout.addWidget(self.download_button)
        translator.on_language_changed(self.retranslate_ui)
        self.retranslate_ui()

    @property
    def ready(self) -> bool:
        return weights.runtime_available() and weights.is_installed()

    @property
    def can_download(self) -> bool:
        return weights.runtime_available() and not weights.is_installed()

    def download(self) -> None:
        if self._downloading or not self.can_download:
            return
        self._downloading = True
        self.download_button.setEnabled(False)
        run_job(
            self,
            translator.tr("tools.ai.model.downloading", model=weights.MODEL_NAME),
            _download,
            on_success=lambda _result: self._ended(),
            on_error=self._on_failed,
            on_cancel=self._ended,
            describe=lambda done, total: translator.tr(
                "tools.ai.model.progress", done=_megabytes(done), total=_megabytes(total)
            ),
        )

    def _ended(self) -> None:
        self._downloading = False
        self.retranslate_ui()
        self.state_changed.emit()

    def _on_failed(self, message: str) -> None:
        self._ended()
        self.error_occurred.emit(explained_error("tools.ai.model.failed", message))

    def retranslate_ui(self) -> None:
        self.setTitle(translator.tr("tools.ai.model.caption"))
        size = _megabytes(weights.CHECKPOINT.size_bytes)
        if not weights.runtime_available():
            text = translator.tr("tools.ai.model.no_runtime")
        elif weights.is_installed():
            text = translator.tr("tools.ai.model.ready", model=weights.MODEL_NAME)
        else:
            text = translator.tr(
                "tools.ai.model.missing",
                model=f'<a href="{weights.MODEL_PAGE}">NVIDIA {weights.MODEL_NAME}</a>',
                size=size,
                license=f'<a href="{weights.LICENSE_URL}">{weights.LICENSE_NAME}</a>',
            )
        self._text.setText(text)
        self.download_button.setText(translator.tr("tools.ai.model.download", size=size))
        self.download_button.setVisible(self.can_download)
        self.download_button.setEnabled(not self._downloading)


__all__ = ["AiModelPanel"]
