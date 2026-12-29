"""AI segmentation inside a workflow: the utility tool on the workflow's own image.

The quantitative Measure step and the radiomics ROI/VOI step both open this
window on their reference image. It is the AI segmentation tool
(qicom.gui.tools.ai_segmenter) with the image already given and a last page
that hands the labels over, so a region is proposed, chosen and named in the
same way everywhere. What a label becomes is the workflow's business: a
freehand ROI there, a ROI/VOI mask here.

The images stay on this computer, and nothing is measured with the model: it
only draws. Metrics and features are computed from the ROI as from any other.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QDialog, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from qicom.gui.tools.ai_segmenter import PAGE_SEGMENT, AiSegmenterTool
from qicom.gui.tools.image_source import ToolImage
from qicom.gui.widgets.adaptive_layout import fit_window_to_screen
from qicom.i18n import translator
from qicom.io.geometry import LAYOUT_ITK, VolumeGeometry, unknown_geometry
from qicom.io.models import make_loaded_image
from qicom.segmentation.ai.engine import SegmentationEngine


def workflow_image(pixels: np.ndarray, *, spacing: tuple[float, ...] | None = None) -> ToolImage:
    """An image already open in a workflow, as the tool takes it.

    `spacing` is in mm per array axis; it only serves to write a volume in
    millilitres, so it is ignored for a 2D image.
    """
    finite = np.asarray(pixels)[np.isfinite(pixels)]
    extent = float(finite.max() - finite.min()) if finite.size else 0.0
    loaded = make_loaded_image(
        pixels,
        data_range=extent or 1.0,
        source_format="workflow",
        source_dtype=str(np.asarray(pixels).dtype),
        source_paths=(),
        source="workflow",
    )
    geometry = unknown_geometry(pixels.shape)
    if spacing is not None and pixels.ndim == 3:
        geometry = VolumeGeometry(np.eye(4), spacing, known=True, layout=LAYOUT_ITK)
    return ToolImage(loaded, geometry, "")


class AiSegmentationDialog(QDialog):
    """Window-modal: the workflow's images cannot change under the labels."""

    labels_accepted = Signal(object)  # list[AiLabel], just before the window closes
    error_occurred = Signal(str)  # already shown here; for the window's error log

    def __init__(
        self,
        image: ToolImage,
        note_key: str,
        parent: QWidget | None = None,
        *,
        levels: tuple[float, float] | None = None,
        slice_index: int = 0,
        engine: SegmentationEngine | None = None,
    ) -> None:
        super().__init__(parent)
        self._note_key = note_key
        self._note = QLabel()
        self._note.setObjectName("panelSectionHint")
        self._note.setWordWrap(True)
        self._status = QLabel()
        self.tool = AiSegmenterTool(self, engine=engine, embedded=True)
        self.tool.error_occurred.connect(self._on_error)
        self.tool.status_message.connect(self._status.setText)
        self.tool.labels_accepted.connect(self._on_labels_accepted)
        layout = QVBoxLayout(self)
        layout.addWidget(self._note)
        layout.addWidget(self.tool, 1)
        layout.addWidget(self._status)

        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        # In a dialog Enter presses a button: after typing a name, any of them.
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)

        self.tool.set_image(image)
        if levels is not None:
            self.tool.canvas.set_levels(*levels)
        if image.pixels.ndim == 3:
            self.tool.canvas.set_slice(slice_index)
        self.tool.go_to(PAGE_SEGMENT)  # stays on the model's page without the model
        translator.on_language_changed(self.retranslate_ui)
        self.retranslate_ui()
        fit_window_to_screen(self, 1240, 800)

    def _on_error(self, message: str) -> None:
        self.error_occurred.emit(message)
        QMessageBox.warning(self, translator.tr("tools.ai.title"), message)

    def _on_labels_accepted(self, labels: object) -> None:
        self.labels_accepted.emit(labels)
        self.close()

    def _may_leave(self) -> bool:
        if self.tool.busy:
            return False
        if not self.tool.has_unused_labels:
            return True
        answer = QMessageBox.question(
            self,
            translator.tr("tools.ai.title"),
            translator.tr("tools.ai.workflow.discard"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def reject(self) -> None:
        """Escape goes through closeEvent too, which asks."""
        self.close()

    def closeEvent(self, event: QCloseEvent | None) -> None:  # noqa: N802
        if event is None:
            return
        if self._may_leave():
            event.accept()
        else:
            event.ignore()

    def retranslate_ui(self) -> None:
        self.setWindowTitle(translator.tr("tools.ai.title"))
        self._note.setText(translator.tr(self._note_key))


__all__ = ["AiSegmentationDialog", "workflow_image"]
