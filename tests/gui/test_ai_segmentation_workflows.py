"""AI segmentation as a step of the quantitative and radiomics workflows.

The window is the utility tool on the workflow's own image; what is tested here
is what the workflows add: where it opens, and what its labels turn into.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ai_tool_fakes import SHAPE, FakeEngine, regions
from message_box_stubs import stub_message_box
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox
from pytestqt.qtbot import QtBot

from qicom.gui.main_window import MainWindow
from qicom.gui.radiomics_main_window import RadiomicsMainWindow
from qicom.gui.tools import ai_segmenter
from qicom.gui.tools.ai_segmenter import PAGE_IMAGE, PAGE_SAVE, PAGE_SEGMENT, AiLabel
from qicom.gui.tools.job_dialog import JobDialog
from qicom.gui.widgets.ai_segmentation_dialog import AiSegmentationDialog, workflow_image
from qicom.gui.widgets.radiomics_roi_panel import method_label
from qicom.gui.workers import wait_for_active_jobs
from qicom.i18n import translator
from qicom.radiomics.models import ImageGeometry, RadiomicsImage
from qicom.segmentation.ai import weights
from qicom.session.storage import SessionStorage

DIALOG = "qicom.gui.widgets.ai_segmentation_dialog"


@pytest.fixture(autouse=True)
def installed(monkeypatch: pytest.MonkeyPatch) -> dict[str, bool]:
    state = {"installed": True}
    monkeypatch.setattr(weights, "runtime_available", lambda: True)
    monkeypatch.setattr(weights, "is_installed", lambda **_kwargs: state["installed"])
    monkeypatch.setattr(ai_segmenter, "SegmentationEngine", FakeEngine)
    # The question about the whole volume: always "Whole volume".
    monkeypatch.setattr(QMessageBox, "exec", _whole_volume)
    translator.set_language("en")
    return state


def _whole_volume(box: QMessageBox) -> int:
    wanted = translator.tr("tools.ai.scope.volume", count=SHAPE[0])
    for button in box.buttons():
        if button.text() == wanted:
            button.click()
    return 0  # any other question is dismissed, as in conftest.py


def _pixels() -> np.ndarray:
    return np.random.default_rng(0).random(SHAPE, dtype=np.float32) * 100


def _segment(qtbot: QtBot, dialog: AiSegmentationDialog, *names: str) -> None:
    """Add every region the fake finds, as labels called `names`."""
    tool = dialog.tool
    tool.run()
    qtbot.waitUntil(lambda: not tool.busy)
    tool._tick_all_button.click()
    if len(names) == 1:
        tool._name.setText(names[0])
        tool.add()
    else:
        tool.add_each()
    qtbot.waitUntil(lambda: not tool.busy)
    if len(names) > 1:
        assert tool.editor is not None
        for label, name in zip(tool.editor.labels, names, strict=True):
            tool.editor.rename_label(label.value, name)
    tool.go_to(PAGE_SAVE)


def _opened(window: Any) -> AiSegmentationDialog:
    dialogs = window.findChildren(AiSegmentationDialog)
    assert len(dialogs) == 1
    return dialogs[0]


class TestDialog:
    @pytest.fixture
    def dialog(self, qtbot: QtBot) -> Iterator[AiSegmentationDialog]:
        widget = AiSegmentationDialog(
            workflow_image(_pixels(), spacing=(5.0, 1.0, 1.0)),
            "tools.ai.workflow.note_radiomics",
            levels=(10.0, 60.0),
            slice_index=2,
        )
        # Kept after closing, to be looked at and for qtbot to dispose of.
        widget.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        qtbot.addWidget(widget)
        widget.show()
        yield widget
        widget.tool._editor = None  # nothing left to ask about when it closes

    def test_it_starts_on_what_the_workflow_showed(self, dialog: AiSegmentationDialog) -> None:
        assert dialog.tool.page == PAGE_SEGMENT
        assert dialog.tool.canvas.current_slice == 2
        assert dialog.tool.canvas.levels == (10.0, 60.0)

    def test_without_the_model_it_starts_by_offering_it(
        self, qtbot: QtBot, installed: dict[str, bool]
    ) -> None:
        installed["installed"] = False
        dialog = AiSegmentationDialog(workflow_image(_pixels()[0]), "tools.ai.workflow.hint")
        qtbot.addWidget(dialog)
        assert dialog.tool.page == PAGE_IMAGE
        assert dialog.tool._page_title(PAGE_IMAGE) == "AI model"

    def test_the_labels_are_handed_over_and_the_window_closes(
        self, qtbot: QtBot, dialog: AiSegmentationDialog
    ) -> None:
        received: list[list[AiLabel]] = []
        dialog.labels_accepted.connect(received.append)
        _segment(qtbot, dialog, "Big", "Small")
        dialog.tool._save_button.click()

        assert [label.name for label in received[0]] == ["Big", "Small"]
        np.testing.assert_array_equal(received[0][0].mask, regions() == 1)
        np.testing.assert_array_equal(received[0][1].mask, regions() == 2)
        assert received[0][0].parameters["method"] == "ai_automatic"
        assert not dialog.isVisible()

    def test_closing_asks_before_losing_labels(
        self, qtbot: QtBot, dialog: AiSegmentationDialog, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answers = [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]
        stub_message_box(monkeypatch, DIALOG, question=lambda *_a, **_k: answers.pop(0))
        _segment(qtbot, dialog, "Organ")
        dialog.reject()
        assert dialog.isVisible()
        dialog.reject()
        assert not dialog.isVisible() and not answers

    def test_closing_with_no_labels_asks_nothing(self, dialog: AiSegmentationDialog) -> None:
        dialog.reject()  # a question here would fail: no dialog is stubbed
        assert not dialog.isVisible()

    def test_an_error_is_shown_and_passed_on(
        self, qtbot: QtBot, dialog: AiSegmentationDialog, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shown: list[str] = []
        passed: list[str] = []
        stub_message_box(monkeypatch, DIALOG, warning=lambda *args: shown.append(args[2]))
        dialog.error_occurred.connect(passed.append)
        dialog.tool._engine.error = ValueError("out of memory")  # type: ignore[attr-defined]
        dialog.tool.run()
        qtbot.waitUntil(lambda: bool(shown))
        assert shown == passed and "out of memory" in shown[0]


class TestQuantitative:
    @pytest.fixture
    def window(self, qtbot: QtBot) -> MainWindow:
        window = MainWindow(storage=SessionStorage(":memory:"))
        qtbot.addWidget(window)
        return window

    def test_the_button_waits_for_the_images(self, window: MainWindow) -> None:
        button = window.roi_manager_panel._ai_button
        assert not button.isEnabled()
        window.roi_manager_panel.set_images_loaded(True)
        assert button.isEnabled()

    def test_nothing_opens_without_an_image(self, window: MainWindow) -> None:
        window._open_ai_segmentation()
        assert not window.findChildren(AiSegmentationDialog)

    def test_labels_become_rois_on_the_slice_on_screen(
        self, qtbot: QtBot, window: MainWindow
    ) -> None:
        view = window.dual_image_view
        view.reference_panel.set_image(_pixels())
        view.comparison_panel.set_image(_pixels())
        view.reference_panel.set_current_index(2)
        window.roi_manager_panel.ai_segmentation_requested.emit()
        dialog = _opened(window)
        assert dialog.tool.canvas.slice_count == 1  # that slice, not the volume

        dialog.tool._engine.shape = SHAPE[1:]  # type: ignore[attr-defined]
        _segment(qtbot, dialog, "Big", "Small")
        dialog.tool._save_button.click()

        pairs = view.list_roi_pairs()
        assert [(pair.name, pair.shape_type) for pair in pairs] == [
            ("Big", "freehand"),
            ("Small", "freehand"),
        ]
        for value, pair in enumerate(pairs, start=1):
            measured = view.get_roi_slice_mask(pair.roi_id, "reference")
            np.testing.assert_array_equal(measured, regions()[1] == value)
            assert pair.created_slice == 2
        assert "2" in window.statusBar().currentMessage()

        window.controller.undo()
        assert [pair.name for pair in view.list_roi_pairs()] == ["Big"]
        window.controller.redo()
        assert [pair.name for pair in view.list_roi_pairs()] == ["Big", "Small"]

    def test_many_regions_show_their_progress_and_can_be_stopped(
        self, window: MainWindow, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dozens of regions froze the window for over ten seconds, long
        enough to be taken for a hang."""
        for panel in (
            window.dual_image_view.reference_panel,
            window.dual_image_view.comparison_panel,
        ):
            panel.set_image(_pixels()[0])
        square = np.zeros(SHAPE[1:], bool)
        square[4:12, 4:12] = True
        labels = [AiLabel(f"R{index}", square, {}) for index in range(12)]
        seen: list[int] = []
        report = JobDialog.report

        def watch(dialog: JobDialog, done: int, total: int) -> None:
            report(dialog, done, total)
            seen.append(done)
            if len(seen) == 16:  # the second time round, after four of them
                dialog.canceled.emit()

        monkeypatch.setattr(JobDialog, "report", watch)
        window._on_ai_labels(labels)
        assert seen == list(range(12))
        assert len(window.dual_image_view.list_roi_pairs()) == 12
        assert window.dual_image_view.updatesEnabled()

        window._on_ai_labels(labels)
        assert seen[12:] == [0, 1, 2, 3]
        assert len(window.dual_image_view.list_roi_pairs()) == 15
        assert "3" in window.statusBar().currentMessage()
        assert window.dual_image_view.updatesEnabled()

    def test_the_user_is_told_what_an_outline_cannot_hold(
        self, window: MainWindow, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        window.dual_image_view.reference_panel.set_image(_pixels()[0])
        shown: list[str] = []
        stub_message_box(
            monkeypatch,
            "qicom.gui.main_window",
            information=lambda *args: shown.append(args[2]),
        )
        ring = np.zeros(SHAPE[1:], bool)
        ring[4:24, 4:24] = True
        square = ring.copy()
        ring[8:20, 8:20] = False
        labels = [
            AiLabel("Ring", ring, {}),
            AiLabel("Square", square, {}),
            AiLabel("Square", square, {}),
            AiLabel("Nothing", np.zeros(SHAPE[1:], bool), {}),
        ]
        window._on_ai_labels(labels)

        names = [pair.name for pair in window.dual_image_view.list_roi_pairs()]
        assert names == ["Ring", "Square", "Square 2"]
        assert len(shown) == 1
        assert "Ring: 64 %" in shown[0] and "Nothing: 0 %" in shown[0]
        assert "Square" not in shown[0]


class TestRadiomics:
    @pytest.fixture
    def errors(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        shown: list[str] = []
        stub_message_box(
            monkeypatch,
            "qicom.gui.radiomics_main_window",
            critical=lambda *args: shown.append(args[2]),
            question=lambda *_a, **_k: QMessageBox.StandardButton.Yes,
        )
        return shown

    @pytest.fixture
    def window(self, qtbot: QtBot, errors: list[str]) -> RadiomicsMainWindow:
        window = RadiomicsMainWindow()
        qtbot.addWidget(window)
        geometry = ImageGeometry(
            spacing=(1.0, 1.0, 5.0),
            origin=(0.0, 0.0, 0.0),
            size=(SHAPE[2], SHAPE[1], SHAPE[0]),
            direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        )
        for role in ("reference", "comparison"):
            image = RadiomicsImage(pixels=_pixels(), geometry=geometry, source_format="array")
            window._on_image_loaded(role, Path(f"{role}.nii.gz"), image)
        return window

    def test_a_whole_volume_becomes_vois_on_both_images(
        self, qtbot: QtBot, window: RadiomicsMainWindow, errors: list[str]
    ) -> None:
        window.segmentation_panel._ai_button.click()
        dialog = _opened(window)
        assert dialog.tool.canvas.slice_count == SHAPE[0]
        _segment(qtbot, dialog, "Big", "Small")
        dialog.tool._save_button.click()
        assert wait_for_active_jobs(5000)
        qtbot.waitUntil(lambda: len(window.controller.rois) == 2)

        assert errors == []
        for value, roi in enumerate(window.controller.rois, start=1):
            assert roi.method == "ai-segmentation"
            np.testing.assert_array_equal(roi.reference_mask, regions() == value)
            np.testing.assert_array_equal(roi.comparison_mask, regions() == value)
            assert roi.parameters["model"] == weights.MODEL_NAME
        assert [roi.name for roi in window.controller.rois] == ["Big", "Small"]
        assert method_label("ai-segmentation") == "AI"

    def test_one_label_that_cannot_be_transferred_does_not_cost_the_others(
        self, qtbot: QtBot, window: RadiomicsMainWindow, errors: list[str]
    ) -> None:
        single = np.zeros(SHAPE, bool)
        single[1, 4, 4] = True  # one voxel is no region
        window._on_ai_labels([AiLabel("Dot", single, {}), AiLabel("Big", regions() == 1, {})])
        assert wait_for_active_jobs(5000)
        qtbot.waitUntil(lambda: bool(errors))

        assert [roi.name for roi in window.controller.rois] == ["Big"]
        assert "Dot: " in errors[0]

    def test_the_panel_speaks_every_language(self, window: RadiomicsMainWindow) -> None:
        translator.set_language("it")
        try:
            panel = window.segmentation_panel
            assert panel._tools_tabs.tabText(2) == "AI"
            assert panel._ai_button.text() == "Segmentazione AI..."
        finally:
            translator.set_language("en")
