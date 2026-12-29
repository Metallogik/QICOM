"""Tests for the AI segmentation tool: its model panel, its four pages, its jobs.

A fake engine stands in for the model, so these run without PyTorch too; what
the real engine does is tested in tests/segmentation/test_ai_engine.py.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from ai_tool_fakes import SHAPE, FakeEngine, regions
from message_box_stubs import stub_message_box
from PySide6.QtWidgets import QMessageBox
from pytestqt.qtbot import QtBot

from qicom.gui.guidance import is_next
from qicom.gui.tools import ai_model_panel, ai_segmenter
from qicom.gui.tools.ai_model_panel import AiModelPanel
from qicom.gui.tools.ai_segmenter import (
    METHOD_AUTOMATIC,
    METHOD_CLICK,
    METHOD_SIMILAR,
    PAGE_CHOOSE,
    PAGE_IMAGE,
    PAGE_SAVE,
    PAGE_SEGMENT,
    AiSegmenterTool,
    SliceProgress,
    duration_text,
    region_overlay,
    similarity_overlay,
)
from qicom.gui.tools.image_source import ToolImage
from qicom.gui.tools.job_dialog import JobDialog
from qicom.i18n import translator
from qicom.io.geometry import unknown_geometry
from qicom.io.models import make_loaded_image
from qicom.segmentation.ai import weights
from qicom.segmentation.ai.regions import RegionMap, region_map
from qicom.verified_download import DownloadCancelled


def _image(pixels: np.ndarray) -> ToolImage:
    loaded = make_loaded_image(
        pixels,
        data_range=100.0,
        source_format="dicom-series",
        source_dtype="int16",
        source_paths=(),
        source="phantom",
    )
    return ToolImage(loaded, unknown_geometry(pixels.shape), "phantom", "CT")


@pytest.fixture(autouse=True)
def _model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, bool]:
    """PyTorch and the model, present or not, as each test decides."""
    state = {"torch": True, "installed": True}
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    monkeypatch.setattr(weights, "runtime_available", lambda: state["torch"])
    monkeypatch.setattr(weights, "is_installed", lambda **_kwargs: state["installed"])

    def forbidden(**_kwargs: object) -> None:
        raise AssertionError("test reached the real download")

    monkeypatch.setattr(weights, "download_model", forbidden)
    return state


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def tool(qtbot: QtBot, engine: FakeEngine) -> AiSegmenterTool:
    widget = AiSegmenterTool(engine=engine)  # type: ignore[arg-type]
    qtbot.addWidget(widget)
    widget.set_image(_image(np.random.default_rng(0).random(SHAPE, dtype=np.float32) * 100))
    widget.go_to(PAGE_SEGMENT)
    return widget


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Answers the whole-volume question with `answer`, keeping what it said."""
    state: dict[str, Any] = {"answer": "volume", "texts": []}

    def answer(box: QMessageBox) -> int:
        state["texts"].append((box.text(), box.informativeText()))
        state["default"] = box.defaultButton().text()
        wanted = {
            "volume": translator.tr("tools.ai.scope.volume", count=SHAPE[0]),
            "slice": translator.tr("tools.ai.scope.slice"),
            "cancel": translator.tr("tools.job.cancel"),
        }[state["answer"]]
        next(button for button in box.buttons() if button.text() == wanted).click()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", answer)
    return state


def _idle(qtbot: QtBot, tool: AiSegmenterTool) -> None:
    qtbot.waitUntil(lambda: not tool.busy)


def _click(qtbot: QtBot, tool: AiSegmenterTool, method: str) -> None:
    """Run a method that starts from a point on slice 1."""
    tool.canvas.set_slice(1)
    tool.set_method(method)
    tool.canvas.pixel_clicked.emit(5, 6)
    tool.run()
    _idle(qtbot, tool)


class TestWholeVolumeQuestion:
    def test_it_warns_about_the_time_and_can_do_every_slice(
        self, qtbot: QtBot, tool: AiSegmenterTool, engine: FakeEngine, asked: dict[str, Any]
    ) -> None:
        tool.run()
        _idle(qtbot, tool)

        text, details = asked["texts"][0]
        assert "4" in text
        assert translator.tr("tools.ai.scope.time_unknown") in details
        assert translator.tr("tools.ai.scope.cancel_hint") in details
        assert engine.calls == [("automatic", {"slice_index": None})]
        assert tool.page == PAGE_CHOOSE
        assert isinstance(tool.result, RegionMap) and len(tool.result.regions) == 2

    def test_it_gives_the_measured_time_when_there_is_one(
        self, qtbot: QtBot, tool: AiSegmenterTool, engine: FakeEngine, asked: dict[str, Any]
    ) -> None:
        engine.seconds = 600.0
        tool.run()
        _idle(qtbot, tool)
        assert duration_text(600.0) in asked["texts"][0][1]

    def test_the_safe_answer_is_the_slice_on_screen(
        self, qtbot: QtBot, tool: AiSegmenterTool, engine: FakeEngine, asked: dict[str, Any]
    ) -> None:
        asked["answer"] = "slice"
        tool.canvas.set_slice(2)
        tool.run()
        _idle(qtbot, tool)

        assert asked["default"] == translator.tr("tools.ai.scope.slice")
        assert engine.calls == [("automatic", {"slice_index": 2})]

    def test_cancel_starts_nothing(
        self, tool: AiSegmenterTool, engine: FakeEngine, asked: dict[str, Any]
    ) -> None:
        asked["answer"] = "cancel"
        tool.run()
        assert not tool.busy and engine.calls == [] and tool.page == PAGE_SEGMENT

    def test_a_2d_image_is_not_asked_about(
        self, qtbot: QtBot, tool: AiSegmenterTool, asked: dict[str, Any]
    ) -> None:
        tool.set_image(_image(np.ones(SHAPE[1:], dtype=np.float32)))
        tool.run()
        _idle(qtbot, tool)
        assert asked["texts"] == [] and tool.page == PAGE_CHOOSE


class TestCancellingAVolume:
    def test_the_dialog_stays_until_the_work_has_stopped(
        self, qtbot: QtBot, tool: AiSegmenterTool, engine: FakeEngine, asked: dict[str, Any]
    ) -> None:
        engine.wait_for_cancel = True
        tool.run()
        dialog = tool.findChild(JobDialog)
        assert dialog is not None and dialog.isVisible()
        qtbot.waitUntil(lambda: dialog.value() == 25)
        assert translator.tr("tools.ai.progress.slice", index=2, count=4) in dialog.labelText()

        with qtbot.waitSignal(tool.status_message) as message:
            dialog.close()
            assert dialog.isVisible() and dialog.stopping
            assert dialog.labelText() == translator.tr("tools.job.stopping")

        assert message.args == [translator.tr("tools.ai.stopped")]
        assert not tool.busy and tool.result is None and tool.page == PAGE_SEGMENT


class TestRegions:
    @pytest.fixture(autouse=True)
    def _found(self, qtbot: QtBot, tool: AiSegmenterTool, asked: dict[str, Any]) -> None:
        tool.run()
        _idle(qtbot, tool)

    def test_the_table_says_where_each_region_runs(self, tool: AiSegmenterTool) -> None:
        cells = [tool._regions_table.item(row, 3).text() for row in range(2)]
        assert cells == ["1–4", "2–3"]

    def test_a_region_on_one_slice_shows_one_number(self) -> None:
        assert ai_segmenter._slice_range(region_map(np.eye(3, dtype=np.uint16)).regions[0]) == "1"

    def test_a_click_on_the_image_ticks_and_unticks(self, tool: AiSegmenterTool) -> None:
        tool.canvas.set_slice(1)
        tool.canvas.pixel_clicked.emit(26, 26)
        assert tool.ticked == {2}
        tool.canvas.pixel_clicked.emit(0, 0)  # on no region
        assert tool.ticked == {2}
        tool.canvas.pixel_clicked.emit(26, 26)
        assert tool.ticked == set()

    def test_ticked_regions_become_one_label(self, qtbot: QtBot, tool: AiSegmenterTool) -> None:
        tool._tick_all_button.click()
        assert tool.ticked == {1, 2}
        assert not tool._add_button.isEnabled()  # until it has a name
        tool._name.setText("Organ")
        assert is_next(tool._add_button)
        tool.add()
        _idle(qtbot, tool)

        assert tool.editor is not None
        assert [label.name for label in tool.editor.labels] == ["Organ"]
        np.testing.assert_array_equal(tool.editor.data > 0, regions() > 0)
        assert tool.ticked == set() and tool._regions_table.rowCount() == 0
        assert is_next(tool._next_button) and is_next(tool._another_button)

    def test_or_one_label_each(self, qtbot: QtBot, tool: AiSegmenterTool) -> None:
        tool.set_ticked(1, True)
        tool.set_ticked(2, True)
        tool.add_each()
        _idle(qtbot, tool)

        assert tool.editor is not None
        counts = tool.editor.counts()
        assert [counts[label.value] for label in tool.editor.labels] == [4 * 18 * 18, 2 * 36]

    def test_a_region_already_used_cannot_be_ticked_again(
        self, qtbot: QtBot, tool: AiSegmenterTool
    ) -> None:
        tool.set_ticked(1, True)
        tool.add_each()
        _idle(qtbot, tool)
        tool.set_ticked(1, True)
        tool._tick_all_button.click()
        assert tool.ticked == {2}

    def test_choosing_a_row_shows_the_region(self, tool: AiSegmenterTool) -> None:
        tool.canvas.set_slice(3)
        tool._regions_table.setCurrentCell(1, 0)
        assert tool.canvas.current_slice in (1, 2)

    def test_more_labels_than_a_map_holds_are_refused(
        self, qtbot: QtBot, tool: AiSegmenterTool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(ai_segmenter, "MAX_LABELS", 1)
        tool.set_ticked(1, True)
        tool.set_ticked(2, True)
        with qtbot.waitSignal(tool.error_occurred):
            tool.add_each()
        tool.set_ticked(2, False)
        tool.add_each()
        _idle(qtbot, tool)
        tool.set_ticked(2, True)
        tool._name.setText("One too many")
        with qtbot.waitSignal(tool.error_occurred):
            tool.add()
        assert tool.editor is not None and len(tool.editor.labels) == 1


class TestClick:
    def test_nothing_runs_without_a_point_inside(
        self, tool: AiSegmenterTool, engine: FakeEngine
    ) -> None:
        tool.set_method(METHOD_CLICK)
        assert not tool._run_button.isEnabled()
        tool.add_point(3, 3, include=False)
        tool.run()
        assert not tool._run_button.isEnabled() and engine.calls == []

    def test_points_belong_to_one_slice(self, tool: AiSegmenterTool) -> None:
        tool.set_method(METHOD_CLICK)
        tool.canvas.set_slice(0)
        tool.canvas.pixel_clicked.emit(1, 2)
        tool._exclude_radio.setChecked(True)
        tool.canvas.pixel_clicked.emit(3, 4)
        assert [(p.row, p.column, p.include) for p in tool.points] == [
            (1, 2, True),
            (3, 4, False),
        ]
        assert len(tool.canvas._markers.data) == 2
        tool.canvas.set_slice(1)
        assert len(tool.canvas._markers.data) == 0
        tool.canvas.pixel_clicked.emit(5, 6)
        assert len(tool.points) == 1
        tool.clear_points()
        assert tool.points == ()

    def test_the_chosen_outline_is_followed_through_the_volume(
        self, qtbot: QtBot, tool: AiSegmenterTool, engine: FakeEngine, asked: dict[str, Any]
    ) -> None:
        _click(qtbot, tool, METHOD_CLICK)
        assert tool.page == PAGE_CHOOSE and tool.selected_candidate == 1
        assert not any(is_next(b) for b in (tool._another_button, tool._next_button))
        tool._candidate_buttons[0].setChecked(True)
        tool._name.setText("Vessel")
        tool.add()
        _idle(qtbot, tool)

        assert [name for name, _details in engine.calls] == ["candidates", "follow"]
        assert tool.editor is not None
        assert np.count_nonzero(tool.editor.data) == 4 * 16

    def test_or_kept_on_its_slice(
        self, qtbot: QtBot, tool: AiSegmenterTool, asked: dict[str, Any]
    ) -> None:
        asked["answer"] = "slice"
        _click(qtbot, tool, METHOD_CLICK)
        tool._name.setText("Vessel")
        tool.add()

        assert tool.editor is not None
        assert np.flatnonzero(tool.editor.data.any(axis=(1, 2))).tolist() == [1]

    def test_thinking_better_of_it_adds_nothing(
        self, qtbot: QtBot, tool: AiSegmenterTool, asked: dict[str, Any]
    ) -> None:
        asked["answer"] = "cancel"
        _click(qtbot, tool, METHOD_CLICK)
        tool._name.setText("Vessel")
        tool.add()
        assert tool.editor is not None and tool.editor.labels == ()

    def test_finding_nothing_says_so(
        self,
        qtbot: QtBot,
        tool: AiSegmenterTool,
        engine: FakeEngine,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        told: list[str] = []
        stub_message_box(
            monkeypatch,
            "qicom.gui.tools.ai_segmenter",
            information=lambda *args: told.append(args[2]),
        )
        engine.empty = True
        _click(qtbot, tool, METHOD_CLICK)
        qtbot.waitUntil(lambda: bool(told))
        assert told == [translator.tr("tools.ai.nothing_found")]
        assert tool.page == PAGE_SEGMENT


class TestSimilarity:
    def test_the_threshold_decides_what_is_added(
        self, qtbot: QtBot, tool: AiSegmenterTool, engine: FakeEngine, asked: dict[str, Any]
    ) -> None:
        _click(qtbot, tool, METHOD_SIMILAR)
        assert engine.calls == [("similarity", {"whole_volume": False})]
        tool._threshold.setValue(100)
        tool._name.setText("Alike")
        tool.add()
        _idle(qtbot, tool)

        assert engine.calls[-1] == ("similarity", {"whole_volume": True})
        assert tool.editor is not None
        assert np.count_nonzero(tool.editor.data[0]) == 8 * 8  # up to the first cell's centre
        assert tool.editor.data.any(axis=(1, 2)).all()

    def test_or_only_on_the_slice_already_compared(
        self, qtbot: QtBot, tool: AiSegmenterTool, engine: FakeEngine, asked: dict[str, Any]
    ) -> None:
        asked["answer"] = "slice"
        _click(qtbot, tool, METHOD_SIMILAR)
        tool._name.setText("Alike")
        tool.add()
        assert len(engine.calls) == 1
        assert tool.editor is not None
        assert np.flatnonzero(tool.editor.data.any(axis=(1, 2))).tolist() == [1]


class TestFailures:
    def test_a_damaged_model_sends_back_to_the_download(
        self,
        qtbot: QtBot,
        tool: AiSegmenterTool,
        engine: FakeEngine,
        asked: dict[str, Any],
        _model: dict[str, bool],
    ) -> None:
        engine.error = RuntimeError("integrity check")
        with qtbot.waitSignal(tool.error_occurred):
            tool.run()
            _model["installed"] = False  # as the engine removes the file
        assert tool.page == PAGE_IMAGE and not tool.busy
        assert is_next(tool.model.download_button)


class TestSaving:
    def test_labels_are_saved_as_the_segmenter_saves_them(
        self, qtbot: QtBot, tool: AiSegmenterTool, asked: dict[str, Any], tmp_path: Path
    ) -> None:
        tool.run()
        _idle(qtbot, tool)
        tool.set_ticked(1, True)
        tool._name.setText("Organ")
        tool.add()
        _idle(qtbot, tool)
        tool.go_to(PAGE_SAVE)
        assert is_next(tool._save_button)
        target = tmp_path / "seg.nii.gz"
        tool.save_to(target)
        _idle(qtbot, tool)

        saved = np.asarray(nib.load(str(target)).dataobj)
        assert np.count_nonzero(saved) == 4 * 18 * 18
        table = json.loads((tmp_path / "seg.nii.gz.json").read_text(encoding="utf-8"))
        text = json.dumps(table)
        assert "Organ" in text and "ai_automatic" in text
        assert weights.MODEL_REVISION in text and weights.CHECKPOINT.sha256 in text
        assert not is_next(tool._save_button)

    def test_undo_hide_rename_and_remove(
        self, qtbot: QtBot, tool: AiSegmenterTool, asked: dict[str, Any]
    ) -> None:
        tool.run()
        _idle(qtbot, tool)
        tool.set_ticked(1, True)
        tool.add_each()
        _idle(qtbot, tool)
        assert tool.editor is not None
        tool._labels_table.item(0, 0).setText("Liver")
        assert tool.editor.labels[0].name == "Liver"
        tool._labels_table.setCurrentCell(0, 0)
        tool._remove_label_button.click()
        assert tool.editor.labels == ()
        tool.undo()
        assert [label.name for label in tool.editor.labels] == ["Liver"]
        tool.redo()
        assert tool.editor.labels == ()

    def test_another_image_does_not_silently_discard_labels(
        self,
        qtbot: QtBot,
        tool: AiSegmenterTool,
        asked: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tool.run()
        _idle(qtbot, tool)
        tool.set_ticked(1, True)
        tool.add_each()
        _idle(qtbot, tool)
        stub_message_box(
            monkeypatch,
            "qicom.gui.tools.ai_segmenter",
            question=lambda *_args: QMessageBox.StandardButton.No,
        )
        kept = tool.editor
        tool.source.image_loaded.emit(_image(np.ones(SHAPE, dtype=np.float32)))
        assert tool.editor is kept


class TestModelPanel:
    def test_without_the_model_the_tool_offers_only_the_download(
        self, qtbot: QtBot, _model: dict[str, bool]
    ) -> None:
        _model["installed"] = False
        tool = AiSegmenterTool(engine=FakeEngine())  # type: ignore[arg-type]
        qtbot.addWidget(tool)
        tool.set_image(_image(np.ones(SHAPE, dtype=np.float32)))
        tool.go_to(PAGE_SEGMENT)

        assert tool.page == PAGE_IMAGE
        assert is_next(tool.model.download_button)
        text = tool.model._text.text()
        assert weights.MODEL_PAGE in text and weights.LICENSE_URL in text and "889" in text

    def test_without_pytorch_it_says_why_and_offers_nothing(
        self, qtbot: QtBot, _model: dict[str, bool]
    ) -> None:
        _model["torch"] = False
        panel = AiModelPanel()
        qtbot.addWidget(panel)

        assert not panel.ready and not panel.can_download
        assert panel._text.text() == translator.tr("tools.ai.model.no_runtime")
        panel.download()  # does nothing: the real one would fail the test

    def test_a_download_reports_and_unlocks_the_tool(
        self, qtbot: QtBot, _model: dict[str, bool], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _model["installed"] = False
        panel = AiModelPanel()
        qtbot.addWidget(panel)

        def download(*, on_progress: Callable[[int, int], None], should_cancel: Any) -> None:
            on_progress(444_000_000, 888_000_000)
            _model["installed"] = True

        monkeypatch.setattr(ai_model_panel.weights, "download_model", download)
        with qtbot.waitSignal(panel.state_changed):
            panel.download_button.click()
        assert panel.ready and panel.download_button.isHidden()

    def test_a_cancelled_download_is_not_an_error(
        self, qtbot: QtBot, _model: dict[str, bool], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _model["installed"] = False
        panel = AiModelPanel()
        qtbot.addWidget(panel)
        errors: list[str] = []
        panel.error_occurred.connect(errors.append)

        def download(**_kwargs: object) -> None:
            raise DownloadCancelled

        monkeypatch.setattr(ai_model_panel.weights, "download_model", download)
        with qtbot.waitSignal(panel.state_changed):
            panel.download()
        assert errors == [] and panel.can_download and panel.download_button.isEnabled()

    def test_a_failed_download_can_be_tried_again(
        self, qtbot: QtBot, _model: dict[str, bool], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _model["installed"] = False
        panel = AiModelPanel()
        qtbot.addWidget(panel)

        def download(**_kwargs: object) -> None:
            raise OSError("no network")

        monkeypatch.setattr(ai_model_panel.weights, "download_model", download)
        with qtbot.waitSignal(panel.error_occurred):
            panel.download()
        assert panel.download_button.isEnabled()


class TestProgressText:
    def test_the_time_left_ignores_loading_the_model(self) -> None:
        now = [0.0]
        describe = SliceProgress(10, clock=lambda: now[0])
        slice_text = translator.tr("tools.ai.progress.slice", index=1, count=10)

        assert describe(0, 1000) == slice_text
        now[0] = 500.0  # a long load; the clock starts after it
        assert describe(50, 1000) == slice_text
        now[0] = 560.0
        text = describe(150, 1000)
        left = translator.tr("tools.ai.progress.left", time=duration_text(510.0))
        assert text == f"{translator.tr('tools.ai.progress.slice', index=2, count=10)} · {left}"
        assert describe(1000, 1000) == translator.tr("tools.ai.progress.slice", index=10, count=10)

    def test_durations_in_words(self) -> None:
        assert duration_text(20) == translator.tr("tools.ai.time.under_minute")
        assert duration_text(150) == translator.tr("tools.ai.time.minutes", count=2)
        assert duration_text(3900) == translator.tr("tools.ai.time.hours", hours=1, minutes=5)


class TestOverlays:
    def test_regions_take_their_colour_and_opacity(self) -> None:
        rgba = region_overlay(np.array([[0, 1, 2]], dtype=np.uint8), {1: ("#ff0000", 1.0)})
        assert rgba.tolist() == [[[0, 0, 0, 0], [255, 0, 0, 255], [0, 0, 0, 0]]]

    def test_what_is_similar_enough_stands_out(self) -> None:
        rgba = similarity_overlay(np.array([[0.2, 0.9]], dtype=np.float32), 0.75)
        assert rgba[0, 1].tolist() == [255, 209, 102, 150]
        assert rgba[0, 0, 3] < 20


def test_every_method_has_its_words(tool: AiSegmenterTool) -> None:
    for method in (METHOD_AUTOMATIC, METHOD_CLICK, METHOD_SIMILAR):
        tool.set_method(method)
        assert tool.method == method
        assert "tools.ai" not in tool._method_hint.text()
