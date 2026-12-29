"""AI segmentation: the model proposes regions, the user keeps and names them.

Four pages, one step each, with the button to press next in colour, like the
semi-automatic segmenter beside it: open an image, let the model work, choose
from what it found, save. The model (qicom.segmentation.ai) can propose every
region it tells apart, outline the structure under a click, or show what
resembles a point. It knows no anatomy: names come from the user.

It reads one slice at a time and takes seconds for each, so on a volume the
tool always asks first - whole volume, or the slice on screen - and says how
long that may take, from what it has measured on this computer. The work then
runs behind a percentage bar, with the time left and a Cancel button.

The result is a label map like the segmenter's own, in the same files, so
that it can be opened and refined there. Embedded in a workflow
(qicom.gui.widgets.ai_segmentation_dialog) the image is given and the last
page hands the labels over instead of saving them.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from qicom.gui.error_reporting import explained_error
from qicom.gui.guidance import guide
from qicom.gui.tools.ai_model_panel import AiModelPanel
from qicom.gui.tools.image_canvas import ImageCanvas, label_overlay
from qicom.gui.tools.image_source import ImageSource, ToolImage, volume_text
from qicom.gui.tools.job_dialog import ProgressCallback, run_job, staged
from qicom.i18n import translator
from qicom.segmentation.ai import weights
from qicom.segmentation.ai.engine import (
    DETAIL_FAST,
    DETAIL_FINE,
    KIND_AUTOMATIC,
    KIND_FOLLOW,
    KIND_SIMILARITY,
    Candidates,
    PromptPoint,
    SegmentationEngine,
    SimilarityMap,
)
from qicom.segmentation.ai.regions import Region, RegionMap
from qicom.segmentation.label_files import save_label_map
from qicom.segmentation.label_map import MAX_LABELS, PALETTE, UNASSIGNED, LabelMapEditor

METHOD_AUTOMATIC = "automatic"
METHOD_CLICK = "click"
METHOD_SIMILAR = "similar"
METHODS = (METHOD_AUTOMATIC, METHOD_CLICK, METHOD_SIMILAR)
SCOPE_VOLUME = "volume"
SCOPE_SLICE = "slice"
PAGE_IMAGE, PAGE_SEGMENT, PAGE_CHOOSE, PAGE_SAVE = range(4)
_PAGE_KEYS = (
    "tools.segmenter.page.image",
    "tools.ai.page.segment",
    "tools.ai.page.choose",
    "tools.segmenter.page.save",
)
_INCLUDE_COLOR = "#06d6a0"
_EXCLUDE_COLOR = "#ef476f"
_NIFTI_FILTER = "NIfTI (*.nii.gz *.nii)"
_DEFAULT_THRESHOLD = 75


@dataclass(frozen=True)
class Run:
    """The settings one model run used; what builds on its result reuses them."""

    method: str
    slice_index: int
    window: tuple[float, float]
    detail: int
    points: tuple[PromptPoint, ...] = ()

    def parameters(self, **more: object) -> dict[str, object]:
        """How a label came to be, for the label map's .json file."""
        return {
            "method": f"ai_{self.method}",
            "model": weights.MODEL_NAME,
            "model_revision": weights.MODEL_REVISION,
            "model_sha256": weights.CHECKPOINT.sha256,
            "window_low": self.window[0],
            "window_high": self.window[1],
            "detail": self.detail,
            "points": "; ".join(
                f"{'+' if p.include else '-'}({p.row:g}, {p.column:g})" for p in self.points
            ),
            **more,
        }


@dataclass(frozen=True)
class AiLabel:
    """One finished label, as a workflow takes it over."""

    name: str
    mask: np.ndarray
    parameters: dict[str, object]


def duration_text(seconds: float) -> str:
    """A rough duration in words: nobody needs the seconds of an estimate."""
    minutes = round(seconds / 60)
    if minutes < 1:
        return translator.tr("tools.ai.time.under_minute")
    if minutes < 60:
        return translator.tr("tools.ai.time.minutes", count=minutes)
    return translator.tr("tools.ai.time.hours", hours=minutes // 60, minutes=minutes % 60)


class SliceProgress:
    """What a volume job says beside its percentage: the slice and the time left."""

    def __init__(self, slices: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._slices = slices
        self._clock = clock
        self._started: tuple[float, float] | None = None

    def __call__(self, done: int, total: int) -> str:
        fraction = done / total if total > 0 else 0.0
        current = min(self._slices, int(fraction * self._slices) + 1)
        parts = [translator.tr("tools.ai.progress.slice", index=current, count=self._slices)]
        now = self._clock()
        if done > 0 and self._started is None:
            # From the first advance on: loading the model is not a slice's time.
            self._started = (now, fraction)
        elif self._started is not None and fraction - self._started[1] >= 0.02 and fraction < 1:
            began, base = self._started
            left = (now - began) / (fraction - base) * (1 - fraction)
            parts.append(translator.tr("tools.ai.progress.left", time=duration_text(left)))
        return " · ".join(parts)


def _hint() -> QLabel:
    label = QLabel()
    label.setObjectName("panelSectionHint")
    label.setWordWrap(True)
    return label


def _caption() -> QLabel:
    label = QLabel()
    label.setObjectName("toolSectionTitle")
    return label


def _table(columns: int, *, stretch: int) -> QTableWidget:
    table = QTableWidget(0, columns)
    table.setMinimumHeight(170)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.verticalHeader().setVisible(False)
    header = table.horizontalHeader()
    for column in range(columns):
        header.setSectionResizeMode(
            column,
            (
                QHeaderView.ResizeMode.Stretch
                if column == stretch
                else QHeaderView.ResizeMode.ResizeToContents
            ),
        )
    return table


def _cell(text: str, *, color: str | None = None) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
    if color is not None:
        item.setForeground(QColor(color))
    return item


def _slice_range(region: Region) -> str:
    first, last = region.first_slice + 1, region.last_slice + 1
    return str(first) if first == last else f"{first}–{last}"


def _region_color(value: int) -> str:
    return PALETTE[(value - 1) % len(PALETTE)]


def _rgb(color: str) -> tuple[int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


def region_overlay(plane: np.ndarray, colors: dict[int, tuple[str, float]]) -> np.ndarray:
    """RGBA of one slice of proposals, from each value's colour and opacity.

    One table lookup for the whole slice: there can be 255 regions, and the
    slice is redrawn at every step of the wheel.
    """
    table = np.zeros((256, 4), dtype=np.uint8)
    for value, (color, opacity) in colors.items():
        table[value] = (*_rgb(color), round(255 * opacity))
    result: np.ndarray = table[plane]
    return result


def similarity_overlay(plane: np.ndarray, threshold: float) -> np.ndarray:
    """RGBA of one slice of similarity: selected in yellow, the rest fading to blue."""
    rgba = np.zeros((*plane.shape, 4), dtype=np.uint8)
    level = np.clip(plane, 0.0, 1.0)
    rgba[..., 0] = (level * 120).astype(np.uint8)
    rgba[..., 1] = (level * 160).astype(np.uint8)
    rgba[..., 2] = 255
    rgba[..., 3] = (level**2 * 110).astype(np.uint8)
    rgba[plane >= threshold] = (*_rgb("#ffd166"), 150)
    return rgba


def add_regions(
    editor: LabelMapEditor,
    data: np.ndarray,
    groups: Sequence[tuple[str, tuple[int, ...]]],
    parameters: dict[str, object],
    *,
    overwrite: bool,
    progress_callback: ProgressCallback | None = None,
) -> list[int]:
    """One new label per (name, region values) group; returns their values."""
    added = []
    for index, (name, values) in enumerate(groups):
        if progress_callback is not None:
            progress_callback(index, len(groups))
        wanted = np.zeros(256, dtype=bool)
        wanted[list(values)] = True
        label = editor.add_label(name)
        editor.assign(wanted[data], label.value, overwrite=overwrite, parameters=parameters)
        added.append(label.value)
    if progress_callback is not None:
        progress_callback(len(groups), len(groups))
    return added


class AiSegmenterTool(QWidget):
    """Regions proposed by a local AI model, chosen and named by the user."""

    error_occurred = Signal(str)
    status_message = Signal(str)
    labels_accepted = Signal(object)  # list[AiLabel]; embedded only

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        engine: SegmentationEngine | None = None,
        embedded: bool = False,
    ) -> None:
        super().__init__(parent)
        self._embedded = embedded
        self._engine = engine if engine is not None else SegmentationEngine()
        self._image: ToolImage | None = None
        self._editor: LabelMapEditor | None = None
        self._busy = False
        self._saved = False
        self._points: list[PromptPoint] = []
        self._points_slice = 0
        self._run: Run | None = None
        self._result: RegionMap | Candidates | SimilarityMap | None = None
        self._ticked: set[int] = set()
        self._used: set[int] = set()
        self._origins: dict[int, dict[str, object]] = {}
        self._added = False
        self._hidden: set[int] = set()

        self.source = ImageSource()
        self.source.image_loaded.connect(self._on_image_loaded)
        self.source.error_occurred.connect(self.error_occurred)
        self.model = AiModelPanel()
        self.model.error_occurred.connect(self.error_occurred)
        self.model.state_changed.connect(self._refresh)
        self.canvas = ImageCanvas(roi_tools=False)
        self.canvas.set_overlay_provider(self._overlay_for)
        self.canvas.pixel_clicked.connect(self._on_pixel_clicked)
        self.canvas.slice_changed.connect(lambda _index: self._refresh_markers())
        if embedded:
            self.source.setVisible(False)
        else:
            self.source.attach_canvas(self.canvas)

        self._pages = QTabWidget()
        self._pages.setDocumentMode(True)
        tab_bar = self._pages.tabBar()
        if tab_bar is not None:
            tab_bar.setExpanding(True)
        for page in (
            self._build_image_page(),
            self._build_segment_page(),
            self._build_choose_page(),
            self._build_save_page(),
        ):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self._pages.addTab(scroll, "")
        self._pages.currentChanged.connect(self._on_page_changed)
        self._back_button = QPushButton()
        self._back_button.clicked.connect(lambda: self.go_to(self.page - 1))
        self._next_button = QPushButton()
        self._next_button.setMinimumHeight(38)
        self._next_button.clicked.connect(lambda: self.go_to(self.page + 1))
        navigation = QHBoxLayout()
        navigation.addWidget(self._back_button)
        navigation.addWidget(self._next_button, 1)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(self._pages, 1)
        right_layout.addLayout(navigation)
        right.setMinimumWidth(480)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.canvas)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setSizes([700, 500])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

        for key, slot in (
            (QKeySequence.StandardKey.Undo, self.undo),
            (QKeySequence.StandardKey.Redo, self.redo),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)

        translator.on_language_changed(self.retranslate_ui)
        self.retranslate_ui()

    # -- building ----------------------------------------------------------------------

    def _build_image_page(self) -> QWidget:
        page = QWidget()
        self._image_hint = _hint()
        layout = QVBoxLayout(page)
        layout.addWidget(self._image_hint)
        layout.addWidget(self.source)
        layout.addWidget(self.model)
        layout.addStretch(1)
        return page

    def _build_segment_page(self) -> QWidget:
        page = QWidget()
        self._segment_hint = _hint()
        self._method_caption = _caption()
        self._method_group = QButtonGroup(self)
        self._method_buttons: dict[str, QRadioButton] = {}
        layout = QVBoxLayout(page)
        layout.addWidget(self._segment_hint)
        layout.addWidget(self._method_caption)
        for method in METHODS:
            button = QRadioButton()
            self._method_group.addButton(button)
            self._method_buttons[method] = button
            layout.addWidget(button)
        self._method_buttons[METHOD_AUTOMATIC].setChecked(True)
        self._method_group.buttonToggled.connect(self._on_method_changed)
        self._method_hint = _hint()
        layout.addWidget(self._method_hint)

        self._points_box = QWidget()
        points_layout = QVBoxLayout(self._points_box)
        points_layout.setContentsMargins(0, 0, 0, 0)
        self._points_text = QLabel()
        self._points_text.setWordWrap(True)
        self._include_radio = QRadioButton()
        self._exclude_radio = QRadioButton()
        self._point_group = QButtonGroup(self)
        self._point_group.addButton(self._include_radio)
        self._point_group.addButton(self._exclude_radio)
        self._include_radio.setChecked(True)
        self._clear_points_button = QPushButton()
        self._clear_points_button.clicked.connect(self.clear_points)
        kind_row = QHBoxLayout()
        kind_row.addWidget(self._include_radio)
        kind_row.addWidget(self._exclude_radio)
        kind_row.addStretch(1)
        kind_row.addWidget(self._clear_points_button)
        points_layout.addWidget(self._points_text)
        points_layout.addLayout(kind_row)
        layout.addWidget(self._points_box)

        self._detail_caption = QLabel()
        self._detail = QComboBox()
        self._detail.addItem("", DETAIL_FAST)
        self._detail.addItem("", DETAIL_FINE)
        form = QFormLayout()
        form.addRow(self._detail_caption, self._detail)
        layout.addLayout(form)
        self._run_button = QPushButton()
        self._run_button.setMinimumHeight(38)
        self._run_button.clicked.connect(self.run)
        layout.addWidget(self._run_button)
        self._window_hint = _hint()
        layout.addWidget(self._window_hint)
        layout.addStretch(1)
        return page

    def _build_choose_page(self) -> QWidget:
        page = QWidget()
        self._choose_hint = _hint()
        self._results = QStackedWidget()

        regions = QWidget()
        self._regions_table = _table(4, stretch=0)
        self._regions_table.itemChanged.connect(self._on_region_item_changed)
        self._regions_table.itemSelectionChanged.connect(self._show_selected_region)
        self._tick_all_button = QPushButton()
        self._tick_all_button.clicked.connect(lambda: self._tick_all(True))
        self._tick_none_button = QPushButton()
        self._tick_none_button.clicked.connect(lambda: self._tick_all(False))
        ticks = QHBoxLayout()
        ticks.addWidget(self._tick_all_button)
        ticks.addWidget(self._tick_none_button)
        regions_layout = QVBoxLayout(regions)
        regions_layout.setContentsMargins(0, 0, 0, 0)
        regions_layout.addWidget(self._regions_table, 1)
        regions_layout.addLayout(ticks)

        candidates = QWidget()
        candidates_layout = QVBoxLayout(candidates)
        candidates_layout.setContentsMargins(0, 0, 0, 0)
        self._candidate_group = QButtonGroup(self)
        self._candidate_buttons: list[QRadioButton] = []
        for index in range(4):
            radio = QRadioButton()
            self._candidate_group.addButton(radio, index)
            self._candidate_buttons.append(radio)
            candidates_layout.addWidget(radio)
        self._candidate_group.idToggled.connect(lambda _id, _on: self.canvas.refresh_overlay())
        candidates_layout.addStretch(1)

        similarity = QWidget()
        similarity_layout = QVBoxLayout(similarity)
        similarity_layout.setContentsMargins(0, 0, 0, 0)
        self._threshold_label = QLabel()
        self._threshold = QSlider(Qt.Orientation.Horizontal)
        self._threshold.setRange(1, 100)
        self._threshold.setValue(_DEFAULT_THRESHOLD)
        self._threshold.valueChanged.connect(self._on_threshold_changed)
        similarity_layout.addWidget(self._threshold_label)
        similarity_layout.addWidget(self._threshold)
        similarity_layout.addStretch(1)

        self._empty_result = QWidget()
        self._result_pages: dict[type, QWidget] = {
            RegionMap: regions,
            Candidates: candidates,
            SimilarityMap: similarity,
        }
        for widget in (self._empty_result, regions, candidates, similarity):
            self._results.addWidget(widget)

        self._name_caption = QLabel()
        self._name = QLineEdit()
        self._name.setMaxLength(64)
        self._name.textChanged.connect(lambda _text: self._refresh_actions())
        self._name.returnPressed.connect(self._add_named)
        name_row = QHBoxLayout()
        name_row.addWidget(self._name_caption)
        name_row.addWidget(self._name, 1)
        self._overwrite = QCheckBox()
        self._add_button = QPushButton()
        self._add_button.setMinimumHeight(38)
        self._add_button.clicked.connect(self.add)
        self._add_each_button = QPushButton()
        self._add_each_button.clicked.connect(self.add_each)
        self._another_button = QPushButton()
        self._another_button.clicked.connect(lambda: self.go_to(PAGE_SEGMENT))
        layout = QVBoxLayout(page)
        layout.addWidget(self._choose_hint)
        layout.addWidget(self._results, 1)
        layout.addLayout(name_row)
        layout.addWidget(self._overwrite)
        layout.addWidget(self._add_button)
        layout.addWidget(self._add_each_button)
        layout.addWidget(self._another_button)
        return page

    def _build_save_page(self) -> QWidget:
        page = QWidget()
        self._save_hint = _hint()
        self._labels_table = _table(3, stretch=0)
        self._labels_table.itemChanged.connect(self._on_label_item_changed)
        self._labels_table.itemSelectionChanged.connect(self._refresh_actions)
        self._color_button = QPushButton()
        self._color_button.clicked.connect(self._choose_color)
        self._remove_label_button = QPushButton()
        self._remove_label_button.clicked.connect(self._remove_label)
        self._undo_button = QPushButton()
        self._undo_button.clicked.connect(self.undo)
        self._redo_button = QPushButton()
        self._redo_button.clicked.connect(self.redo)
        label_row = QHBoxLayout()
        for button in (
            self._color_button,
            self._remove_label_button,
            self._undo_button,
            self._redo_button,
        ):
            label_row.addWidget(button)
        self._opacity_label = QLabel()
        self._opacity = QSlider(Qt.Orientation.Horizontal)
        self._opacity.setRange(0, 100)
        self._opacity.setValue(45)
        self._opacity.valueChanged.connect(lambda _value: self.canvas.refresh_overlay())
        opacity = QHBoxLayout()
        opacity.addWidget(self._opacity_label)
        opacity.addWidget(self._opacity, 1)
        self._save_button = QPushButton()
        self._save_button.setMinimumHeight(38)
        self._save_button.clicked.connect(self._save)
        layout = QVBoxLayout(page)
        layout.addWidget(self._save_hint)
        layout.addWidget(self._labels_table, 1)
        layout.addLayout(label_row)
        layout.addLayout(opacity)
        layout.addWidget(self._save_button)
        return page

    # -- state -------------------------------------------------------------------------

    @property
    def editor(self) -> LabelMapEditor | None:
        return self._editor

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def result(self) -> RegionMap | Candidates | SimilarityMap | None:
        return self._result

    @property
    def points(self) -> tuple[PromptPoint, ...]:
        return tuple(self._points)

    @property
    def page(self) -> int:
        return self._pages.currentIndex()

    @property
    def method(self) -> str:
        return next(name for name, button in self._method_buttons.items() if button.isChecked())

    @property
    def is_volume(self) -> bool:
        return self._image is not None and self._image.pixels.ndim == 3

    def _on_image_loaded(self, image: object) -> None:
        if not isinstance(image, ToolImage):
            return
        if self._editor is not None and self._editor.labels:
            answer = QMessageBox.question(
                self,
                translator.tr("tools.ai.title"),
                translator.tr("tools.segmenter.discard_question"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.set_image(image)

    def set_image(self, image: ToolImage) -> None:
        self._image = image
        self._editor = LabelMapEditor(tuple(image.pixels.shape))
        self._engine.set_image(image.pixels)
        self._points = []
        self._hidden = set()
        self._origins = {}
        self._saved = False
        self._set_result(None, None)
        self.canvas.set_image(image.pixels)
        self._refresh()

    # -- navigation --------------------------------------------------------------------

    def _page_reachable(self, page: int) -> bool:
        if page == PAGE_IMAGE:
            return True
        if self._image is None:
            return False
        if page == PAGE_SEGMENT:
            return self.model.ready
        if page == PAGE_CHOOSE:
            return self._result is not None
        return bool(self._editor and (self._editor.labels or self._editor.can_undo))

    def go_to(self, page: int) -> None:
        if 0 <= page <= PAGE_SAVE and self._page_reachable(page):
            self._pages.setCurrentIndex(page)

    def _on_page_changed(self, _index: int) -> None:
        self._refresh_actions()
        self._refresh_markers()
        self.canvas.refresh_overlay()

    # -- points ------------------------------------------------------------------------

    def set_method(self, method: str) -> None:
        self._method_buttons[method].setChecked(True)

    def _on_method_changed(self, _button: object, checked: bool) -> None:
        if checked:
            self._refresh()

    def _on_pixel_clicked(self, row: int, column: int) -> None:
        if self._busy:
            return
        if self.page == PAGE_CHOOSE and isinstance(self._result, RegionMap):
            self._toggle_region_at(row, column)
        elif self.page == PAGE_SEGMENT and self.method != METHOD_AUTOMATIC:
            self.add_point(row, column, include=self._include_radio.isChecked())

    def add_point(self, row: float, column: float, *, include: bool = True) -> None:
        """Add a point on the slice on screen; points on another are dropped."""
        if self._points and self._points_slice != self.canvas.current_slice:
            self._points = []
        self._points_slice = self.canvas.current_slice
        self._points.append(PromptPoint(row, column, include or self.method == METHOD_SIMILAR))
        self._refresh_actions()
        self._refresh_markers()

    def clear_points(self) -> None:
        self._points = []
        self._include_radio.setChecked(True)
        self._refresh_actions()
        self._refresh_markers()

    def _refresh_markers(self) -> None:
        shown = (
            self.page in (PAGE_SEGMENT, PAGE_CHOOSE)
            and self.method != METHOD_AUTOMATIC
            and self._points_slice == self.canvas.current_slice
        )
        self.canvas.set_markers(
            [
                (p.row, p.column, _INCLUDE_COLOR if p.include else _EXCLUDE_COLOR)
                for p in (self._points if shown else [])
            ]
        )

    # -- running the model -------------------------------------------------------------

    def _ask_scope(self, kind: str, detail: int) -> str | None:
        """Whole volume or this slice; None when the user thinks better of it."""
        assert self._image is not None
        slices = self._image.pixels.shape[0]
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(translator.tr("tools.ai.title"))
        box.setText(translator.tr("tools.ai.scope.question", count=slices))
        box.setInformativeText(self._scope_details(kind, detail, slices))
        volume = box.addButton(
            translator.tr("tools.ai.scope.volume", count=slices), QMessageBox.ButtonRole.AcceptRole
        )
        single = box.addButton(
            translator.tr("tools.ai.scope.slice"), QMessageBox.ButtonRole.AcceptRole
        )
        cancel = box.addButton(translator.tr("tools.job.cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(single)
        box.setEscapeButton(cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked is volume:
            return SCOPE_VOLUME
        return SCOPE_SLICE if clicked is single else None

    def _scope_details(self, kind: str, detail: int, slices: int) -> str:
        seconds = self._engine.estimate_seconds(kind, detail, slices)
        if seconds is None:
            time_text = translator.tr("tools.ai.scope.time_unknown")
        else:
            time_text = translator.tr("tools.ai.scope.time_known", time=duration_text(seconds))
        return f"{time_text}\n\n{translator.tr('tools.ai.scope.cancel_hint')}"

    def run(self) -> None:
        if self._image is None or self._busy or not self.model.ready:
            return
        method = self.method
        if method != METHOD_AUTOMATIC and not any(point.include for point in self._points):
            return
        run = Run(
            method=method,
            slice_index=(
                self.canvas.current_slice if method == METHOD_AUTOMATIC else self._points_slice
            ),
            window=self.canvas.levels,
            detail=int(self._detail.currentData()),
            points=() if method == METHOD_AUTOMATIC else tuple(self._points),
        )
        ready = partial(self._on_result, run)
        if method == METHOD_AUTOMATIC:
            scope = self._ask_scope(KIND_AUTOMATIC, run.detail) if self.is_volume else SCOPE_SLICE
            if scope is None:
                return
            whole = scope == SCOPE_VOLUME
            self._start(
                "tools.ai.working.automatic",
                self._engine.automatic,
                run.window,
                run.detail,
                slice_index=None if whole or not self.is_volume else run.slice_index,
                slices=self._engine.slice_count if whole else 1,
                on_success=ready,
            )
        elif method == METHOD_CLICK:
            self._start(
                "tools.ai.working.click",
                self._engine.candidates,
                run.slice_index,
                run.points,
                run.window,
                run.detail,
                cancellable=False,
                on_success=ready,
            )
        else:
            self._start(
                "tools.ai.working.similar",
                self._engine.similarity,
                run.slice_index,
                run.points,
                run.window,
                run.detail,
                on_success=ready,
            )

    def _start(
        self,
        message_key: str,
        fn: Callable[..., Any],
        *args: Any,
        on_success: Callable[[Any], None],
        slices: int = 1,
        cancellable: bool = True,
        **kwargs: Any,
    ) -> None:
        self._busy = True
        self._refresh_actions()

        def succeeded(result: Any) -> None:
            self._busy = False
            on_success(result)

        run_job(
            self,
            translator.tr(message_key),
            fn,
            *args,
            on_success=succeeded,
            on_error=self._on_failed,
            on_cancel=self._on_cancelled if cancellable else None,
            describe=SliceProgress(slices) if slices > 1 else None,
            **kwargs,
        )

    def _on_failed(self, message: str) -> None:
        self._busy = False
        # A damaged model file is removed when found: offer the download again.
        self.model.retranslate_ui()
        self._refresh()
        if not self.model.ready:
            self.go_to(PAGE_IMAGE)
        self.error_occurred.emit(explained_error("tools.ai.failed", message))

    def _on_cancelled(self) -> None:
        self._busy = False
        self._refresh_actions()
        self.status_message.emit(translator.tr("tools.ai.stopped"))

    def _on_result(self, run: Run, result: object) -> None:
        empty = (isinstance(result, RegionMap) and not result.regions) or (
            isinstance(result, Candidates) and not result.items
        )
        if empty or not isinstance(result, RegionMap | Candidates | SimilarityMap):
            self._refresh_actions()
            QMessageBox.information(
                self, translator.tr("tools.ai.title"), translator.tr("tools.ai.nothing_found")
            )
            return
        self._set_result(run, result)
        self._refresh()
        self.go_to(PAGE_CHOOSE)

    def _set_result(
        self, run: Run | None, result: RegionMap | Candidates | SimilarityMap | None
    ) -> None:
        self._run = run
        self._result = result
        self._ticked = set()
        self._used = set()
        self._added = False
        self._results.setCurrentWidget(self._result_pages.get(type(result), self._empty_result))
        if isinstance(result, Candidates):
            for index, radio in enumerate(self._candidate_buttons):
                radio.setVisible(index < len(result.items))
            self._candidate_buttons[result.proposed].setChecked(True)

    # -- choosing ----------------------------------------------------------------------

    @property
    def ticked(self) -> set[int]:
        return set(self._ticked)

    def set_ticked(self, value: int, on: bool) -> None:
        if on and value not in self._used:
            self._ticked.add(value)
        else:
            self._ticked.discard(value)
        self._refresh_regions_table()
        self._refresh_actions()
        self.canvas.refresh_overlay()

    def _tick_all(self, on: bool) -> None:
        if isinstance(self._result, RegionMap):
            everything = {region.value for region in self._result.regions} - self._used
            self._ticked = everything if on else set()
            self._refresh_regions_table()
            self._refresh_actions()
            self.canvas.refresh_overlay()

    def _toggle_region_at(self, row: int, column: int) -> None:
        assert isinstance(self._result, RegionMap)
        data = self._result.data
        plane = data[self.canvas.current_slice] if data.ndim == 3 else data
        value = int(plane[row, column])
        if value and value not in self._used:
            self.set_ticked(value, value not in self._ticked)

    def _on_region_item_changed(self, item: QTableWidgetItem) -> None:
        value = item.data(Qt.ItemDataRole.UserRole)
        if item.column() == 0 and isinstance(value, int):
            self.set_ticked(value, item.checkState() == Qt.CheckState.Checked)

    def _show_selected_region(self) -> None:
        """Bring a region chosen in the table onto the screen."""
        item = self._regions_table.item(self._regions_table.currentRow(), 0)
        value = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if not isinstance(self._result, RegionMap) or not self.is_volume:
            return
        for region in self._result.regions:
            if region.value == value and not (
                region.first_slice <= self.canvas.current_slice <= region.last_slice
            ):
                self.canvas.set_slice((region.first_slice + region.last_slice) // 2)

    @property
    def selected_candidate(self) -> int:
        return max(0, self._candidate_group.checkedId())

    @property
    def threshold(self) -> float:
        return self._threshold.value() / 100.0

    def _on_threshold_changed(self, _value: int) -> None:
        self._refresh_threshold_text()
        self.canvas.refresh_overlay()

    def _add_named(self) -> None:
        if self._add_button.isEnabled():
            self.add()

    def add(self) -> None:
        """Turn what is chosen into one label, over the volume if so wished."""
        if self._busy or self._run is None or self._editor is None:
            return
        run, name = self._run, self._name.text().strip()
        if not name:
            return
        if len(self._editor.labels) >= MAX_LABELS:
            self.error_occurred.emit(
                translator.tr("errors.segmentation.too_many_labels", count=MAX_LABELS)
            )
            return
        if isinstance(self._result, RegionMap):
            if self._ticked:
                self._add_groups([(name, tuple(sorted(self._ticked)))])
            return
        kind = KIND_FOLLOW if isinstance(self._result, Candidates) else KIND_SIMILARITY
        scope = self._ask_scope(kind, run.detail) if self.is_volume else SCOPE_SLICE
        if scope is None:
            return
        if isinstance(self._result, Candidates):
            mask = self._result.items[self.selected_candidate].mask
            if scope == SCOPE_SLICE:
                self._add_mask(run, name, scope, self._on_one_slice(run, mask))
                return
            self._start(
                "tools.ai.working.follow",
                self._engine.follow,
                run.slice_index,
                mask,
                run.window,
                run.detail,
                slices=self._engine.slice_count,
                on_success=partial(self._add_mask, run, name, scope),
            )
        elif isinstance(self._result, SimilarityMap):
            if scope == SCOPE_SLICE:
                self._add_similar(run, name, scope, self._result)
                return
            self._start(
                "tools.ai.working.similar",
                self._engine.similarity,
                run.slice_index,
                run.points,
                run.window,
                run.detail,
                whole_volume=True,
                slices=self._engine.slice_count,
                on_success=partial(self._add_similar, run, name, scope),
            )

    def _on_one_slice(self, run: Run, mask: np.ndarray) -> np.ndarray:
        if not self.is_volume:
            return mask
        assert self._image is not None
        volume = np.zeros(self._image.pixels.shape, dtype=bool)
        volume[run.slice_index] = mask
        return volume

    def _add_similar(self, run: Run, name: str, scope: str, similar: SimilarityMap) -> None:
        threshold = self.threshold
        self._add_mask(run, name, scope, similar.mask(threshold), threshold=threshold)

    def _add_mask(
        self, run: Run, name: str, scope: str, mask: np.ndarray, **parameters: object
    ) -> None:
        assert self._editor is not None
        label = self._editor.add_label(name)
        origin = run.parameters(scope=scope, slice=run.slice_index, **parameters)
        self._editor.assign(
            mask, label.value, overwrite=self._overwrite.isChecked(), parameters=origin
        )
        self._origins[label.value] = origin
        self._on_labels_added(1)

    def add_each(self) -> None:
        """One label per ticked region, numbered; renamed on the last page."""
        if self._busy or not isinstance(self._result, RegionMap) or self._editor is None:
            return
        room = MAX_LABELS - len(self._editor.labels)
        if len(self._ticked) > room:
            self.error_occurred.emit(
                translator.tr("errors.segmentation.too_many_labels", count=MAX_LABELS)
            )
            return
        self._add_groups([(self._region_name(value), (value,)) for value in sorted(self._ticked)])

    def _add_groups(self, groups: list[tuple[str, tuple[int, ...]]]) -> None:
        assert self._run is not None and self._editor is not None
        assert isinstance(self._result, RegionMap)
        if not groups:
            return
        used = {value for _name, values in groups for value in values}
        origin = self._run.parameters()

        def added(labels: Any) -> None:
            self._used |= used
            self._ticked -= used
            self._origins.update(dict.fromkeys(labels, origin))
            self._on_labels_added(len(labels))

        self._start(
            "tools.ai.working.adding",
            add_regions,
            self._editor,
            self._result.data,
            groups,
            origin,
            overwrite=self._overwrite.isChecked(),
            cancellable=False,
            on_success=added,
        )

    def _on_labels_added(self, count: int) -> None:
        self._saved = False
        self._added = True
        self._name.clear()
        self._refresh()
        self.status_message.emit(translator.tr("tools.ai.added", count=count))

    def _region_name(self, value: int) -> str:
        return translator.tr("tools.ai.region", number=value)

    # -- the labels --------------------------------------------------------------------

    def _selected_label(self) -> int | None:
        item = self._labels_table.item(self._labels_table.currentRow(), 0)
        value = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        return value if isinstance(value, int) else None

    def _on_label_item_changed(self, item: QTableWidgetItem) -> None:
        value = item.data(Qt.ItemDataRole.UserRole)
        if self._editor is None or item.column() != 0 or not isinstance(value, int):
            return
        if item.checkState() == Qt.CheckState.Checked:
            self._hidden.discard(value)
        else:
            self._hidden.add(value)
        name = item.text().strip()
        if name and name != self._editor.label(value).name:
            try:
                self._editor.rename_label(value, name)
                self._saved = False
            except ValueError as exc:
                self.error_occurred.emit(str(exc))
        self._refresh()

    def _choose_color(self) -> None:
        value = self._selected_label()
        if value is None or self._editor is None:
            return
        color = QColorDialog.getColor(QColor(self._editor.label(value).color), self)
        if color.isValid():
            self._editor.recolor_label(value, color.name())
            self._saved = False
            self._refresh()

    def _remove_label(self) -> None:
        value = self._selected_label()
        if value is not None and self._editor is not None:
            self._editor.remove_label(value)
            self._hidden.discard(value)
            self._saved = False
            self._refresh()

    def undo(self) -> None:
        if not self._busy and self._editor is not None and self._editor.undo() is not None:
            self._saved = False
            self._refresh()

    def redo(self) -> None:
        if not self._busy and self._editor is not None and self._editor.redo() is not None:
            self._saved = False
            self._refresh()

    def finished_labels(self) -> list[AiLabel]:
        """The ticked labels that hold at least one pixel."""
        if self._editor is None:
            return []
        counts = self._editor.counts()
        return [
            AiLabel(label.name, self._editor.mask_of((label.value,)), self._origin(label.value))
            for label in self._editor.labels
            if label.value not in self._hidden and counts.get(label.value, 0)
        ]

    def _origin(self, value: int) -> dict[str, object]:
        """How a label was made: from the history, which undo keeps right, or
        from the tool's own record once the history was trimmed."""
        assert self._editor is not None
        for step in reversed(self._editor.history):
            if step.kind == "assign" and step.label == value:
                return dict(step.parameters)
        return dict(self._origins.get(value, {}))

    @property
    def has_unused_labels(self) -> bool:
        """Whether leaving now would lose labels nothing has received."""
        return bool(self._editor is not None and self._editor.labels and not self._saved)

    def _save(self) -> None:
        if self._editor is None or self._image is None:
            return
        if self._embedded:
            labels = self.finished_labels()
            if labels:
                self._saved = True
                self.labels_accepted.emit(labels)
            return
        path, _filter = QFileDialog.getSaveFileName(
            self, translator.tr("tools.segmenter.save_title"), "segmentation.nii.gz", _NIFTI_FILTER
        )
        if path:
            self.save_to(Path(path))

    def save_to(self, path: Path) -> None:
        if self._editor is None or self._image is None or self._busy:
            return
        self._busy = True
        self._refresh_actions()
        run_job(
            self,
            translator.tr("tools.job.saving"),
            staged(save_label_map),
            path,
            self._editor,
            self._image.geometry,
            source_format=self._image.loaded.source_format,
            on_success=self._on_saved,
            on_error=self._on_save_failed,
        )

    def _on_saved(self, written: object) -> None:
        self._busy = False
        self._saved = True
        self._refresh_actions()
        if isinstance(written, tuple):
            self.status_message.emit(translator.tr("tools.dicom.exported", name=written[0].name))

    def _on_save_failed(self, message: str) -> None:
        self._busy = False
        self._refresh_actions()
        self.error_occurred.emit(explained_error("tools.segmenter.save_failed", message))

    # -- the overlay -------------------------------------------------------------------

    def _overlay_for(self, index: int) -> np.ndarray | None:
        if self._editor is None or self._busy:
            return None
        if self.page == PAGE_CHOOSE and self._result is not None:
            return self._result_overlay(index)
        data = self._editor.data
        labels = data[index] if data.ndim == 3 else data
        colors = {
            label.value: label.color
            for label in self._editor.labels
            if label.value not in self._hidden
        }
        return label_overlay(labels, colors, opacity=self._opacity.value() / 100.0)

    def _result_overlay(self, index: int) -> np.ndarray | None:
        result = self._result
        if isinstance(result, RegionMap):
            plane = result.data[index] if result.data.ndim == 3 else result.data
            colors = {
                region.value: (
                    _region_color(region.value),
                    0.65 if region.value in self._ticked else 0.25,
                )
                for region in result.regions
                if region.value not in self._used
            }
            return region_overlay(plane, colors)
        if self._run is None or index != self._run.slice_index:
            return None
        if isinstance(result, Candidates):
            mask = result.items[min(self.selected_candidate, len(result.items) - 1)].mask
            return label_overlay(np.zeros(mask.shape, np.uint8), {}, opacity=0.0, preview=mask)
        assert isinstance(result, SimilarityMap)
        return similarity_overlay(result.plane(index), self.threshold)

    # -- refreshing --------------------------------------------------------------------

    def _refresh(self) -> None:
        self._refresh_regions_table()
        self._refresh_labels_table()
        self._refresh_candidate_texts()
        self._refresh_threshold_text()
        self._refresh_actions()
        self._refresh_markers()
        self.canvas.refresh_overlay()

    def _refresh_regions_table(self) -> None:
        table = self._regions_table
        table.blockSignals(True)
        try:
            current = table.currentRow()
            table.setRowCount(0)
            table.setColumnHidden(3, not self.is_volume)
            if not isinstance(self._result, RegionMap) or self._image is None:
                return
            regions = [r for r in self._result.regions if r.value not in self._used]
            table.setRowCount(len(regions))
            for row, region in enumerate(regions):
                name = _cell(self._region_name(region.value))
                name.setData(Qt.ItemDataRole.UserRole, region.value)
                name.setFlags(name.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                name.setCheckState(
                    Qt.CheckState.Checked
                    if region.value in self._ticked
                    else Qt.CheckState.Unchecked
                )
                table.setItem(row, 0, name)
                table.setItem(row, 1, _cell("■", color=_region_color(region.value)))
                table.setItem(row, 2, _cell(volume_text(region.voxels, self._image)))
                table.setItem(row, 3, _cell(_slice_range(region)))
            if 0 <= current < len(regions):
                table.setCurrentCell(current, 0)
        finally:
            table.blockSignals(False)

    def _refresh_labels_table(self) -> None:
        table = self._labels_table
        table.blockSignals(True)
        try:
            current = table.currentRow()
            table.setRowCount(0)
            if self._editor is None or self._image is None:
                return
            counts = self._editor.counts()
            labels = [label for label in self._editor.labels if label.value != UNASSIGNED]
            table.setRowCount(len(labels))
            for row, label in enumerate(labels):
                name = _cell(label.name)
                name.setData(Qt.ItemDataRole.UserRole, label.value)
                name.setFlags(
                    name.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable
                )
                name.setCheckState(
                    Qt.CheckState.Unchecked
                    if label.value in self._hidden
                    else Qt.CheckState.Checked
                )
                table.setItem(row, 0, name)
                table.setItem(row, 1, _cell("■", color=label.color))
                table.setItem(row, 2, _cell(volume_text(counts.get(label.value, 0), self._image)))
            if 0 <= current < len(labels):
                table.setCurrentCell(current, 0)
        finally:
            table.blockSignals(False)

    def _refresh_candidate_texts(self) -> None:
        if not isinstance(self._result, Candidates) or self._image is None:
            return
        for radio, item in zip(self._candidate_buttons, self._result.items, strict=False):
            radio.setText(
                translator.tr(
                    "tools.ai.candidate",
                    size=translator.tr(
                        "tools.segmenter.volume_voxels", voxels=int(np.count_nonzero(item.mask))
                    ),
                    quality=round(100 * item.quality),
                )
            )

    def _refresh_threshold_text(self) -> None:
        self._threshold_label.setText(
            translator.tr("tools.ai.threshold", value=self._threshold.value())
        )

    def _refresh_actions(self) -> None:
        idle = not self._busy
        automatic = self.method == METHOD_AUTOMATIC
        included = any(point.include for point in self._points)
        self._points_box.setVisible(not automatic)
        similar = self.method == METHOD_SIMILAR
        self._include_radio.setVisible(not similar)
        self._exclude_radio.setVisible(not similar)
        self._clear_points_button.setEnabled(bool(self._points))
        self._run_button.setEnabled(
            idle and self._image is not None and self.model.ready and (automatic or included)
        )
        regions = isinstance(self._result, RegionMap)
        chosen = bool(self._ticked) if regions else self._result is not None
        named = bool(self._name.text().strip())
        self._add_button.setEnabled(idle and chosen and named)
        self._add_each_button.setVisible(regions)
        self._add_each_button.setEnabled(idle and bool(self._ticked))
        editor = self._editor
        selected = self._selected_label() is not None
        self._color_button.setEnabled(idle and selected)
        self._remove_label_button.setEnabled(idle and selected)
        self._undo_button.setEnabled(idle and editor is not None and editor.can_undo)
        self._redo_button.setEnabled(idle and editor is not None and editor.can_redo)
        labels = [] if editor is None else editor.labels
        if self._embedded:
            labels = [label for label in labels if label.value not in self._hidden]
        self._save_button.setEnabled(idle and bool(labels))
        self._refresh_texts()
        self._refresh_navigation()
        self._refresh_guidance()

    def _refresh_texts(self) -> None:
        """The sentences that follow the state rather than only the language."""
        method = self.method
        self._method_hint.setText(translator.tr(f"tools.ai.method.{method}_hint"))
        if self._points:
            text = translator.tr(
                "tools.ai.point.count", count=len(self._points), index=self._points_slice + 1
            )
        else:
            text = translator.tr("tools.ai.point.none")
        self._points_text.setText(text)
        shown = self._run.method if self._run is not None else METHOD_AUTOMATIC
        self._choose_hint.setText(translator.tr(f"tools.ai.hint.choose_{shown}"))
        self._add_button.setText(
            translator.tr(
                "tools.ai.add_one" if isinstance(self._result, RegionMap) else "tools.ai.add"
            )
        )

    def _page_title(self, page: int) -> str:
        if self._embedded and page == PAGE_IMAGE:
            return translator.tr("tools.ai.model.caption")
        if self._embedded and page == PAGE_SAVE:
            return translator.tr("tools.ai.page.use")
        return translator.tr(_PAGE_KEYS[page])

    def _refresh_navigation(self) -> None:
        for page in range(self._pages.count()):
            self._pages.setTabEnabled(page, self._page_reachable(page))
        index = self.page
        self._back_button.setEnabled(index > PAGE_IMAGE)
        self._next_button.setVisible(index < PAGE_SAVE)
        if index < PAGE_SAVE:
            self._next_button.setText(
                translator.tr("tools.segmenter.next", page=self._page_title(index + 1))
            )
            self._next_button.setEnabled(not self._busy and self._page_reachable(index + 1))

    def _refresh_guidance(self) -> None:
        due: tuple[QPushButton, ...] = ()
        if self.page == PAGE_IMAGE:
            if self._image is None:
                due = self.source.open_buttons
            elif self.model.can_download:
                due = (self.model.download_button,)
            else:
                due = (self._next_button,)
        elif self.page == PAGE_SEGMENT:
            due = (self._run_button,)
        elif self.page == PAGE_CHOOSE:
            if self._add_button.isEnabled():
                due = (self._add_button,)
            elif self._add_each_button.isEnabled():
                due = (self._add_button, self._add_each_button)
            elif self._added:
                due = (self._another_button, self._next_button)
        elif not self._saved:
            due = (self._save_button,)
        guide(
            [
                *self.source.open_buttons,
                self.model.download_button,
                self._clear_points_button,
                self._run_button,
                self._tick_all_button,
                self._tick_none_button,
                self._add_button,
                self._add_each_button,
                self._another_button,
                self._color_button,
                self._remove_label_button,
                self._undo_button,
                self._redo_button,
                self._save_button,
                self._back_button,
                self._next_button,
            ],
            *due,
        )

    def retranslate_ui(self) -> None:
        for page in range(len(_PAGE_KEYS)):
            self._pages.setTabText(page, self._page_title(page))
        embedded = self._embedded
        for widget, key in (
            (self._image_hint, "tools.ai.hint.model" if embedded else "tools.ai.hint.image"),
            (self._segment_hint, "tools.ai.hint.segment"),
            (self._window_hint, "tools.ai.hint.window"),
            (self._save_hint, "tools.ai.hint.use" if embedded else "tools.ai.hint.save"),
            (self._method_caption, "tools.ai.method.caption"),
            (self._include_radio, "tools.ai.point.include"),
            (self._exclude_radio, "tools.ai.point.exclude"),
            (self._clear_points_button, "tools.ai.point.clear"),
            (self._detail_caption, "tools.ai.detail"),
            (self._run_button, "tools.ai.run"),
            (self._tick_all_button, "tools.ai.tick_all"),
            (self._tick_none_button, "tools.ai.tick_none"),
            (self._name_caption, "tools.segmenter.label_name"),
            (self._overwrite, "tools.segmenter.overwrite"),
            (self._add_each_button, "tools.ai.add_each"),
            (self._another_button, "tools.ai.another"),
            (self._color_button, "tools.segmenter.color"),
            (self._remove_label_button, "tools.segmenter.remove_label"),
            (self._undo_button, "tools.segmenter.undo"),
            (self._redo_button, "tools.segmenter.redo"),
            (self._opacity_label, "tools.segmenter.opacity"),
            (self._save_button, "tools.ai.use" if embedded else "tools.segmenter.save"),
            (self._back_button, "tools.segmenter.back"),
        ):
            widget.setText(translator.tr(key))
        self._name.setPlaceholderText(translator.tr("tools.ai.name_hint"))
        for method, button in self._method_buttons.items():
            button.setText(translator.tr(f"tools.ai.method.{method}"))
        self._detail.setItemText(0, translator.tr("tools.ai.detail_fast"))
        self._detail.setItemText(1, translator.tr("tools.ai.detail_fine"))
        columns = [
            translator.tr("tools.segmenter.column.label"),
            translator.tr("tools.segmenter.column.color"),
            translator.tr("tools.segmenter.column.size"),
        ]
        self._labels_table.setHorizontalHeaderLabels(columns)
        self._regions_table.setHorizontalHeaderLabels(
            [
                translator.tr("tools.ai.column.region"),
                *columns[1:],
                translator.tr("tools.ai.column.slices"),
            ]
        )
        self._refresh()


__all__ = ["METHODS", "AiLabel", "AiSegmenterTool", "SliceProgress", "duration_text"]
