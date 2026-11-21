"""The window a crash leaves behind: what went wrong, its details, and whether to send them.

Shown by qicom.gui.crash_reporting - by the crash watcher as soon as a session dies, or at the next
start. The headline says, in the user's language, how the session ended; the list shows the
problems it recorded; the technical details are exactly the text that "Send to support" saves and
asks the user to attach, so what would leave the machine can be read first. "Do nothing" closes
the window and the crash is forgotten. Nothing is sent by QICOM itself.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QDateTime, QLocale, Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QPushButton,
    QStyle,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from qicom.about import SUPPORT_EMAIL
from qicom.gui.widgets.adaptive_layout import ScreenFitDialog
from qicom.i18n import translator
from qicom.session.crash_guard import (
    FREEZE_TIMEOUT_SECONDS,
    CrashRecord,
    EndKind,
    LoggedProblem,
    build_crash_report,
)

#: Saves the report, hands it to the user's mail program and returns where
#: it was saved - or None when it was not, and the window stays open.
SendReport = Callable[[CrashRecord, str, QWidget], Path | None]

_ICON_SIZE = 48
_PREFERRED_WIDTH = 680
_MINIMUM_WIDTH = 560
_PROBLEM_LIST_HEIGHT = 120
_DETAILS_HEIGHT = 260
#: The launcher's own name for each workflow (see qicom.gui.app).
_WORKFLOW_LABEL_KEYS = {
    "quantitative": "launcher.quantitative",
    "qualitative": "launcher.qualitative",
    "radiomics": "launcher.radiomics",
    "tools": "launcher.tools",
}


def _local_datetime(moment: datetime) -> str:
    locale = QLocale(translator.language.replace("-", "_"))
    stamp = QDateTime.fromSecsSinceEpoch(int(moment.timestamp()))
    return locale.toString(stamp, QLocale.FormatType.ShortFormat)


def _local_clock(problem: LoggedProblem) -> str:
    if problem.timestamp is None:
        return ""
    return problem.timestamp.astimezone().strftime("%H:%M:%S")


def _fault_detail(headline: str) -> str:
    """'Fatal Python error: Segmentation fault' -> 'Segmentation fault': the
    translated "Fatal error:" in front of it already says the rest."""
    _prefix, separator, detail = headline.partition(": ")
    return detail if separator else headline


class CrashReportDialog(ScreenFitDialog):
    def __init__(
        self,
        record: CrashRecord,
        parent: QWidget | None = None,
        *,
        send: SendReport,
        report_text: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._record = record
        self._send = send
        self._report_text = report_text if report_text is not None else build_crash_report(record)
        self.setMinimumWidth(_MINIMUM_WIDTH)

        icon = QLabel()
        icon.setPixmap(
            self.style()
            .standardIcon(QStyle.StandardPixmap.SP_MessageBoxCritical)
            .pixmap(_ICON_SIZE, _ICON_SIZE)
        )
        icon.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._headline = QLabel()
        self._headline.setObjectName("panelSectionTitle")
        self._headline.setWordWrap(True)
        self._explanation = QLabel()
        self._explanation.setWordWrap(True)
        self._workflow_label = QLabel()
        self._workflow_label.setObjectName("panelSectionHint")
        text_column = QVBoxLayout()
        text_column.setSpacing(4)
        text_column.addWidget(self._headline)
        text_column.addWidget(self._explanation)
        text_column.addWidget(self._workflow_label)
        header = QHBoxLayout()
        header.addWidget(icon, 0, Qt.AlignmentFlag.AlignTop)
        header.addSpacing(10)
        header.addLayout(text_column, 1)

        self._problems_label = QLabel()
        problems_font = self._problems_label.font()
        problems_font.setBold(True)
        self._problems_label.setFont(problems_font)
        self._problems = QListWidget()
        self._problems.setWordWrap(True)
        self._problems.setResizeMode(QListView.ResizeMode.Adjust)
        self._problems.setAlternatingRowColors(True)
        self._problems.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._problems.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._problems.setFixedHeight(_PROBLEM_LIST_HEIGHT)

        self._details_toggle = QToolButton()
        self._details_toggle.setCheckable(True)
        self._details_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._details_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self._details_toggle.toggled.connect(self._set_details_visible)
        self._copy_button = QPushButton()
        self._copy_button.clicked.connect(self._on_copy)
        details_row = QHBoxLayout()
        details_row.addWidget(self._details_toggle)
        details_row.addStretch(1)
        details_row.addWidget(self._copy_button)
        # A QTextEdit rather than a QPlainTextEdit: every theme styles it
        # (light text on a dark base would otherwise be unreadable).
        self._details = QTextEdit()
        self._details.setReadOnly(True)
        self._details.setAcceptRichText(False)
        self._details.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        # The themes set one font on every widget ("*"), which a setFont
        # call does not override; a rule of the widget's own does.
        fixed_family = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont).family()
        self._details.setStyleSheet(f'font-family: "{fixed_family}"; font-size: 12px;')
        self._details.setMinimumHeight(_DETAILS_HEIGHT)
        self._details.setPlainText(self._report_text)
        self._details.setVisible(False)

        self._ask = QLabel()
        self._ask.setWordWrap(True)
        self._send_button = QPushButton()
        self._send_button.setObjectName("primary")
        self._send_button.setDefault(True)
        self._send_button.clicked.connect(self._on_send)
        self._dismiss_button = QPushButton()
        self._dismiss_button.clicked.connect(self.reject)
        buttons = QDialogButtonBox()
        buttons.addButton(self._send_button, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(self._dismiss_button, QDialogButtonBox.ButtonRole.RejectRole)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.addLayout(header)
        layout.addSpacing(4)
        layout.addWidget(self._problems_label)
        layout.addWidget(self._problems)
        layout.addLayout(details_row)
        layout.addWidget(self._details, 1)
        # Spare height lands here, never between the lines of text above;
        # once the details are open they take it instead (stretch 1 wins).
        layout.addStretch(0)
        layout.addSpacing(4)
        layout.addWidget(self._ask)
        layout.addWidget(buttons)

        translator.on_language_changed(self.retranslate_ui)
        self.retranslate_ui()
        self.resize(_PREFERRED_WIDTH, self._height_for(_PREFERRED_WIDTH))

    @property
    def report_text(self) -> str:
        return self._report_text

    def problem_lines(self) -> list[str]:
        """What the list shows: what ended the session, then what it logged."""
        record = self._record
        lines: list[str] = []
        if record.kind is EndKind.NATIVE_CRASH and record.fault_headline:
            detail = _fault_detail(record.fault_headline)
            lines.append(translator.tr("crash_report.fault_item", detail=detail))
        elif record.kind is EndKind.FROZE:
            lines.append(translator.tr("crash_report.freeze_item", seconds=FREEZE_TIMEOUT_SECONDS))
        lines.extend(
            f"{_local_clock(problem)}  {problem.message}".strip() for problem in record.problems
        )
        return lines or [translator.tr("crash_report.no_problems")]

    def _height_for(self, width: int) -> int:
        """What the wrapped text needs at `width`: a top-level window does not
        follow its labels' height-for-width by itself, and cut them off."""
        layout = self.layout()
        if layout is None:
            return self.sizeHint().height()
        return max(layout.totalHeightForWidth(width), layout.totalSizeHint().height())

    def _fit_height(self) -> None:
        """At the narrowest allowed width the text needs the most height, so
        that height as the minimum keeps every label whole at any width."""
        self.setMinimumHeight(self._height_for(_MINIMUM_WIDTH))
        if self.height() < self.minimumHeight():
            self.resize(self.width(), self.minimumHeight())

    def _set_details_visible(self, visible: bool) -> None:
        self._details.setVisible(visible)
        self._details_toggle.setArrowType(
            Qt.ArrowType.DownArrow if visible else Qt.ArrowType.RightArrow
        )
        self._retranslate_details_toggle()
        self._fit_height()
        if not visible:
            self.resize(self.width(), self._height_for(self.width()))

    def _on_copy(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._report_text)

    def _on_send(self) -> None:
        if self._send(self._record, self._report_text, self) is not None:
            self.accept()

    def _retranslate_details_toggle(self) -> None:
        shown = self._details_toggle.isChecked()
        key = "crash_report.hide_details" if shown else "crash_report.show_details"
        self._details_toggle.setText(translator.tr(key))

    def retranslate_ui(self) -> None:
        record = self._record
        self.setWindowTitle(translator.tr("crash_report.title"))
        self._headline.setText(translator.tr(f"crash_report.headline.{record.kind.value}"))
        started = _local_datetime(record.started_at) if record.started_at else "?"
        self._explanation.setText(
            translator.tr(f"crash_report.explanation.{record.kind.value}", started=started)
        )
        workflow_key = _WORKFLOW_LABEL_KEYS.get(record.workflow or "")
        self._workflow_label.setVisible(workflow_key is not None)
        if workflow_key is not None:
            self._workflow_label.setText(
                translator.tr("crash_report.workflow", workflow=translator.tr(workflow_key))
            )
        self._problems_label.setText(translator.tr("crash_report.problems"))
        self._problems.clear()
        self._problems.addItems(self.problem_lines())
        self._retranslate_details_toggle()
        self._copy_button.setText(translator.tr("crash_report.copy"))
        self._ask.setText(translator.tr("crash_report.ask", email=SUPPORT_EMAIL))
        self._send_button.setText(translator.tr("crash_report.send"))
        self._dismiss_button.setText(translator.tr("crash_report.dismiss"))
        self._fit_height()
