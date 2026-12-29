"""Every image tool job shows its progress in a window of its own, as a percentage.

Processing a volume or writing a set of files takes seconds to minutes, and
a button that merely greys out leaves the user wondering whether anything is
happening. Each job a tool starts - a selection, a resampling, a conversion,
a save - therefore opens a small window-modal dialog with a percentage bar
that follows the job's own progress reports and closes when it ends. A job
that can take many minutes also gets a Cancel button and a line of its own
under the message, such as the slice it is on and the time left. The
tool stays responsive underneath: the work runs in the shared worker thread
(qicom.gui.workers.run_in_thread), and the dialog only blocks a second job
being started on the same window while one is running.

A job reports through the ``progress_callback(done, total)`` keyword every
worker function here accepts. `staged` wraps one that has no natural count -
writing one file - into a two-step job, so its dialog still starts at 0 %
and ends at 100 % instead of spinning without a number.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QWidget,
)

from qicom.gui.resources import app_icon
from qicom.gui.workers import run_in_thread
from qicom.i18n import translator

ProgressCallback = Callable[[int, int], None]
DescribeProgress = Callable[[int, int], str]


def percent(done: int, total: int) -> int:
    if total <= 0:
        return 0
    return max(0, min(100, int(round(100.0 * done / total))))


def staged(fn: Callable[..., Any]) -> Callable[..., Any]:
    """`fn` as a job that reports 0 of 1 when it starts and 1 of 1 at the end."""

    def run(*args: Any, progress_callback: ProgressCallback | None = None, **kwargs: Any) -> Any:
        if progress_callback is not None:
            progress_callback(0, 1)
        result = fn(*args, **kwargs)
        if progress_callback is not None:
            progress_callback(1, 1)
        return result

    return run


class JobDialog(QProgressDialog):
    """A percentage bar. Without `cancel` there is no Cancel button: such a
    job runs to the end, and writes its output all at once or not at all.

    With it, Cancel only sets the event. The dialog stays, saying that the job
    is stopping, until the worker has noticed: were it to vanish at once, the
    tool would look free while its thread was still at work.
    """

    def __init__(
        self,
        message: str,
        parent: QWidget | None = None,
        *,
        cancel: threading.Event | None = None,
        describe: DescribeProgress | None = None,
    ) -> None:
        super().__init__(message, "", 0, 100, parent)
        self._message = message
        self._cancel = cancel
        self._describe = describe
        self._finished = False
        self._cancel_button: QPushButton | None = None
        self.setWindowTitle(translator.tr("app.title"))
        self.setWindowIcon(app_icon())
        bar = QProgressBar()
        # The themes style bars by this name; unstyled, the percentage is
        # written in the theme's light text over the platform's white bar.
        bar.setObjectName("analysisProgressBar")
        self.setBar(bar)
        if cancel is None:
            self.setCancelButton(None)
        else:
            self._cancel_button = QPushButton(translator.tr("tools.job.cancel"))
            self.setCancelButton(self._cancel_button)
            # QProgressDialog hides itself when canceled; this one waits.
            self.canceled.disconnect(self.cancel)
            self.canceled.connect(self._request_cancel)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumDuration(0)
        self.setAutoClose(False)
        self.setAutoReset(False)
        self.setMinimumWidth(360)
        self.setValue(0)

    def report(self, done: int, total: int) -> None:
        # The text first: setValue lets events through, and may close the dialog.
        if self._describe is not None and not self.stopping:
            detail = self._describe(done, total)
            self.setLabelText(f"{self._message}\n{detail}" if detail else self._message)
        self.setValue(percent(done, total))

    @property
    def stopping(self) -> bool:
        return self._cancel is not None and self._cancel.is_set()

    def _request_cancel(self) -> None:
        if self._cancel is None or self._finished:
            return
        self._cancel.set()
        self.setLabelText(translator.tr("tools.job.stopping"))
        if self._cancel_button is not None:
            self._cancel_button.setEnabled(False)

    def finish(self) -> None:
        self._finished = True
        self.setValue(100)
        self.close()
        self.deleteLater()

    def closeEvent(self, event: QCloseEvent | None) -> None:  # noqa: N802
        if self._cancel is not None and not self._finished:
            self._request_cancel()
            if event is not None:
                event.ignore()
            return
        super().closeEvent(event)  # type: ignore[arg-type]


def run_job(
    parent: QWidget,
    message: str,
    fn: Callable[..., Any],
    *args: Any,
    on_success: Callable[[Any], None],
    on_error: Callable[[str], None],
    on_cancel: Callable[[], None] | None = None,
    describe: DescribeProgress | None = None,
    **kwargs: Any,
) -> JobDialog:
    """Run `fn(*args, progress_callback=..., **kwargs)` off the GUI thread,
    with its percentage on screen until it returns or fails.

    With `on_cancel` the dialog offers Cancel: `fn` then also receives
    ``should_cancel``, and stops by raising ComputationCancelled.
    `describe(done, total)` is shown under the message as the job advances.
    """
    cancel = threading.Event() if on_cancel is not None else None
    if cancel is not None:
        kwargs["should_cancel"] = cancel.is_set
    dialog = JobDialog(message, parent, cancel=cancel, describe=describe)
    dialog.show()
    # The job starts as soon as this returns: paint the dialog first, so a
    # short job does not finish behind a window that never appeared.
    QApplication.processEvents()

    def finish(callback: Callable[..., None], *values: Any) -> None:
        dialog.finish()
        callback(*values)

    run_in_thread(
        fn,
        *args,
        on_success=lambda result: finish(on_success, result),
        on_error=lambda text: finish(on_error, text),
        on_cancel=lambda: finish(on_cancel or (lambda: None)),
        on_progress=dialog.report,
        **kwargs,
    )
    return dialog


__all__ = ["JobDialog", "percent", "run_job", "staged"]
