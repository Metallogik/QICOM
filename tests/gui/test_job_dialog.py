"""Tests for the tools' progress window: percentage, own text, Cancel."""

from __future__ import annotations

import threading
from collections.abc import Callable

import pytest
from PySide6.QtWidgets import QProgressBar, QPushButton, QWidget
from pytestqt.qtbot import QtBot

from qicom.cancellation import ComputationCancelled
from qicom.gui.tools.job_dialog import JobDialog, run_job
from qicom.i18n import translator


@pytest.fixture
def parent(qtbot: QtBot) -> QWidget:
    widget = QWidget()
    qtbot.addWidget(widget)
    return widget


def _unexpected(*values: object) -> None:
    raise AssertionError(values)


def test_a_plain_job_cannot_be_cancelled(qtbot: QtBot, parent: QWidget) -> None:
    dialog = JobDialog("Working...", parent)
    dialog.report(1, 4)

    assert dialog.findChild(QPushButton) is None
    assert dialog.value() == 25 and dialog.labelText() == "Working..."
    bar = dialog.findChild(QProgressBar)
    assert bar is not None and bar.objectName() == "analysisProgressBar"


def test_a_job_can_describe_its_progress(qtbot: QtBot, parent: QWidget) -> None:
    dialog = JobDialog("Working...", parent, describe=lambda done, total: f"{done} of {total}")
    dialog.report(3, 4)
    assert dialog.labelText() == "Working...\n3 of 4"


def test_cancel_stops_the_job_and_reports_it_once_it_has_stopped(
    qtbot: QtBot, parent: QWidget
) -> None:
    running, release, ended = threading.Event(), threading.Event(), []

    def job(
        *, progress_callback: Callable[[int, int], None], should_cancel: Callable[[], bool]
    ) -> None:
        progress_callback(1, 2)
        running.set()
        release.wait(10)
        if should_cancel():
            raise ComputationCancelled

    dialog = run_job(
        parent,
        "Working...",
        job,
        on_success=_unexpected,
        on_error=_unexpected,
        on_cancel=lambda: ended.append(True),
    )
    qtbot.waitUntil(running.is_set)
    button = dialog.findChild(QPushButton)
    assert button is not None and button.text() == translator.tr("tools.job.cancel")
    button.click()

    assert dialog.isVisible() and not button.isEnabled() and ended == []
    assert dialog.labelText() == translator.tr("tools.job.stopping")
    dialog.report(2, 2)
    assert dialog.labelText() == translator.tr("tools.job.stopping")
    release.set()
    qtbot.waitUntil(lambda: ended == [True])


def test_a_job_without_cancel_is_not_given_the_question(qtbot: QtBot, parent: QWidget) -> None:
    results: list[object] = []

    def job(*, progress_callback: Callable[[int, int], None], **others: object) -> object:
        return others

    run_job(parent, "Working...", job, on_success=results.append, on_error=_unexpected)
    qtbot.waitUntil(lambda: results == [{}])
