"""Tests for qicom.gui.widgets.crash_report_dialog (CrashReportDialog)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QDialog, QWidget
from pytestqt.qtbot import QtBot

from qicom.about import SUPPORT_EMAIL
from qicom.gui.widgets.crash_report_dialog import CrashReportDialog
from qicom.i18n import SUPPORTED_LANGUAGES, Translator, translator
from qicom.session.crash_guard import (
    FREEZE_TIMEOUT_SECONDS,
    CrashRecord,
    EndKind,
    LoggedProblem,
)


def _record(kind: EndKind = EndKind.NATIVE_CRASH, **changes: object) -> CrashRecord:
    fields: dict[str, object] = {
        "session_id": "s1",
        "kind": kind,
        "started_at": datetime(2026, 11, 21, 14, 32, tzinfo=UTC),
        "workflow": "quantitative",
        "build": {"version": "9.9.9"},
        "fault_text": "Windows fatal exception: access violation\n\nThread 0x1:",
        "fault_headline": "Windows fatal exception: access violation",
        "problems": (
            LoggedProblem(
                datetime(2026, 11, 21, 14, 40, 5, tzinfo=UTC), "ERROR", "slice 12 unreadable"
            ),
        ),
        "log_path": None,
    }
    fields.update(changes)
    return CrashRecord(**fields)  # type: ignore[arg-type]


def _never_send(_record: CrashRecord, _text: str, _parent: QWidget) -> Path | None:
    raise AssertionError("nothing should be sent")


@pytest.fixture
def english() -> object:
    previous = translator.language
    translator.set_language("en")
    yield
    translator.set_language(previous)


class TestWhatTheUserSees:
    @pytest.mark.parametrize("kind", list(EndKind))
    def test_every_ending_has_its_own_headline_in_every_language(self, kind: EndKind) -> None:
        for language in SUPPORTED_LANGUAGES:
            strings = Translator(language)._strings[language]
            for key in (f"crash_report.headline.{kind}", f"crash_report.explanation.{kind}"):
                assert strings.get(key), f"{language} has no {key}"
            assert "{started}" in strings[f"crash_report.explanation.{kind}"]

    def test_the_headline_and_the_session_it_was(self, qtbot: QtBot, english: object) -> None:
        dialog = CrashReportDialog(_record(), send=_never_send)
        qtbot.addWidget(dialog)

        assert dialog._headline.text() == translator.tr("crash_report.headline.native_crash")
        assert "2026" in dialog._explanation.text() or "26" in dialog._explanation.text()
        assert dialog._workflow_label.text() == translator.tr(
            "crash_report.workflow", workflow=translator.tr("launcher.quantitative")
        )
        assert SUPPORT_EMAIL in dialog._ask.text()

    def test_the_fatal_error_comes_first_then_what_the_session_logged(
        self, qtbot: QtBot, english: object
    ) -> None:
        dialog = CrashReportDialog(_record(), send=_never_send)
        qtbot.addWidget(dialog)

        lines = dialog.problem_lines()

        assert lines[0] == "Fatal error: access violation"
        assert lines[1].endswith("slice 12 unreadable")
        assert dialog._problems.count() == 2

    def test_a_freeze_says_how_long_it_did_not_answer(self, qtbot: QtBot, english: object) -> None:
        record = _record(EndKind.FROZE, fault_headline="Timeout (0:00:10)!", problems=())
        dialog = CrashReportDialog(record, send=_never_send)
        qtbot.addWidget(dialog)

        assert dialog.problem_lines() == [
            translator.tr("crash_report.freeze_item", seconds=FREEZE_TIMEOUT_SECONDS)
        ]

    def test_with_nothing_recorded_it_says_so(self, qtbot: QtBot, english: object) -> None:
        record = _record(
            EndKind.UNEXPECTED_EXIT, fault_text="", fault_headline=None, problems=(), workflow=None
        )
        dialog = CrashReportDialog(record, send=_never_send)
        qtbot.addWidget(dialog)

        assert dialog.problem_lines() == [translator.tr("crash_report.no_problems")]
        assert dialog._workflow_label.isHidden()

    def test_follows_a_language_change(self, qtbot: QtBot, english: object) -> None:
        dialog = CrashReportDialog(_record(), send=_never_send)
        qtbot.addWidget(dialog)

        translator.set_language("it")

        assert dialog._dismiss_button.text() == "Non fare nulla"
        assert dialog._send_button.text() == "Invia al supporto…"


class TestTheDetails:
    def test_hidden_until_asked_for_and_exactly_what_is_sent(self, qtbot: QtBot) -> None:
        dialog = CrashReportDialog(_record(), send=_never_send, report_text="THE REPORT")
        qtbot.addWidget(dialog)
        dialog.show()

        assert not dialog._details.isVisible()
        dialog._details_toggle.click()

        assert dialog._details.isVisible()
        assert dialog._details.toPlainText() == "THE REPORT"
        assert dialog._details_toggle.text() == translator.tr("crash_report.hide_details")

    def test_copy_puts_the_whole_report_on_the_clipboard(self, qtbot: QtBot) -> None:
        dialog = CrashReportDialog(_record(), send=_never_send, report_text="THE REPORT")
        qtbot.addWidget(dialog)

        dialog._copy_button.click()

        clipboard = QApplication.clipboard()
        assert clipboard is not None and clipboard.text() == "THE REPORT"

    def test_the_report_is_built_from_the_record_by_default(self, qtbot: QtBot) -> None:
        dialog = CrashReportDialog(_record(), send=_never_send)
        qtbot.addWidget(dialog)

        assert dialog.report_text.startswith("QICOM crash report")
        assert "slice 12 unreadable" in dialog.report_text


class TestTheChoice:
    def test_send_hands_over_the_report_and_closes(self, qtbot: QtBot, tmp_path: Path) -> None:
        sent: list[tuple[CrashRecord, str, QWidget]] = []
        record = _record()

        def _send(record: CrashRecord, text: str, parent: QWidget) -> Path:
            sent.append((record, text, parent))
            return tmp_path / "report.txt"

        dialog = CrashReportDialog(record, send=_send, report_text="THE REPORT")
        qtbot.addWidget(dialog)

        dialog._send_button.click()

        assert sent == [(record, "THE REPORT", dialog)]
        assert dialog.result() == QDialog.DialogCode.Accepted

    def test_a_send_that_did_not_happen_keeps_the_window_open(self, qtbot: QtBot) -> None:
        dialog = CrashReportDialog(_record(), send=lambda *_arguments: None)
        qtbot.addWidget(dialog)
        dialog.show()

        dialog._send_button.click()

        assert dialog.isVisible()

    def test_do_nothing_closes_without_sending(self, qtbot: QtBot) -> None:
        dialog = CrashReportDialog(_record(), send=_never_send)
        qtbot.addWidget(dialog)
        dialog.show()

        dialog._dismiss_button.click()

        assert dialog.result() == QDialog.DialogCode.Rejected
        assert not dialog.isVisible()
