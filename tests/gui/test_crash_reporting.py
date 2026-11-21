"""Tests for qicom.gui.crash_reporting: starting the guard, the watcher, and sending a report."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote

import pytest
from message_box_stubs import stub_message_box
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtWidgets import QApplication, QDialog
from pytestqt.qtbot import QtBot

from qicom.about import SUPPORT_EMAIL
from qicom.desktop_entry import CRASH_WATCH_FLAG
from qicom.gui import crash_reporting
from qicom.gui.widgets.crash_report_dialog import CrashReportDialog
from qicom.i18n import translator
from qicom.session import crash_guard
from qicom.session.crash_guard import CrashRecord, EndKind, LoggedProblem


def _record() -> CrashRecord:
    return CrashRecord(
        session_id="s1",
        kind=EndKind.NATIVE_CRASH,
        started_at=datetime(2026, 11, 21, 14, 32, tzinfo=UTC),
        workflow="quantitative",
        build={"version": "9.9.9", "revision": "abc1234"},
        fault_text="Fatal Python error: Segmentation fault",
        fault_headline="Fatal Python error: Segmentation fault",
        problems=(LoggedProblem(None, "ERROR", "slice 12 unreadable"),),
        log_path=None,
    )


def _dead_session(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "s1.json").write_text(
        json.dumps({"started_at": datetime.now(UTC).isoformat(), "build": {}}),
        encoding="utf-8",
    )


def _unwritable(tmp_path: Path) -> Path:
    """A folder that cannot be created: a file is in its way."""
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")
    return blocker


@pytest.fixture
def opened_urls(monkeypatch: pytest.MonkeyPatch) -> list[QUrl]:
    opened: list[QUrl] = []
    monkeypatch.setattr(
        crash_reporting.QDesktopServices, "openUrl", lambda url: opened.append(url) or True
    )
    return opened


class TestTheWatcher:
    def test_a_bundle_starts_itself_again(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(crash_reporting, "is_frozen", lambda: True)

        command = crash_reporting.watcher_command(Path("s.json"))

        assert command == [sys.executable, CRASH_WATCH_FLAG, "s.json"]

    def test_a_source_checkout_runs_the_light_entry_module(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(crash_reporting, "is_frozen", lambda: False)

        command = crash_reporting.watcher_command(Path("s.json"))

        assert command[1:] == ["-m", "qicom.desktop_entry", CRASH_WATCH_FLAG, "s.json"]

    def test_starting_the_guard_starts_the_watcher_and_the_heartbeat(
        self, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started: list[list[str]] = []
        monkeypatch.setattr(
            crash_reporting.subprocess, "Popen", lambda command, **_kw: started.append(command)
        )
        monkeypatch.setattr(crash_reporting, "build_info", lambda: {"version": "9.9.9"})
        original_start = crash_guard.SessionGuard.start

        def _start_without_faulthandler(**kwargs: object) -> object:
            return original_start(capture_faults=False, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(
            crash_reporting.SessionGuard, "start", staticmethod(_start_without_faulthandler)
        )
        app = QApplication.instance()
        assert isinstance(app, QApplication)

        guard = crash_reporting.start_session_guard(app)

        assert guard is not None
        heartbeat = app.findChild(QTimer, crash_reporting.HEARTBEAT_TIMER_NAME)
        try:
            assert started == [crash_reporting.watcher_command(guard.marker_path)]
            assert guard.marker_path.exists()
            assert isinstance(heartbeat, QTimer) and heartbeat.isActive()
            assert heartbeat.interval() == crash_reporting.HEARTBEAT_INTERVAL_MS
        finally:
            guard.end()
            if heartbeat is not None:
                heartbeat.stop()
                heartbeat.deleteLater()
            app.commitDataRequest.disconnect()

    def test_a_watcher_that_cannot_start_does_not_stop_the_session(
        self, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _refuse(*_args: object, **_kwargs: object) -> None:
            raise OSError("blocked")

        monkeypatch.setattr(crash_reporting.subprocess, "Popen", _refuse)

        crash_reporting._start_watcher(Path("s.json"))  # logged, not raised


class TestShowingACrash:
    def test_a_crash_from_an_earlier_session_is_shown_then_forgotten(
        self, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        directory = crash_guard.sessions_directory()
        _dead_session(directory)
        shown: list[CrashRecord] = []

        def _exec(dialog: CrashReportDialog) -> int:
            shown.append(dialog._record)
            return QDialog.DialogCode.Rejected.value

        monkeypatch.setattr(CrashReportDialog, "exec", _exec)

        crash_reporting.report_unreported_crash()

        assert [record.session_id for record in shown] == ["s1"]
        assert not (directory / "s1.json").exists()
        crash_reporting.report_unreported_crash()  # nothing left to show
        assert len(shown) == 1

    def test_a_window_that_fails_keeps_the_crash_for_next_time(
        self, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        directory = crash_guard.sessions_directory()
        _dead_session(directory)

        def _broken(_dialog: CrashReportDialog) -> int:
            raise RuntimeError("no display")

        monkeypatch.setattr(CrashReportDialog, "exec", _broken)

        crash_reporting.report_unreported_crash()

        assert (directory / "s1.json").exists()

    def test_no_crash_shows_nothing(self, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            CrashReportDialog, "exec", lambda _dialog: pytest.fail("nothing to show")
        )

        crash_reporting.report_unreported_crash()


class TestSending:
    def test_saves_to_downloads_opens_the_mail_and_shows_the_file(
        self,
        qtbot: QtBot,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        opened_urls: list[QUrl],
    ) -> None:
        monkeypatch.setattr(crash_reporting, "downloads_directory", lambda: tmp_path)
        revealed: list[Path] = []
        monkeypatch.setattr(crash_reporting, "reveal_file", revealed.append)
        told: list[str] = []
        stub_message_box(
            monkeypatch, crash_reporting, information=lambda _p, _t, text: told.append(text)
        )

        path = crash_reporting.send_crash_report(_record(), "THE REPORT", None)

        assert path is not None and path.parent == tmp_path
        assert path.name.startswith("qicom_crash_report_")
        assert path.read_text(encoding="utf-8") == "THE REPORT"
        assert revealed == [path]
        url = opened_urls[0].toString(QUrl.ComponentFormattingOption.FullyEncoded)
        assert url.startswith(f"mailto:{SUPPORT_EMAIL}?subject=QICOM%20crash%20report&body=")
        body = unquote(url.split("body=", 1)[1])
        assert path.name in body and str(tmp_path) not in body  # the name, never the folder
        assert "Fatal Python error: Segmentation fault" in body
        assert "\r\n" in body
        assert str(path) in told[0]

    def test_asks_where_when_downloads_cannot_be_written(
        self,
        qtbot: QtBot,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        opened_urls: list[QUrl],
    ) -> None:
        monkeypatch.setattr(crash_reporting, "downloads_directory", lambda: _unwritable(tmp_path))
        monkeypatch.setattr(crash_reporting, "reveal_file", lambda _path: None)
        chosen = tmp_path / "mine"
        monkeypatch.setattr(
            crash_reporting.QFileDialog, "getSaveFileName", lambda *a, **k: (str(chosen), "")
        )
        stub_message_box(monkeypatch, crash_reporting, information=lambda *_a: None)

        path = crash_reporting.send_crash_report(_record(), "THE REPORT", None)

        assert path == chosen.with_suffix(".txt")
        assert path.read_text(encoding="utf-8") == "THE REPORT"

    def test_nothing_is_opened_when_the_user_cancels_the_save(
        self,
        qtbot: QtBot,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        opened_urls: list[QUrl],
    ) -> None:
        monkeypatch.setattr(crash_reporting, "downloads_directory", lambda: _unwritable(tmp_path))
        monkeypatch.setattr(
            crash_reporting.QFileDialog, "getSaveFileName", lambda *a, **k: ("", "")
        )

        assert crash_reporting.send_crash_report(_record(), "THE REPORT", None) is None
        assert opened_urls == []

    def test_a_failed_save_is_reported(
        self,
        qtbot: QtBot,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        opened_urls: list[QUrl],
    ) -> None:
        monkeypatch.setattr(crash_reporting, "downloads_directory", lambda: _unwritable(tmp_path))
        monkeypatch.setattr(
            crash_reporting.QFileDialog,
            "getSaveFileName",
            lambda *a, **k: (str(_unwritable(tmp_path) / "r.txt"), ""),
        )
        warned: list[str] = []
        stub_message_box(
            monkeypatch, crash_reporting, warning=lambda _p, _t, text: warned.append(text)
        )

        assert crash_reporting.send_crash_report(_record(), "THE REPORT", None) is None
        assert warned and opened_urls == []

    def test_the_mail_is_in_the_users_language(self, tmp_path: Path) -> None:
        previous = translator.language
        try:
            translator.set_language("it")
            url = crash_reporting.mail_url(_record(), tmp_path / "r.txt")
        finally:
            translator.set_language(previous)

        body = unquote(url.toString(QUrl.ComponentFormattingOption.FullyEncoded))
        assert "QICOM si è chiuso inaspettatamente" in body


class TestRevealingTheFile:
    def test_selects_the_file_in_the_file_manager(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opened_urls: list[QUrl]
    ) -> None:
        commands: list[object] = []
        monkeypatch.setattr(
            crash_reporting.subprocess, "Popen", lambda command, **_kw: commands.append(command)
        )
        report = tmp_path / "r.txt"

        crash_reporting.reveal_file(report)

        if sys.platform == "win32":
            assert commands == [f'explorer /select,"{report}"']
        elif sys.platform == "darwin":
            assert commands == [["open", "-R", str(report)]]
        else:
            assert opened_urls == [QUrl.fromLocalFile(str(tmp_path))]

    def test_a_file_manager_that_fails_is_only_logged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opened_urls: list[QUrl]
    ) -> None:
        def _refuse(*_args: object, **_kwargs: object) -> None:
            raise OSError("no explorer")

        monkeypatch.setattr(crash_reporting.subprocess, "Popen", _refuse)

        crash_reporting.reveal_file(tmp_path / "r.txt")
