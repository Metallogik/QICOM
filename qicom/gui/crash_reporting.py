"""Crash detection for a GUI session, and the report shown when a session ended without closing.

main() starts a SessionGuard (qicom.session.crash_guard) and, beside it, the crash watcher - the
same executable started with CRASH_WATCH_FLAG (qicom.desktop_entry) - which shows the report as
soon as the session dies. Whatever the watcher could not show, the next start shows instead
(report_unreported_crash). Either way the user sees what went wrong and chooses: send it to
support, or do nothing.

Nothing leaves the machine unless the user sends it. "Send to support" saves the report as a text
file in Downloads, opens their own mail program addressed to support with a short summary in the
body, and shows the file to attach: no upload, no network access of QICOM's own.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox, QWidget

from qicom.about import SUPPORT_EMAIL, build_info, is_frozen
from qicom.desktop_entry import CRASH_WATCH_FLAG
from qicom.gui.widgets.crash_report_dialog import CrashReportDialog
from qicom.i18n import translator
from qicom.session.app_logging import default_log_path
from qicom.session.crash_guard import (
    ClaimedCrash,
    CrashRecord,
    SessionGuard,
    claim_unreported_crash,
    default_crash_report_file_name,
    mail_summary,
)
from qicom.session.downloads_dir import downloads_directory
from qicom.session.error_report import write_error_report

_logger = logging.getLogger(__name__)

#: How often the GUI thread pushes the freeze dump back (see
#: SessionGuard.arm_freeze_watchdog): well inside FREEZE_TIMEOUT_SECONDS.
HEARTBEAT_INTERVAL_MS = 2000
HEARTBEAT_TIMER_NAME = "crashGuardHeartbeat"
_MAIL_SUBJECT = "QICOM crash report"
_MAIL_SUMMARY_CHARACTERS = 1200


# -- The running session -------------------------------------------------


def watcher_command(marker_path: Path) -> list[str]:
    if is_frozen():
        return [sys.executable, CRASH_WATCH_FLAG, str(marker_path)]
    return [sys.executable, "-m", "qicom.desktop_entry", CRASH_WATCH_FLAG, str(marker_path)]


def _start_watcher(marker_path: Path) -> None:
    """A process of its own, so it survives the one it watches. No console
    window on Windows; its own session on POSIX, so a signal sent to
    QICOM's process group does not end it as well."""
    command = watcher_command(marker_path)
    try:
        if sys.platform == "win32":
            subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        else:
            subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                start_new_session=True,
            )
    except OSError:
        _logger.warning(
            "The crash watcher could not be started; a crash will be reported at the next start",
            exc_info=True,
        )


def start_session_guard(app: QApplication) -> SessionGuard | None:
    """From here on, a session that ends without closing is reported."""
    guard = SessionGuard.start(build=build_info(), log_path=default_log_path())
    if guard is None:
        return None
    _start_watcher(guard.marker_path)
    # Armed by the first beat, once an event loop runs: the start-up work
    # before it is slow on a cold start, and is not a freeze.
    heartbeat = QTimer(app)
    heartbeat.setObjectName(HEARTBEAT_TIMER_NAME)
    heartbeat.setInterval(HEARTBEAT_INTERVAL_MS)
    heartbeat.timeout.connect(guard.arm_freeze_watchdog)
    heartbeat.start()
    # Logging off or shutting down: the system ends QICOM right after, and
    # that is not a crash. (If the shutdown is cancelled, the rest of the
    # session runs without crash detection.)
    app.commitDataRequest.connect(lambda _manager: guard.end())
    return guard


def report_unreported_crash(parent: QWidget | None = None) -> None:
    """At start: report the last session that ended without closing, if its
    watcher could not (the computer lost power, the watcher was ended too)."""
    try:
        claimed = claim_unreported_crash()
    except OSError:
        _logger.warning("Earlier sessions could not be checked for a crash", exc_info=True)
        return
    if claimed is not None:
        show_crash_report(claimed, parent)


# -- Showing one crash ---------------------------------------------------


def show_crash_report(
    claimed: ClaimedCrash, parent: QWidget | None = None, *, standalone: bool = False
) -> None:
    """Show the crash, and forget it once the user has decided. If the
    window itself fails, the crash is kept for the next start."""
    record = claimed.record
    _logger.warning("Session %s ended without closing (%s)", record.session_id, record.kind.value)
    try:
        dialog = CrashReportDialog(record, parent, send=send_crash_report)
        if standalone:
            # No QICOM window is left to sit above: without this the report
            # can open behind whatever the user switched to.
            dialog.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
            QTimer.singleShot(0, dialog.activateWindow)
        sent = dialog.exec() == QDialog.DialogCode.Accepted
    except Exception:  # noqa: BLE001 - a broken report must not stop QICOM starting
        _logger.exception("The crash report could not be shown")
        claimed.release()
        return
    _logger.info("Crash report %s", "sent to support" if sent else "dismissed")
    claimed.dismiss()


def run_crash_report_app(claimed: ClaimedCrash) -> int:
    """The watcher's half once a crash is found: a QApplication of its own,
    in the user's language and theme, showing only the report."""
    from qicom.gui.preferences import preferences_store
    from qicom.gui.resources import app_icon

    app = QApplication.instance() or QApplication([sys.argv[0]])
    assert isinstance(app, QApplication)
    app.setApplicationName("QICOM")
    app.setDesktopFileName("qicom")
    app.setWindowIcon(app_icon())
    preferences_store.activate(app)
    show_crash_report(claimed, standalone=True)
    return 0


# -- Sending -------------------------------------------------------------


def _save_report(parent: QWidget | None, text: str) -> Path | None:
    """Straight into Downloads - one click is what a user just out of a
    crash should need - and only if that fails, wherever they choose."""
    target = downloads_directory() / default_crash_report_file_name()
    try:
        write_error_report(target, text)
        return target
    except OSError:
        _logger.warning("The crash report could not be saved to Downloads", exc_info=True)
    selected, _filter = QFileDialog.getSaveFileName(
        parent,
        translator.tr("error_report.save_title"),
        str(target),
        translator.tr("file_filter.text"),
    )
    if not selected:
        return None
    path = Path(selected)
    if path.suffix.lower() != ".txt":
        path = path.with_suffix(".txt")
    try:
        write_error_report(path, text)
    except OSError as exc:
        QMessageBox.warning(
            parent,
            translator.tr("crash_report.title"),
            translator.tr("error_report.failed", error=str(exc)),
        )
        return None
    return path


def mail_url(record: CrashRecord, report_path: Path) -> QUrl:
    """mailto: addressed to support. The body names the file to attach -
    by name only, its folder can carry the user's account name - and
    summarises the crash in case the attachment is forgotten."""
    body = (
        translator.tr("crash_report.mail_body", file=report_path.name)
        + mail_summary(record, limit=_MAIL_SUMMARY_CHARACTERS)
        + "\n"
    )
    subject = quote(_MAIL_SUBJECT, safe="")
    encoded_body = quote(body.replace("\n", "\r\n"), safe="")  # RFC 6068: CRLF line breaks
    return QUrl(f"mailto:{SUPPORT_EMAIL}?subject={subject}&body={encoded_body}")


def reveal_file(path: Path) -> None:
    """Show the saved report in the file manager, selected where the
    platform allows it, so it can be dragged into the e-mail."""
    try:
        if sys.platform == "win32":
            subprocess.Popen(f'explorer /select,"{path}"')
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(path)])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))
    except OSError:
        _logger.warning("The folder of the crash report could not be shown", exc_info=True)


def send_crash_report(record: CrashRecord, report_text: str, parent: QWidget | None) -> Path | None:
    """Save the report, open the user's mail program and show the file to
    attach. Where it was saved, or None when it was not."""
    path = _save_report(parent, report_text)
    if path is None:
        return None
    QDesktopServices.openUrl(mail_url(record, path))
    reveal_file(path)
    QMessageBox.information(
        parent,
        translator.tr("crash_report.title"),
        translator.tr("crash_report.sent", path=str(path), email=SUPPORT_EMAIL),
    )
    return path
