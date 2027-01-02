"""Tests for qicom.session.crash_guard: telling a session that closed from one that died.

The deaths are real where they can be: a child process starts a session and then segfaults,
freezes, or is killed, and the parent reads what it left behind - the same files the crash
watcher and the next start read.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from qicom.session import crash_guard
from qicom.session.crash_guard import (
    ClaimedCrash,
    EndKind,
    SessionGuard,
    build_crash_report,
    claim_unreported_crash,
    mail_summary,
    read_crash_record,
    wait_for_session_end,
)

REPO_ROOT = Path(__file__).parents[2]
_BUILD = {"version": "9.9.9", "revision": "abc1234", "build": "source checkout"}

# A session in its own process, ended the way the test asks.
_CHILD = r"""
import faulthandler
import os
import sys
import time
from pathlib import Path

from qicom.session.crash_guard import SessionGuard

directory, how = Path(sys.argv[1]), sys.argv[2]
guard = SessionGuard.start(build={"version": "9.9.9"}, log_path=None, directory=directory)
guard.set_workflow("radiomics")
print(guard.marker_path, flush=True)


def decode_the_slice():
    faulthandler._sigsegv()  # suppresses the OS crash dialog / core dump itself


if how == "segfault":
    decode_the_slice()
elif how == "freeze":
    guard.arm_freeze_watchdog(timeout=0.2)
    time.sleep(3)
    os._exit(1)
elif how == "slow":
    # Busy in Python code while stack after stack is written. The calls go
    # deep and back, so the frames being read keep appearing and going.
    def descend(depth):
        return [descend(depth - 1) for _ in range(2)] if depth else None

    end = time.monotonic() + 3
    while time.monotonic() < end:
        guard.arm_freeze_watchdog(timeout=0.01)
        pause = time.monotonic() + 0.03
        while time.monotonic() < pause:
            descend(9)
        dumped = guard.marker_path.with_suffix(".fault").read_text(encoding="utf-8")
        seen = globals().get("seen", 0) + ("descend" in dumped)
    guard.arm_freeze_watchdog(timeout=60)
    print(seen, len(guard.marker_path.with_suffix(".fault").read_text()), flush=True)
    guard.end()
elif how == "wait":
    sys.stdin.readline()
    os._exit(1)
elif how == "clean":
    guard.end()
"""


def _run_session(directory: Path, how: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _CHILD, str(directory), how],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _dead_session(
    directory: Path,
    session_id: str,
    *,
    started_at: datetime,
    fault: str | None = None,
    log_path: Path | None = None,
    workflow: str | None = None,
) -> Path:
    """The files a session leaves when its process dies: no lock is held."""
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / f"{session_id}.json"
    marker.write_text(
        json.dumps(
            {
                "format": 1,
                "session_id": session_id,
                "started_at": started_at.isoformat(),
                "build": _BUILD,
                "log_path": str(log_path) if log_path else None,
                "workflow": workflow,
            }
        ),
        encoding="utf-8",
    )
    (directory / f"{session_id}.lock").write_bytes(b"")
    if fault is not None:
        (directory / f"{session_id}.fault").write_text(fault, encoding="utf-8")
    return marker


def _log_line(moment: datetime, level: str, message: str, exception: str | None = None) -> str:
    entry: dict[str, object] = {
        "timestamp": moment.isoformat(),
        "level": level,
        "logger_name": "qicom.test",
        "message": message,
    }
    if exception is not None:
        entry["exception"] = exception
    return json.dumps(entry)


class TestTheRunningSession:
    def test_start_leaves_a_marker_with_the_build_and_the_workflow(self, tmp_path: Path) -> None:
        guard = SessionGuard.start(
            build=_BUILD, log_path=tmp_path / "qicom.log", directory=tmp_path, capture_faults=False
        )
        assert guard is not None
        try:
            guard.set_workflow("quantitative")
            marker = json.loads(guard.marker_path.read_text(encoding="utf-8"))
        finally:
            guard.end()

        assert marker["build"] == _BUILD
        assert marker["workflow"] == "quantitative"
        assert marker["log_path"] == str(tmp_path / "qicom.log")

    def test_a_normal_end_leaves_nothing_behind(self, tmp_path: Path) -> None:
        guard = SessionGuard.start(
            build=_BUILD, log_path=None, directory=tmp_path, capture_faults=False
        )
        assert guard is not None

        guard.end()
        guard.end()  # twice is harmless: every exit path may call it

        assert guard.ended
        assert list(tmp_path.iterdir()) == []

    def test_a_running_session_is_never_taken_for_a_crash(self, tmp_path: Path) -> None:
        """A second QICOM, open at the same time, must not report the first."""
        guard = SessionGuard.start(
            build=_BUILD, log_path=None, directory=tmp_path, capture_faults=False
        )
        assert guard is not None
        try:
            assert claim_unreported_crash(tmp_path) is None
            assert guard.marker_path.exists()
        finally:
            guard.end()

    def test_without_its_files_the_session_runs_unguarded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _refuse(_path: Path) -> None:
            raise PermissionError("read-only profile")

        monkeypatch.setattr(crash_guard, "ensure_private_directory", _refuse)

        assert SessionGuard.start(build=_BUILD, log_path=None, directory=tmp_path) is None

    def test_the_default_directory_is_in_the_user_state_folder(self) -> None:
        assert crash_guard.sessions_directory().parent.name == "qicom"


class TestSessionsThatDied:
    """Real deaths in a child process, read back like the watcher does."""

    def test_a_native_crash_leaves_the_stack_where_it_happened(self, tmp_path: Path) -> None:
        completed = _run_session(tmp_path, "segfault")
        assert completed.returncode != 0

        claimed = claim_unreported_crash(tmp_path)

        assert claimed is not None
        record = claimed.record
        assert record.kind is EndKind.NATIVE_CRASH
        assert record.fault_headline is not None
        assert "Segmentation fault" in record.fault_headline
        assert "decode_the_slice" in record.fault_text
        assert record.workflow == "radiomics"
        assert record.build == {"version": "9.9.9"}
        claimed.dismiss()

    def test_a_freeze_the_user_ended_is_told_apart(self, tmp_path: Path) -> None:
        _run_session(tmp_path, "freeze")

        claimed = claim_unreported_crash(tmp_path)

        assert claimed is not None
        assert claimed.record.kind is EndKind.FROZE
        assert claimed.record.fault_headline is not None
        assert claimed.record.fault_headline.startswith("Timeout (")
        claimed.dismiss()

    def test_a_session_that_is_only_slow_survives_its_own_watchdog(self, tmp_path: Path) -> None:
        """faulthandler's timer read the stacks of code still running: adding
        many ROIs took over ten seconds, and describing it ended the session
        with an access violation."""
        completed = _run_session(tmp_path, "slow")

        assert completed.returncode == 0, completed.stderr
        dumps, left = completed.stdout.splitlines()[-1].split()
        assert int(dumps) > 5  # it was described, again and again
        assert int(left) == 0  # and forgotten once it answered
        assert list(tmp_path.iterdir()) == []

    def test_a_clean_exit_is_not_a_crash(self, tmp_path: Path) -> None:
        completed = _run_session(tmp_path, "clean")
        assert completed.returncode == 0, completed.stderr

        assert claim_unreported_crash(tmp_path) is None
        assert list(tmp_path.iterdir()) == []


class TestTheWatcher:
    def test_a_session_that_closes_normally_reports_nothing(self, tmp_path: Path) -> None:
        guard = SessionGuard.start(
            build=_BUILD, log_path=None, directory=tmp_path, capture_faults=False
        )
        assert guard is not None
        results: list[ClaimedCrash | None] = []
        watcher = threading.Thread(
            target=lambda: results.append(
                wait_for_session_end(guard.marker_path, poll_seconds=0.02)
            )
        )
        watcher.start()

        guard.end()
        watcher.join(timeout=10)

        assert results == [None]
        assert list(tmp_path.iterdir()) == []  # the watcher removed the lock file

    def test_a_killed_session_is_reported_as_soon_as_it_dies(self, tmp_path: Path) -> None:
        child = subprocess.Popen(
            [sys.executable, "-c", _CHILD, str(tmp_path), "wait"],
            cwd=REPO_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert child.stdout is not None
            marker_path = Path(child.stdout.readline().strip())
            results: list[ClaimedCrash | None] = []
            watcher = threading.Thread(
                target=lambda: results.append(wait_for_session_end(marker_path, poll_seconds=0.02))
            )
            watcher.start()
            watcher.join(timeout=0.5)
            assert watcher.is_alive()  # still running: nothing to report

            child.kill()
            watcher.join(timeout=10)
        finally:
            child.kill()
            child.wait(timeout=10)

        assert len(results) == 1 and results[0] is not None
        assert results[0].record.kind is EndKind.UNEXPECTED_EXIT
        # Held while it is being reported: the next start leaves it alone.
        assert claim_unreported_crash(tmp_path) is None
        results[0].dismiss()
        assert list(tmp_path.iterdir()) == []


class TestClaimingACrash:
    def test_dismissing_forgets_the_crash(self, tmp_path: Path) -> None:
        _dead_session(tmp_path, "s1", started_at=datetime.now(UTC), fault="")

        claimed = claim_unreported_crash(tmp_path)
        assert claimed is not None
        claimed.dismiss()

        assert list(tmp_path.iterdir()) == []
        assert claim_unreported_crash(tmp_path) is None

    def test_releasing_keeps_it_for_the_next_start(self, tmp_path: Path) -> None:
        _dead_session(tmp_path, "s1", started_at=datetime.now(UTC))

        claimed = claim_unreported_crash(tmp_path)
        assert claimed is not None
        claimed.release()

        again = claim_unreported_crash(tmp_path)
        assert again is not None
        assert again.record.session_id == "s1"
        again.dismiss()

    def test_only_the_latest_of_several_crashes_is_reported(self, tmp_path: Path) -> None:
        now = datetime.now(UTC)
        _dead_session(tmp_path, "older", started_at=now - timedelta(days=2))
        _dead_session(tmp_path, "newest", started_at=now)
        _dead_session(tmp_path, "old", started_at=now - timedelta(days=1))

        claimed = claim_unreported_crash(tmp_path)

        assert claimed is not None
        assert claimed.record.session_id == "newest"
        claimed.dismiss()
        assert list(tmp_path.iterdir()) == []

    def test_a_lock_left_without_its_session_is_cleaned_up(self, tmp_path: Path) -> None:
        (tmp_path / "gone.lock").write_bytes(b"")

        assert claim_unreported_crash(tmp_path) is None
        assert list(tmp_path.iterdir()) == []

    def test_no_sessions_folder_yet_means_no_crash(self, tmp_path: Path) -> None:
        assert claim_unreported_crash(tmp_path / "never-created") is None


class TestReadingWhatASessionLeft:
    def test_a_damaged_marker_still_reports_an_unclean_end(self, tmp_path: Path) -> None:
        marker = tmp_path / "s1.json"
        marker.write_text("{truncated", encoding="utf-8")

        record = read_crash_record(marker)

        assert record.kind is EndKind.UNEXPECTED_EXIT
        assert record.build == {}
        assert record.started_at is None

    def test_only_the_errors_of_that_session_are_listed(self, tmp_path: Path) -> None:
        started = datetime(2026, 11, 21, 14, 0, tzinfo=UTC)
        log = tmp_path / "qicom.log"
        log.write_text(
            "\n".join(
                [
                    _log_line(started - timedelta(minutes=5), "ERROR", "from an earlier session"),
                    _log_line(started + timedelta(minutes=1), "INFO", "not a problem"),
                    _log_line(started + timedelta(minutes=2), "ERROR", "slice 12 unreadable"),
                    "not json at all",
                ]
            ),
            encoding="utf-8",
        )
        marker = _dead_session(tmp_path / "sessions", "s1", started_at=started, log_path=log)

        record = read_crash_record(marker)

        assert [problem.message for problem in record.problems] == ["slice 12 unreadable"]
        assert record.kind is EndKind.UNEXPECTED_EXIT

    def test_an_unhandled_exception_names_its_type(self, tmp_path: Path) -> None:
        started = datetime(2026, 11, 21, 14, 0, tzinfo=UTC)
        log = tmp_path / "qicom.log"
        log.write_text(
            _log_line(
                started + timedelta(seconds=3),
                "CRITICAL",
                "Unhandled exception",
                "Traceback (most recent call last):\n  File ...\nValueError: bad spacing",
            ),
            encoding="utf-8",
        )
        marker = _dead_session(tmp_path / "sessions", "s1", started_at=started, log_path=log)

        record = read_crash_record(marker)

        assert record.kind is EndKind.UNHANDLED_ERROR
        assert record.problems[0].message == "Unhandled exception: ValueError: bad spacing"

    def test_the_home_folder_is_redacted_from_the_stack(self, tmp_path: Path) -> None:
        fault = f'Fatal Python error: Aborted\n\n  File "{Path.home()}\\qicom\\x.py", line 1'
        marker = _dead_session(tmp_path, "s1", started_at=datetime.now(UTC), fault=fault)

        record = read_crash_record(marker)

        assert str(Path.home()) not in record.fault_text
        assert "<user-home>" in record.fault_text
        assert record.fault_headline == "Fatal Python error: Aborted"

    def test_a_windows_exception_counts_as_a_native_crash(self, tmp_path: Path) -> None:
        fault = "Windows fatal exception: access violation\n\nCurrent thread 0x1:"
        marker = _dead_session(tmp_path, "s1", started_at=datetime.now(UTC), fault=fault)

        record = read_crash_record(marker)

        assert record.kind is EndKind.NATIVE_CRASH
        assert record.fault_headline == "Windows fatal exception: access violation"


class TestTheReport:
    def _record(self, tmp_path: Path) -> crash_guard.CrashRecord:
        started = datetime(2026, 11, 21, 14, 0, tzinfo=UTC)
        log = tmp_path / "qicom.log"
        log.write_text(
            _log_line(started + timedelta(seconds=5), "ERROR", "slice 12 unreadable"),
            encoding="utf-8",
        )
        marker = _dead_session(
            tmp_path / "sessions",
            "s1",
            started_at=started,
            fault="Fatal Python error: Segmentation fault\n\nThread 0x1:\n  File x.py",
            log_path=log,
            workflow="quantitative",
        )
        return read_crash_record(marker)

    def test_the_report_has_every_section(self, tmp_path: Path) -> None:
        text = build_crash_report(self._record(tmp_path))

        assert text.startswith("QICOM crash report")
        assert "How the session ended: crashed" in text
        assert "Workflow: quantitative" in text
        assert "version: 9.9.9" in text
        assert "slice 12 unreadable" in text
        assert "    Fatal Python error: Segmentation fault" in text  # the stack, indented
        assert "Application log" in text
        assert "It contains no images" in text

    def test_a_session_ended_from_outside_says_why_there_is_no_stack(self, tmp_path: Path) -> None:
        marker = _dead_session(tmp_path, "s1", started_at=datetime.now(UTC))

        text = build_crash_report(read_crash_record(marker))

        assert "(none: the process was ended from outside" in text
        assert "(not recorded)" not in text  # the build was recorded

    def test_the_mail_summary_stays_short(self, tmp_path: Path) -> None:
        record = self._record(tmp_path)

        summary = mail_summary(record, limit=60)

        assert len(summary) <= 60
        assert summary.endswith("…")
        assert mail_summary(record, limit=2000).startswith("QICOM 9.9.9 (abc1234")

    def test_the_report_file_is_named_after_the_moment(self) -> None:
        name = crash_guard.default_crash_report_file_name(datetime(2026, 11, 21, 9, 5, 7))

        assert name == "qicom_crash_report_20261121-090507.txt"
