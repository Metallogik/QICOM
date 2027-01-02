"""Notice a QICOM session that ended without closing, and say what is known about why.

An exception inside a Qt slot reaches the exception hook (qicom.gui.error_reporting) and QICOM
carries on. What no hook can see is the session that simply stops: a crash inside Qt, NumPy or a
DICOM codec, a window frozen until the user ends it from Task Manager, an exception escaping
main(). Nothing stays on screen, and the log just ends.

So while it runs, each session keeps three files in the user's state directory:

* ``<id>.json`` - the marker: when the session started, the build, which workflow is open. It is
  removed on a normal exit, so a marker that outlives its session is the evidence of an unclean
  end.
* ``<id>.lock`` - locked by the session for as long as its process lives. The operating system
  drops the lock with the process, however it ends, so a marker whose lock is free belongs to a
  session that is gone - and a second QICOM open at the same time is never taken for a crashed
  one.
* ``<id>.fault`` - the Python stack of every thread: written by faulthandler when the process
  dies on a fatal signal or exception, and by a thread of QICOM's own when the GUI thread stops
  responding for FREEZE_TIMEOUT_SECONDS. That second one must not be faulthandler's
  dump_traceback_later(): it reads the stacks without the GIL, while the code it describes is
  still running, and on Windows that ended with an access violation sessions that were only slow.

The crash watcher (qicom.desktop_entry) waits on the lock and reports a crash as soon as it
happens; the next start reports whatever the watcher could not. Qt-free on purpose: the watcher
waits here, for the whole session, before it imports any GUI module.
"""

from __future__ import annotations

import faulthandler
import json
import logging
import os
import re
import secrets
import sys
import threading
import time
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import IO, Any

import platformdirs

from qicom.atomic_files import atomic_write_path
from qicom.session.app_logging import redact_user_home
from qicom.session.error_report import (
    DEFAULT_LOG_TAIL,
    indented_lines,
    render_log_tail,
    report_section,
)
from qicom.session.secure_fs import ensure_private_directory

_logger = logging.getLogger(__name__)

#: How long the GUI thread may stop answering before the stack of every
#: thread is written down. Windows greys a window out after five seconds; a
#: user who then waits a few more and ends QICOM leaves the dump behind.
FREEZE_TIMEOUT_SECONDS = 10
MARKER_FORMAT = 1

_MARKER_SUFFIX = ".json"
_LOCK_SUFFIX = ".lock"
_FAULT_SUFFIX = ".fault"
#: Only the end of a long fault file is read: the last dump is what ended it.
_MAX_FAULT_CHARACTERS = 200_000
_MAX_PROBLEMS = 20
_PROBLEM_LEVELS = ("ERROR", "CRITICAL")
_WATCH_POLL_SECONDS = 0.25
_MAIL_SUMMARY_PROBLEMS = 5

# What faulthandler writes first: on a fatal signal ("Fatal Python error:
# Segmentation fault") and on a fatal Windows exception ("Windows fatal
# exception: access violation"). The freeze watchdog writes "Timeout
# (0:00:10)!", as faulthandler's own timer does.
_NATIVE_FAULT = re.compile(r"^(?:Fatal Python error|Windows fatal exception): .+$", re.MULTILINE)
_FREEZE_DUMP = re.compile(r"^Timeout \([0-9:.]+\)!$", re.MULTILINE)


def sessions_directory() -> Path:
    return Path(platformdirs.user_state_dir("qicom", appauthor=False)) / "sessions"


class EndKind(StrEnum):
    """How a session ended, judged from the files it left behind."""

    NATIVE_CRASH = "native_crash"
    FROZE = "froze"
    UNHANDLED_ERROR = "unhandled_error"
    UNEXPECTED_EXIT = "unexpected_exit"


#: The report's own wording for each EndKind: English, like the rest of it.
_END_DESCRIPTIONS = {
    EndKind.NATIVE_CRASH: "crashed (a fatal error outside Python)",
    EndKind.FROZE: "stopped responding and was ended",
    EndKind.UNHANDLED_ERROR: "stopped after an unexpected error",
    EndKind.UNEXPECTED_EXIT: "ended without closing (no error was recorded)",
}


@dataclass(frozen=True)
class LoggedProblem:
    """An error the session wrote to the application log before it ended."""

    timestamp: datetime | None
    level: str
    message: str


@dataclass(frozen=True)
class CrashRecord:
    """Everything known about one session that ended without closing."""

    session_id: str
    kind: EndKind
    started_at: datetime | None
    workflow: str | None
    build: Mapping[str, str]
    fault_text: str
    #: faulthandler's own first line for what ended the session, if any.
    fault_headline: str | None
    problems: tuple[LoggedProblem, ...]
    log_path: Path | None


def default_crash_report_file_name(now: datetime | None = None) -> str:
    moment = now or datetime.now(UTC)
    return f"qicom_crash_report_{moment:%Y%m%d-%H%M%S}.txt"


# -- Locks ---------------------------------------------------------------


class _SessionLock:
    """One handle on a session's lock file.

    Byte 0 is locked, as in qicom.file_locks: msvcrt and flock locks both
    conflict between handles, so a second handle in the same process is
    refused too. The operating system releases the lock when the process
    ends, which is the whole point.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle: IO[bytes] | None = path.open("a+b")
        self._locked = False

    def try_acquire(self) -> bool:
        if self._handle is None:
            return False
        self._locked = _try_lock(self._handle.fileno())
        return self._locked

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            if self._locked:
                _unlock(handle.fileno())
        except OSError:
            pass  # closing the handle releases it as well
        finally:
            self._locked = False
            handle.close()


if sys.platform == "win32":
    import msvcrt

    def _try_lock(descriptor: int) -> bool:
        os.lseek(descriptor, 0, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def _unlock(descriptor: int) -> None:
        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(descriptor: int) -> bool:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def _unlock(descriptor: int) -> None:
        fcntl.flock(descriptor, fcntl.LOCK_UN)


def _sibling(marker_path: Path, suffix: str) -> Path:
    return marker_path.with_suffix(suffix)


def _remove(path: Path) -> None:
    """Best effort. On Windows a lock file another process still has open
    cannot be removed; that process (a watcher) removes it after it."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


# -- The running session -------------------------------------------------


def _format_stacks(*, skip_thread: int) -> str:
    """Every other thread's stack, laid out as faulthandler does. The caller
    holds the GIL, so no frame can change or be freed while it is read."""
    lines: list[str] = []
    for identifier, top in sys._current_frames().items():
        if identifier == skip_thread:
            continue
        lines.append(f"Thread 0x{identifier:08x} (most recent call first):")
        for frame, line_number in traceback.walk_stack(top):
            code = frame.f_code
            lines.append(f'  File "{code.co_filename}", line {line_number} in {code.co_name}')
        lines.append("")
    return "\n".join(lines)


class _FreezeWatchdog:
    """Writes every thread's stack when beat() is not called in time.

    An ordinary daemon thread, so a slow session survives being described
    (see the module's docstring). The price: code that never releases the
    GIL is not caught, and such a session reads as an unexpected exit.
    """

    def __init__(self, stream: IO[str]) -> None:
        self._stream = stream
        self._condition = threading.Condition()
        self._timeout = 0.0
        self._deadline = 0.0
        self._written = False
        self._stopped = False
        self._thread: threading.Thread | None = None

    def beat(self, timeout: float) -> None:
        with self._condition:
            if self._stopped:
                return
            if self._written:
                self._erase()
            self._timeout = timeout
            self._deadline = time.monotonic() + timeout
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._watch, name="qicom-freeze-watchdog", daemon=True
                )
                self._thread.start()
            self._condition.notify()

    def stop(self) -> None:
        """Once this returns, the stream is not written to any more."""
        with self._condition:
            self._stopped = True
            self._condition.notify()

    def _watch(self) -> None:
        with self._condition:
            while not self._stopped:
                remaining = self._deadline - time.monotonic()
                if self._written:
                    self._condition.wait()
                elif remaining > 0:
                    self._condition.wait(remaining)
                else:
                    self._write()

    def _write(self) -> None:
        self._written = True  # also when it fails: once per freeze
        try:
            self._stream.write(
                f"Timeout ({timedelta(seconds=self._timeout)})!\n"
                + _format_stacks(skip_thread=threading.get_ident())
            )
            self._stream.flush()
        except (OSError, ValueError):
            pass

    def _erase(self) -> None:
        """The session answered again: it was slow, and however it ends later,
        this is not why."""
        self._written = False
        try:
            self._stream.seek(0)
            self._stream.truncate()
        except (OSError, ValueError):
            pass


class SessionGuard:
    """The running session's side: create its files, hold the lock, and
    remove them on a normal exit (end)."""

    def __init__(
        self,
        marker_path: Path,
        lock: _SessionLock,
        fault_stream: IO[str],
        marker: dict[str, Any],
        *,
        capture_faults: bool,
    ) -> None:
        self.marker_path = marker_path
        self._lock = lock
        self._fault_stream = fault_stream
        self._marker = marker
        self._capture_faults = capture_faults
        self._watchdog = _FreezeWatchdog(fault_stream)
        self._ended = False

    @classmethod
    def start(
        cls,
        *,
        build: Mapping[str, str],
        log_path: Path | None,
        directory: Path | None = None,
        capture_faults: bool = True,
        now: datetime | None = None,
    ) -> SessionGuard | None:
        """None when the files cannot be created: the session still runs,
        only without crash detection. `capture_faults` turns faulthandler on;
        it is process-wide, so tests that run in pytest's own process leave
        it off."""
        directory = directory or sessions_directory()
        moment = (now or datetime.now(UTC)).replace(microsecond=0)
        session_id = f"{moment:%Y%m%d-%H%M%S}-{os.getpid()}-{secrets.token_hex(3)}"
        marker_path = directory / f"{session_id}{_MARKER_SUFFIX}"
        marker = {
            "format": MARKER_FORMAT,
            "session_id": session_id,
            "pid": os.getpid(),
            "started_at": moment.isoformat(),
            "build": dict(build),
            "log_path": str(log_path) if log_path is not None else None,
            "workflow": None,
        }
        lock: _SessionLock | None = None
        fault_stream: IO[str] | None = None
        try:
            ensure_private_directory(directory)
            lock = _SessionLock(_sibling(marker_path, _LOCK_SUFFIX))
            if not lock.try_acquire():
                raise OSError(f"the new lock {lock.path.name} is already held")
            fault_stream = _sibling(marker_path, _FAULT_SUFFIX).open("w", encoding="utf-8")
            guard = cls(marker_path, lock, fault_stream, marker, capture_faults=capture_faults)
            guard._write_marker()
        except OSError:
            _logger.warning("Crash detection is off for this session", exc_info=True)
            if fault_stream is not None:
                fault_stream.close()
            if lock is not None:
                lock.close()
            for suffix in (_MARKER_SUFFIX, _FAULT_SUFFIX, _LOCK_SUFFIX):
                _remove(_sibling(marker_path, suffix))
            return None
        if capture_faults:
            faulthandler.enable(file=fault_stream, all_threads=True)
        return guard

    @property
    def ended(self) -> bool:
        return self._ended

    def _write_marker(self) -> None:
        with atomic_write_path(self.marker_path) as temporary:
            with temporary.open("x", encoding="utf-8") as stream:
                json.dump(self._marker, stream, indent=2)

    def set_workflow(self, workflow: str | None) -> None:
        """Which workflow window is open, for the report of a crash in it."""
        if self._ended or self._marker.get("workflow") == workflow:
            return
        self._marker["workflow"] = workflow
        try:
            self._write_marker()
        except OSError:
            _logger.warning("The session marker could not be updated", exc_info=True)

    def arm_freeze_watchdog(self, timeout: float = FREEZE_TIMEOUT_SECONDS) -> None:
        """Called from the GUI thread every few seconds: each call pushes the
        dump back, so it is written only when that thread stops calling."""
        if self._capture_faults and not self._ended:
            self._watchdog.beat(timeout)

    def end(self) -> None:
        """The session is closing normally. The marker goes first: once it
        is gone, nothing that happens afterwards can be taken for a crash."""
        if self._ended:
            return
        self._ended = True
        self._watchdog.stop()
        if self._capture_faults:
            faulthandler.disable()
        _remove(self.marker_path)
        self._fault_stream.close()
        _remove(_sibling(self.marker_path, _FAULT_SUFFIX))
        self._lock.close()
        _remove(self._lock.path)


# -- Sessions that are gone ----------------------------------------------


class ClaimedCrash:
    """A dead session's files, locked so no other QICOM reports it too."""

    def __init__(self, record: CrashRecord, marker_path: Path, lock: _SessionLock) -> None:
        self.record = record
        self._marker_path = marker_path
        self._lock = lock

    def dismiss(self) -> None:
        """Reported or declined: the crash is forgotten."""
        _remove(self._marker_path)
        _remove(_sibling(self._marker_path, _FAULT_SUFFIX))
        self._lock.close()
        _remove(self._lock.path)

    def release(self) -> None:
        """Not reported after all: kept for the next start."""
        self._lock.close()


def _claim(marker_path: Path, lock: _SessionLock) -> ClaimedCrash | None:
    """With the lock of a session that is gone: its crash, or None (after
    cleaning up) when it closed normally."""
    if not marker_path.exists():
        lock.close()
        _remove(lock.path)
        _remove(_sibling(marker_path, _FAULT_SUFFIX))
        return None
    return ClaimedCrash(read_crash_record(marker_path), marker_path, lock)


def wait_for_session_end(
    marker_path: Path, *, poll_seconds: float = _WATCH_POLL_SECONDS
) -> ClaimedCrash | None:
    """The watcher's whole job: block until the session owning `marker_path`
    is gone. Its crash, or None when it closed normally."""
    lock = _SessionLock(_sibling(marker_path, _LOCK_SUFFIX))
    while not lock.try_acquire():
        time.sleep(poll_seconds)
    return _claim(marker_path, lock)


def claim_unreported_crash(directory: Path | None = None) -> ClaimedCrash | None:
    """At start: the latest session that ended without closing and was not
    reported. Older ones are discarded - one report is what the user needs.
    Sessions still running, and crashes another QICOM is reporting, hold
    their lock and are left alone."""
    directory = directory or sessions_directory()
    claimed: list[ClaimedCrash] = []
    for marker_path in sorted(directory.glob(f"*{_MARKER_SUFFIX}")):
        crash = _try_claim(marker_path)
        if crash is not None:
            claimed.append(crash)
    _remove_stale_locks(directory)
    if not claimed:
        return None
    claimed.sort(key=lambda crash: crash.record.started_at or datetime.min.replace(tzinfo=UTC))
    newest = claimed.pop()
    for older in claimed:
        older.dismiss()
    return newest


def _try_claim(marker_path: Path) -> ClaimedCrash | None:
    try:
        lock = _SessionLock(_sibling(marker_path, _LOCK_SUFFIX))
    except OSError:
        return None
    if not lock.try_acquire():
        lock.close()
        return None
    return _claim(marker_path, lock)


def _remove_stale_locks(directory: Path) -> None:
    """Lock files whose session closed while a watcher still had them open."""
    for lock_path in directory.glob(f"*{_LOCK_SUFFIX}"):
        if _sibling(lock_path, _MARKER_SUFFIX).exists():
            continue
        try:
            lock = _SessionLock(lock_path)
        except OSError:
            continue
        acquired = lock.try_acquire()
        lock.close()
        if acquired:
            _remove(lock_path)


# -- Reading what a session left behind ----------------------------------


def _parse_time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _read_marker(marker_path: Path) -> dict[str, Any]:
    """A damaged marker still means a session that did not close."""
    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_fault_text(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return redact_user_home(text[-_MAX_FAULT_CHARACTERS:].strip())


def _problem_from_log_line(line: str, started_at: datetime | None) -> LoggedProblem | None:
    if not any(f'"{level}"' in line for level in _PROBLEM_LEVELS):
        return None  # cheap test first: a log holds tens of thousands of lines
    try:
        entry = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(entry, dict) or entry.get("level") not in _PROBLEM_LEVELS:
        return None
    timestamp = _parse_time(entry.get("timestamp"))
    if started_at is not None and (timestamp is None or timestamp < started_at):
        return None
    message = str(entry.get("message", ""))
    exception = entry.get("exception")
    if isinstance(exception, str) and exception.strip():
        message = f"{message}: {exception.strip().splitlines()[-1]}"
    return LoggedProblem(timestamp, str(entry["level"]), redact_user_home(message))


def _session_problems(
    log_path: Path | None, started_at: datetime | None
) -> tuple[LoggedProblem, ...]:
    """The errors logged since the session started. The log is shared with
    any other QICOM open at the time, which the time filter cannot tell
    apart; it is still the best account of what went wrong."""
    if log_path is None:
        return ()
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ()
    problems = [
        problem
        for line in text.splitlines()
        if (problem := _problem_from_log_line(line, started_at)) is not None
    ]
    return tuple(problems[-_MAX_PROBLEMS:])


def _classify(fault_text: str, problems: tuple[LoggedProblem, ...]) -> EndKind:
    if _NATIVE_FAULT.search(fault_text):
        return EndKind.NATIVE_CRASH
    if _FREEZE_DUMP.search(fault_text):
        return EndKind.FROZE
    if any(problem.level == "CRITICAL" for problem in problems):
        return EndKind.UNHANDLED_ERROR
    return EndKind.UNEXPECTED_EXIT


def _fault_headline(fault_text: str, kind: EndKind) -> str | None:
    pattern = {EndKind.NATIVE_CRASH: _NATIVE_FAULT, EndKind.FROZE: _FREEZE_DUMP}.get(kind)
    if pattern is None:
        return None
    matches = pattern.findall(fault_text)
    return matches[-1] if matches else None


def read_crash_record(marker_path: Path) -> CrashRecord:
    marker = _read_marker(marker_path)
    started_at = _parse_time(marker.get("started_at"))
    raw_log_path = marker.get("log_path")
    log_path = Path(raw_log_path) if isinstance(raw_log_path, str) and raw_log_path else None
    raw_build = marker.get("build")
    build = (
        {str(key): str(value) for key, value in raw_build.items()}
        if isinstance(raw_build, dict)
        else {}
    )
    workflow = marker.get("workflow")
    fault_text = _read_fault_text(_sibling(marker_path, _FAULT_SUFFIX))
    problems = _session_problems(log_path, started_at)
    kind = _classify(fault_text, problems)
    return CrashRecord(
        session_id=marker_path.stem,
        kind=kind,
        started_at=started_at,
        workflow=workflow if isinstance(workflow, str) and workflow else None,
        build=build,
        fault_text=fault_text,
        fault_headline=_fault_headline(fault_text, kind),
        problems=problems,
        log_path=log_path,
    )


# -- The report ----------------------------------------------------------


def _problem_line(problem: LoggedProblem) -> list[str]:
    stamp = problem.timestamp.isoformat(timespec="seconds") if problem.timestamp else "?"
    message_lines = problem.message.splitlines() or [""]
    return [f"[{stamp}] {problem.level} {message_lines[0]}"] + indented_lines(
        "\n".join(message_lines[1:])
    )


def build_crash_report(
    record: CrashRecord,
    *,
    generated_at: datetime | None = None,
    log_tail: int = DEFAULT_LOG_TAIL,
) -> str:
    """The text the user reads, saves and sends: plain UTF-8, like the
    error report (qicom.session.error_report), so they can check what
    leaves their machine."""
    moment = generated_at or datetime.now(UTC)
    started = record.started_at.isoformat() if record.started_at else "unknown"
    lines = [
        "QICOM crash report",
        "==================",
        f"Generated: {moment.isoformat(timespec='seconds')}",
        f"How the session ended: {_END_DESCRIPTIONS[record.kind]}",
        f"Session started: {started}",
    ]
    if record.workflow:
        lines.append(f"Workflow: {record.workflow}")
    lines.extend(
        [
            "",
            "This file describes a QICOM session that ended without closing: the version and",
            "platform it ran on, the errors it logged, the stack of its threads when it stopped",
            "(when Python could write it) and the most recent entries of the application log.",
            "It contains no images. Messages can quote file names: read it before sending it.",
        ]
    )

    lines.extend(report_section("Build"))
    lines.extend(f"{key}: {value}" for key, value in record.build.items())
    if not record.build:
        lines.append("(not recorded)")

    lines.extend(report_section(f"Errors logged by the session ({len(record.problems)})"))
    if not record.problems:
        lines.append("(none)")
    for problem in record.problems:
        lines.extend(_problem_line(problem))

    lines.extend(report_section("Thread stacks when it stopped"))
    if record.fault_text:
        lines.extend(indented_lines(record.fault_text))
    else:
        lines.append("(none: the process was ended from outside, or could not write them)")

    log_lines, missing = render_log_tail(record.log_path, log_tail)
    lines.extend(report_section(f"Application log (last {log_tail} entries at most)"))
    if missing is not None:
        lines.append(f"({missing})")
    lines.extend(log_lines)
    return "\n".join(lines) + "\n"


def mail_summary(record: CrashRecord, *, limit: int) -> str:
    """A few lines for the body of the e-mail, at most `limit` characters:
    a mailto: link much longer than that is cut by some mail programs, and
    the full report travels as the attachment anyway."""
    build = record.build
    lines = [
        f"QICOM {build.get('version', '?')} ({build.get('revision', '?')}, "
        f"{build.get('build', '?')}) on {build.get('platform', '?')}",
        f"How the session ended: {_END_DESCRIPTIONS[record.kind]}",
    ]
    if record.workflow:
        lines.append(f"Workflow: {record.workflow}")
    if record.fault_headline:
        lines.append(record.fault_headline)
    lines.extend(f"- {problem.message}" for problem in record.problems[-_MAIL_SUMMARY_PROBLEMS:])
    text = "\n".join(lines)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
