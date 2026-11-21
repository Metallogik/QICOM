"""The desktop application's process entry point: the GUI, or the crash watcher beside it.

Every GUI session starts one watcher (qicom.gui.crash_reporting): the same executable, started
again with CRASH_WATCH_FLAG and the path of the session's marker. The watcher waits for the
session's lock (qicom.session.crash_guard) and, if the session ended without closing, shows the
crash report at once - the moment a user needs it, not at their next start.

It waits for the whole session, so it must stay small: qicom.gui.app brings in Qt, pyqtgraph and
NumPy. The choice is therefore made here, before either is imported, and the watcher imports Qt
only once there is a crash to show. The frozen bundle runs this file (packaging/qicom.spec); a
source checkout starts the watcher as ``python -m qicom.desktop_entry``.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

CRASH_WATCH_FLAG = "--crash-watch"


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) == 2 and arguments[0] == CRASH_WATCH_FLAG:
        return watch(Path(arguments[1]))
    from qicom.gui.app import main as gui_main

    return gui_main()


def watch(marker_path: Path) -> int:
    """Wait for the session that owns `marker_path`; report it if it crashed."""
    from qicom.session.crash_guard import wait_for_session_end

    try:
        claimed = wait_for_session_end(marker_path)
    except OSError:
        return 1  # nothing to watch; the next start reports a crash instead
    if claimed is None:
        return 0
    from qicom.gui.crash_reporting import run_crash_report_app

    return run_crash_report_app(claimed)


if __name__ == "__main__":
    sys.exit(main())
