"""Tests for qicom.desktop_entry: the GUI or the crash watcher, chosen before Qt loads."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from qicom import desktop_entry

REPO_ROOT = Path(__file__).parents[1]


def test_without_the_flag_it_is_the_gui(monkeypatch: pytest.MonkeyPatch) -> None:
    import qicom.gui.app

    monkeypatch.setattr(qicom.gui.app, "main", lambda: 7)

    assert desktop_entry.main([]) == 7
    assert desktop_entry.main(["--smoke-test"]) == 7


def test_the_flag_and_a_marker_make_it_the_watcher(monkeypatch: pytest.MonkeyPatch) -> None:
    watched: list[Path] = []
    monkeypatch.setattr(desktop_entry, "watch", lambda path: watched.append(path) or 0)

    assert desktop_entry.main([desktop_entry.CRASH_WATCH_FLAG, "s.json"]) == 0
    assert watched == [Path("s.json")]


def test_a_watcher_with_nothing_to_watch_gives_up(tmp_path: Path) -> None:
    assert desktop_entry.watch(tmp_path / "missing-folder" / "s.json") == 1


def test_the_waiting_watcher_never_loads_qt(tmp_path: Path) -> None:
    """It waits for the whole session: Qt, pyqtgraph and NumPy stay out of
    it until there is a crash to show. A session that closed normally (no
    marker, a free lock) ends it at once."""
    probe = (
        "import json, sys\n"
        "from qicom.desktop_entry import main\n"
        "code = main(sys.argv[1:])\n"
        "heavy = sorted(m for m in ('PySide6', 'numpy', 'pyqtgraph', 'qicom.gui') "
        "if m in sys.modules)\n"
        "print(json.dumps({'code': code, 'heavy': heavy}))\n"
    )
    marker = tmp_path / "s.json"
    (tmp_path / "s.lock").write_bytes(b"")

    completed = subprocess.run(
        [sys.executable, "-c", probe, desktop_entry.CRASH_WATCH_FLAG, str(marker)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout.strip().splitlines()[-1]) == {"code": 0, "heavy": []}
    assert list(tmp_path.iterdir()) == []
