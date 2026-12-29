"""Tests for the AI segmentation model's download and integrity checks.

Nothing here touches the network or the developer's own cache: TORCH_HOME is
a tmp_path, urlopen is stubbed, and the pinned model is replaced by a few bytes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
from pathlib import Path

import pytest

from qicom import verified_download
from qicom.metrics import learned_weights
from qicom.segmentation.ai import weights

PAYLOAD = b"model " * 1000


@pytest.fixture(autouse=True)
def _small_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    monkeypatch.setattr(
        weights,
        "CHECKPOINT",
        learned_weights.Checkpoint(
            url="https://example.invalid/model",
            sha256=hashlib.sha256(PAYLOAD).hexdigest(),
            size_bytes=len(PAYLOAD),
        ),
    )


def _serve(monkeypatch: pytest.MonkeyPatch, payload: bytes | None) -> list[str]:
    requested: list[str] = []

    def fake_urlopen(url: str, timeout: float | None = None) -> io.BytesIO:
        requested.append(url)
        if payload is None:
            raise AssertionError("no download was expected")
        return io.BytesIO(payload)

    monkeypatch.setattr(verified_download.urllib.request, "urlopen", fake_urlopen)
    return requested


def _install(payload: bytes) -> Path:
    path = weights.model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


class TestPinnedModel:
    def test_the_url_names_a_commit_of_the_official_repository(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.undo()
        url = weights.CHECKPOINT.url

        assert url.startswith("https://huggingface.co/nvidia/C-RADIOv5-B/resolve/")
        assert f"/{weights.MODEL_REVISION}/" in url
        assert len(weights.MODEL_REVISION) == 40
        assert len(weights.CHECKPOINT.sha256) == 64

    def test_preparing_the_metrics_does_not_fetch_it(self) -> None:
        assert weights.FILE_NAME not in learned_weights.CHECKPOINTS


class TestInstalled:
    def test_a_missing_file_is_not_installed(self) -> None:
        assert not weights.is_installed()

    def test_a_truncated_file_is_not_installed(self) -> None:
        _install(PAYLOAD[:-1])
        assert not weights.is_installed()

    def test_only_verifying_notices_altered_content(self) -> None:
        _install(b"x" * len(PAYLOAD))
        assert weights.is_installed()
        assert not weights.is_installed(verify=True)


class TestVerifiedPath:
    def test_an_intact_model_is_returned(self) -> None:
        path = _install(PAYLOAD)
        assert weights.verified_model_path() == path

    def test_a_missing_model_is_an_error_and_never_a_download(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        requested = _serve(monkeypatch, None)
        with pytest.raises(FileNotFoundError, match="not installed"):
            weights.verified_model_path()
        assert requested == []

    def test_an_altered_model_is_refused_and_removed(self) -> None:
        """Left in place it would read as installed, by its size, forever."""
        path = _install(b"x" * len(PAYLOAD))
        with pytest.raises(RuntimeError, match="integrity"):
            weights.verified_model_path()
        assert not path.exists()


class TestDownload:
    def test_it_installs_the_verified_file_and_reports_progress(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        requested = _serve(monkeypatch, PAYLOAD)
        reports: list[tuple[int, int]] = []

        weights.download_model(on_progress=lambda done, total: reports.append((done, total)))

        assert requested == ["https://example.invalid/model"]
        assert weights.is_installed(verify=True)
        assert reports[-1] == (len(PAYLOAD), len(PAYLOAD))

    @pytest.mark.parametrize("report", [True, False])
    def test_an_intact_file_is_kept(self, monkeypatch: pytest.MonkeyPatch, report: bool) -> None:
        requested = _serve(monkeypatch, None)
        _install(PAYLOAD)
        reports: list[tuple[int, int]] = []

        weights.download_model(
            on_progress=(lambda done, total: reports.append((done, total))) if report else None
        )

        assert requested == []
        assert reports == ([(len(PAYLOAD), len(PAYLOAD))] if report else [])

    def test_wrong_content_leaves_nothing_behind(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _serve(monkeypatch, b"x" * len(PAYLOAD))
        with pytest.raises(RuntimeError):
            weights.download_model()
        assert list(weights.model_path().parent.iterdir()) == []

    def test_cancelling_leaves_nothing_behind(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _serve(monkeypatch, PAYLOAD)
        with pytest.raises(verified_download.DownloadCancelled):
            weights.download_model(should_cancel=lambda: True)
        assert list(weights.model_path().parent.iterdir()) == []


def test_the_runtime_is_looked_up_without_importing_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert not weights.runtime_available()
