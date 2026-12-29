"""The AI segmentation model's weights: one official file, pinned, fetched only on request.

QICOM neither bundles nor hosts them. The user downloads the file from
NVIDIA's own Hugging Face repository after seeing its size and licence, and
it is accepted only if its size and SHA-256 are the ones recorded here - the
same rules as the learned metrics (qicom.metrics.learned_weights), whose
cache directory and transfer code it shares. It is kept out of that module's
CHECKPOINTS on purpose: preparing a machine for the metrics must not fetch
another 889 MB nobody asked for.

The URL names a commit, not a branch, so an upstream update cannot change
what is downloaded. Segmenting never downloads: without the file it fails.
"""

from __future__ import annotations

import contextlib
import importlib.util
from collections.abc import Callable
from pathlib import Path

from qicom.metrics.learned_weights import Checkpoint, checkpoints_dir, file_digest
from qicom.verified_download import download_verified

MODEL_NAME = "C-RADIOv5-B"
MODEL_PAGE = "https://huggingface.co/nvidia/C-RADIOv5-B"
LICENSE_NAME = "NVIDIA Open Model License"
LICENSE_URL = (
    "https://developer.download.nvidia.com/licenses/"
    "nvidia-open-model-license-agreement-june-2024.pdf"
)
MODEL_REVISION = "f149b7fd8b6d75bc8fa261c305f64b675039ff7c"
FILE_NAME = "c-radio_v5-b_half.safetensors"
CHECKPOINT = Checkpoint(
    url=f"https://huggingface.co/nvidia/C-RADIOv5-B/resolve/{MODEL_REVISION}/{FILE_NAME}",
    sha256="f9a370ebbf58d288566417f571bb637a46aec96bb1f87eef543aa8063bdaff55",
    size_bytes=888833968,
)


def runtime_available() -> bool:
    """Whether this installation has PyTorch, without paying for its import."""
    return importlib.util.find_spec("torch") is not None


def model_path() -> Path:
    return checkpoints_dir() / FILE_NAME


def is_installed(*, verify: bool = False) -> bool:
    """Whether the file is there at its exact size; `verify` also hashes it."""
    path = model_path()
    if not path.is_file() or path.stat().st_size != CHECKPOINT.size_bytes:
        return False
    return file_digest(path) == CHECKPOINT.sha256 if verify else True


def verified_model_path() -> Path:
    """The model file, hashed on every load; raises rather than download, and
    discards a file whose content is not the recorded one."""
    if not model_path().is_file():
        raise FileNotFoundError(
            f"The {MODEL_NAME} model is not installed. Download it from the AI segmentation tool."
        )
    if not is_installed(verify=True):
        # A damaged file of the right size would keep reading as installed,
        # and the tool would never offer the download that repairs it.
        with contextlib.suppress(OSError):
            model_path().unlink()
        raise RuntimeError(
            f"The {MODEL_NAME} model failed its size/SHA-256 integrity check and was removed. "
            "Download it again."
        )
    return model_path()


def download_model(
    *,
    on_progress: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> None:
    """Fetch and verify the model; a file already present and intact is kept."""
    target = model_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if is_installed(verify=True):
        if on_progress is not None:
            on_progress(CHECKPOINT.size_bytes, CHECKPOINT.size_bytes)
        return
    download_verified(
        CHECKPOINT.url,
        target,
        size=CHECKPOINT.size_bytes,
        sha256=CHECKPOINT.sha256,
        on_progress=on_progress,
        should_cancel=should_cancel,
    )
