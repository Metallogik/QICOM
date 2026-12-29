"""An AI engine for the GUI tests: no PyTorch, no model, an answer at once.

What the real engine does is tested in tests/segmentation/test_ai_engine.py.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from qicom.cancellation import ComputationCancelled
from qicom.segmentation.ai.engine import Candidate, Candidates, SimilarityMap
from qicom.segmentation.ai.regions import RegionMap, region_map

SHAPE = (4, 32, 32)


def regions() -> np.ndarray:
    data = np.zeros(SHAPE, dtype=np.uint16)
    data[:, 2:20, 2:20] = 1
    data[1:3, 24:30, 24:30] = 2
    return data


class FakeEngine:
    """Answers at once, and remembers what it was asked."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.seconds: float | None = None
        self.shape: tuple[int, ...] = SHAPE
        self.empty = False
        self.wait_for_cancel = False
        self.error: Exception | None = None

    def set_image(self, pixels: np.ndarray) -> None:
        self.shape = pixels.shape

    @property
    def slice_count(self) -> int:
        return self.shape[0] if len(self.shape) == 3 else 1

    def estimate_seconds(self, kind: str, detail: int, slices: int) -> float | None:
        return self.seconds

    def _work(
        self, name: str, progress: Callable[[int, int], None], cancel: Any = None, **details: Any
    ) -> None:
        self.calls.append((name, details))
        if self.error is not None:
            raise self.error
        progress(1, 4)
        if self.wait_for_cancel:
            assert cancel is not None
            waiter = threading.Event()
            while not cancel():
                waiter.wait(0.005)
            raise ComputationCancelled
        progress(4, 4)

    def automatic(
        self,
        window: Any,
        detail: int,
        *,
        slice_index: int | None = None,
        progress_callback: Any,
        should_cancel: Any,
    ) -> RegionMap:
        self._work("automatic", progress_callback, should_cancel, slice_index=slice_index)
        data = regions() if len(self.shape) == 3 else regions()[1]
        if self.empty:
            data[:] = 0
        elif slice_index is not None:
            data[[i for i in range(len(data)) if i != slice_index]] = 0
        return region_map(data)

    def candidates(
        self, index: int, points: Any, window: Any, detail: int, *, progress_callback: Any
    ) -> Candidates:
        self._work("candidates", progress_callback, index=index, points=points)
        if self.empty:
            return Candidates((), 0)
        small, large = np.zeros(SHAPE[1:], bool), np.zeros(SHAPE[1:], bool)
        small[4:8, 4:8] = True
        large[2:20, 2:20] = True
        return Candidates((Candidate(small, 0.8), Candidate(large, 0.95)), 1)

    def follow(
        self,
        index: int,
        mask: np.ndarray,
        window: Any,
        detail: int,
        *,
        progress_callback: Any,
        should_cancel: Any,
    ) -> np.ndarray:
        self._work("follow", progress_callback, should_cancel, index=index)
        return np.repeat(mask[None], self.slice_count, axis=0)

    def similarity(
        self,
        index: int,
        points: Any,
        window: Any,
        detail: int,
        *,
        whole_volume: bool = False,
        progress_callback: Any,
        should_cancel: Any,
    ) -> SimilarityMap:
        self._work("similarity", progress_callback, should_cancel, whole_volume=whole_volume)
        grid = np.full((self.slice_count, 2, 2), np.nan, dtype=np.float32)
        grid[slice(None) if whole_volume else index] = [[1.0, 0.0], [0.0, 0.0]]
        return SimilarityMap(grid, self.shape)
