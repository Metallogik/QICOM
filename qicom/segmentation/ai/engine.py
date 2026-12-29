"""Runs the AI model on slices and volumes, with progress, cancellation and no network access.

The model is two-dimensional. A volume is therefore worked through slice by
slice, and what makes it one result is done here: regions proposed on each
slice are joined by overlap (qicom.segmentation.ai.regions), a structure
picked on one slice is followed to its neighbours by prompting each with the
mask found on the last, and similarity uses the same reference throughout.

The model sees the image through a window, like a person: values below it are
black, above it white. The caller passes the window on screen, so what the
user can tell apart is what the model is given.

Reading a slice into the model is the slow part (seconds on a CPU) and
answering a prompt the fast one, so the readings are kept, within a budget:
a second click, or a volume run started again after a cancel, reuses them.
An engine serves one job at a time.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import ndimage

from qicom.cancellation import ComputationCancelled
from qicom.segmentation.ai import weights
from qicom.segmentation.ai.regions import (
    RegionLinker,
    RegionMap,
    flatten_masks,
    overlap,
    region_map,
)

if TYPE_CHECKING:
    import torch

DETAIL_FAST = 512
DETAIL_FINE = 1024
KIND_AUTOMATIC = "automatic"
KIND_FOLLOW = "follow"
KIND_SIMILARITY = "similarity"

#: Below this overlap with the previous slice, a followed structure has ended.
FOLLOW_MINIMUM_OVERLAP = 0.5
# One slice keeps 0.5 MiB at DETAIL_FAST and 2 MiB at DETAIL_FINE.
CACHE_BYTE_BUDGET = 512 * 1024 * 1024

_PATCH = 16
_GRID_POINTS = 16
_POINT_BATCH = 16
_MINIMUM_QUALITY = 0.8
_MINIMUM_STABILITY = 0.88
_MINIMUM_AREA = 0.0005
_MAXIMUM_AREA = 0.9
_DUPLICATE_OVERLAP = 0.7
_SAME_CANDIDATE_OVERLAP = 0.95
_VISIBLE_LEVEL = 0.02
_MINIMUM_VISIBLE = 0.1
#: Progress units per slice, so that the bar also moves within one.
_UNITS = 100
_ENCODING_UNITS = 50
# Cost of a slice relative to reading it, until the kind itself was measured.
_RELATIVE_COST = {KIND_AUTOMATIC: 2.0, KIND_FOLLOW: 1.05, KIND_SIMILARITY: 1.0}

ProgressCallback = Callable[[int, int], None]
CancelCheck = Callable[[], bool]
Window = tuple[float, float]


@dataclass(frozen=True)
class PromptPoint:
    """A clicked pixel: part of the structure, or explicitly not part of it."""

    row: float
    column: float
    include: bool = True


@dataclass(frozen=True)
class Candidate:
    """One answer to a click, with the quality the model itself predicts."""

    mask: np.ndarray
    quality: float


@dataclass(frozen=True)
class Candidates:
    """The answers from the smallest to the largest, and which one to propose."""

    items: tuple[Candidate, ...]
    proposed: int


@dataclass(frozen=True)
class SimilarityMap:
    """Similarity to the clicked points, one value per model patch, 0 to 1."""

    grid: np.ndarray  # float32 (slices, patch rows, patch columns); NaN where not computed
    shape: tuple[int, ...]

    def plane(self, index: int) -> np.ndarray:
        """One slice at the image's size."""
        rows, columns = self.shape[-2:]
        grid = self.grid[index]
        # Sampled at pixel centres, so the map does not shift by half a patch.
        y = (np.arange(rows) + 0.5) * grid.shape[0] / rows - 0.5
        x = (np.arange(columns) + 0.5) * grid.shape[1] / columns - 0.5
        result: np.ndarray = ndimage.map_coordinates(
            grid, np.meshgrid(y, x, indexing="ij"), order=1, mode="nearest"
        )
        return result.astype(np.float32, copy=False)

    def computed(self, index: int) -> bool:
        return not bool(np.isnan(self.grid[index, 0, 0]))

    def mask(self, threshold: float) -> np.ndarray:
        """Every pixel at least this similar, in the image's shape."""
        mask = np.zeros(self.shape, dtype=bool)
        planes = mask if mask.ndim == 3 else mask[None]
        for index in range(planes.shape[0]):
            if self.computed(index):
                planes[index] = self.plane(index) >= threshold
        return mask


@dataclass
class _Reading:
    """What the model keeps of one slice: enough to answer prompts on it."""

    embedding: torch.Tensor
    visible: np.ndarray  # fraction of non-black pixels per patch


def model_size(rows: int, columns: int, detail: int) -> tuple[int, int]:
    """The size a slice is given to the model: longest side `detail`, in patches."""
    scale = detail / max(rows, columns)
    return (
        max(_PATCH, round(rows * scale / _PATCH) * _PATCH),
        max(_PATCH, round(columns * scale / _PATCH) * _PATCH),
    )


def _check(should_cancel: CancelCheck | None) -> None:
    if should_cancel is not None and should_cancel():
        raise ComputationCancelled


class SegmentationEngine:
    """The loaded model, the image it works on and the slices already read."""

    def __init__(self, network: Any | None = None) -> None:
        self._network = network
        self._pixels: np.ndarray | None = None
        self._readings: OrderedDict[tuple[object, ...], _Reading] = OrderedDict()
        self._features: tuple[tuple[object, ...], torch.Tensor] | None = None
        self._blank: dict[tuple[int, int], torch.Tensor] = {}
        self._seconds: dict[tuple[str, int], float] = {}

    # -- the model and the image ---------------------------------------------------

    @property
    def loaded(self) -> bool:
        return self._network is not None

    def set_image(self, pixels: np.ndarray) -> None:
        """Work on `pixels` (2D, or 3D sliced along axis 0) from now on."""
        if pixels.ndim not in (2, 3):
            raise ValueError("The AI segmentation needs a 2D image or a 3D volume.")
        self._pixels = pixels
        self._readings.clear()
        self._features = None

    @property
    def slice_count(self) -> int:
        return self._image.shape[0] if self._image.ndim == 3 else 1

    @property
    def _image(self) -> np.ndarray:
        if self._pixels is None:
            raise RuntimeError("No image was given to the AI segmentation.")
        return self._pixels

    @property
    def _plane_shape(self) -> tuple[int, int]:
        rows, columns = self._image.shape[-2:]
        return int(rows), int(columns)

    def _load(self) -> Any:
        if self._network is None:
            from qicom.segmentation.ai.network import load_network

            self._network = load_network(weights.verified_model_path())
        return self._network

    # -- time ------------------------------------------------------------------------

    def _measured(self, kind: str, detail: int, seconds: float) -> None:
        """Learn from a slice that was read; one from the cache is far quicker
        and would promise the next volume a time it cannot keep."""
        previous = self._seconds.get((kind, detail))
        self._seconds[(kind, detail)] = (
            seconds if previous is None else 0.7 * previous + 0.3 * seconds
        )

    def estimate_seconds(self, kind: str, detail: int, slices: int) -> float | None:
        """How long `slices` should take here, from what was measured on this
        computer in this session; None before the first slice."""
        measured = self._seconds.get((kind, detail))
        if measured is not None:
            return measured * slices
        for other in (detail, DETAIL_FAST, DETAIL_FINE):
            reading = self._seconds.get(("read", other))
            if reading is not None:
                return reading * _RELATIVE_COST[kind] * (detail / other) ** 2 * slices
        return None

    # -- reading slices ----------------------------------------------------------------

    def _model_input(self, index: int, window: Window, detail: int) -> torch.Tensor:
        import torch
        from torch.nn import functional as F

        plane = self._image[index] if self._image.ndim == 3 else self._image
        low, high = window
        values = np.nan_to_num(
            np.asarray(plane, dtype=np.float32), nan=low, posinf=high, neginf=low
        )
        values = np.clip((values - low) / max(high - low, 1e-12), 0.0, 1.0)
        tensor = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))[None, None]
        size = model_size(*self._plane_shape, detail)
        return F.interpolate(
            tensor, size, mode="bicubic", align_corners=False, antialias=True
        ).clamp(0, 1)

    def _read(
        self, index: int, window: Window, detail: int, *, features: bool = False
    ) -> tuple[_Reading, torch.Tensor | None]:
        from torch.nn import functional as F

        key = (index, window, detail)
        reading = self._readings.get(key)
        latest = self._features[1] if self._features and self._features[0] == key else None
        if reading is not None and (latest is not None or not features):
            self._readings.move_to_end(key)
            return reading, latest
        network = self._load()
        started = time.perf_counter()
        image = self._model_input(index, window, detail)
        latest, embedding = network.encode(image.expand(1, 3, -1, -1))
        self._measured("read", detail, time.perf_counter() - started)
        visible = F.avg_pool2d((image > _VISIBLE_LEVEL).float(), _PATCH)[0, 0].numpy()
        # Half precision halves the cache; the decoder gets float32 back.
        reading = _Reading(embedding.half(), visible)
        self._readings[key] = reading
        self._features = (key, latest)
        size = 2 * embedding.numel()
        while len(self._readings) > 1 and len(self._readings) * size > CACHE_BYTE_BUDGET:
            self._readings.popitem(last=False)
        return reading, latest

    # -- prompts --------------------------------------------------------------------------

    def _decode(
        self, reading: _Reading, positions: np.ndarray, kinds: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import torch

        logits, quality = self._load().decode(
            reading.embedding.float(),
            torch.from_numpy(positions.astype(np.float32)),
            torch.from_numpy(kinds.astype(np.int64)),
        )
        return logits, quality

    def _to_image(self, logits: torch.Tensor) -> np.ndarray:
        """Mask logits (n, rows, columns) as masks of the image's own size."""
        from torch.nn import functional as F

        full = F.interpolate(logits[None], self._plane_shape, mode="bilinear", align_corners=False)[
            0
        ]
        masks: np.ndarray = (full > 0).numpy()
        return masks

    def _normalised(self, points: Sequence[tuple[float, float]]) -> np.ndarray:
        """(row, column) pixels as the (x, y) in [0, 1] the model works in."""
        rows, columns = self._plane_shape
        return np.array([((c + 0.5) / columns, (r + 0.5) / rows) for r, c in points])

    def candidates(
        self,
        index: int,
        points: Sequence[PromptPoint],
        window: Window,
        detail: int,
        *,
        progress_callback: ProgressCallback | None = None,
    ) -> Candidates:
        """What the clicked points may mean on one slice.

        One click is ambiguous - the vessel, the organ or the whole body - so
        SAM's three alternatives are returned and the user chooses. Several
        points settle it, and then SAM's single answer is proposed first.
        """
        if not any(point.include for point in points):
            raise ValueError("At least one point must be inside the structure.")
        if progress_callback is not None:
            progress_callback(0, 1)
        reading, _features = self._read(index, window, detail)
        positions = self._normalised([(p.row, p.column) for p in points] + [(0.0, 0.0)])
        kinds = np.array([1 if p.include else 0 for p in points] + [-1])
        logits, quality = self._decode(reading, positions[None], kinds[None])
        masks = self._to_image(logits[0])
        scores = quality[0].tolist()
        settled = len(points) > 1
        order = [0, 1, 2, 3] if settled else sorted((1, 2, 3), key=lambda i: -scores[i])
        kept: list[int] = []
        for i in order:
            if masks[i].any() and all(
                overlap(masks[i], masks[j]) < _SAME_CANDIDATE_OVERLAP for j in kept
            ):
                kept.append(i)
        if progress_callback is not None:
            progress_callback(1, 1)
        if not kept:
            return Candidates((), 0)
        proposed = kept[0]
        kept.sort(key=lambda i: int(np.count_nonzero(masks[i])))
        items = tuple(Candidate(masks[i], min(1.0, max(0.0, scores[i]))) for i in kept)
        return Candidates(items, kept.index(proposed))

    # -- automatic regions -----------------------------------------------------------------

    def automatic(
        self,
        window: Window,
        detail: int,
        *,
        slice_index: int | None = None,
        progress_callback: ProgressCallback | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> RegionMap:
        """Every region the model can tell apart, on one slice or on all."""
        volume = self._image.ndim == 3
        indices = range(self.slice_count) if slice_index is None else (slice_index,)
        total = len(indices) * _UNITS
        linker = RegionLinker((len(indices), *self._plane_shape))
        for position, index in enumerate(indices):

            def report(units: int, base: int = position * _UNITS) -> None:
                _check(should_cancel)
                if progress_callback is not None:
                    progress_callback(base + units, total)

            report(0)
            fresh = (index, window, detail) not in self._readings and self.loaded
            started = time.perf_counter()
            linker.add(position, self._regions_of_slice(index, window, detail, report))
            if fresh:
                self._measured(KIND_AUTOMATIC, detail, time.perf_counter() - started)
            report(_UNITS)
        found = linker.result()
        if slice_index is None and volume:
            return found
        data = np.zeros(self._image.shape, dtype=np.uint8)
        if volume:
            data[indices[0]] = found.data[0]
        else:
            data[...] = found.data[0]
        return region_map(data)

    def _regions_of_slice(
        self, index: int, window: Window, detail: int, report: Callable[[int], None]
    ) -> np.ndarray:
        import torch
        from torch.nn import functional as F

        rows, columns = self._plane_shape
        reading, _features = self._read(index, window, detail)
        report(_ENCODING_UNITS)
        positions = self._grid_positions(reading.visible)
        kept: list[torch.Tensor] = []
        scores: list[torch.Tensor] = []
        visible: torch.Tensor | None = None
        for start in range(0, len(positions), _POINT_BATCH):
            batch = positions[start : start + _POINT_BATCH]
            padded = np.concatenate([batch[:, None], np.zeros_like(batch)[:, None]], axis=1)
            logits, quality = self._decode(
                reading, padded, np.tile(np.array([[1, -1]]), (len(batch), 1))
            )
            logits, quality = logits[:, 1:].flatten(0, 1), quality[:, 1:].flatten()
            if visible is None:
                visible = F.interpolate(
                    torch.from_numpy(reading.visible)[None, None], logits.shape[-2:]
                )[0, 0]
            good = self._acceptable(logits, quality, visible)
            kept.append(logits[good])
            scores.append(quality[good])
            done = min(start + _POINT_BATCH, len(positions)) / len(positions)
            report(_ENCODING_UNITS + int(done * (_UNITS - _ENCODING_UNITS - 1)))
        if not kept or not sum(len(item) for item in kept):
            return np.zeros((rows, columns), dtype=np.uint16)
        chosen = self._without_duplicates(torch.cat(kept), torch.cat(scores))
        return flatten_masks(
            list(self._to_image(chosen)),
            (rows, columns),
            minimum_pixels=int(_MINIMUM_AREA * rows * columns),
        )

    @staticmethod
    def _grid_positions(visible: np.ndarray) -> np.ndarray:
        """A regular grid of points, leaving out patches that are entirely black."""
        axis = (np.arange(_GRID_POINTS) + 0.5) / _GRID_POINTS
        return np.array(
            [
                (x, y)
                for y in axis
                for x in axis
                if visible[int(y * visible.shape[0]), int(x * visible.shape[1])] > 0
            ]
        ).reshape(-1, 2)

    @staticmethod
    def _acceptable(
        logits: torch.Tensor, quality: torch.Tensor, visible: torch.Tensor
    ) -> torch.Tensor:
        """Masks the model trusts, whose outline is firm, and that are neither
        specks, nor the whole picture, nor the black around the patient."""
        inside = logits > 0
        area = inside.flatten(1).float().mean(1)
        firm = (logits > 1).flatten(1).sum(1) / (logits > -1).flatten(1).sum(1).clamp(min=1)
        shown = (inside * visible).flatten(1).sum(1) / inside.flatten(1).sum(1).clamp(min=1)
        return (
            (quality > _MINIMUM_QUALITY)
            & (firm > _MINIMUM_STABILITY)
            & (area > _MINIMUM_AREA)
            & (area < _MAXIMUM_AREA)
            & (shown > _MINIMUM_VISIBLE)
        )

    @staticmethod
    def _without_duplicates(logits: torch.Tensor, quality: torch.Tensor) -> torch.Tensor:
        """The best of every group of masks that are nearly the same."""
        flat = (logits > 0).flatten(1).float()
        shared = flat @ flat.T
        sizes = flat.sum(1)
        ratio = shared / (sizes[:, None] + sizes[None] - shared).clamp(min=1)
        kept: list[int] = []
        for i in quality.argsort(descending=True).tolist():
            if all(ratio[i, j] < _DUPLICATE_OVERLAP for j in kept):
                kept.append(i)
        return logits[kept]

    # -- following one structure --------------------------------------------------------------

    def follow(
        self,
        index: int,
        mask: np.ndarray,
        window: Window,
        detail: int,
        *,
        progress_callback: ProgressCallback | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> np.ndarray:
        """Carry a slice's mask through the volume, both ways, until it ends."""
        result = np.zeros(self._image.shape, dtype=bool)
        result[index] = mask
        total = self.slice_count
        done = 1
        for step in (1, -1):
            current = mask
            position = index + step
            remaining = total - 1 - index if step > 0 else index
            while 0 <= position < total:
                _check(should_cancel)
                if progress_callback is not None:
                    progress_callback(done, total)
                fresh = (position, window, detail) not in self._readings
                started = time.perf_counter()
                following = self._next_mask(position, current, window, detail)
                if fresh:
                    self._measured(KIND_FOLLOW, detail, time.perf_counter() - started)
                if following is None:
                    break
                result[position] = current = following
                position += step
                remaining -= 1
                done += 1
            # The structure ended before the volume did: nothing left this way.
            done += remaining
        if progress_callback is not None:
            progress_callback(total, total)
        return result

    def _next_mask(
        self, index: int, previous: np.ndarray, window: Window, detail: int
    ) -> np.ndarray | None:
        """`previous` found again on slice `index`, or None if it is not there."""
        occupied_rows = np.flatnonzero(previous.any(axis=1))
        occupied_columns = np.flatnonzero(previous.any(axis=0))
        if not occupied_rows.size:
            return None
        depth = ndimage.distance_transform_edt(np.pad(previous, 1))[1:-1, 1:-1]
        row, column = np.unravel_index(int(depth.argmax()), depth.shape)
        inside = (float(row), float(column))
        start = (float(occupied_rows[0]), float(occupied_columns[0]))
        end = (float(occupied_rows[-1]), float(occupied_columns[-1]))
        reading, _features = self._read(index, window, detail)
        best, best_overlap = None, FOLLOW_MINIMUM_OVERLAP
        # The deepest point alone, then with the bounding box: the first follows
        # a structure that grows, the second one that borders on its like.
        for points, kinds in (
            ([inside, (0.0, 0.0)], [1, -1]),
            ([inside, start, end], [1, 2, 3]),
        ):
            logits, _quality = self._decode(
                reading, self._normalised(points)[None], np.array(kinds)[None]
            )
            for mask in self._to_image(logits[0]):
                score = overlap(mask, previous)
                if score >= best_overlap:
                    best, best_overlap = mask, score
        return best

    # -- similarity ------------------------------------------------------------------------------

    def _content(self, index: int, window: Window, detail: int) -> torch.Tensor:
        """The slice's features without what they owe to position alone.

        Features of an empty picture still differ from place to place, and
        compared as they are they draw a cross through the clicked point.
        """
        import torch
        from torch.nn import functional as F

        _reading, features = self._read(index, window, detail, features=True)
        assert features is not None
        size = (features.shape[-2] * _PATCH, features.shape[-1] * _PATCH)
        blank = self._blank.get(size)
        if blank is None:
            blank, _embedding = self._load().encode(torch.zeros(1, 3, *size))
            self._blank[size] = blank
        return F.normalize(features - blank, dim=0)

    def similarity(
        self,
        index: int,
        points: Sequence[PromptPoint],
        window: Window,
        detail: int,
        *,
        whole_volume: bool = False,
        progress_callback: ProgressCallback | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> SimilarityMap:
        """How much every place looks, to the model, like the clicked points."""
        import torch
        from torch.nn import functional as F

        included = [(point.row, point.column) for point in points if point.include]
        if not included:
            raise ValueError("At least one point must be inside the structure.")
        others = [i for i in range(self.slice_count) if i != index] if whole_volume else []
        total = len(others) + 1
        if progress_callback is not None:
            progress_callback(0, total)
        content = self._content(index, window, detail)
        rows, columns = content.shape[-2:]
        cells = self._normalised(included)
        reference = F.normalize(
            torch.stack(
                [content[:, int(y * rows), int(x * columns)] for x, y in cells.tolist()]
            ).mean(0),
            dim=0,
        )
        grid = np.full((self.slice_count, rows, columns), np.nan, dtype=np.float32)
        for done, current in enumerate([index, *others]):
            _check(should_cancel)
            started = time.perf_counter()
            if done:
                content = self._content(current, window, detail)
                self._measured(KIND_SIMILARITY, detail, time.perf_counter() - started)
            grid[current] = torch.einsum("chw,c->hw", content, reference).clamp(0, 1).numpy()
            if progress_callback is not None:
                progress_callback(done + 1, total)
        return SimilarityMap(grid, tuple(self._image.shape))


__all__ = [
    "DETAIL_FAST",
    "DETAIL_FINE",
    "KIND_AUTOMATIC",
    "KIND_FOLLOW",
    "KIND_SIMILARITY",
    "Candidate",
    "Candidates",
    "PromptPoint",
    "SegmentationEngine",
    "SimilarityMap",
    "model_size",
]
