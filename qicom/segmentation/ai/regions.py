"""Regions proposed slice by slice, joined into one set for the whole volume.

The model sees one slice at a time and names nothing, so region 3 of one
slice and region 7 of the next may be the same organ. Neighbouring slices are
matched by overlap (intersection over union), one to one, best match first; a
region that skips a single slice keeps its number. NumPy only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# As many as a label map can hold beside "unassigned" (label_map.MAX_LABELS).
MAX_REGIONS = 255
MINIMUM_OVERLAP = 0.4
_MAX_IDENTIFIER = int(np.iinfo(np.uint16).max)


@dataclass(frozen=True)
class Region:
    """One proposed region: its value in the map, its size and where it runs."""

    value: int
    voxels: int
    first_slice: int
    last_slice: int


@dataclass(frozen=True)
class RegionMap:
    """Proposed regions, largest first; 0 is what no region covers."""

    data: np.ndarray  # uint8, the image's shape
    regions: tuple[Region, ...]


def overlap(first: np.ndarray, second: np.ndarray) -> float:
    """Intersection over union of two masks; 0 when both are empty."""
    union = int(np.count_nonzero(first | second))
    return int(np.count_nonzero(first & second)) / union if union else 0.0


def flatten_masks(
    masks: Sequence[np.ndarray], shape: tuple[int, int], *, minimum_pixels: int
) -> np.ndarray:
    """Overlapping masks as one plane of numbers, the smaller ones on top.

    A structure inside another stays visible that way: the kidney is not
    swallowed by the body outline. What is left of a covered region counts
    only from `minimum_pixels` up.
    """
    plane = np.zeros(shape, dtype=np.uint16)
    ordered = sorted(masks, key=lambda mask: -int(np.count_nonzero(mask)))
    for value, mask in enumerate(ordered, start=1):
        plane[mask] = value
    counts = np.bincount(plane.ravel(), minlength=len(ordered) + 1)
    lookup = np.zeros(counts.size, dtype=np.uint16)
    kept = [value for value in range(1, counts.size) if counts[value] >= max(1, minimum_pixels)]
    lookup[kept] = np.arange(1, len(kept) + 1)
    return lookup[plane]


class RegionLinker:
    """Receives one plane per slice, in order, and numbers regions across them."""

    def __init__(self, shape: tuple[int, int, int]) -> None:
        self._data = np.zeros(shape, dtype=np.uint16)
        self._next = 1

    def add(self, index: int, plane: np.ndarray) -> None:
        local = np.asarray(plane)
        lookup = np.zeros(int(local.max(initial=0)) + 1, dtype=np.uint16)
        taken: set[int] = set()
        for distance in (1, 2):
            if index - distance >= 0:
                self._match(local, self._data[index - distance], lookup, taken)
        for value in np.unique(local):
            if value and not lookup[value] and self._next <= _MAX_IDENTIFIER:
                lookup[value] = self._next
                self._next += 1
        self._data[index] = lookup[local]

    @staticmethod
    def _match(
        local: np.ndarray, reference: np.ndarray, lookup: np.ndarray, taken: set[int]
    ) -> None:
        both = (local > 0) & (reference > 0)
        if not both.any():
            return
        pairs, shared = np.unique(
            np.stack([local[both], reference[both]]), axis=1, return_counts=True
        )
        local_sizes = np.bincount(local.ravel())
        reference_sizes = np.bincount(reference.ravel())
        scores = shared / (local_sizes[pairs[0]] + reference_sizes[pairs[1]] - shared)
        for position in np.argsort(-scores, kind="stable"):
            if scores[position] < MINIMUM_OVERLAP:
                return
            value, identifier = int(pairs[0, position]), int(pairs[1, position])
            if not lookup[value] and identifier not in taken:
                lookup[value] = identifier
                taken.add(identifier)

    def result(self) -> RegionMap:
        return region_map(self._data)


def region_map(data: np.ndarray, *, limit: int = MAX_REGIONS) -> RegionMap:
    """Renumber a map from the largest region down, keeping at most `limit`."""
    volume = data if data.ndim == 3 else data[None]
    per_slice = np.zeros((volume.shape[0], int(volume.max(initial=0)) + 1), dtype=np.int64)
    for index, plane in enumerate(volume):
        counts = np.bincount(plane.ravel())
        per_slice[index, : counts.size] = counts
    sizes = per_slice.sum(axis=0)
    sizes[0] = 0
    order = [int(value) for value in np.argsort(-sizes, kind="stable") if sizes[value]][:limit]
    lookup = np.zeros(sizes.size, dtype=np.uint8)
    regions = []
    for value, original in enumerate(order, start=1):
        lookup[original] = value
        present = np.flatnonzero(per_slice[:, original])
        regions.append(Region(value, int(sizes[original]), int(present[0]), int(present[-1])))
    return RegionMap(lookup[data], tuple(regions))


__all__ = [
    "MAX_REGIONS",
    "Region",
    "RegionLinker",
    "RegionMap",
    "flatten_masks",
    "overlap",
    "region_map",
]
