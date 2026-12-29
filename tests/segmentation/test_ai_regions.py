"""Tests for joining the regions of single slices into one set for a volume."""

from __future__ import annotations

import numpy as np
import pytest

from qicom.segmentation.ai.regions import (
    Region,
    RegionLinker,
    flatten_masks,
    overlap,
    region_map,
)


def _box(top: int, left: int, size: int, shape: tuple[int, int] = (20, 20)) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[top : top + size, left : left + size] = True
    return mask


def _plane(*boxes: tuple[int, int, int, int]) -> np.ndarray:
    plane = np.zeros((20, 20), dtype=np.uint16)
    for value, top, left, size in boxes:
        plane[_box(top, left, size)] = value
    return plane


class TestOverlap:
    def test_it_is_intersection_over_union(self) -> None:
        assert overlap(_box(0, 0, 4), _box(0, 2, 4)) == pytest.approx(8 / 24)

    def test_two_empty_masks_do_not_overlap(self) -> None:
        empty = np.zeros((3, 3), dtype=bool)
        assert overlap(empty, empty) == 0.0


class TestFlattenMasks:
    def test_a_structure_inside_another_stays_visible(self) -> None:
        inner, outer = _box(5, 5, 4), _box(0, 0, 18)
        plane = flatten_masks([inner, outer], (20, 20), minimum_pixels=1)

        assert plane[6, 6] == 2 and plane[1, 1] == 1
        assert np.count_nonzero(plane == 2) == 16

    def test_what_is_nearly_covered_is_dropped(self) -> None:
        """Three pixels showing round the edge of another mask are no region."""
        covered = _box(0, 0, 5)
        cover = _box(0, 0, 5)
        cover[0, :3] = False
        plane = flatten_masks([covered, cover], (20, 20), minimum_pixels=4)

        assert sorted(np.unique(plane)) == [0, 1]
        assert np.count_nonzero(plane) == 22

    def test_no_masks_give_an_empty_plane(self) -> None:
        assert not flatten_masks([], (4, 5), minimum_pixels=1).any()


class TestRegionLinker:
    def test_a_structure_keeps_its_number_whatever_each_slice_called_it(self) -> None:
        linker = RegionLinker((3, 20, 20))
        linker.add(0, _plane((1, 0, 0, 8), (2, 12, 12, 5)))
        linker.add(1, _plane((2, 0, 1, 8), (1, 12, 12, 5)))
        linker.add(2, _plane((1, 1, 1, 8), (2, 12, 12, 5)))
        result = linker.result()

        assert result.regions == (Region(1, 192, 0, 2), Region(2, 75, 0, 2))
        assert (result.data[:, 5, 5] == 1).all()
        assert (result.data[:, 14, 14] == 2).all()

    def test_one_skipped_slice_does_not_split_a_region(self) -> None:
        linker = RegionLinker((3, 20, 20))
        for index, plane in enumerate((_plane((1, 2, 2, 6)), _plane(), _plane((1, 2, 2, 6)))):
            linker.add(index, plane)

        assert linker.result().regions == (Region(1, 72, 0, 2),)

    def test_two_skipped_slices_do(self) -> None:
        linker = RegionLinker((4, 20, 20))
        for index in range(4):
            linker.add(index, _plane((1, 2, 2, 6)) if index in (0, 3) else _plane())

        assert len(linker.result().regions) == 2

    def test_little_overlap_is_another_region(self) -> None:
        linker = RegionLinker((2, 20, 20))
        linker.add(0, _plane((1, 0, 0, 6)))
        linker.add(1, _plane((1, 4, 4, 6)))

        assert len(linker.result().regions) == 2

    def test_a_region_is_continued_by_its_best_match_only(self) -> None:
        linker = RegionLinker((2, 20, 20))
        linker.add(0, _plane((1, 0, 0, 10)))
        second = np.zeros((20, 20), dtype=np.uint16)
        second[0:10, 0:6] = 1
        second[0:10, 6:10] = 2
        linker.add(1, second)
        result = linker.result()

        assert result.data[1, 0, 0] == result.data[0, 0, 0]
        assert result.data[1, 0, 8] != result.data[0, 0, 0]


class TestRegionMap:
    def test_regions_are_numbered_from_the_largest(self) -> None:
        result = region_map(_plane((9, 0, 0, 3), (4, 10, 10, 6)))

        assert [region.voxels for region in result.regions] == [36, 9]
        assert result.data.dtype == np.uint8 and result.data.shape == (20, 20)
        assert result.data[12, 12] == 1 and result.data[1, 1] == 2

    def test_only_as_many_as_a_label_map_holds(self) -> None:
        data = np.arange(400, dtype=np.uint16).reshape(20, 20)
        assert len(region_map(data).regions) == 255
        assert len(region_map(data, limit=3).regions) == 3
        assert np.count_nonzero(region_map(data, limit=3).data) == 3

    def test_an_empty_map_has_no_regions(self) -> None:
        assert region_map(np.zeros((2, 3, 3), dtype=np.uint16)).regions == ()
