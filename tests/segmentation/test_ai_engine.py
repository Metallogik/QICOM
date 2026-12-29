"""Tests for what the engine does around the AI model, with a fake in its place."""

from __future__ import annotations

import numpy as np
import pytest
from ai_fakes import BRIGHT, DETAIL, MEDIUM, WINDOW, FakeNetwork, phantom

from qicom.cancellation import ComputationCancelled
from qicom.segmentation.ai import engine as engine_module
from qicom.segmentation.ai.engine import (
    KIND_AUTOMATIC,
    KIND_FOLLOW,
    KIND_SIMILARITY,
    PromptPoint,
    SegmentationEngine,
    model_size,
)

IN_MEDIUM, IN_BRIGHT = PromptPoint(20, 20), PromptPoint(48, 48)


def test_a_slice_keeps_its_proportions_in_whole_patches() -> None:
    assert model_size(512, 512, 1024) == (1024, 1024)
    assert model_size(300, 600, 512) == (256, 512)
    assert model_size(4, 4000, 512) == (16, 512)


def test_an_engine_without_an_image_says_so() -> None:
    engine = SegmentationEngine(FakeNetwork())
    with pytest.raises(RuntimeError, match="No image"):
        _ = engine.slice_count
    with pytest.raises(ValueError, match="2D image or a 3D volume"):
        engine.set_image(np.zeros((2, 2, 2, 2)))


def test_the_model_is_loaded_only_when_first_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> None:
        raise FileNotFoundError("not installed")

    monkeypatch.setattr(engine_module.weights, "verified_model_path", refuse)
    engine = SegmentationEngine()
    engine.set_image(phantom())

    assert not engine.loaded


@pytest.fixture
def network() -> FakeNetwork:
    return FakeNetwork()


@pytest.fixture
def engine(network: FakeNetwork) -> SegmentationEngine:
    result = SegmentationEngine(network)
    result.set_image(phantom())
    return result


@pytest.mark.requires_learned
class TestCandidates:
    def test_a_click_gives_alternatives_from_small_to_large(
        self, engine: SegmentationEngine
    ) -> None:
        found = engine.candidates(0, [IN_MEDIUM], WINDOW, DETAIL)

        assert len(found.items) == 2
        small, large = (item.mask for item in found.items)
        np.testing.assert_array_equal(small, phantom()[0] == MEDIUM)
        np.testing.assert_array_equal(large, phantom()[0] > 0)
        assert found.proposed == 0
        assert found.items[0].quality == pytest.approx(0.9)

    def test_points_can_add_and_exclude(self, engine: SegmentationEngine) -> None:
        both = engine.candidates(0, [IN_MEDIUM, IN_BRIGHT], WINDOW, DETAIL)
        np.testing.assert_array_equal(both.items[both.proposed].mask, phantom()[0] > 0)

        without = PromptPoint(48, 48, include=False)
        one = engine.candidates(0, [IN_MEDIUM, IN_BRIGHT, without], WINDOW, DETAIL)
        np.testing.assert_array_equal(one.items[one.proposed].mask, phantom()[0] == MEDIUM)

    def test_only_excluding_is_refused(self, engine: SegmentationEngine) -> None:
        with pytest.raises(ValueError, match="inside"):
            engine.candidates(0, [PromptPoint(1, 1, include=False)], WINDOW, DETAIL)

    def test_a_second_click_on_a_slice_does_not_read_it_again(
        self, engine: SegmentationEngine, network: FakeNetwork
    ) -> None:
        engine.candidates(0, [IN_MEDIUM], WINDOW, DETAIL)
        engine.candidates(0, [IN_BRIGHT], WINDOW, DETAIL)
        assert network.encoded == 1

        engine.candidates(0, [IN_BRIGHT], (0.0, 200.0), DETAIL)
        assert network.encoded == 2  # another window shows the model another picture

    def test_the_kept_readings_stay_within_their_budget(
        self,
        engine: SegmentationEngine,
        network: FakeNetwork,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(engine_module, "CACHE_BYTE_BUDGET", 2 * 2 * 16 * 16)
        for index in (0, 1, 2, 2, 1, 0):
            engine.candidates(index, [IN_MEDIUM], WINDOW, DETAIL)
        assert network.encoded == 4

    def test_a_new_image_forgets_the_old_one(
        self, engine: SegmentationEngine, network: FakeNetwork
    ) -> None:
        engine.candidates(0, [IN_MEDIUM], WINDOW, DETAIL)
        engine.set_image(phantom()[0])
        found = engine.candidates(0, [IN_MEDIUM], WINDOW, DETAIL)

        assert network.encoded == 2
        assert found.items[0].mask.shape == (64, 64)

    def test_values_that_are_not_numbers_read_as_black(self, network: FakeNetwork) -> None:
        plane = phantom()[0]
        plane[:4] = np.nan
        plane[4:8] = -np.inf
        engine = SegmentationEngine(network)
        engine.set_image(plane)
        found = engine.candidates(0, [IN_MEDIUM], WINDOW, DETAIL)

        np.testing.assert_array_equal(found.items[0].mask, plane == MEDIUM)


@pytest.mark.requires_learned
class TestAutomatic:
    def test_a_volume_becomes_regions_that_run_through_it(self, engine: SegmentationEngine) -> None:
        reports: list[tuple[int, int]] = []
        found = engine.automatic(
            WINDOW, DETAIL, progress_callback=lambda done, total: reports.append((done, total))
        )

        assert found.data.shape == (5, 64, 64)
        assert [(r.first_slice, r.last_slice) for r in found.regions] == [(0, 4), (0, 2)]
        np.testing.assert_array_equal(found.data == 1, phantom() == MEDIUM)
        np.testing.assert_array_equal(found.data == 2, phantom() == BRIGHT)
        assert reports[0] == (0, 500) and reports[-1] == (500, 500)
        assert [done for done, _total in reports] == sorted(done for done, _total in reports)

    def test_one_slice_leaves_the_others_empty(self, engine: SegmentationEngine) -> None:
        found = engine.automatic(WINDOW, DETAIL, slice_index=1)

        assert found.data.shape == (5, 64, 64)
        assert found.data[1].any() and not np.delete(found.data, 1, axis=0).any()
        assert {(r.first_slice, r.last_slice) for r in found.regions} == {(1, 1)}

    def test_a_2d_image(self, network: FakeNetwork) -> None:
        engine = SegmentationEngine(network)
        engine.set_image(phantom()[0])
        found = engine.automatic(WINDOW, DETAIL)

        assert found.data.shape == (64, 64)
        assert len(found.regions) == 2

    def test_a_black_image_has_no_regions(self, engine: SegmentationEngine) -> None:
        engine.set_image(np.zeros((2, 64, 64), dtype=np.float32))
        assert engine.automatic(WINDOW, DETAIL).regions == ()

    def test_it_stops_when_asked_and_reuses_what_was_read(
        self, engine: SegmentationEngine, network: FakeNetwork
    ) -> None:
        reached: list[int] = []

        with pytest.raises(ComputationCancelled):
            engine.automatic(
                WINDOW,
                DETAIL,
                progress_callback=lambda done, _total: reached.append(done),
                should_cancel=lambda: bool(reached) and reached[-1] >= 200,
            )
        assert network.encoded == 2

        engine.automatic(WINDOW, DETAIL)
        assert network.encoded == 5


@pytest.mark.requires_learned
class TestFollow:
    def test_a_structure_is_followed_until_it_ends(self, engine: SegmentationEngine) -> None:
        reports: list[int] = []
        start = phantom()[1] == BRIGHT
        found = engine.follow(
            1,
            start,
            WINDOW,
            DETAIL,
            progress_callback=lambda done, total: reports.append(round(100 * done / total)),
        )

        np.testing.assert_array_equal(found, phantom() == BRIGHT)
        assert reports == sorted(reports) and reports[-1] == 100

    def test_an_empty_mask_goes_nowhere(self, engine: SegmentationEngine) -> None:
        assert not engine.follow(1, np.zeros((64, 64), dtype=bool), WINDOW, DETAIL).any()

    def test_it_stops_when_asked(self, engine: SegmentationEngine) -> None:
        with pytest.raises(ComputationCancelled):
            engine.follow(1, phantom()[1] == BRIGHT, WINDOW, DETAIL, should_cancel=lambda: True)


@pytest.mark.requires_learned
class TestSimilarity:
    def test_the_clicked_slice_alone_by_default(self, engine: SegmentationEngine) -> None:
        similar = engine.similarity(1, [IN_BRIGHT], WINDOW, DETAIL)

        assert [similar.computed(index) for index in range(5)] == [False, True, False, False, False]
        assert similar.plane(1).shape == (64, 64)
        assert similar.plane(1)[48, 48] == pytest.approx(1.0, abs=1e-3)
        assert similar.plane(1)[2, 2] < 0.5
        assert not similar.mask(0.99)[0].any()
        assert similar.mask(0.99)[1, 48, 48]

    def test_the_volume_is_compared_with_the_same_point(self, engine: SegmentationEngine) -> None:
        reports: list[tuple[int, int]] = []
        similar = engine.similarity(
            1,
            [IN_BRIGHT],
            WINDOW,
            DETAIL,
            whole_volume=True,
            progress_callback=lambda done, total: reports.append((done, total)),
        )
        mask = similar.mask(0.999)

        assert mask[:3, 48, 48].all() and not mask[3:, 48, 48].any()
        assert reports == [(done, 5) for done in range(6)]

    def test_a_2d_image_gives_a_2d_mask(self, engine: SegmentationEngine) -> None:
        engine.set_image(phantom()[0])
        assert engine.similarity(0, [IN_BRIGHT], WINDOW, DETAIL).mask(0.9).shape == (64, 64)

    def test_it_needs_a_point_and_stops_when_asked(self, engine: SegmentationEngine) -> None:
        with pytest.raises(ValueError, match="inside"):
            engine.similarity(1, [], WINDOW, DETAIL)
        with pytest.raises(ComputationCancelled):
            engine.similarity(
                1, [IN_BRIGHT], WINDOW, DETAIL, whole_volume=True, should_cancel=lambda: True
            )


@pytest.mark.requires_learned
class TestEstimates:
    def test_nothing_is_promised_before_the_first_slice(self, engine: SegmentationEngine) -> None:
        assert engine.estimate_seconds(KIND_AUTOMATIC, DETAIL, 100) is None

    def test_one_click_is_enough_to_estimate_a_volume(self, engine: SegmentationEngine) -> None:
        engine.candidates(0, [IN_MEDIUM], WINDOW, DETAIL)

        follow = engine.estimate_seconds(KIND_FOLLOW, DETAIL, 100)
        automatic = engine.estimate_seconds(KIND_AUTOMATIC, DETAIL, 100)
        assert follow is not None and automatic is not None
        assert 0 < follow < automatic

    def test_slices_already_read_do_not_make_the_next_volume_look_quick(
        self, engine: SegmentationEngine
    ) -> None:
        engine.similarity(1, [IN_BRIGHT], WINDOW, DETAIL, whole_volume=True)
        engine.automatic(WINDOW, DETAIL)
        before = engine.estimate_seconds(KIND_AUTOMATIC, DETAIL, 10)
        engine.automatic(WINDOW, DETAIL)

        assert engine.estimate_seconds(KIND_AUTOMATIC, DETAIL, 10) == before
        assert engine.estimate_seconds(KIND_SIMILARITY, DETAIL, 10) is not None
