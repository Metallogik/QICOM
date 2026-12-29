"""Tests for the AI network's reader and structure, without the real weights.

That its outputs match the official implementation was checked by hand against
the real model (relative difference about 3e-6 in float32); 889 MB of weights
have no place in the suite.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

pytestmark = pytest.mark.requires_learned


def _write(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> Path:
    table, data = {}, b""
    for name, (dtype, shape, raw) in tensors.items():
        table[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data += raw
    header = json.dumps(table).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)
    return path


class TestReader:
    def test_needed_tensors_are_read_as_float32_under_their_new_names(self, tmp_path: Path) -> None:
        import torch

        from qicom.segmentation.ai.network import read_tensors

        path = _write(
            tmp_path / "m.safetensors",
            {
                "somewhere.else": ("I64", [1], bytes(8)),
                "base_model.a": ("F16", [1, 2], struct.pack("<2e", 0.5, -2.0)),
                "sam_decoder.neck.0.weight": ("F32", [1], struct.pack("<f", 3.0)),
            },
        )
        tensors = read_tensors(path)

        assert sorted(tensors) == ["backbone.a", "decoder.neck.0.weight"]
        assert tensors["backbone.a"].dtype == torch.float32
        assert tensors["backbone.a"].tolist() == [[0.5, -2.0]]

    @pytest.mark.parametrize(
        "content", [b"", b"short", struct.pack("<Q", 0), struct.pack("<Q", 1 << 40) + b"{}"]
    )
    def test_what_is_not_safetensors_is_refused(self, tmp_path: Path, content: bytes) -> None:
        from qicom.segmentation.ai.network import read_tensors

        path = tmp_path / "m.safetensors"
        path.write_bytes(content)
        with pytest.raises(ValueError, match="Not a valid"):
            read_tensors(path)

    def test_a_tensor_reaching_past_the_file_is_refused(self, tmp_path: Path) -> None:
        from qicom.segmentation.ai.network import read_tensors

        path = _write(tmp_path / "m.safetensors", {"base_model.a": ("F32", [2], bytes(8))})
        path.write_bytes(path.read_bytes()[:-4])
        with pytest.raises(ValueError, match="declared size"):
            read_tensors(path)

    def test_a_shape_that_disagrees_with_the_data_is_refused(self, tmp_path: Path) -> None:
        from qicom.segmentation.ai.network import read_tensors

        path = _write(tmp_path / "m.safetensors", {"base_model.a": ("F32", [3], bytes(8))})
        with pytest.raises(ValueError, match="declared size"):
            read_tensors(path)


def test_a_file_without_the_networks_tensors_is_refused(tmp_path: Path) -> None:
    from qicom.segmentation.ai.network import load_network

    path = _write(tmp_path / "m.safetensors", {"base_model.a": ("F32", [2], bytes(8))})
    with pytest.raises(RuntimeError, match="Missing key"):
        load_network(path)


def test_shapes_from_image_to_masks() -> None:
    import torch

    from qicom.segmentation.ai.network import PROMPT_INCLUDE, PROMPT_PADDING, SegmentationNetwork

    torch.manual_seed(0)
    network = SegmentationNetwork().eval()
    features, embedding = network.encode(torch.rand(1, 3, 32, 48))
    assert features.shape == (768, 2, 3)
    assert embedding.shape == (1, 256, 2, 3)

    masks, quality = network.decode(
        embedding,
        torch.rand(5, 2, 2),
        torch.tensor([[PROMPT_INCLUDE, PROMPT_PADDING]] * 5),
    )
    assert masks.shape == (5, 4, 8, 12)
    assert quality.shape == (5, 4)
    assert not masks.requires_grad


def test_prefix_tokens_and_the_lowest_frequencies_have_known_angles() -> None:
    import torch

    from qicom.segmentation.ai.network import rotary_table

    cos, sin = rotary_table(2, 3)
    assert cos.shape == (9 + 6, 64)
    # The first patch is at (0, 0): no rotation.
    assert torch.equal(cos[9], torch.ones(64)) and torch.equal(sin[9], torch.zeros(64))
    # The last quarter of every axis' frequencies is unused.
    assert torch.equal(cos[:, 12:16], torch.ones(15, 4))
    assert cos[0, 0] == pytest.approx(0.5403, abs=1e-4)  # cos(-1)
