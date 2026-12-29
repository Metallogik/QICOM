"""A stand-in for the AI network: 110 million weights fewer, and predictable.

It "sees" brightness. A point selects every patch about as bright as the one
under it, which is enough to test all the engine does around the model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

DARK, MEDIUM, BRIGHT = 0.0, 40.0, 80.0
WINDOW = (0.0, 100.0)
#: 16 x 16 patches: one per 4 x 4 pixels of `phantom`.
DETAIL = 256


def phantom(slices: int = 5) -> np.ndarray:
    """A medium square on every slice; a bright one on all but the last two."""
    volume = np.full((slices, 64, 64), DARK, dtype=np.float32)
    volume[:, 8:32, 8:32] = MEDIUM
    volume[: max(1, slices - 2), 40:56, 40:56] = BRIGHT
    return volume


class FakeNetwork:
    def __init__(self) -> None:
        self.encoded = 0

    def encode(self, image: Any) -> tuple[Any, Any]:
        import torch
        from torch.nn import functional as F

        self.encoded += 1
        level = F.avg_pool2d(image[:, :1], 16)
        # Two channels whose direction, not length, follows the brightness;
        # nothing of a blank image is left once it is subtracted.
        angle = level[0, 0] * 1.5
        features = torch.stack([angle.sin(), 1 - angle.cos()]) + (level[0] > 0) * 0.01
        return features, level

    def decode(self, embedding: Any, positions: Any, kinds: Any) -> tuple[Any, Any]:
        import torch
        from torch.nn import functional as F

        level = embedding[0, 0]
        rows, columns = level.shape
        masks = []
        for prompt, kind in zip(positions, kinds, strict=True):
            chosen = torch.zeros_like(level, dtype=torch.bool)
            for (x, y), meaning in zip(prompt.tolist(), kind.tolist(), strict=True):
                if meaning in (0, 1):
                    under = level[min(int(y * rows), rows - 1), min(int(x * columns), columns - 1)]
                    alike = (level - under).abs() < 0.1
                    chosen = chosen | alike if meaning == 1 else chosen & ~alike
            # Above the faint ring that resampling leaves round an edge.
            everything = level > 0.1
            masks.append(torch.stack([chosen, chosen, everything, torch.zeros_like(chosen)]))
        logits = torch.stack(masks).float() * 20 - 10
        quality = torch.tensor([[0.95, 0.9, 0.85, 0.1]]).expand(len(masks), -1)
        return F.interpolate(logits, scale_factor=4, mode="nearest"), quality
