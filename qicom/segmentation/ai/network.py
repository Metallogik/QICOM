"""The C-RADIOv5-B encoder and SAM's mask decoder in plain PyTorch.

Only what segmentation needs: the backbone, its `sam` feature head and the
decoder. Written here rather than loaded with `trust_remote_code`, which
would execute Python fetched from the network, and which would also bring in
transformers, timm and einops. Module names follow the checkpoint's, so its
tensors load by name and a missing or misshapen one is an error.

The mask decoder, its transformer, the neck and the point encoding are
adapted from Segment Anything, Copyright (c) Meta Platforms, Inc. and
affiliates, Apache License 2.0 (packaging/notices/SEGMENT-ANYTHING.txt).
Changes: rewritten for inference only, mask prompts removed, and
positions normalised by the image's own size rather than a 1024 x 1024 canvas.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

PATCH = 16
WIDTH = 768
_HEADS = 12
_DEPTH = 12
_PREFIX_TOKENS = 9
_ROPE_BASE = 1000.0
_ROPE_FRACTION = 0.75
_HEAD_WIDTH = 1520
_SAM_FEATURES = 1280
_SAM_WIDTH = 256
_MAX_HEADER_BYTES = 16 * 1024 * 1024
# What a prompt position means to the decoder. SAM expects one padding entry
# after points given without a box, and none after a box.
PROMPT_PADDING, PROMPT_EXCLUDE, PROMPT_INCLUDE, PROMPT_BOX_START, PROMPT_BOX_END = range(-1, 4)
_DTYPES = {"F16": torch.float16, "F32": torch.float32}

_PREFIXES = {
    "base_model.": "backbone.",
    "input_conditioner.": "input_conditioner.",
    "_feature_projections.sam.": "sam_features.",
    "sam_decoder.neck.": "decoder.neck.",
    "sam_decoder.mask_decoder.": "decoder.mask_decoder.",
    "sam_decoder.prompt_encoder.pe_layer.": "decoder.prompt_encoder.pe_layer.",
    "sam_decoder.prompt_encoder.point_embeddings.": "decoder.prompt_encoder.point_embeddings.",
    "sam_decoder.prompt_encoder.no_mask_embed.": "decoder.prompt_encoder.no_mask_embed.",
    "sam_decoder.prompt_encoder.not_a_point_embed.": "decoder.prompt_encoder.not_a_point_embed.",
}


def _renamed(name: str) -> str | None:
    for source, target in _PREFIXES.items():
        if name.startswith(source):
            return target + name[len(source) :]
    return None


def read_tensors(path: Path) -> dict[str, Tensor]:
    """The tensors this network uses, as float32, from a safetensors file.

    The format is a length, a JSON table and raw little-endian data: nothing
    in it can execute, and only the needed ranges are read.
    """
    tensors: dict[str, Tensor] = {}
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        length = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        if not 0 < length <= min(_MAX_HEADER_BYTES, file_size - 8):
            raise ValueError("Not a valid safetensors file.")
        table = json.loads(handle.read(length))
        start = 8 + length
        for name, entry in table.items():
            target = _renamed(name)
            if target is None:
                continue
            dtype = _DTYPES[entry["dtype"]]
            begin, end = entry["data_offsets"]
            shape = tuple(entry["shape"])
            if (
                not 0 <= begin <= end <= file_size - start
                or end - begin != math.prod(shape) * dtype.itemsize
            ):
                raise ValueError(f"Tensor {name!r} does not match its declared size.")
            handle.seek(start + begin)
            buffer = bytearray(handle.read(end - begin))
            tensors[target] = torch.frombuffer(buffer, dtype=dtype).reshape(shape).float()
    return tensors


# -- the encoder -------------------------------------------------------------------


def rotary_table(rows: int, columns: int) -> tuple[Tensor, Tensor]:
    """cos and sin of every token's rotary angles, prefix tokens at (-1, -1).

    A quarter of each head's channels carries no position at all: the lowest
    frequencies are zero.
    """
    quarter = WIDTH // _HEADS // 4
    used = int(_ROPE_FRACTION * quarter)
    frequencies = torch.zeros(quarter)
    frequencies[:used] = 1.0 / _ROPE_BASE ** (torch.arange(used, dtype=torch.float32) / quarter)
    row, column = torch.meshgrid(
        torch.arange(rows, dtype=torch.float32),
        torch.arange(columns, dtype=torch.float32),
        indexing="ij",
    )
    positions = torch.cat(
        [
            torch.full((_PREFIX_TOKENS, 2), -1.0),
            torch.stack([row.flatten(), column.flatten()], dim=-1),
        ]
    )
    angles = (positions[:, :, None] * frequencies).flatten(1).repeat(1, 2)
    return angles.cos(), angles.sin()


def _rotate(x: Tensor, table: tuple[Tensor, Tensor]) -> Tensor:
    first, second = x.chunk(2, dim=-1)
    return x * table[0] + torch.cat((-second, first), dim=-1) * table[1]


class _SelfAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x: Tensor, table: tuple[Tensor, Tensor]) -> Tensor:
        batch, tokens, _ = x.shape
        q, k, v = self.qkv(x).view(batch, tokens, 3, _HEADS, -1).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(_rotate(q, table), _rotate(k, table), v)
        projected: Tensor = self.proj(out.transpose(1, 2).reshape(batch, tokens, WIDTH))
        return projected


class _Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(WIDTH, 4 * WIDTH)
        self.fc2 = nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.fc2(F.gelu(self.fc1(x)))
        return out


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm_attn_pre = nn.LayerNorm(WIDTH, eps=1e-6)
        self.attn = _SelfAttention()
        self.norm_mlp_pre = nn.LayerNorm(WIDTH, eps=1e-6)
        self.mlp = _Mlp()

    def forward(self, x: Tensor, table: tuple[Tensor, Tensor]) -> Tensor:
        x = x + self.attn(self.norm_attn_pre(x), table)
        out: Tensor = x + self.mlp(self.norm_mlp_pre(x))
        return out


class _PatchEmbed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(3 * PATCH * PATCH, WIDTH)

    def forward(self, x: Tensor) -> Tensor:
        # unfold lays each patch out as channel, row, column - the order trained on.
        out: Tensor = self.proj(F.unfold(x, PATCH, stride=PATCH).transpose(1, 2))
        return out


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, _PREFIX_TOKENS, WIDTH))
        self.patch_embed = _PatchEmbed()
        self.blocks = nn.ModuleList(_Block() for _ in range(_DEPTH))

    def forward(self, x: Tensor) -> Tensor:
        table = rotary_table(x.shape[-2] // PATCH, x.shape[-1] // PATCH)
        tokens = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), self.patch_embed(x)], dim=1)
        for block in self.blocks:
            tokens = block(tokens, table)
        return F.layer_norm(tokens, (WIDTH,), eps=1e-6)[:, _PREFIX_TOKENS:]


class _InputConditioner(nn.Module):
    norm_mean: Tensor
    norm_std: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("norm_mean", torch.zeros(3, 1, 1))
        self.register_buffer("norm_std", torch.ones(3, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        return (x - self.norm_mean) / self.norm_std


class _SamFeatureHead(nn.Module):
    """Turns backbone features into the ones SAM ViT-H's encoder would give."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(WIDTH, _HEAD_WIDTH)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(_HEAD_WIDTH), nn.GELU(), nn.Linear(_HEAD_WIDTH, _HEAD_WIDTH))
            for _ in range(2)
        )
        self.final = nn.Sequential(
            nn.LayerNorm(_HEAD_WIDTH), nn.GELU(), nn.Linear(_HEAD_WIDTH, _SAM_FEATURES)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        for block in self.blocks:
            x = x + block(x)
        out: Tensor = self.final(x)
        return out


# -- SAM's decoder (adapted from Segment Anything, Apache License 2.0) ----------------


class _LayerNorm2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(1, keepdim=True)
        variance = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(variance + 1e-6)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class _Attention(nn.Module):
    def __init__(self, inner: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(_SAM_WIDTH, inner)
        self.k_proj = nn.Linear(_SAM_WIDTH, inner)
        self.v_proj = nn.Linear(_SAM_WIDTH, inner)
        self.out_proj = nn.Linear(inner, _SAM_WIDTH)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        def split(x: Tensor) -> Tensor:
            return x.view(x.shape[0], x.shape[1], 8, -1).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            split(self.q_proj(q)), split(self.k_proj(k)), split(self.v_proj(v))
        )
        merged: Tensor = self.out_proj(out.transpose(1, 2).flatten(2))
        return merged


class _TwoWayMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin1 = nn.Linear(_SAM_WIDTH, 2048)
        self.lin2 = nn.Linear(2048, _SAM_WIDTH)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.lin2(F.relu(self.lin1(x)))
        return out


class _TwoWayBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention(_SAM_WIDTH)
        self.norm1 = nn.LayerNorm(_SAM_WIDTH)
        self.cross_attn_token_to_image = _Attention(_SAM_WIDTH // 2)
        self.norm2 = nn.LayerNorm(_SAM_WIDTH)
        self.mlp = _TwoWayMlp()
        self.norm3 = nn.LayerNorm(_SAM_WIDTH)
        self.norm4 = nn.LayerNorm(_SAM_WIDTH)
        self.cross_attn_image_to_token = _Attention(_SAM_WIDTH // 2)

    def forward(
        self, tokens: Tensor, image: Tensor, token_pe: Tensor, image_pe: Tensor, first: bool
    ) -> tuple[Tensor, Tensor]:
        if first:
            # As in Segment Anything: the first block replaces, it does not add.
            tokens = self.self_attn(tokens, tokens, tokens)
        else:
            query = tokens + token_pe
            tokens = tokens + self.self_attn(query, query, tokens)
        tokens = self.norm1(tokens)
        tokens = self.norm2(
            tokens + self.cross_attn_token_to_image(tokens + token_pe, image + image_pe, image)
        )
        tokens = self.norm3(tokens + self.mlp(tokens))
        image = self.norm4(
            image + self.cross_attn_image_to_token(image + image_pe, tokens + token_pe, tokens)
        )
        return tokens, image


class _TwoWayTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_TwoWayBlock() for _ in range(2))
        self.final_attn_token_to_image = _Attention(_SAM_WIDTH // 2)
        self.norm_final_attn = nn.LayerNorm(_SAM_WIDTH)

    def forward(self, image: Tensor, image_pe: Tensor, prompt: Tensor) -> tuple[Tensor, Tensor]:
        tokens = prompt
        for index, layer in enumerate(self.layers):
            tokens, image = layer(tokens, image, prompt, image_pe, index == 0)
        attended = self.final_attn_token_to_image(tokens + prompt, image + image_pe, image)
        return self.norm_final_attn(tokens + attended), image


class _PerceptronStack(nn.Module):
    def __init__(self, output: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Linear(_SAM_WIDTH, _SAM_WIDTH),
                nn.Linear(_SAM_WIDTH, _SAM_WIDTH),
                nn.Linear(_SAM_WIDTH, output),
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.layers[1](F.relu(self.layers[0](x))))
        out: Tensor = self.layers[2](x)
        return out


class _MaskDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformer = _TwoWayTransformer()
        self.iou_token = nn.Embedding(1, _SAM_WIDTH)
        self.mask_tokens = nn.Embedding(4, _SAM_WIDTH)
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(_SAM_WIDTH, _SAM_WIDTH // 4, 2, stride=2),
            _LayerNorm2d(_SAM_WIDTH // 4),
            nn.GELU(),
            nn.ConvTranspose2d(_SAM_WIDTH // 4, _SAM_WIDTH // 8, 2, stride=2),
            nn.GELU(),
        )
        self.output_hypernetworks_mlps = nn.ModuleList(
            _PerceptronStack(_SAM_WIDTH // 8) for _ in range(4)
        )
        self.iou_prediction_head = _PerceptronStack(4)

    def forward(self, image: Tensor, image_pe: Tensor, prompts: Tensor) -> tuple[Tensor, Tensor]:
        count, (rows, columns) = prompts.shape[0], image.shape[-2:]
        output = torch.cat([self.iou_token.weight, self.mask_tokens.weight])
        tokens = torch.cat([output.expand(count, -1, -1), prompts], dim=1)
        flat = image.flatten(2).transpose(1, 2).expand(count, -1, -1)
        flat_pe = image_pe.flatten(2).transpose(1, 2)
        tokens, flat = self.transformer(flat, flat_pe, tokens)
        upscaled = self.output_upscaling(flat.transpose(1, 2).reshape(count, -1, rows, columns))
        weights = torch.stack(
            [mlp(tokens[:, 1 + i]) for i, mlp in enumerate(self.output_hypernetworks_mlps)], dim=1
        )
        masks = (weights @ upscaled.flatten(2)).view(count, 4, *upscaled.shape[-2:])
        return masks, self.iou_prediction_head(tokens[:, 0])


class _PositionEncoding(nn.Module):
    positional_encoding_gaussian_matrix: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("positional_encoding_gaussian_matrix", torch.zeros(2, _SAM_WIDTH // 2))

    def forward(self, normalised_xy: Tensor) -> Tensor:
        angles = 2 * math.pi * ((2 * normalised_xy - 1) @ self.positional_encoding_gaussian_matrix)
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class _PromptEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pe_layer = _PositionEncoding()
        # Excluded point, included point, first and second box corner.
        self.point_embeddings = nn.ModuleList(nn.Embedding(1, _SAM_WIDTH) for _ in range(4))
        self.not_a_point_embed = nn.Embedding(1, _SAM_WIDTH)
        self.no_mask_embed = nn.Embedding(1, _SAM_WIDTH)

    def prompts(self, normalised_xy: Tensor, kinds: Tensor) -> Tensor:
        """(prompts, points, 2) positions in [0, 1] and what each one is (PROMPT_*)."""
        meanings = [self.not_a_point_embed, *(cast(nn.Embedding, e) for e in self.point_embeddings)]
        table = torch.cat([meaning.weight for meaning in meanings])
        position = self.pe_layer(normalised_xy) * (kinds != PROMPT_PADDING)[..., None]
        return position + table[kinds + 1]

    def grid(self, rows: int, columns: int) -> Tensor:
        y, x = torch.meshgrid(
            (torch.arange(rows) + 0.5) / rows,
            (torch.arange(columns) + 0.5) / columns,
            indexing="ij",
        )
        encoded: Tensor = self.pe_layer(torch.stack([x, y], dim=-1))
        return encoded.permute(2, 0, 1)[None]


class _Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.neck = nn.Sequential(
            nn.Conv2d(_SAM_FEATURES, _SAM_WIDTH, 1, bias=False),
            _LayerNorm2d(_SAM_WIDTH),
            nn.Conv2d(_SAM_WIDTH, _SAM_WIDTH, 3, padding=1, bias=False),
            _LayerNorm2d(_SAM_WIDTH),
        )
        self.prompt_encoder = _PromptEncoder()
        self.mask_decoder = _MaskDecoder()


class SegmentationNetwork(nn.Module):
    """Encoder and decoder together, on the CPU in float32."""

    def __init__(self) -> None:
        super().__init__()
        self.input_conditioner = _InputConditioner()
        self.backbone = _Backbone()
        self.sam_features = _SamFeatureHead()
        self.decoder = _Decoder()

    @torch.no_grad()
    def encode(self, image: Tensor) -> tuple[Tensor, Tensor]:
        """An RGB image in [0, 1], sides multiples of 16, as (features, embedding).

        Features are the backbone's, (WIDTH, rows, columns); the embedding is
        what `decode` takes. Both have one cell per 16 x 16 patch.
        """
        rows, columns = image.shape[-2] // PATCH, image.shape[-1] // PATCH
        tokens = self.backbone(self.input_conditioner(image))
        sam = self.sam_features(tokens).transpose(1, 2).reshape(1, _SAM_FEATURES, rows, columns)
        features = tokens[0].transpose(0, 1).reshape(WIDTH, rows, columns)
        return features, self.decoder.neck(sam)

    @torch.no_grad()
    def decode(
        self, embedding: Tensor, normalised_xy: Tensor, kinds: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Mask logits (prompts, 4, 4*rows, 4*columns) and their predicted quality.

        Mask 0 is SAM's answer for an unambiguous prompt; 1 to 3 are its
        alternatives for a single, ambiguous point.
        """
        prompt = self.decoder.prompt_encoder
        dense = embedding + prompt.no_mask_embed.weight[:, :, None, None]
        masks, quality = self.decoder.mask_decoder(
            dense, prompt.grid(*embedding.shape[-2:]), prompt.prompts(normalised_xy, kinds)
        )
        return masks, quality


def load_network(path: Path) -> SegmentationNetwork:
    # Built on the meta device: initialising 110 million weights only to
    # overwrite them would take longer than reading the file.
    with torch.device("meta"):
        network = SegmentationNetwork()
    network.load_state_dict(read_tensors(path), strict=True, assign=True)
    return network.eval().requires_grad_(False)
