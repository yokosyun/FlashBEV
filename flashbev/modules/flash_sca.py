"""FlashSpatialCrossAttention (alias FlashSCA) — BEVFormer-faithful nn.Module
that wraps the `flash_bevpool_sca` kernel.

Bit-exact equivalent to BEVFormer's
`SpatialCrossAttention + MSDeformableAttention3D + per-cam aggregation` under
shared weights:
- attention_weights Linear has the same total output size as BEVFormer's
  MSDeformableAttention3D (`H * L * num_points` where BEVFormer's
  `num_points = num_points_per_anchor * num_z_anchors`).
- sampling_offsets Linear similarly has Z folded into the points dim.
- softmax pool is over `L * num_points_per_anchor * num_z_anchors`.
- Per-query camera-count averaging (kernel does this internally).
- Half-pixel + zero-pad bilinear (kernel does this internally).
"""

from __future__ import annotations

import math
from typing import List, Sequence

import torch
import torch.nn as nn
from beartype import beartype
import jaxtyping as jt
from torch import Tensor

from ..ops.flash_bevpool_sca import flash_bevpool_sca


@jt.jaxtyped(typechecker=beartype)
def pack_value_pyramid(
    value_pyramid: Sequence[jt.Float[Tensor, "B N ... C"]],  # h,w vary per FPN level
) -> tuple[jt.Float[Tensor, "B N total_HW C"], jt.Int[Tensor, "L 2"], jt.Int[Tensor, "L"]]:
    """Pack per-FPN-level feature maps into the fused-kernel layout:
    (packed value, spatial_shapes, level_start_index).
    """
    assert len(value_pyramid) >= 1
    B, N = value_pyramid[0].shape[0], value_pyramid[0].shape[1]
    C = value_pyramid[0].shape[-1]
    flats: List[torch.Tensor] = []
    spatial_shapes: List[List[int]] = []
    level_start_index: List[int] = []
    cur = 0
    for v in value_pyramid:
        h, w = v.shape[2], v.shape[3]
        flats.append(v.reshape(B, N, h * w, C))
        spatial_shapes.append([h, w])
        level_start_index.append(cur)
        cur += h * w
    packed = torch.cat(flats, dim=2).contiguous()
    ss = torch.tensor(spatial_shapes, device=packed.device, dtype=torch.int32)
    lsi = torch.tensor(level_start_index, device=packed.device, dtype=torch.int32)
    return packed, ss, lsi


def _bevformer_offset_bias(num_heads: int, num_levels: int, num_points: int) -> torch.Tensor:
    """The BEVFormer `MSDeformableAttention3D` sampling-offset bias init:
    a per-head ring of points at radii 1, 2, ..., num_points (in feature
    pixels), evenly spaced around the unit circle."""
    thetas = torch.arange(num_heads, dtype=torch.float32) * (2.0 * math.pi / num_heads)
    grid = torch.stack([thetas.cos(), thetas.sin()], dim=-1)
    grid = (grid / grid.abs().max(dim=-1, keepdim=True)[0]).view(num_heads, 1, 1, 2)
    grid = grid.repeat(1, num_levels, num_points, 1)
    for i in range(num_points):
        grid[:, :, i, :] *= float(i + 1)
    return grid.view(-1)


class FlashSpatialCrossAttention(nn.Module):
    """BEVFormer-faithful FlashSCA. `num_points_per_anchor` is per-pillar; the
    BEVFormer-equivalent "total points" for the Linear is
    `num_points_per_anchor * num_z_anchors`."""

    def __init__(
        self,
        embed_dims: int = 256,
        num_heads: int = 8,
        num_levels: int = 4,
        num_points_per_anchor: int = 2,
        num_z_anchors: int = 4,
        num_cams: int = 6,
        dropout: float = 0.1,
        epsilon: float = 1e-6,
    ):
        super().__init__()
        if embed_dims % num_heads != 0:
            raise ValueError("embed_dims must be divisible by num_heads")
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points_per_anchor = num_points_per_anchor
        self.num_z_anchors = num_z_anchors
        self.num_cams = num_cams
        self.epsilon = epsilon

        # BEVFormer's MSDA: num_points (linear) = num_points_per_anchor * num_z_anchors
        bev_num_points = num_points_per_anchor * num_z_anchors
        self.bev_num_points = bev_num_points
        self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_levels * bev_num_points * 2)
        self.attention_weights = nn.Linear(embed_dims, num_heads * num_levels * bev_num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.dropout = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        nn.init.constant_(self.sampling_offsets.weight, 0.0)
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(
                _bevformer_offset_bias(self.num_heads, self.num_levels, self.bev_num_points)
            )
        nn.init.constant_(self.attention_weights.weight, 0.0)
        nn.init.constant_(self.attention_weights.bias, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

    @jt.jaxtyped(typechecker=beartype)
    def forward(
        self,
        query: jt.Float[Tensor, "B Y X C"],
        value_pyramid: Sequence[jt.Float[Tensor, "B N ... C"]],  # h,w vary per FPN level
        projection_matrices: jt.Float[Tensor, "B N 3 4"],
        image_size: jt.Int[Tensor, "2"],
        roi_range: jt.Float[Tensor, "6"],
        grid_size: jt.Int[Tensor, "3"],
        residual: jt.Float[Tensor, "B Y X C"] | None = None,
    ) -> jt.Float[Tensor, "B Y X C"]:
        value_packed, spatial_shapes, level_start_index = pack_value_pyramid(value_pyramid)
        return self.forward_packed(
            query, value_packed, spatial_shapes, level_start_index,
            projection_matrices=projection_matrices,
            image_size=image_size,
            roi_range=roi_range,
            grid_size=grid_size,
            residual=residual,
        )

    @jt.jaxtyped(typechecker=beartype)
    def forward_packed(
        self,
        query: jt.Float[Tensor, "B Y X C"],
        value: jt.Float[Tensor, "B N total_HW C"],
        spatial_shapes: jt.Int[Tensor, "L 2"],
        level_start_index: jt.Int[Tensor, "L"],
        projection_matrices: jt.Float[Tensor, "B N 3 4"],
        image_size: jt.Int[Tensor, "2"],
        roi_range: jt.Float[Tensor, "6"],
        grid_size: jt.Int[Tensor, "3"],
        residual: jt.Float[Tensor, "B Y X C"] | None = None,
    ) -> jt.Float[Tensor, "B Y X C"]:
        B, Y, X, C = query.shape
        if residual is None:
            residual = query
        # Validate grid_z matches num_z_anchors.
        gz = int(grid_size[2])
        assert gz == self.num_z_anchors, (
            f"grid_size[2]={gz} must equal num_z_anchors={self.num_z_anchors}"
        )

        value = self.value_proj(value)

        # BEVFormer's offset_normalizer (= [w_l, h_l] per level) converts the raw
        # Linear-pixel offset to normalized [0,1] coords before adding to ref.
        # Our kernel works in feature-pixel coords directly: we cancel BEVFormer's
        # division by spatial_shape[l] by leaving the offset un-normalized. That
        # is, the raw offset bias (init'd as a ring at radii 1..P_total in pixel
        # coords) IS in pixel coords here and goes straight into the kernel.
        # → Same Linear weights, same math, no extra scaling.
        P_total = self.bev_num_points
        Z = self.num_z_anchors
        Pa = self.num_points_per_anchor
        H = self.num_heads
        L = self.num_levels

        offsets_linear = self.sampling_offsets(query).view(B, Y, X, H, L, P_total, 2)
        # Reshape P_total → (Pa, Z) with z varying fastest, matching BEVFormer's
        # `view(B, num_q, H, L, P_total // Z, Z, 2)`.
        offsets = offsets_linear.view(B, Y, X, H, L, Pa, Z, 2).contiguous()

        attn_logits = self.attention_weights(query).view(B, Y, X, H, L * P_total)
        attn = attn_logits.softmax(dim=-1).view(B, Y, X, H, L, P_total)
        # Reshape with z fastest → [B, Y, X, H, L, Pa, Z]
        attn = attn.view(B, Y, X, H, L, Pa, Z).contiguous()

        out = flash_bevpool_sca(
            value=value,
            projection_matrices=projection_matrices,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            image_size=image_size,
            roi_range=roi_range,
            grid_size=grid_size,
            sampling_offsets=offsets,
            attention_weights=attn,
            num_heads=self.num_heads,
            epsilon=self.epsilon,
        )

        out = self.output_proj(out)
        return self.dropout(out) + residual


# Short alias.
FlashSCA = FlashSpatialCrossAttention
