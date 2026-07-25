"""BEVFormer-faithful FlashBEV variant.

BEVFormer-faithful design (vs a generic multi-level/head/point deformable
BEV pooling):
- attention_weights now have a Z dim, softmaxed over (L*P*Z) outside.
- Camera count averaging is per-query (one divide at end), matching BEVFormer.
- Bilinear uses half-pixel shift + zero-padding to match
  `grid_sample(align_corners=False, padding_mode='zeros')`.
"""

import torch
from beartype import beartype
import jaxtyping as jt
from torch import Tensor

from .. import _ext


class FlashBEVPoolSCA(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        value: jt.Float[Tensor, "B N total_HW C"],
        projection_matrices: jt.Float[Tensor, "B N 3 4"],
        spatial_shapes: jt.Int[Tensor, "L 2"],
        level_start_index: jt.Int[Tensor, "L"],
        image_size: jt.Int[Tensor, "2"],
        roi_range: jt.Float[Tensor, "6"],
        grid_size: jt.Int[Tensor, "3"],  # (gx, gy, gz)
        sampling_offsets: jt.Float[Tensor, "B Y X H L P Z 2"],
        attention_weights: jt.Float[Tensor, "B Y X H L P Z"],
        num_heads: int,
        epsilon: float = 1e-6,
    ) -> jt.Float[Tensor, "B Y X C"]:
        value = value.contiguous().float()
        projection_matrices = projection_matrices.contiguous().float()
        spatial_shapes = spatial_shapes.contiguous().int()
        level_start_index = level_start_index.contiguous().int()
        image_size = image_size.contiguous().int()
        roi_range = roi_range.contiguous().float()
        grid_size = grid_size.contiguous().int()
        sampling_offsets = sampling_offsets.contiguous().float()
        attention_weights = attention_weights.contiguous().float()

        C = value.size(-1)
        assert C % num_heads == 0, f"channels {C} not divisible by num_heads {num_heads}"

        B = value.size(0)
        gx = grid_size[0].item(); gy = grid_size[1].item(); gz = grid_size[2].item()
        vsx = (roi_range[1] - roi_range[0]) / gx
        vsy = (roi_range[3] - roi_range[2]) / gy
        vsz = (roi_range[5] - roi_range[4]) / gz
        vxmin = roi_range[0].item(); vymin = roi_range[2].item(); vzmin = roi_range[4].item()

        out = value.new_zeros((B, gy, gx, C))
        total_threads = out.numel()
        _ext.flash_bevpool_sca_forward(
            value, projection_matrices, spatial_shapes, level_start_index,
            image_size, grid_size, sampling_offsets, attention_weights,
            int(num_heads),
            vsx, vsy, vsz, vxmin, vymin, vzmin,
            out, total_threads, epsilon,
        )

        ctx.save_for_backward(
            value, projection_matrices, spatial_shapes, level_start_index,
            image_size, roi_range, grid_size, sampling_offsets, attention_weights,
        )
        ctx.num_heads = int(num_heads)
        ctx.total_threads = total_threads
        ctx.epsilon = epsilon
        return out

    @staticmethod
    def backward(ctx, out_grad):
        (value, projection_matrices, spatial_shapes, level_start_index,
         image_size, roi_range, grid_size,
         sampling_offsets, attention_weights) = ctx.saved_tensors
        out_grad = out_grad.contiguous()
        value_grad = torch.zeros_like(value)
        offsets_grad = torch.zeros_like(sampling_offsets)
        weights_grad = torch.zeros_like(attention_weights)
        _ext.flash_bevpool_sca_backward(
            out_grad, value, projection_matrices, spatial_shapes,
            level_start_index, image_size, roi_range, grid_size,
            sampling_offsets, attention_weights, ctx.num_heads,
            value_grad, offsets_grad, weights_grad,
            ctx.total_threads, ctx.epsilon,
        )
        return (value_grad, None, None, None, None, None, None,
                offsets_grad, weights_grad, None, None)


@jt.jaxtyped(typechecker=beartype)
def flash_bevpool_sca(
    value: jt.Float[Tensor, "B N total_HW C"],
    projection_matrices: jt.Float[Tensor, "B N 3 4"],
    spatial_shapes: jt.Int[Tensor, "L 2"],
    level_start_index: jt.Int[Tensor, "L"],
    image_size: jt.Int[Tensor, "2"],
    roi_range: jt.Float[Tensor, "6"],
    grid_size: jt.Int[Tensor, "3"],
    sampling_offsets: jt.Float[Tensor, "B Y X H L P Z 2"],
    attention_weights: jt.Float[Tensor, "B Y X H L P Z"],
    num_heads: int,
    epsilon: float = 1e-6,
) -> jt.Float[Tensor, "B Y X C"]:
    """BEVFormer-faithful FlashSCA fused op (see module docstring for semantics).

    Index-vector semantics: image_size [height, width]; roi_range [min_x, max_x,
    min_y, max_y, min_z, max_z]; grid_size [grid_x, grid_y, grid_z].
    """
    return FlashBEVPoolSCA.apply(
        value, projection_matrices, spatial_shapes, level_start_index,
        image_size, roi_range, grid_size, sampling_offsets, attention_weights,
        num_heads, epsilon,
    )
