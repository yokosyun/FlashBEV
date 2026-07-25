import torch
from beartype import beartype
import jaxtyping as jt
from torch import Tensor

from .. import _ext


class FlashBEVPool(torch.autograd.Function):
    r"""FlashBEVPool implementation with fused projection and BEV pooling.

    This implementation uses a fused CUDA kernel that performs:
    - 3D to 2D projection with 4x4 matrices
    - Bilinear interpolation over image features
    - Reduction over cameras (N) and height (Z)

    """

    @staticmethod
    def forward(
        ctx,
        image_feats: jt.Float[Tensor, "B N H W C"],
        projection_matrices: jt.Float[Tensor, "B N 3 4"],
        feature_size: jt.Int[Tensor, "B N 2"],
        image_size: jt.Int[Tensor, "2"],
        roi_range: jt.Float[Tensor, "6"],
        grid_size: jt.Int[Tensor, "3"],
        epsilon: float = 1e-6,
    ) -> jt.Float[Tensor, "B Y X C"]:
        """Forward pass for the FlashBEVPool fused kernel.

        See the ``flash_bevpool`` wrapper below for the argument reference.
        """
        image_feats = image_feats.contiguous().float()
        projection_matrices = projection_matrices.contiguous().float()
        feature_size = feature_size.contiguous().int()
        image_size = image_size.contiguous().int()
        roi_range = roi_range.contiguous().float()
        grid_size = grid_size.contiguous().int()

        batch_size = image_feats.size(0)
        num_channels = image_feats.size(-1)

        grid_x = grid_size[0].item()
        grid_y = grid_size[1].item()
        grid_z = grid_size[2].item()

        voxel_size_x = (roi_range[1] - roi_range[0]) / grid_x
        voxel_size_y = (roi_range[3] - roi_range[2]) / grid_y
        voxel_size_z = (roi_range[5] - roi_range[4]) / grid_z
        voxel_x_min = roi_range[0].item()
        voxel_y_min = roi_range[2].item()
        voxel_z_min = roi_range[4].item()

        out = image_feats.new_zeros((batch_size, grid_size[1], grid_size[0], num_channels))

        total_threads = out.numel()
        _ext.flash_bevpool_forward(
            image_feats,
            projection_matrices,
            feature_size,
            image_size,
            grid_size,
            voxel_size_x,
            voxel_size_y,
            voxel_size_z,
            voxel_x_min,
            voxel_y_min,
            voxel_z_min,
            out,
            total_threads,
            epsilon,
        )

        ctx.save_for_backward(
            image_feats,
            projection_matrices,
            feature_size,
            image_size,
            roi_range,
            grid_size,
        )
        ctx.total_threads = total_threads
        ctx.epsilon = epsilon

        return out

    @staticmethod
    def backward(ctx, out_grad):
        (
            image_feats,
            projection_matrices,
            feature_size,
            image_size,
            roi_range,
            grid_size,
        ) = ctx.saved_tensors

        out_grad = out_grad.contiguous()
        image_feats_grad = torch.zeros_like(image_feats)

        _ext.flash_bevpool_backward(
            out_grad,
            image_feats,
            projection_matrices,
            feature_size,
            image_size,
            roi_range,
            grid_size,
            image_feats_grad,
            ctx.total_threads,
            ctx.epsilon,
        )

        return (image_feats_grad, None, None, None, None, None, None)


@jt.jaxtyped(typechecker=beartype)
def flash_bevpool(
    image_feats: jt.Float[Tensor, "B N H W C"],
    projection_matrices: jt.Float[Tensor, "B N 3 4"],
    feature_size: jt.Int[Tensor, "B N 2"],
    image_size: jt.Int[Tensor, "2"],
    roi_range: jt.Float[Tensor, "6"],
    grid_size: jt.Int[Tensor, "3"],
    epsilon: float = 1e-6,
) -> jt.Float[Tensor, "B Y X C"]:
    """FlashBEVPool fused view transformation.

    Tensor shapes are in the type annotations. Index-vector semantics:
        image_size: [image_height, image_width]
        roi_range:  [min_x, max_x, min_y, max_y, min_z, max_z]
        grid_size:  [grid_x, grid_y, grid_z]
        epsilon:    small value for numerical stability
    """
    return FlashBEVPool.apply(
        image_feats,
        projection_matrices,
        feature_size,
        image_size,
        roi_range,
        grid_size,
        epsilon,
    )
