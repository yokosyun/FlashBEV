"""ONNX export for FlashSpatialCrossAttention with the `flash_bevpool_sca`
TensorRT plugin as the inner op.

Linear layers (value_proj, sampling_offsets, attention_weights, output_proj)
flow through standard ONNX ops; only the fused-kernel call is replaced with a
custom op `flashbev::flash_bevpool_sca` that the TRT plugin matches.

Usage:
    .venv/bin/python tools/export_flash_sca.py \
        --output outputs/flash_sca.onnx \
        --load-calib inputs/projection_matrices_nuscenes.json \
        --num-height-bins 4 --num-levels 2 --num-points-per-anchor 4
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn as nn

from utils.data_utils import load_calibration_params
from utils.cli_args import add_sca_export_args
from utils.pyramid import build_pyramid_spatial_shapes

from flashbev import flash_bevpool_sca


class FlashBEVPoolSCAOnnxOp(torch.autograd.Function):
    """ONNX symbolic wrapper for the fused FlashSCA kernel.

    Inputs (runtime ONNX tensors):
        value [B, N, total_HW, C]
        projection_matrices [B, N, 3, 4]
        sampling_offsets [B, Y, X, H, L, P, Z, 2]
        attention_weights [B, Y, X, H, L, P, Z]
    Static (ONNX attributes):
        grid_x, grid_y, grid_z, image_h, image_w, num_heads, num_levels,
        roi_range (6 floats), spatial_shapes (2*L ints), level_start_index (L
        ints), epsilon.
    Output:
        bev [B, Y, X, C]
    """

    @staticmethod
    def symbolic(
        graph,
        value,
        projection_matrices,
        sampling_offsets,
        attention_weights,
        grid_size: list[int],
        image_size: list[int],
        roi_range: list[float],
        num_heads: int,
        num_levels: int,
        spatial_shapes: list[int],
        level_start_index: list[int],
        epsilon: float,
    ):
        # batch/channel are read from the traced input shape, which torch's
        # shape inference may not have populated (intermittently None). Fall back
        # to a dynamic dim (-1) — the TRT plugin computes the real output shape at
        # build time via getOutputDimensions(), so this hint does not affect the
        # built engine. Spatial dims come from grid_size (constants).
        in_sizes = value.type().sizes()
        B = in_sizes[0] if in_sizes is not None else -1
        C = in_sizes[3] if in_sizes is not None else -1
        out_shape = [B, int(grid_size[1]), int(grid_size[0]), C]
        return graph.op(
            "flashbev::flash_bevpool_sca",
            value,
            projection_matrices,
            sampling_offsets,
            attention_weights,
            grid_x_i=int(grid_size[0]),
            grid_y_i=int(grid_size[1]),
            grid_z_i=int(grid_size[2]),
            image_h_i=int(image_size[0]),
            image_w_i=int(image_size[1]),
            num_heads_i=int(num_heads),
            num_levels_i=int(num_levels),
            roi_range_f=[float(v) for v in roi_range],
            spatial_shapes_i=[int(v) for v in spatial_shapes],
            level_start_index_i=[int(v) for v in level_start_index],
            epsilon_f=float(epsilon),
        ).setType(value.type().with_sizes(out_shape))

    @staticmethod
    def forward(
        ctx,
        value,
        projection_matrices,
        sampling_offsets,
        attention_weights,
        grid_size: list[int],
        image_size: list[int],
        roi_range: list[float],
        num_heads: int,
        num_levels: int,
        spatial_shapes: list[int],
        level_start_index: list[int],
        epsilon: float,
    ):
        ss = value.new_tensor(spatial_shapes, dtype=torch.int32).view(-1, 2)
        lsi = value.new_tensor(level_start_index, dtype=torch.int32).view(-1)
        gs = value.new_tensor(grid_size, dtype=torch.int32)
        imgs = value.new_tensor(image_size, dtype=torch.int32)
        roi = value.new_tensor(roi_range, dtype=torch.float32)
        return flash_bevpool_sca(
            value=value,
            projection_matrices=projection_matrices,
            spatial_shapes=ss,
            level_start_index=lsi,
            image_size=imgs,
            roi_range=roi,
            grid_size=gs,
            sampling_offsets=sampling_offsets,
            attention_weights=attention_weights,
            num_heads=int(num_heads),
            epsilon=float(epsilon),
        )


class FlashSCATRTExportModule(nn.Module):
    """Wraps FlashSpatialCrossAttention for ONNX export. The Linear
    projections + softmax run as native ONNX ops; the fused kernel call hits
    the TRT plugin via FlashBEVPoolSCAOnnxOp.apply()."""

    def __init__(
        self,
        embed_dims: int,
        num_heads: int,
        num_levels: int,
        num_points_per_anchor: int,
        num_z_anchors: int,
        num_cams: int,
        grid_x: int,
        grid_y: int,
        grid_z: int,
        roi_range: list[float],
        image_h: int,
        image_w: int,
        spatial_shapes: list[int],     # flat [h0, w0, h1, w1, ...]
        level_start_index: list[int],  # flat [s0, s1, ...]
        epsilon: float = 1e-6,
    ):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points_per_anchor = num_points_per_anchor
        self.num_z_anchors = num_z_anchors
        self.num_cams = num_cams
        self.grid_size = [grid_x, grid_y, grid_z]
        self.image_size = [image_h, image_w]
        self.roi_range = list(roi_range)
        self.spatial_shapes = list(spatial_shapes)
        self.level_start_index = list(level_start_index)
        self.epsilon = float(epsilon)

        bev_num_points = num_points_per_anchor * num_z_anchors
        self.bev_num_points = bev_num_points
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_levels * bev_num_points * 2)
        self.attention_weights = nn.Linear(embed_dims, num_heads * num_levels * bev_num_points)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self._init_weights()

    def _init_weights(self):
        # Match BEVFormer's MSDA + FlashSCA init.
        nn.init.constant_(self.sampling_offsets.weight, 0.0)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid = torch.stack([thetas.cos(), thetas.sin()], dim=-1)
        grid = (grid / grid.abs().max(dim=-1, keepdim=True)[0]).view(self.num_heads, 1, 1, 2)
        grid = grid.repeat(1, self.num_levels, self.bev_num_points, 1)
        for i in range(self.bev_num_points):
            grid[:, :, i, :] *= float(i + 1)
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid.view(-1))
        nn.init.constant_(self.attention_weights.weight, 0.0)
        nn.init.constant_(self.attention_weights.bias, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

    def forward(self, query, value, projection_matrices):
        """
        query: [B, Y, X, C]
        value: [B, N, total_HW, C]   (multi-scale pyramid pre-packed)
        projection_matrices: [B, N, 3, 4]
        """
        B, Y, X, C = query.shape
        H = self.num_heads
        L = self.num_levels
        Pa = self.num_points_per_anchor
        Z = self.num_z_anchors
        P_total = Pa * Z

        v = self.value_proj(value)

        offsets_linear = self.sampling_offsets(query).view(B, Y, X, H, L, P_total, 2)
        offsets = offsets_linear.view(B, Y, X, H, L, Pa, Z, 2).contiguous()

        attn_logits = self.attention_weights(query).view(B, Y, X, H, L * P_total)
        attn = attn_logits.softmax(dim=-1).view(B, Y, X, H, L, P_total)
        attn = attn.view(B, Y, X, H, L, Pa, Z).contiguous()

        out = FlashBEVPoolSCAOnnxOp.apply(
            v, projection_matrices, offsets, attn,
            self.grid_size, self.image_size, self.roi_range,
            H, L, self.spatial_shapes, self.level_start_index, self.epsilon,
        )
        out = self.output_proj(out)
        return out + query  # residual; no dropout in eval


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    add_sca_export_args(p)
    p.add_argument("--load-calib", type=str, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    pairs, level_start_index, total_hw = build_pyramid_spatial_shapes(
        args.feat_h0, args.feat_w0, args.num_levels)
    spatial_shapes_flat = [v for hw in pairs for v in hw]

    # FlashBEV roi_range = [xmin, xmax, ymin, ymax, zmin, zmax].
    roi_range = [args.x_min, args.x_max, args.y_min, args.y_max, args.z_min, args.z_max]

    module = FlashSCATRTExportModule(
        embed_dims=args.num_channels,
        num_heads=args.num_heads,
        num_levels=args.num_levels,
        num_points_per_anchor=args.num_points_per_anchor,
        num_z_anchors=args.num_z_anchors,
        num_cams=args.num_cameras,
        grid_x=args.grid_x,
        grid_y=args.grid_y,
        grid_z=args.num_z_anchors,
        roi_range=roi_range,
        image_h=args.input_height,
        image_w=args.input_width,
        spatial_shapes=spatial_shapes_flat,
        level_start_index=level_start_index,
    ).eval().to(args.device)

    query = torch.randn(args.batch_size, args.grid_y, args.grid_x, args.num_channels,
                         device=args.device, dtype=torch.float32)
    value = torch.randn(args.batch_size, args.num_cameras, total_hw, args.num_channels,
                         device=args.device, dtype=torch.float32)
    P = load_calibration_params(args.load_calib, device=args.device).to(torch.float32)
    if P.dim() == 4:
        P = P[0]                                          # [N, 3, 4]
    P = P[: args.num_cameras].unsqueeze(0).expand(args.batch_size, -1, -1, -1).contiguous()

    torch.onnx.export(
        module,
        (query, value, P),
        str(args.output),
        input_names=["query", "value", "projection_matrices"],
        output_names=["bev_feat"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported {args.output}")


if __name__ == "__main__":
    main()
