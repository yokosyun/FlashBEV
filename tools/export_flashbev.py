import argparse

import torch

from utils.data_utils import load_calibration_params
from utils.grid_utils import grid_config_to_ints, grid_config_to_roi_range
from utils.cli_args import add_flashbev_export_args, grid_config_from_args


class FlashBEVPoolOnnxOp(torch.autograd.Function):
    @staticmethod
    def symbolic(
        graph: torch.Graph,
        image_feats: torch.Value,
        projection_matrices: torch.Value,
        feature_size: torch.Value,
        image_size: torch.Value,
        depth_params: torch.Value,
        roi_range: list[float],
        grid_size: list[int],
        epsilon: float,
        depth_distribution: int,
    ) -> torch.Value:
        # Spatial dims come from grid_size (constants); batch/channel are read
        # from the traced input shape, which torch's shape inference may not have
        # populated (intermittently None). Fall back to a dynamic dim (-1) in that
        # case — the TRT plugin computes the real output shape at build time via
        # getOutputDimensions(), so this hint does not affect the built engine.
        in_sizes = image_feats.type().sizes()
        batch = in_sizes[0] if in_sizes is not None else -1
        channels = in_sizes[4] if in_sizes is not None else -1
        output_shape = [
            batch,
            int(grid_size[1]),
            int(grid_size[0]),
            channels,
        ]
        return graph.op(
            "flashbev::flash_bevpool",
            image_feats,
            projection_matrices,
            feature_size,
            image_size,
            depth_params,
            grid_x_i=int(grid_size[0]),
            grid_y_i=int(grid_size[1]),
            grid_z_i=int(grid_size[2]),
            roi_range_f=[float(value) for value in roi_range],
            epsilon_f=float(epsilon),
            depth_distribution_i=int(depth_distribution),
        ).setType(image_feats.type().with_sizes(output_shape))

    @staticmethod
    def forward(
        ctx,
        image_feats: torch.Tensor,
        projection_matrices: torch.Tensor,
        feature_size: torch.Tensor,
        image_size: torch.Tensor,
        depth_params: torch.Tensor,
        roi_range: list[float],
        grid_size: list[int],
        epsilon: float,
        depth_distribution: int,
    ) -> torch.Tensor:
        from flashbev import flash_bevpool

        return flash_bevpool(
            image_feats=image_feats,
            projection_matrices=projection_matrices,
            feature_size=feature_size,
            image_size=image_size,
            roi_range=image_feats.new_tensor(roi_range, dtype=torch.float32),
            grid_size=image_feats.new_tensor(grid_size, dtype=torch.int32),
            epsilon=epsilon,
        )


class FlashBEVTRTExportModule(torch.nn.Module):
    def __init__(
        self,
        grid_config: dict,
        image_height: int,
        image_width: int,
        feature_h: int,
        feature_w: int,
        epsilon: float = 1.0e-6,
    ) -> None:
        super().__init__()
        self.roi_range = grid_config_to_roi_range(grid_config)
        grid_x, grid_y = grid_config_to_ints(grid_config)
        grid_z = int(round((float(grid_config["z"][1]) - float(grid_config["z"][0])) / float(grid_config["z"][2])))
        self.grid_size = [grid_x, grid_y, grid_z]
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.feature_h = int(feature_h)
        self.feature_w = int(feature_w)
        self.epsilon = float(epsilon)

    def forward(self, image_feats: torch.Tensor, projection_matrices: torch.Tensor) -> torch.Tensor:
        batch_size, num_cameras = image_feats.shape[:2]
        image_feats = image_feats.movedim(-3, -1)
        feature_size = torch.tensor(
            [self.feature_h, self.feature_w],
            device=image_feats.device,
            dtype=torch.int32,
        ).unsqueeze(0).unsqueeze(0).expand(batch_size, num_cameras, -1)
        image_size = torch.tensor(
            [self.image_height, self.image_width],
            device=image_feats.device,
            dtype=torch.int32,
        )
        depth_params = torch.ones(
            batch_size,
            num_cameras,
            self.feature_h,
            self.feature_w,
            2,
            device=image_feats.device,
            dtype=image_feats.dtype,
        )
        bev_feat = FlashBEVPoolOnnxOp.apply(
            image_feats,
            projection_matrices,
            feature_size,
            image_size,
            depth_params,
            self.roi_range,
            self.grid_size,
            self.epsilon,
            2,
        )
        return bev_feat.permute(0, 3, 2, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a minimal FlashBEV ONNX graph for TensorRT plugin benchmarking.")
    add_flashbev_export_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    z_res = (args.z_max - args.z_min) / float(args.num_height_bins)
    grid_config = grid_config_from_args(args, z_res)
    module = FlashBEVTRTExportModule(
        grid_config=grid_config,
        image_height=args.input_height,
        image_width=args.input_width,
        feature_h=args.feature_h,
        feature_w=args.feature_w,
    ).eval()

    image_feats = torch.randn(
        args.batch_size,
        args.num_cameras,
        args.num_channels,
        args.feature_h,
        args.feature_w,
        device=args.device,
        dtype=torch.float32,
    )
    projection_matrices = load_calibration_params(args.load_calib, device=args.device).to(torch.float32)

    torch.onnx.export(
        module,
        (image_feats, projection_matrices),
        str(args.output),
        input_names=["image_feats", "projection_matrices"],
        output_names=["bev_feat"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported {args.output}")


if __name__ == "__main__":
    main()
