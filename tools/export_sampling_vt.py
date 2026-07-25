import argparse

import torch

from utils.data_utils import load_calibration_params
from utils.grid_utils import grid_config_to_ints
from utils.cli_args import add_flashbev_export_args, grid_config_from_args


def project_coords(
    coords_xyz: torch.Tensor,
    projection_matrices: torch.Tensor,
    epsilon: float = 1.0e-6,
) -> torch.Tensor:
    coords_xyzw = torch.nn.functional.pad(coords_xyz, (0, 1), mode="constant", value=1.0)
    camera_uvd = torch.einsum("bnij,bnxyzj->bnxyzi", projection_matrices, coords_xyzw)
    clamped_d = torch.where(
        camera_uvd[..., 2:3] >= 0.0,
        torch.clamp(camera_uvd[..., 2:3], min=epsilon),
        torch.clamp(camera_uvd[..., 2:3], max=-epsilon),
    )
    camera_uvd[..., 0:1] = camera_uvd[..., 0:1] / clamped_d
    camera_uvd[..., 1:2] = camera_uvd[..., 1:2] / clamped_d
    return camera_uvd


class TensorizedSamplingVTExportModule(torch.nn.Module):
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
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.feature_h = int(feature_h)
        self.feature_w = int(feature_w)
        self.epsilon = float(epsilon)

        x_cfg = grid_config["x"]
        y_cfg = grid_config["y"]
        z_cfg = grid_config["z"]
        grid_x, grid_y = grid_config_to_ints(grid_config)
        grid_z = int(round((float(z_cfg[1]) - float(z_cfg[0])) / float(z_cfg[2])))

        xs = torch.linspace(float(x_cfg[0]), float(x_cfg[1]), grid_x + 1, device="cpu")[:-1] + float(x_cfg[2]) / 2.0
        ys = torch.linspace(float(y_cfg[0]), float(y_cfg[1]), grid_y + 1, device="cpu")[:-1] + float(y_cfg[2]) / 2.0
        zs = torch.linspace(float(z_cfg[0]), float(z_cfg[1]), grid_z + 1, device="cpu")[:-1] + float(z_cfg[2]) / 2.0
        coords = torch.meshgrid(xs, ys, zs, indexing="ij")
        coords_3d = torch.stack(coords, dim=-1)
        self.register_buffer("coords_3d", coords_3d)

    def forward(self, features_pv: torch.Tensor, projection_matrices: torch.Tensor) -> torch.Tensor:
        batch_size, num_cameras, channels, feat_h, feat_w = features_pv.shape
        coords_3d = self.coords_3d.unsqueeze(0).unsqueeze(0).expand(batch_size, num_cameras, -1, -1, -1, -1)
        image_uvd = project_coords(coords_3d, projection_matrices, epsilon=self.epsilon)

        image_u = image_uvd[..., 0]
        image_v = image_uvd[..., 1]
        image_d = image_uvd[..., 2]

        feat_u = image_u / float(self.image_width) * float(feat_w)
        feat_v = image_v / float(self.image_height) * float(feat_h)
        valid_mask = (
            (feat_u >= 0.0)
            & (feat_u < float(feat_w))
            & (feat_v >= 0.0)
            & (feat_v < float(feat_h))
            & (image_d > 0.0)
        )

        feat_u_normalized = feat_u / float(feat_w - 1) * 2.0 - 1.0
        feat_v_normalized = feat_v / float(feat_h - 1) * 2.0 - 1.0
        coords_uv = torch.stack([feat_u_normalized, feat_v_normalized], dim=-1)

        features_flat = features_pv.reshape(batch_size * num_cameras, channels, feat_h, feat_w)
        grid = coords_uv.reshape(batch_size * num_cameras, -1, coords_uv.shape[3], 2)
        features_3d = torch.nn.functional.grid_sample(
            input=features_flat,
            grid=grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        features_3d = features_3d.reshape(
            batch_size,
            num_cameras,
            channels,
            coords_uv.shape[2],
            coords_uv.shape[3],
            coords_uv.shape[4],
        )
        features_3d = features_3d * valid_mask.unsqueeze(2)
        voxel_feat = features_3d.sum(dim=1)
        valid_counts = valid_mask.sum(dim=1)
        voxel_feat = voxel_feat / torch.clamp(valid_counts, min=1).unsqueeze(1)
        bev_feat = voxel_feat.sum(dim=-1)
        return bev_feat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a minimal Tensorized Sampling-VT ONNX graph for TensorRT benchmarking.")
    add_flashbev_export_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    z_res = (args.z_max - args.z_min) / float(args.num_height_bins)
    grid_config = grid_config_from_args(args, z_res)
    module = TensorizedSamplingVTExportModule(
        grid_config=grid_config,
        image_height=args.input_height,
        image_width=args.input_width,
        feature_h=args.feature_h,
        feature_w=args.feature_w,
    ).to(args.device).eval()

    features_pv = torch.randn(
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
        (features_pv, projection_matrices),
        str(args.output),
        input_names=["features_pv", "projection_matrices"],
        output_names=["bev_feat"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported {args.output}")


if __name__ == "__main__":
    main()
