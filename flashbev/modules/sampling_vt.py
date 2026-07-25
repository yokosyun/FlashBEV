import torch
import torch.nn as nn
from typing import Tuple

from beartype import beartype
import jaxtyping as jt
from torch import Tensor

from ..ops.flash_bevpool import flash_bevpool


def tensorized_sampling_vt(
    image_uvd: torch.Tensor,
    features_pv: torch.Tensor,
    B: int,
    N: int,
    image_size: Tuple[int, int],
) -> torch.Tensor:
    image_uvd = image_uvd.flatten(0, 1)
    image_height, image_width = image_size
    feat_h, feat_w = features_pv.shape[-2:]

    image_u = image_uvd[..., 0]
    image_v = image_uvd[..., 1]
    image_d = image_uvd[..., 2]

    feat_u = image_u / image_width * feat_w
    feat_v = image_v / image_height * feat_h

    valid_mask = (
        (feat_u >= 0) & (feat_u < feat_w) &
        (feat_v >= 0) & (feat_v < feat_h) &
        (image_d > 0.0)
    )

    feat_u_normalized = feat_u / (feat_w - 1.0) * 2.0 - 1.0
    feat_v_normalized = feat_v / (feat_h - 1.0) * 2.0 - 1.0
    coords_uv = torch.stack([feat_u_normalized, feat_v_normalized], dim=-1)
    bev_grid_shape = coords_uv.shape[1:3]

    features_3d = torch.nn.functional.grid_sample(
        input=features_pv,
        grid=coords_uv.flatten(1, 2),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    ).unflatten(2, bev_grid_shape)

    features_3d = features_3d * valid_mask.unsqueeze(1)
    voxel_feat = features_3d.unflatten(0, (B, N)).sum(dim=[1])
    valid_counts = valid_mask.unflatten(0, (B, N)).sum(dim=[1])
    voxel_feat = voxel_feat / (torch.clamp(valid_counts, min=1).unsqueeze(1))
    bev_feat = voxel_feat.sum(dim=-1)

    return bev_feat


class SamplingVT(nn.Module):
    def __init__(
        self,
        grid_x,
        grid_y,
        grid_z,
        image_height,
        image_width,
        fuse_projection,
    ):
        super(SamplingVT, self).__init__()
        self.image_size = (image_height, image_width)
        self.fuse_projection = fuse_projection

        self.register_buffer(
            name="roi_ranges",
            tensor=torch.as_tensor(
                [grid_x[:2], grid_y[:2], grid_z[:2]]),
        )
        self.register_buffer(
            name="sample_grid_size",
            tensor=torch.tensor([(cfg[1] - cfg[0]) / cfg[2]
                                for cfg in [grid_x, grid_y, grid_z]], dtype=torch.int32),
        )
        if self.fuse_projection == False:
            self.register_buffer(
                name="voxel_size",
                tensor=torch.as_tensor([grid_x[2], grid_y[2], grid_z[2]]),
            )
            coords_3d = self._calculate_coords_3d(device="cpu")
            self.register_buffer(
                name="coords_3d",
                tensor=coords_3d,
            )

    @jt.jaxtyped(typechecker=beartype)
    def forward(
        self,
        projection_matrices: jt.Float[Tensor, "B N 3 4"],
        features_pv: jt.Float[Tensor, "B N C H W"],
    ) -> jt.Float[Tensor, "B C X Y"]:
        B, N = features_pv.shape[:2]
        features_pv = features_pv.flatten(0, 1)

        if self.fuse_projection:
            feature_size = torch.tensor(
                [features_pv.shape[-2], features_pv.shape[-1]],
                device=features_pv.device,
                dtype=torch.int32,
            )
            feature_size = feature_size.unsqueeze(0).unsqueeze(0).expand(B, N, -1)
            image_size = torch.tensor(
                [self.image_size[0], self.image_size[1]],
                device=features_pv.device,
                dtype=torch.int32,
            )
            bev_feat = flash_bevpool(
                image_feats=features_pv.movedim(-3, -1).unflatten(0, (B, N)),
                projection_matrices=projection_matrices,
                feature_size=feature_size,
                image_size=image_size,
                roi_range=self.roi_ranges.flatten(),
                grid_size=self.sample_grid_size,
                epsilon=1e-6,
            )
            bev_feat = bev_feat.permute(0, 3, 2, 1)
        else:
            coords_3d = self.coords_3d.to(projection_matrices.device)
            coords_3d = coords_3d.unsqueeze(0).unsqueeze(0).expand(
                B, N, -1, -1, -1, -1
            )
            image_uvd = project_coords(
                coords_xyz=coords_3d,
                projection_matrices=projection_matrices,
            )
            bev_feat = tensorized_sampling_vt(
                image_uvd=image_uvd,
                features_pv=features_pv,
                B=B,
                N=N,
                image_size=self.image_size,
            )

        return bev_feat

    def _calculate_coords_3d(self, device: torch.device) -> torch.Tensor:
        coords_3d = [
            torch.linspace(*roi_range, sample_grid_size + 1, device=device)[:-1] + voxel_size / 2.0
            for roi_range, voxel_size, sample_grid_size in (
                list(zip(self.roi_ranges, self.voxel_size, self.sample_grid_size))
            )
        ]
        coords_3d = torch.meshgrid(*coords_3d, indexing="ij")
        coords_3d = torch.stack(coords_3d, dim=-1)
        return coords_3d


def project_coords(
    coords_xyz: torch.Tensor,
    projection_matrices: torch.Tensor = None,
) -> torch.Tensor:
    coords_xyzw = nn.functional.pad(coords_xyz, (0, 1), mode="constant", value=1.0)
    camera_uvd = torch.einsum("bnij,bn...j->bn...i", projection_matrices, coords_xyzw)
    epsilon = 1e-6
    clamped_d = torch.where(
        camera_uvd[..., 2:3] >= 0.0,
        torch.clamp(camera_uvd[..., 2:3], min=epsilon),
        torch.clamp(camera_uvd[..., 2:3], max=-epsilon)
    )
    camera_uvd[..., 0:1] = camera_uvd[..., 0:1] / clamped_d
    camera_uvd[..., 1:2] = camera_uvd[..., 1:2] / clamped_d
    return camera_uvd
