"""Test harness shared across variant kernels.

Generates small synthetic inputs (or reads nuScenes calibration), runs the
candidate kernel + the slow PyTorch reference, and reports max abs / mean abs
error on forward and on each gradient.

Defaults stay tiny (B=1, N=2, small feature maps, small BEV grid) so the slow
reference returns in seconds.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch


@dataclass
class HarnessConfig:
    batch_size: int = 1
    num_cameras: int = 2
    num_channels: int = 4
    feat_h: int = 24
    feat_w: int = 32
    image_h: int = 928
    image_w: int = 1600
    grid_x: int = 8
    grid_y: int = 6
    grid_z: int = 4
    roi: tuple = (-50.0, 50.0, -50.0, 50.0, -3.0, 5.0)
    seed: int = 0
    device: str = "cuda"
    dtype: torch.dtype = torch.float32
    calib_path: str | None = "inputs/projection_matrices_nuscenes.json"  # nuScenes by default


def _make_synthetic_proj(cfg: HarnessConfig) -> torch.Tensor:
    """Build N synthetic perspective + extrinsic matrices that mostly project
    voxels into image bounds. Parameterised by camera yaw."""
    torch.manual_seed(cfg.seed)
    fy = cfg.image_h * 0.6
    fx = cfg.image_w * 0.6
    cx, cy = cfg.image_w / 2, cfg.image_h / 2
    K = torch.tensor(
        [[fx, 0.0, cx, 0.0], [0.0, fy, cy, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        device=cfg.device, dtype=cfg.dtype,
    )
    Ps = []
    for n in range(cfg.num_cameras):
        yaw = (n / max(cfg.num_cameras, 1)) * 2 * torch.pi
        c, s = torch.cos(torch.tensor(yaw)), torch.sin(torch.tensor(yaw))
        # Rotate world axes so different cameras see different sectors. Place
        # camera optical axis along +z after this rotation.
        R = torch.tensor(
            [[c, -s, 0.0], [0.0, 0.0, -1.0], [s, c, 0.0]],
            device=cfg.device, dtype=cfg.dtype,
        )
        T = torch.eye(4, device=cfg.device, dtype=cfg.dtype)
        T[:3, :3] = R
        T[:3, 3] = torch.tensor([0.0, -1.5, 0.0], device=cfg.device, dtype=cfg.dtype)
        Ps.append((K @ T)[:3, :])  # kernel reads first 3 rows (12 floats per cam)
    return torch.stack(Ps, dim=0)  # [N,3,4]


def make_inputs(cfg: HarnessConfig):
    torch.manual_seed(cfg.seed)
    B, N, C = cfg.batch_size, cfg.num_cameras, cfg.num_channels
    H, W = cfg.feat_h, cfg.feat_w
    image_feats = torch.randn(B, N, H, W, C, device=cfg.device, dtype=cfg.dtype) * 0.5

    if cfg.calib_path and os.path.exists(cfg.calib_path):
        with open(cfg.calib_path) as f:
            P = torch.tensor(json.load(f), device=cfg.device, dtype=cfg.dtype)
        # nuScenes JSON ships [1, 6, 3, 4]; squeeze and slice to N cams.
        if P.dim() == 4:
            P = P[0]
        if P.shape[0] < N:
            P = torch.cat([P] * (N // P.shape[0] + 1), dim=0)
        P = P[:N]
    else:
        P = _make_synthetic_proj(cfg)
    projection_matrices = P.unsqueeze(0).expand(B, -1, -1, -1).contiguous()

    feature_size = torch.tensor([H, W], device=cfg.device, dtype=torch.int32)
    feature_size = feature_size.view(1, 1, 2).expand(B, N, 2).contiguous()
    image_size = torch.tensor([cfg.image_h, cfg.image_w], device=cfg.device, dtype=torch.int32)
    roi_range = torch.tensor(cfg.roi, device=cfg.device, dtype=cfg.dtype)
    grid_size = torch.tensor([cfg.grid_x, cfg.grid_y, cfg.grid_z], device=cfg.device, dtype=torch.int32)
    return dict(
        image_feats=image_feats,
        projection_matrices=projection_matrices,
        feature_size=feature_size,
        image_size=image_size,
        roi_range=roi_range,
        grid_size=grid_size,
    )


def report(name: str, ref: torch.Tensor, got: torch.Tensor, atol: float = 1e-4) -> bool:
    diff = (ref - got).detach().abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    ok = max_abs < atol
    flag = "OK" if ok else "FAIL"
    print(f"  [{flag}] {name:24s} max_abs={max_abs:.3e} mean_abs={mean_abs:.3e}")
    return ok


def projection_to_lidar2img(P3x4: torch.Tensor) -> torch.Tensor:
    """[B, N, 3, 4] → [B, N, 4, 4] by appending a (0,0,0,1) row. The harness
    builds projections that already are full lidar→image transforms (since
    the synthetic K @ T forms 4×4 and we kept rows 0..2). Re-pad here."""
    B, N = P3x4.shape[:2]
    bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], device=P3x4.device, dtype=P3x4.dtype)
    bottom = bottom.view(1, 1, 1, 4).expand(B, N, 1, 4)
    return torch.cat([P3x4, bottom], dim=2)
