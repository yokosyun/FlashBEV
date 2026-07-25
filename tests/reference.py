"""Slow PyTorch reference for FlashBEV.

Mirrors the kernel's exact semantics (border-clamped bilinear, camera-count
averaging per Z, frustum clipping) as a correctness oracle for the fused CUDA
kernel — not optimized for speed.

Conventions:
- image_feats: [B, N, H, W, C] (channel-last)
- projection_matrices: [B, N, 4, 4]; only first 3 rows are used
- feature_size: [B, N, 2] (feat_h, feat_w)
- image_size: [2] (img_h, img_w)
- roi_range: [6] (xmin,xmax,ymin,ymax,zmin,zmax)
- grid_size: [3] (grid_x, grid_y, grid_z)
- output: [B, Y, X, C]
"""

from __future__ import annotations

import torch


def _voxel_centers(roi_range: torch.Tensor, grid_size: torch.Tensor, device, dtype):
    gx, gy, gz = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
    xmin, xmax, ymin, ymax, zmin, zmax = [float(v) for v in roi_range.tolist()]
    vsx = (xmax - xmin) / gx
    vsy = (ymax - ymin) / gy
    vsz = (zmax - zmin) / gz
    xs = xmin + (torch.arange(gx, device=device, dtype=dtype) + 0.5) * vsx
    ys = ymin + (torch.arange(gy, device=device, dtype=dtype) + 0.5) * vsy
    zs = zmin + (torch.arange(gz, device=device, dtype=dtype) + 0.5) * vsz
    return xs, ys, zs


def _project_to_feat_uv(
    voxel_xyz: torch.Tensor,         # [B, N, Z, Y, X, 3]
    projection_matrices: torch.Tensor,  # [B, N, 4, 4]
    feature_size: torch.Tensor,      # [B, N, 2]
    image_size: torch.Tensor,        # [2]
    epsilon: float,
):
    """Return feat_uv [B,N,Z,Y,X,2], depth [B,N,Z,Y,X], valid mask [B,N,Z,Y,X]."""
    P = projection_matrices[:, :, :3, :]                     # [B,N,3,4]
    ones = torch.ones_like(voxel_xyz[..., :1])
    voxel_h = torch.cat([voxel_xyz, ones], dim=-1)           # [B,N,Z,Y,X,4]
    uvd = torch.einsum("bnij,bnzyxj->bnzyxi", P, voxel_h)    # [B,N,Z,Y,X,3]
    d = uvd[..., 2]
    valid_d = d > 0.0
    clamped_d = torch.clamp(d, min=epsilon)
    img_u = uvd[..., 0] / clamped_d
    img_v = uvd[..., 1] / clamped_d

    img_h = float(image_size[0])
    img_w = float(image_size[1])
    feat_h = feature_size[..., 0].to(img_u.dtype)            # [B,N]
    feat_w = feature_size[..., 1].to(img_u.dtype)
    feat_h = feat_h[:, :, None, None, None]                  # [B,N,1,1,1]
    feat_w = feat_w[:, :, None, None, None]
    feat_u = img_u / img_w * feat_w
    feat_v = img_v / img_h * feat_h

    in_bounds = (feat_u >= 0) & (feat_u < feat_w) & (feat_v >= 0) & (feat_v < feat_h)
    valid = valid_d & in_bounds
    return feat_u, feat_v, valid


def _bilinear_sample_border(
    image_feats: torch.Tensor,       # [B, N, H, W, C]
    feat_u: torch.Tensor,            # [B, N, ...]
    feat_v: torch.Tensor,            # [B, N, ...]
    valid: torch.Tensor,             # [B, N, ...]
    feature_size: torch.Tensor,      # [B, N, 2]
):
    """Border-padded bilinear sample matching the kernel's clamp behaviour."""
    B, N = image_feats.shape[0], image_feats.shape[1]
    C = image_feats.shape[-1]
    out = torch.zeros(*feat_u.shape, C, device=image_feats.device, dtype=image_feats.dtype)
    for b in range(B):
        for n in range(N):
            fh = int(feature_size[b, n, 0])
            fw = int(feature_size[b, n, 1])
            feat = image_feats[b, n, :fh, :fw, :]            # [fh,fw,C]
            u = feat_u[b, n]                                 # [...]
            v = feat_v[b, n]
            v_mask = valid[b, n]
            u0 = torch.floor(u).long()
            v0 = torch.floor(v).long()
            du = u - u0.to(u.dtype)
            dv = v - v0.to(v.dtype)
            u0c = u0.clamp(0, fw - 1)
            v0c = v0.clamp(0, fh - 1)
            u1c = (u0 + 1).clamp(0, fw - 1)
            v1c = (v0 + 1).clamp(0, fh - 1)
            w00 = (1 - du) * (1 - dv)
            w01 = (1 - du) * dv
            w10 = du * (1 - dv)
            w11 = du * dv
            f00 = feat[v0c, u0c, :]
            f01 = feat[v1c, u0c, :]
            f10 = feat[v0c, u1c, :]
            f11 = feat[v1c, u1c, :]
            sample = (
                w00.unsqueeze(-1) * f00
                + w01.unsqueeze(-1) * f01
                + w10.unsqueeze(-1) * f10
                + w11.unsqueeze(-1) * f11
            )
            sample = sample * v_mask.unsqueeze(-1).to(sample.dtype)
            out[b, n] = sample
    return out


def slow_flash_bevpool(
    image_feats: torch.Tensor,        # [B, N, H, W, C]
    projection_matrices: torch.Tensor,  # [B, N, 4, 4]
    feature_size: torch.Tensor,       # [B, N, 2]
    image_size: torch.Tensor,         # [2]
    roi_range: torch.Tensor,          # [6]
    grid_size: torch.Tensor,          # [3]
    epsilon: float = 1e-6,
):
    """Slow PyTorch reference for the base FlashBEV kernel."""
    device = image_feats.device
    dtype = image_feats.dtype
    B, N = image_feats.shape[0], image_feats.shape[1]
    gx, gy, gz = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])

    xs, ys, zs = _voxel_centers(roi_range, grid_size, device, dtype)
    # Build voxel_xyz [B,N,Z,Y,X,3]
    Z, Y, X = gz, gy, gx
    grid_x = xs.view(1, 1, 1, 1, X).expand(B, N, Z, Y, X)
    grid_y = ys.view(1, 1, 1, Y, 1).expand(B, N, Z, Y, X)
    grid_z = zs.view(1, 1, Z, 1, 1).expand(B, N, Z, Y, X)
    voxel_xyz = torch.stack([grid_x, grid_y, grid_z], dim=-1)

    feat_u, feat_v, valid = _project_to_feat_uv(
        voxel_xyz, projection_matrices, feature_size, image_size, epsilon
    )

    sample = _bilinear_sample_border(image_feats, feat_u, feat_v, valid, feature_size)
    # sample: [B, N, Z, Y, X, C]; per-z camera-count average then sum over Z.
    valid_count = valid.to(sample.dtype).sum(dim=1)         # [B,Z,Y,X]
    safe_count = torch.clamp(valid_count, min=1.0)
    cam_sum = sample.sum(dim=1)                             # [B,Z,Y,X,C]
    per_z = cam_sum / safe_count.unsqueeze(-1)
    per_z = per_z * (valid_count > 0).unsqueeze(-1).to(sample.dtype)
    out = per_z.sum(dim=1)                                  # [B,Y,X,C]
    return out

