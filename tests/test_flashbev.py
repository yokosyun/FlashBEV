"""Sanity check: slow PyTorch reference matches the existing FlashBEV kernel.

Run from repo root:
    .venv/bin/python -m tests.test_flashbev
"""

from __future__ import annotations

import sys

import torch

from flashbev import flash_bevpool

from .harness import HarnessConfig, make_inputs, report
from .reference import slow_flash_bevpool


def main() -> int:
    cfg = HarnessConfig()
    inputs = make_inputs(cfg)

    # CUDA kernel
    img = inputs["image_feats"].clone().detach().requires_grad_(True)
    out_kernel = flash_bevpool(
        image_feats=img,
        projection_matrices=inputs["projection_matrices"],
        feature_size=inputs["feature_size"],
        image_size=inputs["image_size"],
        roi_range=inputs["roi_range"],
        grid_size=inputs["grid_size"],
    )
    grad_target = torch.randn_like(out_kernel)
    out_kernel.backward(grad_target)
    grad_kernel = img.grad.detach().clone()

    # Slow ref
    img_ref = inputs["image_feats"].clone().detach().requires_grad_(True)
    out_ref = slow_flash_bevpool(
        image_feats=img_ref,
        projection_matrices=inputs["projection_matrices"],
        feature_size=inputs["feature_size"],
        image_size=inputs["image_size"],
        roi_range=inputs["roi_range"],
        grid_size=inputs["grid_size"],
    )
    out_ref.backward(grad_target)
    grad_ref = img_ref.grad.detach().clone()

    print("Phase 0 — base FlashBEV vs slow reference:")
    ok_fwd = report("forward", out_ref, out_kernel.detach())
    ok_bwd = report("grad image_feats", grad_ref, grad_kernel)
    return 0 if (ok_fwd and ok_bwd) else 1


if __name__ == "__main__":
    sys.exit(main())
