<div align="center">

# FlashBEV

### Fast and Memory-Efficient Exact BEV Transformation with IO-Awareness

**Shunsuke Yokokawa · Hironori Kasahara** &nbsp;•&nbsp; _ECCV 2026_

[![Paper](https://img.shields.io/badge/Paper-ECCV%202026-4b44ce.svg)](https://arxiv.org/abs/2607.10071)
[![arXiv](https://img.shields.io/badge/arXiv-2607.10071-b31b1b.svg)](https://arxiv.org/abs/2607.10071)
[![Project Page](https://img.shields.io/badge/Project-Page-2ea44f.svg)](https://yokosyun.github.io/FlashBEV/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
![CUDA](https://img.shields.io/badge/CUDA-11%2B-76b900.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)

<img src="assets/figures/pipeline.svg" alt="Where FlashBEV fits: the camera-based BEV perception pipeline" width="95%">

</div>

> **FlashBEV is a drop-in, numerically exact view transformation for camera-based BEV perception** (3D object detection, map segmentation). It projects features **on the fly in a single fused kernel and materializes no intermediate tensors in HBM** — so peak memory is the output alone, **independent of the number of height bins**. The large latency speedups follow directly from that reduced memory traffic.

View transformation (VT) is one stage of the standard camera→BEV stack shown above — **surround cameras → 2D backbone → VT → BEV features → task heads** — and it is that stack's memory/latency bottleneck.

## Splatting vs. Sampling

VT comes in two families. *Splatting-VT* **forward-projects** (scatters) image features into BEV — memory-friendly with index-based pooling, but geometry-dependent and uneven. *Sampling-VT* **backward-queries** (gathers) features at each BEV cell — dense and continuous, ideal for high-resolution, long-range perception. The catch: the standard *tensorized* Sampling-VT materializes large intermediates over BEV cells × cameras × height bins, so its memory and latency scale poorly.

![Splatting-VT vs Sampling-VT](assets/figures/splatting-vt_vs_sampling-vt.jpg)

## FlashBEV — same math, different execution

**FlashBEV** recasts Sampling-VT as a single **fused, IO-aware kernel**: it computes projection coordinates *on the fly* and accumulates straight into the BEV output, so **no intermediate tensor is ever allocated in HBM**. Peak memory collapses to `O(BCXY)` (output only), **independent of the number of height bins**. Because the operator no longer streams large intermediates through global memory, it also runs **~5× faster** — the speedup is a *consequence* of the memory-aware execution, not a separate trick. And it is **numerically identical** to Tensorized Sampling-VT (bit-exact output *and* gradients), so it drops in with no retraining.

![FlashBEV fuses projection, sampling, and reduction into one IO-aware kernel](assets/figures/flashbev_overview.jpg)

On the SimpleBEV reference config (RTX A6000): **>37× lower peak memory, ≈5.2× faster forward, numerically exact**. FlashBEV slots into any **sampling-based VT** pipeline (SimpleBEV- and BEVFormer-style); the same idea transfers to BEVFormer's Spatial Cross-Attention (**FlashSCA**).

## ✨ Highlights

- 🧠 **Zero intermediate HBM allocation** — projection, sampling, and reduction fuse on-chip; nothing height-dependent is written to global memory. Peak memory is `O(BCXY)` (output only), **independent of height bins (Z)** → **>37× lower peak memory**
- 🚀 **Faster as a consequence** — cutting HBM traffic and kernel launches yields **~5× faster** forward VT (backward too)
- 🎯 **Numerically exact** — bit-exact vs the tensorized baseline (cosine similarity 1.000000), no retraining
- ⚡ **Deploys in TensorRT** as a custom plugin (exact, `MaxErr = 0`)
- 🔁 **Transfers across operators** — the same idea applied to BEVFormer's Spatial Cross-Attention (**FlashSCA**)

## 📊 Results

View transformation at the SimpleBEV reference config (BEV 200×200, Z=8, C=128), RTX A6000, FP32:

| Method | Forward latency | Forward peak mem | Backward latency | Backward peak mem |
|---|---:|---:|---:|---:|
| Tensorized Sampling-VT | 9.18 ms | 1971.94 MB | 17.90 ms | 1174.86 MB |
| **FlashBEV (ours)** | **1.77 ms** | **52.82 MB** | **3.27 ms** | **105.63 MB** |
| | **≈5.2× faster** | **≈37× smaller** | ≈5.5× faster | ≈11× smaller |

Peak memory is **flat in Z** while the tensorized baseline grows linearly — unlocking higher BEV range/resolution and more height bins under a fixed budget. Reproduce every number below.

## 🚀 Quickstart

FlashBEV's view transformation is a drop-in `nn.Module`:

```python
import torch
from flashbev import SamplingVT

# BEV grid as (min, max, cell size) per axis; reference config -> 200 x 200 x 8
vt = SamplingVT(
    grid_x=(-50.0, 50.0, 0.5),          # X -> 200 cells
    grid_y=(-50.0, 50.0, 0.5),          # Y -> 200 cells
    grid_z=(-5.0, 5.0, 1.25),           # Z -> 8 height bins
    image_height=448, image_width=800,  # original image size (for projection)
    fuse_projection=True,
).cuda()

# from your 2D backbone + camera calibration
features_pv = torch.randn(1, 6, 128, 56, 100, device="cuda")  # [B, N, C, H, W]
projection  = torch.randn(1, 6, 3, 4,        device="cuda")   # [B, N, 3, 4]

bev = vt(projection, features_pv)   # -> [B, C, X, Y] = [1, 128, 200, 200]
# feed `bev` into your BEV encoder + detection / segmentation heads
```

See [§2 Setup](#2-setup) to install, and [§3](#3-how-to-run-experiments) to reproduce the paper's numbers.

---

## 1. Overview

**What FlashBEV does:** In BEV perception pipelines, view transformation (VT) maps multi-camera features into a bird’s-eye-view grid. A common baseline—*Tensorized Sampling-VT*—materializes large 3D tensors (BEV × cameras × height bins × channels), which blows up memory and limits scalability. FlashBEV keeps the same math but changes the *execution*: a single fused kernel does sampling and reduction with thread-local accumulation and no height-dependent intermediates, so peak memory drops (e.g. ~37× in the paper) and latency improves (e.g. ~5× forward speedup) while remaining numerically equivalent.

**What this repo provides:** The FlashBEV CUDA implementation (in `flashbev/`) and scripts to reproduce the paper’s experiments:

- **Equivalence:** Check that FlashBEV matches Tensorized Sampling-VT in forward and gradient outputs.
- **VT performance:** Measure forward/backward latency and peak GPU memory at a reference config.
- **Scaling:** Sweep height bins (Z), channels (C), or BEV grid size (X=Y) and plot memory/latency for both methods.
- **Fixed-budget deployment:** Find max Z or max grid that FlashBEV achieves under a given latency or memory budget.
- **Multi-GPU:** Collect VT timings on several GPUs and plot speedup (paper’s multi-GPU figure).

All experiments use a single **reference configuration** (batch 1, grid 200×200, Z=8, C=128, nuScenes-style calibration). Scaling experiments vary one axis at a time; scripts write tables/JSON and optionally PDF figures.

---

## 2. Setup

Run everything from the **FlashBEV repo root** with the venv activated.

### Prerequisites

- **Python** 3.8+
- **CUDA** and **nvcc** (required to build the CUDA extensions)
- **[uv](https://github.com/astral-sh/uv)** for dependency management

*Tested with CUDA 12.x and PyTorch 2.x on NVIDIA RTX 4060 and A6000 GPUs.*

**Calibration:** Every experiment needs a calibration file (nuScenes-style projection matrices JSON). Use `load_calib=...`. Sample: `inputs/projection_matrices_nuscenes.json`.

### Install uv and create environment

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv venv
source .venv/bin/activate
```

(Or ensure `$HOME/.local/bin` is in your PATH.) `uv venv` provisions a compatible Python (≥3.8); `uv sync` below also creates/uses this environment.

### Install dependencies and FlashBEV

```bash
uv sync --extra benchmark
uv pip install -e . --no-build-isolation
```

`uv sync --extra benchmark` installs dependencies (including matplotlib, tabulate, hydra-core for the tools). `uv pip install -e . --no-build-isolation` builds the `flashbev` CUDA package.

> **Note:** `--no-build-isolation` is required so the CUDA extension is compiled against the **same** PyTorch that is installed in the environment. Without it, the build pulls a separate PyTorch in an isolated environment, and the resulting extension fails to import at runtime with an error like `undefined symbol: ...c10::cuda...` (a PyTorch ABI mismatch).

### Reference configuration

The paper uses one reference setup: batch 1, grid 200×200, Z=8, C=128, nuScenes-style range/resolution. Scaling experiments vary Z, C, or grid size; scripts use this config by default.

---

## 3. How to run experiments

From the **FlashBEV repo root**, pass `load_calib=...` (e.g. `load_calib=inputs/projection_matrices_nuscenes.json`) to every command. Scripts write JSON and tables to **`outputs/`** by default (figures to `assets/figures/` when `plot_output=...` is set). Order below matches the paper: **Accuracy** → **Efficiency on reference config** (VT forward/backward, then Multi-GPU speedup) → **VT scaling** (fixed-budget, then height, BEV grid, channels). After each subsection, **Result** shows the figure or points to the paper table.

### Equivalence verification

To confirm installation and that FlashBEV matches Tensorized Sampling-VT numerically (and in gradients), run:

```bash
uv run python tools/profile_differences.py load_calib=inputs/projection_matrices_nuscenes.json
```

**Measured:** Max/mean absolute error, mean relative error, cosine similarity for forward outputs and gradients. Corresponds to the numerical-equivalence table in the paper.

**Result:** Console table only (no figure). **Expected:** `✅ Methods MATCH` — forward and gradient max absolute difference on the order of `1e-4` and cosine similarity `~1.0` (floating-point rounding). Corresponds to the numerical-equivalence table in the paper.

### VT forward / backward

**Purpose:** Report latency and peak GPU memory of the view-transform module (forward and backward) at the reference config, comparing Tensorized Sampling-VT and FlashBEV.

**Measured:** Forward latency (ms), backward latency (ms), peak memory (MB) for each method.

**Command:**
```bash
uv run python tools/profile_vt_forward_backward.py load_calib=inputs/projection_matrices_nuscenes.json
```

**Result:** Console table only (no figure). **Expected:** FlashBEV's VT **peak memory ≈ 52.8 MB vs ≈ 1971.9 MB** for Tensorized Sampling-VT (**≈ 37× lower**). Peak memory is **GPU-independent**; absolute latency varies by GPU (the paper reports ≈ 5.2× forward speedup on an A6000). Reference (paper, A6000):

| Method | Forward (ms / MB) | Backward (ms / MB) |
|---|---|---|
| Tensorized Sampling-VT | 9.18 / 1971.9 | 17.90 / 1174.9 |
| FlashBEV (ours) | 1.77 / 52.8 | 3.27 / 105.6 |

### Multi-GPU VT speedup (reference config)

**Purpose:** Plot VT forward (and backward) speedup of FlashBEV over Tensorized Sampling-VT across multiple GPUs at the reference config (paper: Efficiency on Reference Config). Same config as VT forward/backward above; run on each GPU and aggregate.

**Workflow:**

1. On each GPU, run the VT forward/backward profiler and write a JSON, e.g.:
   ```bash
   uv run python tools/profile_vt_forward_backward.py load_calib=inputs/projection_matrices_nuscenes.json output_json=outputs/vt_forward_backward_a6000.json
   ```
   Repeat with different `output_json=outputs/vt_forward_backward_<gpu>.json` per device (e.g. `a4000`, `a6000`, `rtx2060`, `orin_nano_8gb`).

2. From the repo root, generate the speedup figure from the collected JSONs:
   ```bash
   uv run python tools/plot_multigpu_speedup.py \
       --inputs outputs/vt_forward_backward_a4000.json \
                outputs/vt_forward_backward_a6000.json \
                outputs/vt_forward_backward_rtx2060.json \
                outputs/vt_forward_backward_orin_nano_8gb.json \
       --output assets/figures/latency_speedup_gpus.pdf
   ```

**Result:** ![VT forward/backward speedup across GPUs](assets/figures/latency_speedup_gpus.jpg)

### Fixed-budget deployment (VT scaling)

**Purpose:** Report the maximum Z and maximum BEV grid (X=Y) that FlashBEV can achieve under a fixed latency or memory budget. The budget is set to Tensorized Sampling-VT's cost at the reference config (e.g. from the VT forward/backward table) or passed explicitly.

**Measured:** Max Z and max grid within the given latency (ms) or memory (MB) budget.

**Commands:** Using the paper's reference budget (Tensorized Sampling-VT forward at reference config: 9.18 ms latency or 1972 MB memory):

```bash
uv run python tools/fixed_budget_benchmark.py load_calib=inputs/projection_matrices_nuscenes.json fixed_budget.latency_budget_ms=9.18 fixed_budget.z=[4,96]
uv run python tools/fixed_budget_benchmark.py load_calib=inputs/projection_matrices_nuscenes.json fixed_budget.latency_budget_ms=9.18 fixed_budget.grid=[200,1000]
uv run python tools/fixed_budget_benchmark.py load_calib=inputs/projection_matrices_nuscenes.json fixed_budget.memory_budget_mb=1972 fixed_budget.grid=[200,1000]
```

**Result:** Console table only (no figure). See paper for the deployment-capacity table.

### Scaling: height (Z)

**Purpose:** Show how peak memory and latency scale with the number of height bins Z at fixed BEV grid and channels.

**Measured:** Peak GPU memory and inference latency vs Z for Tensorized Sampling-VT and FlashBEV.

**Command:**
```bash
uv run python tools/profile_latency.py load_calib=inputs/projection_matrices_nuscenes.json num_height_bins=[4,8,12,16,20,24,28,32] plot_output=assets/figures/memory_and_latency_vs_num_height_bins_X200Y200_C128.pdf
```

**Result:** ![Peak memory and latency vs height bins (Z)](assets/figures/memory_and_latency_vs_num_height_bins_X200Y200_C128.jpg)

### Scaling: BEV grid

**Purpose:** Show how memory and latency scale with BEV grid size (X=Y) at fixed Z and C.

**Measured:** Peak GPU memory and inference latency vs grid size for both methods.

**Command:**
```bash
uv run python tools/profile_latency.py load_calib=inputs/projection_matrices_nuscenes.json grid_sizes=[100,200,300,400,500,600,700,800] plot_output=assets/figures/memory_and_latency_vs_bev_grid_Z8_C128.pdf
```

**Result:** ![Peak memory and latency vs BEV grid](assets/figures/memory_and_latency_vs_bev_grid_Z8_C128.jpg)

### Scaling: channels (C)

**Purpose:** Show how memory and latency scale with the number of channels C at fixed BEV grid and height bins.

**Measured:** Peak GPU memory and inference latency vs C for both methods.

**Command:**
```bash
uv run python tools/profile_latency.py load_calib=inputs/projection_matrices_nuscenes.json num_channels_list=[64,128,192,256,320,384,448,512] plot_output=assets/figures/memory_and_latency_vs_num_channels_X200Y200_Z8.pdf
```

**Result:** ![Peak memory and latency vs channels (C)](assets/figures/memory_and_latency_vs_num_channels_X200Y200_Z8.jpg)

### TensorRT plugin experiment: height-bin (Z) scaling (paper Table 6)

**Purpose:** Deploy FlashBEV as a TensorRT plugin and compare it against a Tensorized Sampling-VT TRT graph across a height-bin (Z) sweep, measuring latency, peak GPU memory, and numerical exactness. This reproduces the paper's Table 6.

**What is compared fairly:** Both paths use this repo's shape contract, the same calibration input, and the same Z sweep. Memory is measured by a shared external observer (`nvidia-smi` sampled during the benchmark window via `tools/utils/memory_utils.py:GpuMemorySampler`) so both methods are on the same basis. FlashBEV runs through the custom plugin; Tensorized Sampling-VT is a pure-ONNX `grid_sample` graph.

One-shot wrapper (builds the plugin, runs both methods + verification, writes the table):

```bash
bash scripts/sweep_trt_flashbev_heightbins.sh
# Override the sweep / arch:  Z="8 16 32" CUDA_ARCH=sm_89 bash scripts/sweep_trt_flashbev_heightbins.sh
```

Or run the steps manually:

1. Build the FlashBEV TRT plugin once (`CUDA_ARCH` defaults to `sm_89`; set it to your GPU's arch):
```bash
CUDA_ARCH=sm_89 bash scripts/build_flashbev_trtplugin.sh
```

2. Profile latency + peak memory across Z, once per method:
```bash
uv run python tools/profile_latency_trt.py --method flashbev \
    --load-calib inputs/projection_matrices_nuscenes.json \
    --num-height-bins 8 16 32 --skip-build-plugin \
    --output-json outputs/trt_heightbins_flashbev.json

uv run python tools/profile_latency_trt.py --method sampling_vt \
    --load-calib inputs/projection_matrices_nuscenes.json \
    --num-height-bins 8 16 32 \
    --output-json outputs/trt_heightbins_sampling_vt.json
```

3. Verify TRT numerical exactness against the PyTorch baseline:
```bash
uv run python tools/verify_trt_max_error.py \
    --load-calib inputs/projection_matrices_nuscenes.json \
    --num-height-bins 8 16 32 --methods all --skip-build-plugin \
    --output-json outputs/trt_max_error.json
```

4. Assemble the comparison table (Markdown + CSV):
```bash
uv run python tools/make_trt_height_bin_table.py \
    --flashbev-json outputs/trt_heightbins_flashbev.json \
    --sampling-vt-json outputs/trt_heightbins_sampling_vt.json \
    --flashbev-max-error-json outputs/trt_max_error.json \
    --sampling-vt-max-error-json outputs/trt_max_error.json \
    --output-md outputs/trt_height_bin_summary_table.md \
    --output-csv outputs/trt_height_bin_summary_table.csv
```

**Notes:**

- All TRT numbers in the paper were measured on an **NVIDIA RTX 4070 Ti SUPER (FP32)**, a different device from the RTX A6000 used for the PyTorch results. Absolute latency/memory vary by GPU, so compare *within* the table. Two invariants hold on any GPU: **FlashBEV peak memory is independent of Z**, and **FlashBEV's max error is exactly 0** (cf. the operator-level equivalence table).
- Tensorized Sampling-VT materializes a voxel tensor that scales with `O(X·Y·Z)`; large `Z` (e.g. `Z=32` at the reference grid) needs a multi-GB GPU. On smaller GPUs, restrict the sweep (e.g. `--num-height-bins 8 16`).
- Default precision is FP32 (`--precision fp32`); `--precision fp16` is also supported.


## 4. FlashSCA — extending the FlashBEV idea to BEVFormer SCA

`FlashSCA` ports the FlashBEV recipe (project + sample + reduce in one fused kernel) to BEVFormer's `SpatialCrossAttention`, showing the approach transfers beyond view transformation. It ships as its own operator, TensorRT plugin, and tooling:

- **Operator:** `flashbev.FlashSpatialCrossAttention` (a.k.a. `flashbev.FlashSCA`) as an `nn.Module`, or the functional `flashbev.flash_bevpool_sca`.
- **TensorRT plugin:** `bash scripts/build_flashsca_trtplugin.sh` (sources in `trt/plugins/flash_bevpool_sca/`).
- **ONNX export:** `tools/export_flash_sca.py`.
- **TRT latency profiling:** `tools/profile_latency_trt_sca.py`.

> The head-to-head comparison against the BEVFormer SCA baseline (paper Table 7) is **not reproducible from this repository**: that baseline is the third-party `mmcv` / `mmdeploy` multi-scale deformable-attention kernel, which is not redistributed here. FlashSCA itself is fully usable.

## Scope

This repository provides the FlashBEV view-transformation operator (CUDA) and the scripts to reproduce the paper's **operator-level** results: numerical equivalence, VT forward/backward latency and peak memory, scaling (height bins, BEV grid, channels), fixed-budget capacity, and multi-GPU speedup. End-to-end detection numbers in the paper use the [Simple-BEV](https://github.com/aharley/simple_bev) pipeline (Harley et al., ICRA 2023) with FlashBEV swapped in as the view-transformation module; that detector is not redistributed here.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{yokokawa2026flashbev,
  title     = {FlashBEV: Fast and Memory-Efficient Exact BEV Transformation with IO-Awareness},
  author    = {Yokokawa, Shunsuke and Kasahara, Hironori},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026},
  eprint    = {2607.10071},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV}
}
```

## License

Copyright 2026 Shunsuke Yokokawa. Released under the Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

`inputs/projection_matrices_nuscenes.json` holds 6-camera projection matrices derived from [nuScenes](https://www.nuscenes.org/) calibration, provided as a convenience input for reproducing the benchmarks. nuScenes is released for non-commercial use ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)); replace this file with your own calibration for other settings.
