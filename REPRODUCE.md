# FlashBEV — Reproduction Guide

Reproduce every number in the paper. **Complete [Setup](README.md#setup) first** (install `flashbev` + the CUDA extension), then run the commands below.

From the **FlashBEV repo root**, pass `load_calib=...` (e.g. `load_calib=inputs/projection_matrices_nuscenes.json`) to every command. Scripts write JSON and tables to **`outputs/`** by default (figures to `assets/figures/` when `plot_output=...` is set). Order below matches the paper: **Accuracy** → **Efficiency on reference config** (VT forward/backward, then Multi-GPU speedup) → **VT scaling** (fixed-budget, then height, BEV grid, channels). After each subsection, **Result** shows the figure or points to the paper table.

## Equivalence verification

To confirm installation and that FlashBEV matches Tensorized Sampling-VT numerically (and in gradients), run:

```bash
uv run python tools/profile_differences.py load_calib=inputs/projection_matrices_nuscenes.json
```

**Measured:** Max/mean absolute error, mean relative error, cosine similarity for forward outputs and gradients. Corresponds to the numerical-equivalence table in the paper.

**Result:** Console table only (no figure). **Expected:** `✅ Methods MATCH` — forward and gradient max absolute difference on the order of `1e-4` and cosine similarity `~1.0` (floating-point rounding). Corresponds to the numerical-equivalence table in the paper.

## VT forward / backward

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

## Multi-GPU VT speedup (reference config)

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

## Fixed-budget deployment (VT scaling)

**Purpose:** Report the maximum Z and maximum BEV grid (X=Y) that FlashBEV can achieve under a fixed latency or memory budget. The budget is set to Tensorized Sampling-VT's cost at the reference config (e.g. from the VT forward/backward table) or passed explicitly.

**Measured:** Max Z and max grid within the given latency (ms) or memory (MB) budget.

**Commands:** Using the paper's reference budget (Tensorized Sampling-VT forward at reference config: 9.18 ms latency or 1972 MB memory):

```bash
uv run python tools/fixed_budget_benchmark.py load_calib=inputs/projection_matrices_nuscenes.json fixed_budget.latency_budget_ms=9.18 fixed_budget.z=[4,96]
uv run python tools/fixed_budget_benchmark.py load_calib=inputs/projection_matrices_nuscenes.json fixed_budget.latency_budget_ms=9.18 fixed_budget.grid=[200,1000]
uv run python tools/fixed_budget_benchmark.py load_calib=inputs/projection_matrices_nuscenes.json fixed_budget.memory_budget_mb=1972 fixed_budget.grid=[200,1000]
```

**Result:** Console table only (no figure). See paper for the deployment-capacity table.

## Scaling: height (Z)

**Purpose:** Show how peak memory and latency scale with the number of height bins Z at fixed BEV grid and channels.

**Measured:** Peak GPU memory and inference latency vs Z for Tensorized Sampling-VT and FlashBEV.

**Command:**
```bash
uv run python tools/profile_latency.py load_calib=inputs/projection_matrices_nuscenes.json num_height_bins=[4,8,12,16,20,24,28,32] plot_output=assets/figures/memory_and_latency_vs_num_height_bins_X200Y200_C128.pdf
```

**Result:** ![Peak memory and latency vs height bins (Z)](assets/figures/memory_and_latency_vs_num_height_bins_X200Y200_C128.jpg)

## Scaling: BEV grid

**Purpose:** Show how memory and latency scale with BEV grid size (X=Y) at fixed Z and C.

**Measured:** Peak GPU memory and inference latency vs grid size for both methods.

**Command:**
```bash
uv run python tools/profile_latency.py load_calib=inputs/projection_matrices_nuscenes.json grid_sizes=[100,200,300,400,500,600,700,800] plot_output=assets/figures/memory_and_latency_vs_bev_grid_Z8_C128.pdf
```

**Result:** ![Peak memory and latency vs BEV grid](assets/figures/memory_and_latency_vs_bev_grid_Z8_C128.jpg)

## Scaling: channels (C)

**Purpose:** Show how memory and latency scale with the number of channels C at fixed BEV grid and height bins.

**Measured:** Peak GPU memory and inference latency vs C for both methods.

**Command:**
```bash
uv run python tools/profile_latency.py load_calib=inputs/projection_matrices_nuscenes.json num_channels_list=[64,128,192,256,320,384,448,512] plot_output=assets/figures/memory_and_latency_vs_num_channels_X200Y200_Z8.pdf
```

**Result:** ![Peak memory and latency vs channels (C)](assets/figures/memory_and_latency_vs_num_channels_X200Y200_Z8.jpg)

## TensorRT plugin experiment: height-bin (Z) scaling (paper Table 6)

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

## FlashSCA — extending the FlashBEV idea to BEVFormer SCA

`FlashSCA` ports the FlashBEV recipe (project + sample + reduce in one fused kernel) to BEVFormer's `SpatialCrossAttention`, showing the approach transfers beyond view transformation. It ships as its own operator, TensorRT plugin, and tooling:

- **Operator:** `flashbev.FlashSpatialCrossAttention` (a.k.a. `flashbev.FlashSCA`) as an `nn.Module`, or the functional `flashbev.flash_bevpool_sca`.
- **TensorRT plugin:** `bash scripts/build_flashsca_trtplugin.sh` (sources in `trt/plugins/flash_bevpool_sca/`).
- **ONNX export:** `tools/export_flash_sca.py`.
- **TRT latency profiling:** `tools/profile_latency_trt_sca.py`.

> The head-to-head comparison against the BEVFormer SCA baseline (paper Table 7) is **not reproducible from this repository**: that baseline is the third-party `mmcv` / `mmdeploy` multi-scale deformable-attention kernel, which is not redistributed here. FlashSCA itself is fully usable.
