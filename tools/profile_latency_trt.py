"""Profile TensorRT latency and peak GPU memory for the FlashBEV / Tensorized
Sampling-VT plugins across a height-bin (Z) sweep.

For each Z it exports a minimal ONNX graph (reusing the export modules in
``export_flashbev`` / ``export_sampling_vt``), builds a TensorRT engine
(loading the FlashBEV plugin for the ``flashbev`` method), then times
``n_iters`` forward passes with cudaEvent timing and captures the peak GPU
memory delta via a background ``nvidia-smi`` sampler (the same shared external
observer used by the SCA profiler).

The output JSON (`{"config": ..., "results": [...]}`) has one row per Z with
``num_height_bins``, ``latency_mean_ms`` and ``external_gpu_memory_peak_delta_mb``,
which is exactly the schema consumed by ``make_trt_height_bin_table.py`` to
build the Table 6 height-bin comparison.

Run once per method (``--method flashbev`` and ``--method sampling_vt``) to
produce the two JSONs the table formatter expects.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
FLASHBEV_DIR = REPO_ROOT / "flashbev"
for _p in (REPO_ROOT, TOOLS_DIR, FLASHBEV_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils.data_utils import load_calibration_params
from utils.grid_utils import copy_grid_with_z
from utils.memory_utils import GpuMemorySampler
from utils.seed import set_seed
from utils.trt_utils import build_engine
from export_flashbev import FlashBEVTRTExportModule
from export_sampling_vt import TensorizedSamplingVTExportModule

INPUT_NAME = {"flashbev": "image_feats", "sampling_vt": "features_pv"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile TRT latency and peak memory for FlashBEV / Tensorized Sampling-VT across a Z sweep."
    )
    parser.add_argument("--method", choices=["flashbev", "sampling_vt"], required=True)
    parser.add_argument("--load-calib", dest="load_calib", type=str, required=True)
    parser.add_argument("--num-height-bins", type=int, nargs="+", required=True)
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("outputs/trt_latency"))
    parser.add_argument("--plugin-so", type=Path, default=None,
                        help="FlashBEV plugin .so; built via build_flashbev_trtplugin.sh if omitted.")
    parser.add_argument("--cuda-arch", default="sm_89")
    parser.add_argument("--skip-build-plugin", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-cameras", type=int, default=6)
    parser.add_argument("--feature-h", type=int, default=56)
    parser.add_argument("--feature-w", type=int, default=100)
    parser.add_argument("--num-channels", type=int, default=128)
    parser.add_argument("--input-height", type=int, default=448)
    parser.add_argument("--input-width", type=int, default=800)
    parser.add_argument("--builder-optimization-level", type=int, default=3)
    parser.add_argument("--n-warmup", type=int, default=20)
    parser.add_argument("--n-iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-artifacts", action="store_true")
    return parser.parse_args()


def load_grid_config() -> dict:
    cfg = OmegaConf.load(REPO_ROOT / "tools/config/config.yaml")
    return OmegaConf.to_container(cfg.grid_config, resolve=True)


def export_onnx(method: str, num_bins: int, output_path: Path, grid_cfg: dict, args: argparse.Namespace) -> None:
    z_res = (float(grid_cfg["z"][1]) - float(grid_cfg["z"][0])) / float(num_bins)
    grid_config = copy_grid_with_z(grid_cfg, z_res)
    module_cls = FlashBEVTRTExportModule if method == "flashbev" else TensorizedSamplingVTExportModule
    module = module_cls(
        grid_config=grid_config,
        image_height=args.input_height,
        image_width=args.input_width,
        feature_h=args.feature_h,
        feature_w=args.feature_w,
    )
    module = (module.to("cuda") if method == "sampling_vt" else module).eval()
    feats = torch.randn(
        args.batch_size, args.num_cameras, args.num_channels, args.feature_h, args.feature_w,
        device="cuda", dtype=torch.float32,
    )
    projection_matrices = load_calibration_params(args.load_calib, device="cuda").to(torch.float32)
    torch.onnx.export(
        module,
        (feats, projection_matrices),
        str(output_path),
        input_names=[INPUT_NAME[method], "projection_matrices"],
        output_names=["bev_feat"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )


def build_plugin(args: argparse.Namespace) -> Path:
    if args.plugin_so is not None:
        return args.plugin_so
    plugin_path = REPO_ROOT / "build/trt_plugins/flash_bevpool/libflashbevpool_inference_plugin.so"
    if plugin_path.exists() and args.skip_build_plugin:
        return plugin_path
    env = dict(os.environ, CUDA_ARCH=args.cuda_arch, OUTPUT_DIR=str(plugin_path.parent))
    subprocess.run(["bash", "scripts/build_flashbev_trtplugin.sh"], cwd=REPO_ROOT, check=True, env=env)
    if not plugin_path.exists():
        raise FileNotFoundError(plugin_path)
    return plugin_path


def profile_engine(engine_path: Path, inputs: dict, plugin_so: Path | None, n_warmup: int, n_iters: int) -> dict:
    """Load + run the engine inside a memory-sampled window; cudaEvent timing."""
    sampler = GpuMemorySampler(poll_interval_s=0.02)
    sampler.start()
    logger = trt.Logger(trt.Logger.ERROR)
    if plugin_so is not None:
        ctypes.CDLL(str(plugin_so), mode=ctypes.RTLD_GLOBAL)
    trt.init_libnvinfer_plugins(logger, "")
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"Failed to load engine {engine_path}")
    context = engine.create_execution_context()

    bufs = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            t = inputs[name].contiguous().cuda()
            bufs[name] = t
            context.set_input_shape(name, tuple(t.shape))
            context.set_tensor_address(name, int(t.data_ptr()))
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            shape = tuple(context.get_tensor_shape(name))
            dtype = torch.float16 if engine.get_tensor_dtype(name) == trt.float16 else torch.float32
            out = torch.empty(shape, device="cuda", dtype=dtype)
            bufs[name] = out
            context.set_tensor_address(name, int(out.data_ptr()))

    stream = torch.cuda.Stream()
    for _ in range(n_warmup):
        context.execute_async_v3(stream.cuda_stream)
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    torch.cuda.synchronize()
    for i in range(n_iters):
        starts[i].record(stream)
        context.execute_async_v3(stream.cuda_stream)
        ends[i].record(stream)
    torch.cuda.synchronize()
    sample = sampler.stop()

    latencies = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return {
        "latency_mean_ms": float(np.mean(latencies)),
        "latency_p50_ms": latencies[len(latencies) // 2],
        "latency_p90_ms": latencies[int(len(latencies) * 0.9)] if n_iters >= 10 else latencies[-1],
        "external_gpu_memory_peak_delta_mb": float(sample.peak_delta_mb),
        "external_gpu_memory_baseline_mb": float(sample.baseline_mb),
        "external_gpu_memory_peak_mb": float(sample.peak_mb),
    }


def profile_one(method: str, num_bins: int, grid_cfg: dict, args: argparse.Namespace, plugin_so: Path | None) -> dict:
    set_seed(args.seed)
    artifacts_dir = args.artifacts_dir / f"{method}_z{num_bins}_{args.precision}"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = artifacts_dir / f"{method}.onnx"
    engine_path = artifacts_dir / f"{method}.engine"

    export_onnx(method, num_bins, onnx_path, grid_cfg, args)
    build_engine(onnx_path, engine_path, args.precision, args.builder_optimization_level, plugin_so)

    feats = torch.randn(
        args.batch_size, args.num_cameras, args.num_channels, args.feature_h, args.feature_w,
        device="cuda", dtype=torch.float32,
    )
    projection_matrices = load_calibration_params(args.load_calib, device="cuda").to(torch.float32)
    inputs = {INPUT_NAME[method]: feats, "projection_matrices": projection_matrices}

    stats = profile_engine(engine_path, inputs, plugin_so, args.n_warmup, args.n_iters)

    if not args.keep_artifacts:
        for p in (onnx_path, engine_path):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
        try:
            artifacts_dir.rmdir()
        except OSError:
            pass
    gc.collect()
    torch.cuda.empty_cache()

    return {"num_height_bins": num_bins, **stats}


def main() -> None:
    args = parse_args()
    grid_cfg = load_grid_config()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    plugin_so = build_plugin(args) if args.method == "flashbev" else None

    results = []
    for num_bins in args.num_height_bins:
        row = profile_one(args.method, num_bins, grid_cfg, args, plugin_so)
        results.append(row)
        print(
            f"{args.method} Z={num_bins}: "
            f"latency_mean={row['latency_mean_ms']:.3f} ms  "
            f"peak_delta={row['external_gpu_memory_peak_delta_mb']:.1f} MB",
            flush=True,
        )

    payload = {
        "config": {
            "method": args.method,
            "load_calib": args.load_calib,
            "num_height_bins": [int(v) for v in args.num_height_bins],
            "precision": args.precision,
            "num_channels": args.num_channels,
            "n_warmup": args.n_warmup,
            "n_iters": args.n_iters,
            "builder_optimization_level": args.builder_optimization_level,
            "seed": args.seed,
        },
        "results": results,
    }
    args.output_json.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {args.output_json}")


if __name__ == "__main__":
    main()
