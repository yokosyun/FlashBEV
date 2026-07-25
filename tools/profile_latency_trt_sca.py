"""Build a TRT engine from the FlashSCA ONNX export and time forward.

Loads the FlashSCA plugin .so, parses the ONNX, builds the engine,
runs `n_iters` forward passes with cudaEvent timing, captures peak GPU
memory via nvidia-smi sampling. JSON output.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch

from utils.data_utils import load_calibration_params
from utils.memory_utils import GpuMemorySampler
from utils.pyramid import build_pyramid_spatial_shapes


def query_gpu_mb() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return float(out.strip().splitlines()[0])


def build_engine(onnx_path: Path, plugin_so, fp16: bool = False, verbose: bool = False) -> bytes:
    plugin_paths = plugin_so if isinstance(plugin_so, (list, tuple)) else [plugin_so]
    for so in plugin_paths:
        print(f"  loading plugin {so}", flush=True)
        ctypes.CDLL(str(so))
    print("  initializing TRT plugin registry", flush=True)
    log_level = trt.Logger.VERBOSE if verbose else trt.Logger.WARNING
    logger = trt.Logger(log_level)
    trt.init_libnvinfer_plugins(logger, "")
    print("  parsing ONNX", flush=True)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError("ONNX parse failed")
    print(f"  network has {network.num_layers} layers", flush=True)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 * 1024 ** 3)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    print("  building serialized engine ...", flush=True)
    t0 = time.time()
    engine = builder.build_serialized_network(network, config)
    print(f"  engine built in {time.time()-t0:.1f}s", flush=True)
    if engine is None:
        raise RuntimeError("Engine build failed")
    return bytes(engine)


def run_engine(engine_bytes: bytes, inputs: dict, n_warmup: int, n_iters: int):
    sampler = GpuMemorySampler(poll_interval_s=0.02)
    sampler.start()
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_bytes)
    ctx = engine.create_execution_context()

    name_to_buf = {}
    output_name = None
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        is_input = engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
        if is_input:
            t = inputs[name].contiguous().cuda()
            name_to_buf[name] = t
            ctx.set_input_shape(name, tuple(t.shape))
            ctx.set_tensor_address(name, int(t.data_ptr()))
        else:
            output_name = name

    # Allocate output (after shapes set).
    out_shape = tuple(ctx.get_tensor_shape(output_name))
    out_dtype = trt.nptype(engine.get_tensor_dtype(output_name))
    out_torch_dtype = torch.from_numpy(np.empty(0, dtype=out_dtype)).dtype
    out = torch.empty(*out_shape, dtype=out_torch_dtype, device="cuda")
    ctx.set_tensor_address(output_name, int(out.data_ptr()))

    stream = torch.cuda.Stream()
    # warmup
    for _ in range(n_warmup):
        ctx.execute_async_v3(stream.cuda_stream)
    torch.cuda.synchronize()

    # Sample memory in a tight loop while running iters.
    base_mem = query_gpu_mb()
    peak_mem = base_mem
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    torch.cuda.synchronize()
    for i in range(n_iters):
        starts[i].record(stream)
        ctx.execute_async_v3(stream.cuda_stream)
        ends[i].record(stream)
        if i % 5 == 0:
            try:
                m = query_gpu_mb()
                if m > peak_mem:
                    peak_mem = m
            except Exception:
                pass
    torch.cuda.synchronize()
    sample = sampler.stop()
    latencies_ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return {
        "fwd_ms_p50": sorted(latencies_ms)[len(latencies_ms) // 2],
        "fwd_ms_mean": float(np.mean(latencies_ms)),
        "fwd_ms_p90": sorted(latencies_ms)[int(len(latencies_ms) * 0.9)] if n_iters >= 10 else max(latencies_ms),
        "external_peak_mb": peak_mem - base_mem,
        "external_base_mb": base_mem,
        "external_lifecycle_peak_delta_mb": float(sample.peak_delta_mb),
        "external_lifecycle_baseline_mb": float(sample.baseline_mb),
        "external_lifecycle_peak_mb": float(sample.peak_mb),
    }


def make_inputs(args):
    _, _, total_hw = build_pyramid_spatial_shapes(args.feat_h0, args.feat_w0, args.num_levels)
    torch.manual_seed(0)
    query = torch.randn(args.batch_size, args.grid_y, args.grid_x, args.num_channels, dtype=torch.float32)
    value = torch.randn(args.batch_size, args.num_cameras, total_hw, args.num_channels, dtype=torch.float32)
    P = load_calibration_params(args.load_calib, device="cpu")
    if P.dim() == 4: P = P[0]
    P = P[: args.num_cameras].unsqueeze(0).expand(args.batch_size, -1, -1, -1).contiguous()
    if args.bevformer:
        # BEVFormer SCA expects [1, N, 4, 4] lidar2img.
        bottom = torch.tensor([0.0, 0.0, 0.0, 1.0]).view(1, 1, 1, 4).expand(args.batch_size, args.num_cameras, 1, 4)
        l2i = torch.cat([P, bottom], dim=2)
        return dict(query=query, value=value, lidar2img=l2i)
    return dict(query=query, value=value, projection_matrices=P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--plugin-so", type=Path, action="append", default=[])
    ap.add_argument("--load-calib", type=str, required=True)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-cameras", type=int, default=6)
    ap.add_argument("--num-channels", type=int, default=128)
    ap.add_argument("--num-levels", type=int, default=2)
    ap.add_argument("--grid-x", type=int, default=100)
    ap.add_argument("--grid-y", type=int, default=100)
    ap.add_argument("--feat-h0", type=int, default=58)
    ap.add_argument("--feat-w0", type=int, default=100)
    ap.add_argument("--n-warmup", type=int, default=20)
    ap.add_argument("--n-iters", type=int, default=100)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--output-json", type=Path, default=None)
    ap.add_argument("--bevformer", action="store_true",
                    help="profile a BEVFormer SCA ONNX (lidar2img input) instead of FlashSCA (projection_matrices input).")
    args = ap.parse_args()
    if not args.plugin_so:
        # Default: only the FlashSCA plugin, unless --bevformer in which
        # case the user must supply both.
        repo_root = Path(__file__).resolve().parents[1]
        args.plugin_so = [
            repo_root / "build/trt_plugins/flash_bevpool_sca/libflashbevpool_sca_inference_plugin.so"]

    print(f"Building TRT engine from {args.onnx} ...")
    engine = build_engine(args.onnx, args.plugin_so, fp16=args.fp16)
    print(f"  engine size: {len(engine) / 1024:.1f} KiB")

    inputs = make_inputs(args)
    res = run_engine(engine, inputs, args.n_warmup, args.n_iters)
    print(f"\nFlashSCA TRT: fwd p50 = {res['fwd_ms_p50']:.3f} ms  "
          f"mean = {res['fwd_ms_mean']:.3f} ms  p90 = {res['fwd_ms_p90']:.3f} ms")
    print(f"  external peak ΔMB = {res['external_peak_mb']:.1f} (base={res['external_base_mb']:.0f})")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps({"args": vars(args), "result": res}, indent=2, default=str))
        print(f"  wrote {args.output_json}")


if __name__ == "__main__":
    main()
