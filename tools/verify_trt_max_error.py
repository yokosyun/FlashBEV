from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import subprocess
import sys
from pathlib import Path

import tensorrt as trt
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
FLASHBEV_DIR = REPO_ROOT / "flashbev"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
if str(FLASHBEV_DIR) not in sys.path:
    sys.path.insert(0, str(FLASHBEV_DIR))

from flashbev import SamplingVT
from utils.data_utils import load_calibration_params
from utils.grid_utils import copy_grid_with_z
from utils.seed import set_seed
from utils.trt_utils import build_engine
from export_flashbev import FlashBEVTRTExportModule
from export_sampling_vt import TensorizedSamplingVTExportModule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify TRT max error against the PyTorch baseline for Tensorized Sampling-VT and FlashBEV."
    )
    parser.add_argument("--load-calib", dest="load_calib", type=str, required=True)
    parser.add_argument("--num-height-bins", type=int, nargs="+", required=True)
    parser.add_argument(
        "--methods",
        choices=["all", "sampling_vt", "flashbev"],
        default="all",
        help="Which method families to verify.",
    )
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--output-json", type=Path, default=Path("outputs/trt_max_error.json"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("outputs/trt_max_error"))
    parser.add_argument("--cuda-arch", default="sm_89")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-cameras", type=int, default=6)
    parser.add_argument("--feature-h", type=int, default=56)
    parser.add_argument("--feature-w", type=int, default=100)
    parser.add_argument("--num-channels", type=int, default=128)
    parser.add_argument("--input-height", type=int, default=448)
    parser.add_argument("--input-width", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--builder-optimization-level", type=int, default=3)
    parser.add_argument("--skip-build-plugin", action="store_true")
    parser.add_argument("--keep-artifacts", action="store_true")
    return parser.parse_args()


def load_grid_config() -> dict:
    cfg = OmegaConf.load(REPO_ROOT / "tools/config/config.yaml")
    return OmegaConf.to_container(cfg.grid_config, resolve=True)


def compare_tensors(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float]:
    ref = reference.detach().float().reshape(-1)
    cand = candidate.detach().float().reshape(-1)
    diff = cand - ref
    abs_diff = diff.abs()
    eps = 1e-8
    rel = abs_diff / torch.clamp(ref.abs(), min=eps)
    return {
        "max_abs_diff": float(abs_diff.max().item()),
        "mean_abs_diff": float(abs_diff.mean().item()),
        "max_relative_error": float(rel.max().item()),
        "mean_relative_error": float(rel.mean().item()),
        "mse": float((diff**2).mean().item()),
    }


def export_onnx(
    *,
    method: str,
    num_bins: int,
    output_path: Path,
    grid_cfg: dict,
    batch_size: int,
    num_cameras: int,
    num_channels: int,
    input_height: int,
    input_width: int,
    feature_h: int,
    feature_w: int,
) -> None:
    z_res = (float(grid_cfg["z"][1]) - float(grid_cfg["z"][0])) / float(num_bins)
    if method == "sampling_vt":
        module = TensorizedSamplingVTExportModule(
            grid_config=copy_grid_with_z(grid_cfg, z_res),
            image_height=input_height,
            image_width=input_width,
            feature_h=feature_h,
            feature_w=feature_w,
        ).to("cuda").eval()
        features_pv = torch.randn(
            batch_size, num_cameras, num_channels, feature_h, feature_w, device="cuda", dtype=torch.float32
        )
        projection_matrices = load_calibration_params(args.load_calib, device="cuda").to(torch.float32)
        torch.onnx.export(
            module,
            (features_pv, projection_matrices),
            str(output_path),
            input_names=["features_pv", "projection_matrices"],
            output_names=["bev_feat"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    else:
        module = FlashBEVTRTExportModule(
            grid_config=copy_grid_with_z(grid_cfg, z_res),
            image_height=input_height,
            image_width=input_width,
            feature_h=feature_h,
            feature_w=feature_w,
        ).eval()
        image_feats = torch.randn(
            batch_size, num_cameras, num_channels, feature_h, feature_w, device="cuda", dtype=torch.float32
        )
        projection_matrices = load_calibration_params(args.load_calib, device="cuda").to(torch.float32)
        torch.onnx.export(
            module,
            (image_feats, projection_matrices),
            str(output_path),
            input_names=["image_feats", "projection_matrices"],
            output_names=["bev_feat"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )


def build_plugin(repo_root: Path, cuda_arch: str) -> Path:
    plugin_path = repo_root / "build/trt_plugins/flash_bevpool/libflashbevpool_inference_plugin.so"
    if plugin_path.exists() and args.skip_build_plugin:
        return plugin_path
    env = dict(os.environ, CUDA_ARCH=cuda_arch, OUTPUT_DIR=str(plugin_path.parent))
    subprocess.run(["bash", "scripts/build_flashbev_trtplugin.sh"], cwd=repo_root, check=True, env=env)
    if not plugin_path.exists():
        raise FileNotFoundError(plugin_path)
    return plugin_path


def load_engine(engine_path: Path, plugin_so: Path | None = None) -> tuple[trt.ICudaEngine, trt.IExecutionContext]:
    logger = trt.Logger(trt.Logger.ERROR)
    if plugin_so is not None:
        ctypes.CDLL(str(plugin_so), mode=ctypes.RTLD_GLOBAL)
    trt.init_libnvinfer_plugins(logger, "")
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"Failed to load engine from {engine_path}")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Failed to create TRT execution context")
    return engine, context


def run_engine(
    engine_path: Path,
    inputs: dict[str, torch.Tensor],
    plugin_so: Path | None = None,
) -> dict[str, torch.Tensor]:
    engine, context = load_engine(engine_path, plugin_so=plugin_so)
    stream = torch.cuda.current_stream().cuda_stream

    outputs: dict[str, torch.Tensor] = {}
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        mode = engine.get_tensor_mode(name)
        if mode == trt.TensorIOMode.INPUT:
            tensor = inputs[name]
            context.set_input_shape(name, tuple(tensor.shape))
            context.set_tensor_address(name, int(tensor.data_ptr()))

    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        mode = engine.get_tensor_mode(name)
        if mode == trt.TensorIOMode.OUTPUT:
            shape = tuple(context.get_tensor_shape(name))
            dtype = torch.float16 if engine.get_tensor_dtype(name) == trt.float16 else torch.float32
            out = torch.empty(shape, device="cuda", dtype=dtype)
            outputs[name] = out
            context.set_tensor_address(name, int(out.data_ptr()))

    ok = context.execute_async_v3(stream_handle=stream)
    if not ok:
        raise RuntimeError(f"TRT execution failed for {engine_path}")
    torch.cuda.synchronize()
    return outputs


def baseline_output(
    method: str,
    projection_matrices: torch.Tensor,
    features_pv: torch.Tensor,
    grid_cfg: dict,
    num_bins: int,
    input_height: int,
    input_width: int,
) -> torch.Tensor:
    z_res = (float(grid_cfg["z"][1]) - float(grid_cfg["z"][0])) / float(num_bins)
    grid_z = [grid_cfg["z"][0], grid_cfg["z"][1], z_res]
    model = SamplingVT(
        grid_x=grid_cfg["x"],
        grid_y=grid_cfg["y"],
        grid_z=grid_z,
        image_height=input_height,
        image_width=input_width,
        fuse_projection=(method == "flashbev"),
    ).to("cuda").eval()
    with torch.inference_mode():
        return model(projection_matrices, features_pv)


def verify_one(method: str, num_bins: int, grid_cfg: dict, args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    artifacts_dir = args.artifacts_dir / f"{method}_z{num_bins}_{args.precision}"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = artifacts_dir / f"{method}.onnx"
    engine_path = artifacts_dir / f"{method}.engine"

    export_onnx(
        method=method,
        num_bins=num_bins,
        output_path=onnx_path,
        grid_cfg=grid_cfg,
        batch_size=args.batch_size,
        num_cameras=args.num_cameras,
        num_channels=args.num_channels,
        input_height=args.input_height,
        input_width=args.input_width,
        feature_h=args.feature_h,
        feature_w=args.feature_w,
    )

    plugin_so = None
    if method == "flashbev":
        plugin_so = build_plugin(REPO_ROOT, args.cuda_arch)

    build_engine(
        onnx_path=onnx_path,
        engine_path=engine_path,
        precision=args.precision,
        builder_optimization_level=args.builder_optimization_level,
        plugin_so=plugin_so,
    )

    if method == "sampling_vt":
        features_pv = torch.randn(
            args.batch_size,
            args.num_cameras,
            args.num_channels,
            args.feature_h,
            args.feature_w,
            device="cuda",
            dtype=torch.float32,
        )
        projection_matrices = load_calibration_params(args.load_calib, device="cuda").to(torch.float32)
        baseline = baseline_output(method, projection_matrices, features_pv, grid_cfg, num_bins, args.input_height, args.input_width)
        outputs = run_engine(engine_path, {"features_pv": features_pv, "projection_matrices": projection_matrices}, plugin_so=plugin_so)
    else:
        image_feats = torch.randn(
            args.batch_size,
            args.num_cameras,
            args.num_channels,
            args.feature_h,
            args.feature_w,
            device="cuda",
            dtype=torch.float32,
        )
        projection_matrices = load_calibration_params(args.load_calib, device="cuda").to(torch.float32)
        baseline = baseline_output(method, projection_matrices, image_feats, grid_cfg, num_bins, args.input_height, args.input_width)
        outputs = run_engine(
            engine_path,
            {
                "image_feats": image_feats,
                "projection_matrices": projection_matrices,
            },
            plugin_so=plugin_so,
        )

    candidate = next(iter(outputs.values()))
    metrics = compare_tensors(baseline, candidate)

    if not args.keep_artifacts:
        try:
            onnx_path.unlink()
            engine_path.unlink()
        except FileNotFoundError:
            pass
        try:
            artifacts_dir.rmdir()
        except OSError:
            pass

    del baseline
    del candidate
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "method": "Tensorized Sampling-VT(TRT FP32)" if method == "sampling_vt" else "FlashBEV(TRT FP32)",
        "num_height_bins": num_bins,
        "max_abs_diff": metrics["max_abs_diff"],
        "mean_abs_diff": metrics["mean_abs_diff"],
        "max_relative_error": metrics["max_relative_error"],
        "mean_relative_error": metrics["mean_relative_error"],
        "mse": metrics["mse"],
    }


def main() -> None:
    global args
    args = parse_args()
    grid_cfg = load_grid_config()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    methods = []
    if args.methods in {"all", "sampling_vt"}:
        methods.append("sampling_vt")
    if args.methods in {"all", "flashbev"}:
        methods.append("flashbev")

    results = []
    for num_bins in args.num_height_bins:
        for method in methods:
            results.append(verify_one(method, num_bins, grid_cfg, args))

    payload = {
        "config": {
            "load_calib": args.load_calib,
            "num_height_bins": [int(v) for v in args.num_height_bins],
            "methods": args.methods,
            "precision": args.precision,
            "builder_optimization_level": args.builder_optimization_level,
            "seed": args.seed,
        },
        "results": results,
    }
    args.output_json.write_text(json.dumps(payload, indent=2))

    print("\nMax-error verification")
    print("=" * 80)
    for row in results:
        print(
            f"{row['method']} Z={row['num_height_bins']}: "
            f"max_abs_diff={row['max_abs_diff']:.6e}, "
            f"mean_abs_diff={row['mean_abs_diff']:.6e}, "
            f"max_rel_err={row['max_relative_error']:.6e}"
        )
    print(f"\nSaved {args.output_json}")


if __name__ == "__main__":
    main()
