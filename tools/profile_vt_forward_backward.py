"""
VT-level forward, backward, and forward+backward latency and peak memory.
Produces one table and JSON for experiments.tex (reference config only).

Usage: run from tools/ (e.g. cd tools && python profile_vt_forward_backward.py ...)
or from repo root with config path so tools/config is found.
  uv run python tools/profile_vt_forward_backward.py load_calib=inputs/projection_matrices_nuscenes.json grid_config.x="[-50.0,50.0,0.5]" grid_config.y="[-50.0,50.0,0.5]" grid_config.z="[-5.0,5.0,1.25]"
"""

import os
os.environ.setdefault("JAXTYPING_DISABLE", "1")  # set before flashbev import; off for clean timing

import json
import subprocess
import sys
import gc
from pathlib import Path
from typing import Any, Dict, List

import hydra
from omegaconf import DictConfig, OmegaConf
from tabulate import tabulate

import torch

_tools_dir = Path(__file__).resolve().parent
if str(_tools_dir) not in sys.path:
    sys.path.insert(0, str(_tools_dir))

from utils.data_utils import load_calibration_params
from utils.grid_utils import grid_config_to_ints, grid_config_to_z_params, copy_grid_with_z
from flashbev import SamplingVT
from profile_latency import benchmark_method_vt_modes


def run_vt_forward_backward(cfg: DictConfig, method_index: Any = None) -> List[Dict[str, Any]]:
    if cfg.load_calib is None:
        raise ValueError("load_calib is required")
    try:
        from hydra.utils import get_original_cwd
        cwd = Path(get_original_cwd())
    except Exception:
        cwd = Path.cwd()
    calib_path = str(cfg.load_calib)
    if not os.path.isabs(calib_path):
        calib_path = str(cwd / calib_path)
    grid_config = OmegaConf.to_container(cfg.grid_config, resolve=True)
    num_bins, z_res = grid_config_to_z_params(grid_config)
    grid_x, grid_y = grid_config_to_ints(grid_config)
    if grid_x <= 0 or grid_y <= 0:
        raise ValueError(f"Invalid grid: grid_x={grid_x}, grid_y={grid_y}")
    projection_matrices = load_calibration_params(calib_path, device=cfg.device)
    methods = list(cfg.methods)
    if not methods:
        raise ValueError("No methods to benchmark")
    if method_index is not None:
        method_index = int(method_index)
        if method_index < 0 or method_index >= len(methods):
            raise ValueError(f"method_index must be 0..{len(methods)-1}")
        methods = [methods[method_index]]

    channels = cfg.in_channels
    device = cfg.device
    batch_size = cfg.batch_size
    num_cams = cfg.num_cameras
    feature_h = cfg.feature_h
    feature_w = cfg.feature_w
    image_height = cfg.input_height
    image_width = cfg.input_width
    num_warmup = cfg.num_warmup
    num_iterations = cfg.num_iterations

    current_grid = copy_grid_with_z(grid_config, z_res)

    results = []
    for method_config in methods:
        name = method_config["name"]
        print(f"\n{name}...")
        row = {"method": name, "grid_x": grid_x, "grid_y": grid_y, "num_height_bins": num_bins}

        def make_transformer_and_inputs():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            img = torch.randn(
                batch_size, num_cams, channels, feature_h, feature_w,
                device=device, dtype=torch.float32,
            )
            tr = SamplingVT(
                grid_x=current_grid["x"],
                grid_y=current_grid["y"],
                grid_z=current_grid["z"],
                image_height=image_height,
                image_width=image_width,
                fuse_projection=method_config["fuse_projection"],
            )
            tr = tr.to(device)
            return tr, img

        for mode_label, modes in [
            ("Forward", ["forward"]),
            ("Backward", ["backward"]),
            ("Forward+Back", ["forward_backward"]),
        ]:
            tr, img = make_transformer_and_inputs()
            try:
                stats = benchmark_method_vt_modes(
                    transformer=tr,
                    projection_matrices=projection_matrices,
                    img_feat=img,
                    num_warmup=num_warmup,
                    num_iterations=num_iterations,
                    modes=modes,
                )
                row.update(stats)
                if modes == ["forward"] and stats.get("latency_mean_ms") is not None:
                    print(f"  Forward:       {stats['latency_mean_ms']:.2f} ± {stats.get('latency_std_ms', 0):.2f} ms, {stats['peak_memory_allocated_mb']:.2f} MB")
                elif modes == ["backward"] and stats.get("backward_latency_mean_ms") is not None:
                    print(f"  Backward:      {stats['backward_latency_mean_ms']:.2f} ± {stats.get('backward_latency_std_ms', 0):.2f} ms, {stats['backward_peak_memory_allocated_mb']:.2f} MB")
                elif modes == ["forward_backward"] and stats.get("fwd_bwd_latency_mean_ms") is not None:
                    print(f"  Forward+Back:  {stats['fwd_bwd_latency_mean_ms']:.2f} ± {stats.get('fwd_bwd_latency_std_ms', 0):.2f} ms, {stats['fwd_bwd_peak_memory_allocated_mb']:.2f} MB")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if modes == ["forward"]:
                    row.update(latency_mean_ms=None, peak_memory_allocated_mb=None)
                elif modes == ["backward"]:
                    row.update(backward_latency_mean_ms=None, backward_peak_memory_allocated_mb=None)
                else:
                    row.update(fwd_bwd_latency_mean_ms=None, fwd_bwd_peak_memory_allocated_mb=None)
                print(f"  {mode_label}: OOM")
            except RuntimeError as e:
                if "CUDA" in str(e) or "cuda" in str(e).lower():
                    if modes == ["forward"]:
                        row.update(latency_mean_ms=None, peak_memory_allocated_mb=None)
                    elif modes == ["backward"]:
                        row.update(backward_latency_mean_ms=None, backward_peak_memory_allocated_mb=None, backward_latency_std_ms=None, backward_peak_memory_reserved_mb=None)
                    else:
                        row.update(fwd_bwd_latency_mean_ms=None, fwd_bwd_peak_memory_allocated_mb=None, fwd_bwd_latency_std_ms=None, fwd_bwd_peak_memory_reserved_mb=None)
                    print(f"  {mode_label}: CUDA error (skipped)")
                    if modes == ["backward"]:
                        row.update(fwd_bwd_latency_mean_ms=None, fwd_bwd_latency_std_ms=None, fwd_bwd_peak_memory_allocated_mb=None, fwd_bwd_peak_memory_reserved_mb=None)
                        print("  Forward+Back: skipped (GPU in error state)")
                        break
                else:
                    raise
            finally:
                del tr, img
                gc.collect()
                try:
                    torch.cuda.empty_cache()
                except RuntimeError:
                    pass

        results.append(row)
    return results


def format_cell(mean_ms: float, std_ms: float, mem_mb: float) -> str:
    if mean_ms is None or mem_mb is None:
        return "OOM"
    return f"{mean_ms:.2f} ± {std_ms:.2f} ms / {mem_mb:.2f} MB"


def save_json(results: List[Dict], path: Path) -> None:
    out = []
    for r in results:
        out.append({
            "method": r["method"],
            "forward_latency_ms": r.get("latency_mean_ms"),
            "forward_latency_std_ms": r.get("latency_std_ms"),
            "forward_mem_mb": r.get("peak_memory_allocated_mb"),
            "backward_latency_ms": r.get("backward_latency_mean_ms"),
            "backward_latency_std_ms": r.get("backward_latency_std_ms"),
            "backward_mem_mb": r.get("backward_peak_memory_allocated_mb"),
            "fwd_bwd_latency_ms": r.get("fwd_bwd_latency_mean_ms"),
            "fwd_bwd_latency_std_ms": r.get("fwd_bwd_latency_std_ms"),
            "fwd_bwd_mem_mb": r.get("fwd_bwd_peak_memory_allocated_mb"),
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {path}")


@hydra.main(version_base=None, config_path="config", config_name="config")
def main(cfg: DictConfig) -> None:
    from hydra.utils import get_original_cwd
    method_index = cfg.get("method_index")
    methods = list(cfg.methods)
    n_methods = len(methods)

    if method_index is not None:
        try:
            idx = int(method_index)
        except (TypeError, ValueError):
            idx = int(OmegaConf.to_container(method_index, resolve=True))
        if idx < 0 or idx >= n_methods:
            raise ValueError(f"method_index must be 0..{n_methods-1}, got {idx}")
        print(f"VT forward/backward benchmark (method {idx}: {methods[idx]['name']})")
        print("=" * 80)
        results = run_vt_forward_backward(cfg, method_index=idx)
        out_dir = Path(get_original_cwd()) / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"vt_fwd_bwd_{idx}.json"
        save_json(results, out_path)
        return

    print("VT forward / backward / forward+backward benchmark (reference config)")
    print("Running each method in a separate process for a fresh CUDA context.")
    print("=" * 80)
    cwd = get_original_cwd()
    argv_base = [a for a in sys.argv[1:] if not a.strip().startswith("method_index=")]
    for i in range(n_methods):
        cmd = [sys.executable, str(Path(__file__).resolve())] + argv_base + [f"method_index={i}"]
        ret = subprocess.run(cmd, cwd=cwd, env=os.environ)
        if ret.returncode != 0:
            raise RuntimeError(f"Subprocess for method {i} ({methods[i]['name']}) exited with {ret.returncode}")
    results = []
    for i in range(n_methods):
        p = Path(cwd) / "outputs" / f"vt_fwd_bwd_{i}.json"
        with open(p) as f:
            part = json.load(f)
        results.extend(part)
        try:
            p.unlink()
        except OSError:
            pass
    results = sorted(results, key=lambda r: (1 if r["method"] == "Tensorized Sampling-VT" else 0))
    table_rows = []
    for r in results:
        table_rows.append([
            r["method"],
            format_cell(
                r.get("latency_mean_ms") or r.get("forward_latency_ms"),
                r.get("latency_std_ms") or r.get("forward_latency_std_ms", 0) or 0,
                r.get("peak_memory_allocated_mb") or r.get("forward_mem_mb"),
            ),
            format_cell(
                r.get("backward_latency_mean_ms") or r.get("backward_latency_ms"),
                r.get("backward_latency_std_ms", 0) or 0,
                r.get("backward_peak_memory_allocated_mb") or r.get("backward_mem_mb"),
            ),
            format_cell(
                r.get("fwd_bwd_latency_mean_ms") or r.get("fwd_bwd_latency_ms"),
                r.get("fwd_bwd_latency_std_ms", 0) or 0,
                r.get("fwd_bwd_peak_memory_allocated_mb") or r.get("fwd_bwd_mem_mb"),
            ),
        ])
    print("\n" + tabulate(
        table_rows,
        headers=["Method", "Forward (ms / MB)", "Backward (ms / MB)", "Forward+Backward (ms / MB)"],
        tablefmt="grid",
    ))
    out_path = Path(get_original_cwd()) / "outputs" / "vt_forward_backward.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
