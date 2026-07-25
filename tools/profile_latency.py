"""
Benchmark script for evaluating memory peak and latency of different view transform methods.

Usage (run from tools/ directory so config resolves to tools/config):
    python profile_latency.py

    python profile_latency.py num_height_bins=[8,10,16,20,40]

    python profile_latency.py --config-path=config --config-name=my_config

Or from repo root with config path: python tools/profile_latency.py --config-path=tools/config --config-name=config
Edit config.yaml to customize settings.
"""

import os
os.environ.setdefault("JAXTYPING_DISABLE", "1")  # set before flashbev import; off for clean timing

import csv
import gc
import json
from typing import Dict, List, Optional
import time
import numpy as np

import hydra
from omegaconf import DictConfig, OmegaConf

from utils.data_utils import (
    load_calibration_params,
)
from utils.config_utils import to_list
from utils.grid_utils import (
    grid_config_to_ints,
    copy_grid_with_z,
    copy_grid_with_xy,
)
from utils.memory_utils import GpuMemorySampler
from utils.plotting import (
    get_plot_paths,
    plot_latency_vs_x,
    plot_memory_vs_x,
    plot_memory_and_latency_vs_x,
    setup_output_directory,
)
from flashbev import SamplingVT

from tabulate import tabulate

import torch

def determine_experiment_type(cfg: DictConfig):
    has_height_bins_exp = cfg.num_height_bins is not None
    has_cameras_exp = cfg.num_cameras_list is not None
    _channels_raw = to_list(getattr(cfg, "num_channels_list", None))
    has_channels_exp = len(_channels_raw) > 0
    _grid_raw = to_list(getattr(cfg, "grid_sizes", None))
    has_grid_exp = len(_grid_raw) > 0

    if sum([has_height_bins_exp, has_cameras_exp, has_channels_exp, has_grid_exp]) > 1:
        raise ValueError("Cannot run multiple experiments simultaneously. "
                       "Please specify only one: num_height_bins OR num_cameras_list OR num_channels_list OR grid_sizes")

    z_range = cfg.grid_config.z[1] - cfg.grid_config.z[0]
    z_step = float(cfg.grid_config.z[2])
    default_num_height_bins = int(round(z_range / z_step))

    if not has_height_bins_exp and not has_cameras_exp and not has_channels_exp and not has_grid_exp:
        num_height_bins_list = [default_num_height_bins]
        has_height_bins_exp = True
    elif has_height_bins_exp:
        num_height_bins_list = to_list(cfg.num_height_bins)
    else:
        num_height_bins_list = [default_num_height_bins]

    num_cameras_list = to_list(cfg.num_cameras_list) if has_cameras_exp else [cfg.num_cameras]
    num_channels_list = _channels_raw if has_channels_exp else []
    grid_sizes_list = _grid_raw if has_grid_exp else []

    z_resolutions = [z_range / float(num_bins) for num_bins in num_height_bins_list]

    return {
        "has_height_bins_exp": has_height_bins_exp,
        "has_cameras_exp": has_cameras_exp,
        "has_channels_exp": has_channels_exp,
        "has_grid_exp": has_grid_exp,
        "num_height_bins_list": num_height_bins_list,
        "num_cameras_list": num_cameras_list,
        "num_channels_list": num_channels_list,
        "grid_sizes_list": grid_sizes_list,
        "z_resolutions": z_resolutions,
    }


def benchmark_method(
    transformer: SamplingVT,
    projection_matrices: torch.Tensor,
    img_feat: torch.Tensor,
    num_warmup: int = 10,
    num_iterations: int = 100,
) -> Dict[str, float]:
    """Benchmark a view transform method."""
    sampler = GpuMemorySampler()
    sampler.start()
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = transformer(projection_matrices, img_feat)
    
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    latencies = []
    with torch.no_grad():
        for _ in range(num_iterations):
            torch.cuda.synchronize()
            start_time = time.perf_counter()
            _ = transformer(projection_matrices, img_feat)
            torch.cuda.synchronize()
            end_time = time.perf_counter()
            latency_ms = (end_time - start_time) * 1000.0
            latencies.append(latency_ms)

    peak_memory_allocated_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_memory_reserved_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
    external_memory_sample = sampler.stop()
    
    latencies = np.array(latencies)
    stats = {
        "latency_mean_ms": float(np.mean(latencies)),
        "latency_std_ms": float(np.std(latencies)),
        "latency_min_ms": float(np.min(latencies)),
        "latency_max_ms": float(np.max(latencies)),
        "latency_p50_ms": float(np.percentile(latencies, 50)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "latency_p99_ms": float(np.percentile(latencies, 99)),
        "peak_memory_allocated_mb": float(peak_memory_allocated_mb),
        "peak_memory_reserved_mb": float(peak_memory_reserved_mb),
        "external_gpu_memory_baseline_mb": float(external_memory_sample.baseline_mb),
        "external_gpu_memory_peak_mb": float(external_memory_sample.peak_mb),
        "external_gpu_memory_peak_delta_mb": float(external_memory_sample.peak_delta_mb),
    }
    
    return stats


def benchmark_method_vt_modes(
    transformer: SamplingVT,
    projection_matrices: torch.Tensor,
    img_feat: torch.Tensor,
    num_warmup: int = 10,
    num_iterations: int = 100,
    modes: Optional[List[str]] = None,
) -> Dict[str, float]:
    if modes is None:
        modes = ["forward", "backward", "forward_backward"]
    result = {}
    if "forward" in modes:
        sampler = GpuMemorySampler()
        sampler.start()
        with torch.no_grad():
            for _ in range(num_warmup):
                _ = transformer(projection_matrices, img_feat)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        latencies = []
        with torch.no_grad():
            for _ in range(num_iterations):
                torch.cuda.synchronize()
                start = time.perf_counter()
                _ = transformer(projection_matrices, img_feat)
                torch.cuda.synchronize()
                latencies.append((time.perf_counter() - start) * 1000.0)
        result["latency_mean_ms"] = float(np.mean(latencies))
        result["latency_std_ms"] = float(np.std(latencies))
        result["peak_memory_allocated_mb"] = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        result["peak_memory_reserved_mb"] = float(torch.cuda.max_memory_reserved() / (1024 ** 2))
        external_memory_sample = sampler.stop()
        result["external_gpu_memory_baseline_mb"] = float(external_memory_sample.baseline_mb)
        result["external_gpu_memory_peak_mb"] = float(external_memory_sample.peak_mb)
        result["external_gpu_memory_peak_delta_mb"] = float(external_memory_sample.peak_delta_mb)

    if "backward" in modes:
        img_g = img_feat.detach().clone().requires_grad_(True)
        sampler = GpuMemorySampler()
        sampler.start()
        for _ in range(num_warmup):
            out = transformer(projection_matrices, img_g)
            out.sum().backward()
            img_g.grad = None
            img_g = img_g.detach().clone().requires_grad_(True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        latencies = []
        peak_mems = []
        for _ in range(num_iterations):
            img_g = img_feat.detach().clone().requires_grad_(True)
            out = transformer(projection_matrices, img_g)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            out.sum().backward()
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - start) * 1000.0)
            peak_mems.append(torch.cuda.max_memory_allocated() / (1024 ** 2))
        result["backward_latency_mean_ms"] = float(np.mean(latencies))
        result["backward_latency_std_ms"] = float(np.std(latencies))
        result["backward_peak_memory_allocated_mb"] = float(np.max(peak_mems))
        result["backward_peak_memory_reserved_mb"] = float(torch.cuda.max_memory_reserved() / (1024 ** 2))
        external_memory_sample = sampler.stop()
        result["backward_external_gpu_memory_baseline_mb"] = float(external_memory_sample.baseline_mb)
        result["backward_external_gpu_memory_peak_mb"] = float(external_memory_sample.peak_mb)
        result["backward_external_gpu_memory_peak_delta_mb"] = float(external_memory_sample.peak_delta_mb)

    if "forward_backward" in modes:
        img_g = img_feat.detach().clone().requires_grad_(True)
        sampler = GpuMemorySampler()
        sampler.start()
        for _ in range(num_warmup):
            out = transformer(projection_matrices, img_g)
            out.sum().backward()
            img_g.grad = None
            img_g = img_g.detach().clone().requires_grad_(True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        latencies = []
        peak_mems = []
        for _ in range(num_iterations):
            img_g = img_feat.detach().clone().requires_grad_(True)
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            out = transformer(projection_matrices, img_g)
            out.sum().backward()
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - start) * 1000.0)
            peak_mems.append(torch.cuda.max_memory_allocated() / (1024 ** 2))
        result["fwd_bwd_latency_mean_ms"] = float(np.mean(latencies))
        result["fwd_bwd_latency_std_ms"] = float(np.std(latencies))
        result["fwd_bwd_peak_memory_allocated_mb"] = float(np.max(peak_mems))
        result["fwd_bwd_peak_memory_reserved_mb"] = float(torch.cuda.max_memory_reserved() / (1024 ** 2))
        external_memory_sample = sampler.stop()
        result["fwd_bwd_external_gpu_memory_baseline_mb"] = float(external_memory_sample.baseline_mb)
        result["fwd_bwd_external_gpu_memory_peak_mb"] = float(external_memory_sample.peak_mb)
        result["fwd_bwd_external_gpu_memory_peak_delta_mb"] = float(external_memory_sample.peak_delta_mb)

    return result


def run_single_benchmark(
    method_config: Dict,
    cfg: DictConfig,
    grid_config: Dict,
    grid_x: int,
    grid_y: int,
    image_height: int,
    image_width: int,
    projection_matrices,
    num_bins: int,
    z_res: float,
    num_cams: int,
    num_channels: Optional[int] = None,
):
    """Run a single benchmark for a method."""
    method_name = method_config["name"]
    channels = num_channels if num_channels is not None else cfg.in_channels
            
    img_feat = torch.randn(
        cfg.batch_size,
        cfg.num_cameras,
        channels,
        cfg.feature_h,
        cfg.feature_w,
        device=cfg.device,
        dtype=torch.float32,
    )
    
    transformer = SamplingVT(
        grid_x=grid_config["x"],
        grid_y=grid_config["y"],
        grid_z=grid_config["z"],
        image_height=image_height,
        image_width=image_width,
        fuse_projection=method_config["fuse_projection"],
    )
    
    try:
        stats = benchmark_method(
            transformer=transformer,
            projection_matrices=projection_matrices,
            img_feat=img_feat,
            num_warmup=cfg.num_warmup,
            num_iterations=cfg.num_iterations,
        )
    finally:
        del transformer
        del img_feat
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    print(f"  ✓ Latency: {stats['latency_mean_ms']:.2f} ± {stats['latency_std_ms']:.2f} ms")
    print(f"  ✓ Peak Memory (allocated): {stats['peak_memory_allocated_mb']:.2f} MB")
    print(f"  ✓ Peak Memory (reserved): {stats['peak_memory_reserved_mb']:.2f} MB")
    
    return {
        "method": method_name,
        "num_height_bins": num_bins,
        "num_cameras": num_cams,
        "num_channels": channels,
        "z_resolution": z_res,
        **method_config,
        **stats,
    }


def run_experiment(
    cfg: DictConfig,
    exp_config: Dict,
    grid_config: Dict,
    methods: List[Dict],
    projection_matrices,
):
    """Run the benchmark experiment."""
    grid_x, grid_y = grid_config_to_ints(grid_config)
    if grid_x <= 0 or grid_y <= 0:
        raise ValueError(f"Invalid grid dimensions: grid_x={grid_x}, grid_y={grid_y}. Check grid_config values.")
    
    all_results = []
    memory_data = {method["name"]: {exp_config["x_axis_label"]: [], "memory_mb": [], "latency_ms": []} 
                   for method in methods}
    
    if exp_config["has_height_bins_exp"]:
        values_to_test = exp_config["num_height_bins_list"]
        value_key = "num_height_bins"
    elif exp_config["has_channels_exp"]:
        values_to_test = exp_config["num_channels_list"]
        value_key = "num_channels"
    elif exp_config["has_grid_exp"]:
        values_to_test = exp_config["grid_sizes_list"]
        value_key = "grid_size"
    else:
        values_to_test = exp_config["num_cameras_list"]
        value_key = "num_cameras"

    for idx, value in enumerate(values_to_test):
        if exp_config["has_height_bins_exp"]:
            num_bins = value
            z_res = exp_config["z_resolutions"][idx]
            num_cams = exp_config["num_cameras_list"][0]
            num_channels_val = None
            current_grid_config = copy_grid_with_z(grid_config, z_res)
            iter_grid_x, iter_grid_y = grid_x, grid_y
        elif exp_config["has_channels_exp"]:
            num_channels_val = value
            num_bins = exp_config["num_height_bins_list"][0]
            z_res = exp_config["z_resolutions"][0]
            num_cams = exp_config["num_cameras_list"][0]
            current_grid_config = copy_grid_with_z(grid_config, z_res)
            iter_grid_x, iter_grid_y = grid_x, grid_y
        elif exp_config["has_grid_exp"]:
            N = int(value)
            x_min, x_max = float(grid_config["x"][0]), float(grid_config["x"][1])
            y_min, y_max = float(grid_config["y"][0]), float(grid_config["y"][1])
            x_res = (x_max - x_min) / N
            y_res = (y_max - y_min) / N
            z_res = exp_config["z_resolutions"][0]
            current_grid_config = copy_grid_with_xy(grid_config, x_res, y_res, z_res)
            num_bins = exp_config["num_height_bins_list"][0]
            num_cams = exp_config["num_cameras_list"][0]
            num_channels_val = None
            iter_grid_x, iter_grid_y = N, N
        else:
            num_cams = value
            num_bins = exp_config["num_height_bins_list"][0]
            z_res = exp_config["z_resolutions"][0]
            num_channels_val = None
            current_grid_config = copy_grid_with_z(grid_config, z_res)
            iter_grid_x, iter_grid_y = grid_x, grid_y
        
        print(f"\n{'='*80}")
        print(f"Testing {value_key}: {value}")
        print(f"{'='*80}\n")
        
        
        for method_config in methods:
            method_name = method_config["name"]
            num_runs = cfg.get("num_runs", 1)
            
            if num_runs > 1:
                print(f"Benchmarking {method_name} ({value_key}={value}) - {num_runs} independent runs...")
                run_results = []
                
                for run_idx in range(num_runs):
                    print(f"  Run {run_idx + 1}/{num_runs}...", end=" ", flush=True)
                    result = run_single_benchmark(
                        method_config, cfg, current_grid_config, iter_grid_x, iter_grid_y,
                        cfg.input_height, cfg.input_width, projection_matrices, num_bins, z_res, num_cams,
                        num_channels=num_channels_val,
                    )
                    
                    if result:
                        result["run_id"] = run_idx
                        run_results.append(result)
                        print(f"✓ ({result['latency_mean_ms']:.2f} ms)")
                
                if run_results:
                    aggregated = {
                        "method": method_name,
                        "num_height_bins": num_bins,
                        "num_cameras": num_cams,
                        "z_resolution": z_res,
                        **method_config,
                        "latency_mean_ms": float(np.mean([r["latency_mean_ms"] for r in run_results])),
                        "latency_std_ms": float(np.std([r["latency_mean_ms"] for r in run_results])),
                        "latency_min_ms": float(np.min([r["latency_min_ms"] for r in run_results])),
                        "latency_max_ms": float(np.max([r["latency_max_ms"] for r in run_results])),
                        "latency_p50_ms": float(np.mean([r["latency_p50_ms"] for r in run_results])),
                        "latency_p95_ms": float(np.mean([r["latency_p95_ms"] for r in run_results])),
                        "latency_p99_ms": float(np.mean([r["latency_p99_ms"] for r in run_results])),
                        "peak_memory_allocated_mb": float(np.mean([r["peak_memory_allocated_mb"] for r in run_results])),
                        "peak_memory_reserved_mb": float(np.mean([r["peak_memory_reserved_mb"] for r in run_results])),
                        "memory_std_mb": float(np.std([r["peak_memory_allocated_mb"] for r in run_results])),
                        "num_runs": num_runs,
                        "individual_runs": run_results,
                    }
                    if num_channels_val is not None:
                        aggregated["num_channels"] = num_channels_val
                    if exp_config.get("has_grid_exp"):
                        aggregated["grid_size"] = value
                    
                    all_results.append(aggregated)
                    memory_data[method_name][exp_config["x_axis_label"]].append(value)
                    memory_data[method_name]["memory_mb"].append(aggregated['peak_memory_allocated_mb'])
                    memory_data[method_name]["latency_ms"].append(aggregated['latency_mean_ms'])
                    
                    if num_runs > 1:
                        memory_data[method_name].setdefault("latency_std", []).append(aggregated['latency_std_ms'])
                        memory_data[method_name].setdefault("memory_std", []).append(aggregated['memory_std_mb'])
                        memory_data[method_name].setdefault("individual_runs", []).append(run_results)
                    
                    print(f"  → Aggregated: {aggregated['latency_mean_ms']:.2f} ± {aggregated['latency_std_ms']:.2f} ms")
                    print(f"  → Memory: {aggregated['peak_memory_allocated_mb']:.2f} ± {aggregated['memory_std_mb']:.2f} MB")
            else:
                print(f"Benchmarking {method_name} ({value_key}={value})...")
                
                result = run_single_benchmark(
                    method_config, cfg, current_grid_config, iter_grid_x, iter_grid_y,
                    cfg.input_height, cfg.input_width, projection_matrices, num_bins, z_res, num_cams,
                    num_channels=num_channels_val,
                )
                
                if result:
                    if exp_config.get("has_grid_exp"):
                        result = {**result, "grid_size": value}
                    all_results.append(result)
                    memory_data[method_name][exp_config["x_axis_label"]].append(value)
                    memory_data[method_name]["memory_mb"].append(result['peak_memory_allocated_mb'])
                    memory_data[method_name]["latency_ms"].append(result['latency_mean_ms'])
            
            print()
                    
    return all_results, memory_data, exp_config
                    
                
def print_summary(all_results, exp_config, x_axis_values):
    """Print summary table."""
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    
    if len(x_axis_values) == 1:
        if exp_config["has_height_bins_exp"]:
            current_results = [r for r in all_results if r["num_height_bins"] == x_axis_values[0]]
        elif exp_config["has_channels_exp"]:
            current_results = [r for r in all_results if r.get("num_channels") == x_axis_values[0]]
        elif exp_config.get("has_grid_exp"):
            current_results = [r for r in all_results if r.get("grid_size") == x_axis_values[0]]
        else:
            current_results = [r for r in all_results if r["num_cameras"] == x_axis_values[0]]
        
        table_data = []
        for result in current_results:
            num_runs = result.get("num_runs", 1)
            if num_runs > 1:
                latency_str = f"{result['latency_mean_ms']:.2f} ± {result['latency_std_ms']:.2f} (n={num_runs})"
                memory_str = f"{result['peak_memory_allocated_mb']:.2f} ± {result.get('memory_std_mb', 0):.2f}"
            else:
                latency_str = f"{result['latency_mean_ms']:.2f} ± {result['latency_std_ms']:.2f}"
                memory_str = f"{result['peak_memory_allocated_mb']:.2f}"
            
            table_data.append([
                result["method"],
                latency_str,
                f"{result['latency_p95_ms']:.2f}",
                f"{result['latency_p99_ms']:.2f}",
                memory_str,
                f"{result['peak_memory_reserved_mb']:.2f}",
            ])
        
        headers = ["Method", "Latency (ms)", "P95 (ms)", "P99 (ms)", 
                  "Peak Mem Alloc (MB)", "Peak Mem Resv (MB)"]
        
        print(tabulate(table_data, headers=headers, tablefmt="grid"))
    else:
        print(f"Tested {len(x_axis_values)} values: {x_axis_values}")
        print(f"Total results: {len(all_results)}")
    print()
    

def save_results(all_results, cfg: DictConfig, grid_config: Dict, exp_config: Dict):
    """Save results to CSV/JSON files."""
    if cfg.output_csv:
        print(f"Saving results to {cfg.output_csv}...")
        with open(cfg.output_csv, "w", newline="") as f:
            if len(all_results) > 0:
                writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
                writer.writeheader()
                writer.writerows(all_results)
        print("  ✓ Saved CSV")
    
    output_json = cfg.output_json
    if not output_json and all_results:
        from pathlib import Path
        outputs_dir = Path("outputs")
        outputs_dir.mkdir(exist_ok=True)
        output_json = str(outputs_dir / "benchmark_results.json")
    
    if output_json:
        print(f"Saving results to {output_json}...")
        with open(output_json, "w") as f:
            json.dump({
                "config": {
                    "batch_size": cfg.batch_size,
                    "num_cameras": cfg.num_cameras,
                    "feature_h": cfg.feature_h,
                    "feature_w": cfg.feature_w,
                    "in_channels": cfg.in_channels,
                    "input_height": cfg.input_height,
                    "input_width": cfg.input_width,
                    "downsample": cfg.downsample,
                    "num_warmup": cfg.num_warmup,
                    "num_iterations": cfg.num_iterations,
                    "device": cfg.device,
                    "grid_config": grid_config,
                    "num_height_bins": exp_config["num_height_bins_list"],
                    "num_cameras_list": exp_config["num_cameras_list"] if exp_config["has_cameras_exp"] else None,
                    "num_channels_list": exp_config.get("num_channels_list") if exp_config.get("has_channels_exp") else None,
                    "grid_sizes_list": exp_config.get("grid_sizes_list") if exp_config.get("has_grid_exp") else None,
                    "z_resolutions": exp_config["z_resolutions"],
                    "experiment_type": (
                        "height_bins" if exp_config["has_height_bins_exp"] else
                        "channels" if exp_config.get("has_channels_exp") else
                        "grid" if exp_config.get("has_grid_exp") else "cameras"
                    ),
                },
                "results": all_results,
            }, f, indent=2)
        print("  ✓ Saved JSON")
        print(f"  → Run 'python tools/paper_results.py --results-json {output_json}' to generate paper-ready tables")
    

@hydra.main(version_base=None, config_path="config", config_name="config")
def main(cfg: DictConfig):
    """Main entry point."""
    grid_config = OmegaConf.to_container(cfg.grid_config, resolve=True)
    exp_config = determine_experiment_type(cfg)
    
    exp_type_configs = {
        "height_bins": {
            "x_axis_label": "num_height_bins",
            "plot_title": "Peak GPU Memory vs. Number of Height Bins (Z)",
            "default_plot_name": "memory_vs_num_height_bins.pdf",
            "latency_plot_title": "Inference Latency vs. Number of Height Bins (Z)",
            "latency_plot_name": "latency_vs_num_height_bins.pdf",
            "x_axis_values": exp_config["num_height_bins_list"],
        },
        "cameras": {
            "x_axis_label": "num_cameras",
            "plot_title": "Peak GPU Memory vs Num Cameras",
            "default_plot_name": "memory_vs_num_cameras.pdf",
            "latency_plot_title": "Inference Latency vs Num Cameras",
            "latency_plot_name": "latency_vs_num_cameras.pdf",
            "x_axis_values": exp_config["num_cameras_list"],
        },
        "channels": {
            "x_axis_label": "num_channels",
            "plot_title": "Peak GPU Memory vs. Number of Channels (C)",
            "default_plot_name": "memory_vs_num_channels.pdf",
            "latency_plot_title": "Inference Latency vs. Number of Channels (C)",
            "latency_plot_name": "latency_vs_num_channels.pdf",
            "x_axis_values": exp_config["num_channels_list"],
        },
        "grid": {
            "x_axis_label": "grid_size",
            "plot_title": "Peak GPU Memory vs. BEV Grid Size (X=Y)",
            "default_plot_name": "memory_vs_bev_grid.pdf",
            "latency_plot_title": "Inference Latency vs. BEV Grid Size (X=Y)",
            "latency_plot_name": "latency_vs_bev_grid.pdf",
            "x_axis_values": exp_config["grid_sizes_list"],
        },
    }

    exp_type = "height_bins" if exp_config["has_height_bins_exp"] else (
        "channels" if exp_config["has_channels_exp"] else (
        "grid" if exp_config["has_grid_exp"] else "cameras"))
    exp_config.update(exp_type_configs[exp_type])

    grid_x, grid_y = grid_config_to_ints(grid_config)

    grid_suffix = f"_Z{exp_config['num_height_bins_list'][0]}" if exp_config.get("has_grid_exp") else f"_X{grid_x}Y{grid_y}"
    
    if "default_plot_name" in exp_config:
        base_name = exp_config["default_plot_name"]
        name_parts = base_name.rsplit(".", 1)
        exp_config["default_plot_name"] = f"{name_parts[0]}{grid_suffix}.{name_parts[1]}"
    
    if "latency_plot_name" in exp_config:
        base_name = exp_config["latency_plot_name"]
        name_parts = base_name.rsplit(".", 1)
        exp_config["latency_plot_name"] = f"{name_parts[0]}{grid_suffix}.{name_parts[1]}"
    
    methods = list(cfg.methods)
    
    projection_matrices = load_calibration_params(cfg.load_calib, device=cfg.device)
     
    print("\n" + "=" * 80)
    print("Benchmarking View Transform Methods")
    print("=" * 80)
    print(f"Batch size: {cfg.batch_size}")
    print(f"Feature size: {cfg.feature_h} x {cfg.feature_w}")
    print(f"Input size: {cfg.input_height} x {cfg.input_width}")
    print(f"Grid config: {grid_config}")
    print(f"Warmup iterations: {cfg.num_warmup}")
    print(f"Benchmark iterations: {cfg.num_iterations}")
    num_runs = cfg.get("num_runs", 1)
    if num_runs > 1:
        print(f"Independent runs: {num_runs} (results will be aggregated)")
    print("=" * 80 + "\n")
    
    all_results, memory_data, exp_config = run_experiment(
        cfg, exp_config, grid_config, methods, projection_matrices
    )
    
    print_summary(all_results, exp_config, exp_config["x_axis_values"])
    
    outputs_dir = setup_output_directory()
    plot_output, latency_plot_output = get_plot_paths(
        cfg.plot_output, exp_config["default_plot_name"],
        exp_config["latency_plot_name"], outputs_dir
    )
    
    if len(exp_config["x_axis_values"]) > 1:
        if exp_config["has_height_bins_exp"]:
            combined_plot_output = plot_output.replace("memory_vs", "memory_and_latency_vs")
            plot_memory_and_latency_vs_x(
                memory_data,
                exp_config["x_axis_label"],
                combined_plot_output,
                x_axis_title=f"Number of Height Bins (Z) (fixed C={cfg.in_channels})",
            )
        elif exp_config.get("has_channels_exp"):
            combined_plot_output = plot_output.replace("memory_vs", "memory_and_latency_vs")
            plot_memory_and_latency_vs_x(
                memory_data,
                exp_config["x_axis_label"],
                combined_plot_output,
                x_axis_title="Number of Channels (C)",
            )
        elif exp_config.get("has_grid_exp"):
            combined_plot_output = plot_output.replace("memory_vs", "memory_and_latency_vs")
            plot_memory_and_latency_vs_x(
                memory_data,
                exp_config["x_axis_label"],
                combined_plot_output,
                x_axis_title=f"BEV grid size (X=Y) (fixed C={cfg.in_channels})",
            )
        else:
            plot_memory_vs_x(
                memory_data, exp_config["x_axis_label"], exp_config["plot_title"],
                plot_output, exp_config["has_height_bins_exp"],
                exp_config.get("has_channels_exp", False),
            )
            plot_latency_vs_x(
                memory_data, exp_config["x_axis_label"], exp_config["latency_plot_title"],
                latency_plot_output, exp_config["has_height_bins_exp"],
                exp_config.get("has_channels_exp", False),
            )
    
    save_results(all_results, cfg, grid_config, exp_config)
    
    print("\nBenchmark complete!")


if __name__ == "__main__":
    main()
