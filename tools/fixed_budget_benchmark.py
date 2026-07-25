"""
Fixed-budget benchmark: find max Z or max BEV grid per method under a latency or memory budget (closest within budget).

Usage: run from tools/ or repo root (sys.path is set so profile_latency can be imported).
  uv run python tools/fixed_budget_benchmark.py load_calib=inputs/projection_matrices_nuscenes.json fixed_budget.z=[4,96] fixed_budget.latency_budget_ms=9.18
  uv run python tools/fixed_budget_benchmark.py load_calib=... fixed_budget.grid=[200,1000] fixed_budget.memory_budget_mb=1972
"""

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
from omegaconf import DictConfig, OmegaConf
from tabulate import tabulate

import torch

_tools_dir = Path(__file__).resolve().parent
if str(_tools_dir) not in sys.path:
    sys.path.insert(0, str(_tools_dir))

from utils.data_utils import load_calibration_params
from utils.config_utils import to_list
from utils.grid_utils import (
    grid_config_to_ints,
    copy_grid_with_z,
    copy_grid_with_xy,
)
from profile_latency import run_single_benchmark


def _run_single_safe(
    method_config: Dict,
    cfg: DictConfig,
    grid_config: Dict,
    grid_x: int,
    grid_y: int,
    num_bins: int,
    z_res: float,
    num_cams: int,
    projection_matrices: torch.Tensor,
) -> Optional[Dict[str, Any]]:
    """Run a single benchmark; return None on OOM."""
    try:
        return run_single_benchmark(
            method_config=method_config,
            cfg=cfg,
            grid_config=grid_config,
            grid_x=grid_x,
            grid_y=grid_y,
            image_height=cfg.input_height,
            image_width=cfg.input_width,
            projection_matrices=projection_matrices,
            num_bins=num_bins,
            z_res=z_res,
            num_cams=num_cams,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None


def _get_baseline_method(methods: List[Dict]) -> Optional[Dict]:
    """First method with fuse_projection=false (Tensorized Sampling-VT)."""
    for m in methods:
        if not m.get("fuse_projection", True):
            return m
    return None


def run_baseline_for_budget(
    cfg: DictConfig,
    grid_config: Dict,
    methods: List[Dict],
    projection_matrices: torch.Tensor,
    sweep: str,
    reference_z: int,
    reference_grid: int,
    num_height_bins: int,
    z_range: float,
    num_cams: int,
) -> Tuple[Optional[float], Optional[float]]:
    """Run baseline at reference config; return (latency_mean_ms, peak_memory_mb)."""
    baseline = _get_baseline_method(methods)
    if not baseline:
        return None, None
    if sweep == "z":
        num_bins = reference_z
        z_res = z_range / float(num_bins)
        gx, gy = grid_config_to_ints(grid_config)
        current_grid = copy_grid_with_z(grid_config, z_res)
    else:
        num_bins = num_height_bins
        z_res = z_range / float(num_bins)
        x_span = float(grid_config["x"][1]) - float(grid_config["x"][0])
        y_span = float(grid_config["y"][1]) - float(grid_config["y"][0])
        gx = reference_grid
        gy = reference_grid
        x_res = x_span / gx
        y_res = y_span / gy
        current_grid = copy_grid_with_xy(grid_config, x_res, y_res, z_res)
    result = _run_single_safe(
        baseline, cfg, current_grid, gx, gy,
        num_bins, z_res, num_cams,
        projection_matrices,
    )
    if result is None:
        return None, None
    return result["latency_mean_ms"], result["peak_memory_allocated_mb"]


def run_fixed_budget_z(
    cfg: DictConfig,
    grid_config: Dict,
    methods: List[Dict],
    projection_matrices: torch.Tensor,
    budget_ms: Optional[float],
    budget_mb: Optional[float],
    budget_type: str,
    z_candidates: List[int],
    search_mode: str = "linear",
) -> List[Dict[str, Any]]:
    """Sweep Z; for each method find max Z under latency or memory budget (closest within budget)."""
    grid_x, grid_y = grid_config_to_ints(grid_config)
    if grid_x <= 0 or grid_y <= 0:
        raise ValueError(f"Invalid grid dimensions: grid_x={grid_x}, grid_y={grid_y}")
    z_range = float(grid_config["z"][1]) - float(grid_config["z"][0])
    num_cams = int(cfg.num_cameras)

    sorted_z = sorted(z_candidates)
    budget = budget_ms if budget_type == "latency" else budget_mb

    def metric(result: Dict) -> float:
        if budget_type == "latency":
            return result["latency_mean_ms"]
        return result["peak_memory_allocated_mb"]

    def run_one(method_config: Dict, num_bins: int) -> Optional[Dict]:
        z_res = z_range / float(num_bins)
        current_grid = copy_grid_with_z(grid_config, z_res)
        return _run_single_safe(
            method_config, cfg, current_grid, grid_x, grid_y,
            num_bins, z_res, num_cams,
            projection_matrices,
        )

    summary: List[Dict[str, Any]] = []
    for method_config in methods:
        method_name = method_config["name"]
        best_z: Optional[int] = None
        best_result: Optional[Dict[str, Any]] = None
        oom_at: Optional[int] = None

        if search_mode == "binary" and budget is not None and len(sorted_z) > 0:
            cache: Dict[int, Optional[Dict]] = {}
            lo, hi = 0, len(sorted_z) - 1
            best_idx = -1

            while lo <= hi:
                mid = (lo + hi) // 2
                num_bins = sorted_z[mid]
                if num_bins not in cache:
                    print(f"  {method_name}: z={num_bins}")
                    cache[num_bins] = run_one(method_config, num_bins)
                result = cache[num_bins]
                if result is None:
                    oom_at = num_bins
                    hi = mid - 1
                    continue
                if metric(result) <= budget:
                    best_idx = mid
                    best_z = num_bins
                    best_result = result
                    lo = mid + 1
                else:
                    hi = mid - 1

            if best_idx < 0:
                best_z = None
                best_result = None
        else:
            for num_bins in sorted_z:
                print(f"  {method_name}: z={num_bins}")
                result = run_one(method_config, num_bins)
                if result is None:
                    oom_at = num_bins
                    continue
                if budget is not None and metric(result) <= budget:
                    if best_z is None or num_bins > best_z:
                        best_z = num_bins
                        best_result = result

        if best_result is not None and best_z is not None:
            r = best_result
            summary.append({
                "method": method_name,
                "sweep": "z",
                "best_z": best_z,
                "budget_type": budget_type,
                "latency_budget_ms": budget_ms,
                "memory_budget_mb": budget_mb,
                "latency_mean_ms": r["latency_mean_ms"],
                "latency_std_ms": r["latency_std_ms"],
                "peak_memory_allocated_mb": r["peak_memory_allocated_mb"],
                "peak_memory_reserved_mb": r["peak_memory_reserved_mb"],
                "oom_at_z": oom_at,
            })
        else:
            summary.append({
                "method": method_name,
                "sweep": "z",
                "best_z": 0,
                "budget_type": budget_type,
                "latency_budget_ms": budget_ms,
                "memory_budget_mb": budget_mb,
                "latency_mean_ms": None,
                "latency_std_ms": None,
                "peak_memory_allocated_mb": None,
                "peak_memory_reserved_mb": None,
                "oom_at_z": oom_at,
                "note": "no Z under budget" if oom_at else "no results",
            })
    return summary


def run_fixed_budget_grid(
    cfg: DictConfig,
    grid_config: Dict,
    methods: List[Dict],
    projection_matrices: torch.Tensor,
    budget_ms: Optional[float],
    budget_mb: Optional[float],
    budget_type: str,
    grid_candidates: List[int],
    num_height_bins: int,
    search_mode: str = "linear",
) -> List[Dict[str, Any]]:
    """Sweep square grid (X=Y); for each method find max grid under latency or memory budget (closest within budget)."""
    x_min, x_max = float(grid_config["x"][0]), float(grid_config["x"][1])
    y_min, y_max = float(grid_config["y"][0]), float(grid_config["y"][1])
    z_min, z_max = float(grid_config["z"][0]), float(grid_config["z"][1])
    z_range = z_max - z_min
    z_res = z_range / float(num_height_bins)
    num_cams = int(cfg.num_cameras)
    x_span = x_max - x_min
    y_span = y_max - y_min

    sorted_grid = sorted(grid_candidates)
    budget = budget_ms if budget_type == "latency" else budget_mb

    def metric(result: Dict) -> float:
        if budget_type == "latency":
            return result["latency_mean_ms"]
        return result["peak_memory_allocated_mb"]

    def run_one(method_config: Dict, G: int) -> Optional[Dict]:
        grid_x = G
        grid_y = G
        x_res = x_span / grid_x
        y_res = y_span / grid_y
        current_grid = copy_grid_with_xy(grid_config, x_res, y_res, z_res)
        return _run_single_safe(
            method_config, cfg, current_grid, grid_x, grid_y,
            num_height_bins, z_res, num_cams,
            projection_matrices,
        )

    summary: List[Dict[str, Any]] = []
    for method_config in methods:
        method_name = method_config["name"]
        best_G: Optional[int] = None
        best_result: Optional[Dict[str, Any]] = None
        oom_at: Optional[Tuple[int, int]] = None

        if search_mode == "binary" and budget is not None and len(sorted_grid) > 0:
            cache: Dict[int, Optional[Dict]] = {}
            lo, hi = 0, len(sorted_grid) - 1
            best_idx = -1

            while lo <= hi:
                mid = (lo + hi) // 2
                G = sorted_grid[mid]
                if G not in cache:
                    print(f"  {method_name}: grid={G}")
                    cache[G] = run_one(method_config, G)
                result = cache[G]
                if result is None:
                    oom_at = (G, G)
                    hi = mid - 1
                    continue
                if metric(result) <= budget:
                    best_idx = mid
                    best_G = G
                    best_result = result
                    lo = mid + 1
                else:
                    hi = mid - 1

            if best_idx < 0:
                best_G = None
                best_result = None
        else:
            for G in sorted_grid:
                print(f"  {method_name}: grid={G}")
                result = run_one(method_config, G)
                if result is None:
                    oom_at = (G, G)
                    continue
                if budget is not None and metric(result) <= budget:
                    if best_G is None or G > best_G:
                        best_G = G
                        best_result = result

        if best_result is not None and best_G is not None:
            r = best_result
            summary.append({
                "method": method_name,
                "sweep": "grid",
                "best_grid_x": best_G,
                "best_grid_y": best_G,
                "budget_type": budget_type,
                "latency_budget_ms": budget_ms,
                "memory_budget_mb": budget_mb,
                "latency_mean_ms": r["latency_mean_ms"],
                "latency_std_ms": r["latency_std_ms"],
                "peak_memory_allocated_mb": r["peak_memory_allocated_mb"],
                "peak_memory_reserved_mb": r["peak_memory_reserved_mb"],
                "oom_at_grid": f"{oom_at[0]}x{oom_at[1]}" if oom_at else None,
            })
        else:
            summary.append({
                "method": method_name,
                "sweep": "grid",
                "best_grid_x": 0,
                "best_grid_y": 0,
                "budget_type": budget_type,
                "latency_budget_ms": budget_ms,
                "memory_budget_mb": budget_mb,
                "latency_mean_ms": None,
                "latency_std_ms": None,
                "peak_memory_allocated_mb": None,
                "peak_memory_reserved_mb": None,
                "oom_at_grid": f"{oom_at[0]}x{oom_at[1]}" if oom_at else None,
                "note": "no grid under budget" if oom_at else "no results",
            })
    return summary


def print_summary_table(
    summary_results: List[Dict[str, Any]],
    sweep: str,
    budget_type: str,
    budget_ms: Optional[float],
    budget_mb: Optional[float],
) -> None:
    """Print summary table for Z or grid mode (max under budget)."""
    if sweep == "z":
        budget_str = f"{budget_ms} ms" if budget_type == "latency" else f"{budget_mb} MB"
        headers = ["Method", f"Max Z under {budget_str}", "Latency (ms)", "Peak memory (MB)"]
        rows = []
        for r in summary_results:
            best_z = r.get("best_z", 0)
            if best_z == 0:
                best_str = f"0 ({r.get('note', '')})"
            else:
                best_str = str(best_z)
            lat = r.get("latency_mean_ms")
            lat_str = f"{lat:.2f} ± {r.get('latency_std_ms', 0):.2f}" if lat is not None else "—"
            mem = r.get("peak_memory_allocated_mb")
            mem_str = f"{mem:.2f}" if mem is not None else "—"
            rows.append([r["method"], best_str, lat_str, mem_str])
    else:
        budget_str = f"{budget_ms} ms" if budget_type == "latency" else f"{budget_mb} MB"
        headers = ["Method", f"Max grid under {budget_str}", "Latency (ms)", "Peak memory (MB)"]
        rows = []
        for r in summary_results:
            gx, gy = r.get("best_grid_x", 0), r.get("best_grid_y", 0)
            if gx == 0 and gy == 0:
                best_str = f"0 ({r.get('note', '')})"
            else:
                best_str = f"({gx},{gy})"
            lat = r.get("latency_mean_ms")
            lat_str = f"{lat:.2f} ± {r.get('latency_std_ms', 0):.2f}" if lat is not None else "—"
            mem = r.get("peak_memory_allocated_mb")
            mem_str = f"{mem:.2f}" if mem is not None else "—"
            rows.append([r["method"], best_str, lat_str, mem_str])
    print(tabulate(rows, headers=headers, tablefmt="grid"))


def save_results(
    summary_results: List[Dict[str, Any]],
    cfg: DictConfig,
    grid_config: Dict,
    sweep: str,
    budget_type: str,
    budget_ms: Optional[float],
    budget_mb: Optional[float],
    z_candidates: List[int],
    grid_candidates: List[int],
) -> None:
    """Save summary to CSV and/or JSON."""
    if cfg.get("output_csv"):
        path = cfg.output_csv
        print(f"Saving results to {path}...")
        with open(path, "w", newline="") as f:
            if summary_results:
                writer = csv.DictWriter(f, fieldnames=summary_results[0].keys())
                writer.writeheader()
                writer.writerows(summary_results)
        print("  Saved CSV")

    output_json = cfg.get("output_json")
    if output_json:
        print(f"Saving results to {output_json}...")
        payload = {
            "config": {
                "sweep": sweep,
                "budget_type": budget_type,
                "latency_budget_ms": budget_ms,
                "memory_budget_mb": budget_mb,
                "z_candidates": z_candidates if sweep == "z" else None,
                "grid_candidates": grid_candidates if sweep == "grid" else None,
                "batch_size": cfg.batch_size,
                "num_cameras": cfg.num_cameras,
                "grid_config": grid_config,
                "num_warmup": cfg.num_warmup,
                "num_iterations": cfg.num_iterations,
                "device": cfg.device,
            },
            "results": summary_results,
        }
        with open(output_json, "w") as f:
            json.dump(payload, f, indent=2)
        print("  Saved JSON")


@hydra.main(version_base=None, config_path="config", config_name="config")
def main(cfg: DictConfig) -> None:
    if cfg.get("load_calib") is None:
        raise ValueError(
            "load_calib is required. Example: "
            "uv run python tools/fixed_budget_benchmark.py load_calib=inputs/projection_matrices_nuscenes.json"
        )

    fixed = cfg.get("fixed_budget") or {}
    grid_list = to_list(fixed.get("grid"))
    z_list = to_list(fixed.get("z"))
    z_configured = z_list and len(z_list) >= 2
    grid_configured = grid_list and len(grid_list) >= 2
    if z_configured and grid_configured:
        sweep = "z"
    elif z_configured:
        sweep = "z"
    elif grid_configured:
        sweep = "grid"
    else:
        raise ValueError("Set fixed_budget.z or fixed_budget.grid (e.g. z=[4,48] or grid=[200,800])")

    budget_from_baseline = fixed.get("budget_from_baseline") or False
    budget_ms = cfg.get("latency_budget_ms") or fixed.get("latency_budget_ms")
    budget_ms = float(budget_ms) if budget_ms is not None else None
    memory_budget_mb = fixed.get("memory_budget_mb")
    budget_mb = float(memory_budget_mb) if memory_budget_mb is not None else None

    if budget_ms is not None and budget_mb is not None:
        budget_type = "latency"
        budget_mb = None
    elif budget_ms is not None:
        budget_type = "latency"
    elif budget_mb is not None:
        budget_type = "memory"
    elif budget_from_baseline:
        budget_type = "latency"
    else:
        raise ValueError("Set fixed_budget.latency_budget_ms or fixed_budget.memory_budget_mb or fixed_budget.budget_from_baseline=true")

    if sweep == "z":
        if not z_list or len(z_list) < 2:
            raise ValueError("When sweep=z set fixed_budget.z as [min, max] (e.g. z=[4, 48])")
        z_min_val = int(z_list[0])
        z_max_val = int(z_list[1])
        if z_min_val > z_max_val:
            raise ValueError(f"fixed_budget.z[0] ({z_min_val}) must be <= fixed_budget.z[1] ({z_max_val})")
        z_candidates = list(range(z_min_val, z_max_val + 1))
    else:
        z_candidates = None
    if sweep == "grid":
        if not grid_list or len(grid_list) < 2:
            raise ValueError("When sweep=grid set fixed_budget.grid as [min, max] (e.g. grid=[200, 800])")
        grid_min_val = int(grid_list[0])
        grid_max_val = int(grid_list[1])
        if grid_min_val > grid_max_val:
            raise ValueError(f"fixed_budget.grid[0] ({grid_min_val}) must be <= fixed_budget.grid[1] ({grid_max_val})")
        grid_candidates = list(range(grid_min_val, grid_max_val + 1))
    else:
        grid_candidates = None

    grid_config = OmegaConf.to_container(cfg.grid_config, resolve=True)
    z_range_g = float(grid_config["z"][1]) - float(grid_config["z"][0])
    z_step_g = float(grid_config["z"][2])
    default_reference_z = int(round(z_range_g / z_step_g))
    x_span_g = float(grid_config["x"][1]) - float(grid_config["x"][0])
    x_step_g = float(grid_config["x"][2])
    default_reference_grid = int(round(x_span_g / x_step_g)) if x_step_g else 400
    reference_z = int(fixed.get("reference_z") or default_reference_z)
    reference_grid = int(fixed.get("reference_grid") or default_reference_grid)

    if sweep == "grid":
        if z_list and len(z_list) >= 2:
            fixed_z_grid = int(z_list[1])
        else:
            fixed_z_grid = reference_z
    else:
        fixed_z_grid = None

    num_height_bins = fixed_z_grid if sweep == "grid" else reference_z
    search_mode = str(fixed.get("search") or "linear").lower()
    if search_mode not in ("linear", "binary"):
        raise ValueError(f"fixed_budget.search must be 'linear' or 'binary', got {search_mode}")

    all_methods = list(cfg.methods)
    fixed_methods_cfg = to_list(fixed.get("methods")) if fixed.get("methods") is not None else None
    if fixed_methods_cfg:
        names = set(str(n).strip() for n in fixed_methods_cfg)
        methods = [m for m in all_methods if m.get("name") in names]
        if not methods:
            raise ValueError(f"fixed_budget.methods names {list(names)} not found in config methods")
    else:
        methods = [m for m in all_methods if m.get("fuse_projection", False)]
        if not methods:
            methods = all_methods
    if not methods:
        raise ValueError("No methods to benchmark")

    projection_matrices = load_calibration_params(cfg.load_calib, device=cfg.device)
    z_range = float(grid_config["z"][1]) - float(grid_config["z"][0])
    num_cams = int(cfg.num_cameras)

    # Optional: set budget from baseline run
    if budget_from_baseline:
        print("Running baseline at reference config to get budget...")
        bl_lat, bl_mem = run_baseline_for_budget(
            cfg, grid_config, all_methods, projection_matrices,
            sweep, reference_z, reference_grid, num_height_bins,
            z_range, num_cams,
        )
        if budget_type == "latency" and bl_lat is not None:
            budget_ms = bl_lat
            print(f"  Baseline latency: {budget_ms:.2f} ms → using as latency budget")
        elif budget_type == "memory" and bl_mem is not None:
            budget_mb = bl_mem
            print(f"  Baseline memory: {budget_mb:.2f} MB → using as memory budget")
        else:
            print("  WARNING: baseline run failed or OOM; using explicit budget if set")

    if budget_type == "latency" and budget_ms is None:
        raise ValueError("Set fixed_budget.latency_budget_ms or fixed_budget.budget_from_baseline=true")
    if budget_type == "memory" and budget_mb is None:
        raise ValueError("Set fixed_budget.memory_budget_mb or fixed_budget.budget_from_baseline=true")

    print("\n" + "=" * 80)
    title = "Fixed-budget benchmark"
    if sweep == "z":
        title += " (max Z under budget)"
    else:
        title += " (max grid under budget)"
    print(title)
    print("=" * 80)
    print("Search parameters:")
    print(f"  sweep:        {sweep}")
    print(f"  budget_type:  {budget_type}")
    if budget_type == "latency":
        print(f"  budget:       {budget_ms} ms")
    else:
        print(f"  budget:       {budget_mb} MB")
    if sweep == "z":
        print(f"  z_range:      [{z_candidates[0]}, {z_candidates[-1]}] ({len(z_candidates)} values)")
    else:
        print(f"  grid_range:   [{grid_candidates[0]}, {grid_candidates[-1]}] ({len(grid_candidates)} values)")
        print(f"  fixed_z:      {fixed_z_grid}")
    print(f"  methods:      {[m['name'] for m in methods]}")
    print(f"  search:       {search_mode}")
    print("=" * 80 + "\n")

    if sweep == "z":
        summary_results = run_fixed_budget_z(
            cfg, grid_config, methods, projection_matrices,
            budget_ms, budget_mb, budget_type, z_candidates, search_mode,
        )
    else:
        summary_results = run_fixed_budget_grid(
            cfg, grid_config, methods, projection_matrices,
            budget_ms, budget_mb, budget_type, grid_candidates, num_height_bins, search_mode,
        )

    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    print_summary_table(summary_results, sweep, budget_type, budget_ms, budget_mb)
    print()

    save_results(
        summary_results, cfg, grid_config,
        sweep, budget_type, budget_ms, budget_mb,
        z_candidates, grid_candidates,
    )
    print("\nFixed-budget benchmark complete.")


if __name__ == "__main__":
    main()
