import json
from typing import Dict, List

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from tabulate import tabulate

from utils.data_utils import load_calibration_params
from utils.seed import set_seed
from flashbev import SamplingVT

def compute_difference_metrics(
    baseline: torch.Tensor,
    target: torch.Tensor,
) -> Dict[str, float]:
    """Compute various difference metrics between baseline and target tensors."""
    with torch.no_grad():
        diff = target - baseline
        
        mse = torch.mean(diff ** 2).item()
        mae = torch.mean(torch.abs(diff)).item()
        max_diff = torch.max(torch.abs(diff)).item()
        min_diff = torch.min(torch.abs(diff)).item()
        mean_diff = torch.mean(diff).item()
        std_diff = torch.std(diff).item()
        
        baseline_norm = torch.norm(baseline).item()
        target_norm = torch.norm(target).item()
        
        abs_baseline = torch.abs(baseline)
        abs_diff = torch.abs(diff)
        eps = 1e-8
        
        elementwise_relative_error = abs_diff / torch.clamp(abs_baseline, min=eps)
        
        max_relative_error = torch.max(elementwise_relative_error).item()
        mean_relative_error = torch.mean(elementwise_relative_error).item()
        
        baseline_flat = baseline.flatten()
        target_flat = target.flatten()
        
        if baseline_norm > 1e-8 and target_norm > 1e-8:
            cosine_sim = torch.nn.functional.cosine_similarity(
                baseline_flat.unsqueeze(0),
                target_flat.unsqueeze(0)
            ).item()
        else:
            cosine_sim = 1.0 if baseline_norm < 1e-8 and target_norm < 1e-8 else 0.0
        
        metrics = {
            "mse": mse,
            "mae": mae,
            "max_abs_diff": max_diff,
            "min_abs_diff": min_diff,
            "mean_diff": mean_diff,
            "std_diff": std_diff,
            "max_relative_error": max_relative_error,
            "mean_relative_error": mean_relative_error,
            "cosine_similarity": cosine_sim,
        }
        
        return metrics


def compare_two_methods(
    method1_output: torch.Tensor,
    method2_output: torch.Tensor,
    method1_name: str = "Method 1",
    method2_name: str = "Method 2",
    tolerance_mse: float = 1e-6,
    tolerance_mae: float = 1e-5,
    tolerance_mean_relative: float = 1e-3,
) -> Dict:
    """Compare two methods with focused metrics and pass/fail assessment.
    
    Args:
        method1_output: Output tensor from first method
        method2_output: Output tensor from second method
        method1_name: Name of first method
        method2_name: Name of second method
        tolerance_mse: Tolerance for MSE (default: 1e-6)
        tolerance_mae: Tolerance for MAE (default: 1e-5)
        tolerance_mean_relative: Tolerance for mean relative error (default: 1e-3)
    
    Returns:
        Dictionary with metrics and pass/fail status
    """
    if method1_output.shape != method2_output.shape:
        return {
            "error": f"Shape mismatch: {method1_output.shape} vs {method2_output.shape}",
            "match": False,
        }
    
    metrics = compute_difference_metrics(method1_output, method2_output)
    
    mse_pass = metrics["mse"] < tolerance_mse
    mae_pass = metrics["mae"] < tolerance_mae
    mean_relative_pass = metrics["mean_relative_error"] < tolerance_mean_relative
    cosine_pass = metrics["cosine_similarity"] > 0.9999
    
    overall_match = mse_pass and mae_pass and mean_relative_pass and cosine_pass
    
    comparison = {
        "method1": method1_name,
        "method2": method2_name,
        "metrics": metrics,
        "tolerances": {
            "mse": tolerance_mse,
            "mae": tolerance_mae,
            "mean_relative_error": tolerance_mean_relative,
            "cosine_similarity": 0.9999,
        },
        "pass_fail": {
            "mse": mse_pass,
            "mae": mae_pass,
            "mean_relative_error": mean_relative_pass,
            "cosine_similarity": cosine_pass,
        },
        "overall_match": overall_match,
    }
    
    return comparison


def print_two_method_comparison(comparison: Dict):
    """Print a focused comparison table for two methods."""
    if "error" in comparison:
        print(f"\n❌ Error: {comparison['error']}")
        return
    
    print("\n" + "=" * 80)
    print("Two-Method Comparison")
    print("=" * 80)
    print(f"Method 1: {comparison['method1']}")
    print(f"Method 2: {comparison['method2']}\n")
    
    metrics = comparison["metrics"]
    pass_fail = comparison["pass_fail"]
    tolerances = comparison["tolerances"]
    
    table_data = [
        ["Metric", "Value", "Tolerance", "Status"],
        ["MSE", f"{metrics['mse']:.6e}", f"< {tolerances['mse']:.6e}", 
         "✓ PASS" if pass_fail["mse"] else "✗ FAIL"],
        ["MAE", f"{metrics['mae']:.6e}", f"< {tolerances['mae']:.6e}", 
         "✓ PASS" if pass_fail["mae"] else "✗ FAIL"],
        ["Mean Relative Error", f"{metrics['mean_relative_error']:.6e}", f"< {tolerances['mean_relative_error']:.6e}", 
         "✓ PASS" if pass_fail["mean_relative_error"] else "✗ FAIL"],
        ["Max Relative Error", f"{metrics['max_relative_error']:.6e}", "- (info only)", "-"],
        ["Cosine Similarity", f"{metrics['cosine_similarity']:.6f}", f"> {tolerances['cosine_similarity']:.4f}", 
         "✓ PASS" if pass_fail["cosine_similarity"] else "✗ FAIL"],
        ["Max Abs Diff", f"{metrics['max_abs_diff']:.6e}", "-", "-"],
        ["Mean Diff", f"{metrics['mean_diff']:.6e}", "-", "-"],
        ["Std Diff", f"{metrics['std_diff']:.6e}", "-", "-"],
    ]
    
    print(tabulate(table_data, headers="firstrow", tablefmt="grid"))
    
    print(f"\n{'=' * 80}")
    if comparison["overall_match"]:
        print("✅ OVERALL: Methods MATCH within tolerances")
    else:
        print("❌ OVERALL: Methods DO NOT MATCH within tolerances")
    print("=" * 80)


def evaluate_methods(
    methods: List[Dict],
    projection_matrices: torch.Tensor,
    img_feat: torch.Tensor,
    grid_config: Dict,
    image_height: int,
    image_width: int,
    device: str = "cuda",
    seed: int = 42,
) -> Dict:
    """Evaluate all methods and compare outputs against baseline."""
    if not methods:
        raise ValueError("No methods specified in config!")
    
    baseline_name = methods[0]["name"]
    baseline_output = None
    
    results = {}
    
    print("\n" + "=" * 80)
    print("Evaluating Output Differences")
    print("=" * 80)
    print(f"Baseline: {baseline_name}")
    
    for method_config in methods:
        method_name = method_config["name"]
        print(f"Processing {method_name}...")
        
        try:
            set_seed(seed)
            transformer = SamplingVT(
                grid_x=grid_config["x"],
                grid_y=grid_config["y"],
                grid_z=grid_config["z"],
                image_height=image_height,
                image_width=image_width,
                fuse_projection=method_config.get("fuse_projection", False),
            ).to(device)
            transformer.eval()
            
            with torch.no_grad():
                bev_feat = transformer(projection_matrices, img_feat)
     
            if method_name == baseline_name:
                baseline_output = bev_feat
                results[method_name] = {
                    "output": bev_feat,
                    "transformer": transformer,
                    "metrics": None,
                }
                print(f"  ✓ Baseline output captured: {bev_feat.shape}")
            else:
                if baseline_output is None:
                    raise ValueError(f"Baseline ({baseline_name}) must be processed first!")
                
                if bev_feat.shape != baseline_output.shape:
                    print(f"  ⚠ Warning: Shape mismatch! Baseline: {baseline_output.shape}, {method_name}: {bev_feat.shape}")
                    results[method_name] = {
                        "output": bev_feat,
                        "transformer": transformer,
                        "metrics": {"error": "Shape mismatch"},
                    }
                else:
                    metrics = compute_difference_metrics(baseline_output, bev_feat)
                    results[method_name] = {
                        "output": bev_feat,
                        "transformer": transformer,
                        "metrics": metrics,
                    }
                    print(f"  ✓ Output captured: {bev_feat.shape}")
                    print(f"    MSE: {metrics['mse']:.6e}, MAE: {metrics['mae']:.6e}")
                    print(f"    Cosine Similarity: {metrics['cosine_similarity']:.6f}")
        
        except Exception as e:
            print(f"  ✗ Error processing {method_name}: {e}")
            import traceback
            traceback.print_exc()
            results[method_name] = {
                "output": None,
                "transformer": None,
                "metrics": {"error": str(e)},
            }
    
    return results, baseline_name


def print_results_table(results: Dict, baseline_name: str):
    """Print results in a formatted table."""
    print("\n" + "=" * 80)
    print("Output Difference Results")
    print("=" * 80)
    print(f"Baseline: {baseline_name}\n")
    
    table_data = []
    headers = ["Method", "MSE", "MAE", "Max Abs Diff", "Mean Diff", "Std Diff", 
               "Max Rel Error", "Mean Rel Error", "Cosine Sim"]
    
    for method_name, result in results.items():
        if method_name == baseline_name:
            table_data.append([method_name, "BASELINE", "-", "-", "-", "-", "-", "-", "-"])
        elif result["metrics"] is None or "error" in result["metrics"]:
            error_msg = result["metrics"].get("error", "Unknown error") if result["metrics"] else "No metrics"
            table_data.append([method_name, f"ERROR: {error_msg}", "-", "-", "-", "-", "-", "-", "-"])
        else:
            metrics = result["metrics"]
            table_data.append([
                method_name,
                f"{metrics['mse']:.6e}",
                f"{metrics['mae']:.6e}",
                f"{metrics['max_abs_diff']:.6e}",
                f"{metrics['mean_diff']:.6e}",
                f"{metrics['std_diff']:.6e}",
                f"{metrics['max_relative_error']:.6e}",
                f"{metrics['mean_relative_error']:.6e}",
                f"{metrics['cosine_similarity']:.6f}",
            ])
    
    print(tabulate(table_data, headers=headers, tablefmt="grid"))


def save_results_json(results: Dict, baseline_name: str, output_path: str):
    json_results = {
        "baseline": baseline_name,
        "methods": {}
    }
    
    for method_name, result in results.items():
        if method_name == baseline_name:
            json_results["methods"][method_name] = {
                "is_baseline": True,
                "output_shape": list(result["output"].shape) if result["output"] is not None else None,
            }
        else:
            json_results["methods"][method_name] = {
                "is_baseline": False,
                "output_shape": list(result["output"].shape) if result["output"] is not None else None,
                "metrics": result["metrics"],
            }
    
    with open(output_path, "w") as f:
        json.dump(json_results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")


def evaluate_gradient_differences(
    method1_config: Dict,
    method2_config: Dict,
    projection_matrices: torch.Tensor,
    grid_config: Dict,
    batch_size: int,
    num_cameras: int,
    in_channels: int,
    feature_h: int,
    feature_w: int,
    image_height: int,
    image_width: int,
    device: str = "cuda",
    seed: int = 42,
) -> Dict:
    set_seed(seed)
    img_feat = torch.randn(
        batch_size,
        num_cameras,
        in_channels,
        feature_h,
        feature_w,
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    transformer1 = SamplingVT(
        grid_x=grid_config["x"],
        grid_y=grid_config["y"],
        grid_z=grid_config["z"],
        image_height=image_height,
        image_width=image_width,
        fuse_projection=method1_config.get("fuse_projection", False),
    ).to(device)
    transformer2 = SamplingVT(
        grid_x=grid_config["x"],
        grid_y=grid_config["y"],
        grid_z=grid_config["z"],
        image_height=image_height,
        image_width=image_width,
        fuse_projection=method2_config.get("fuse_projection", False),
    ).to(device)
    transformer1.eval()
    transformer2.eval()
    out1 = transformer1(projection_matrices, img_feat)
    loss1 = out1.sum()
    loss1.backward()
    if device == "cuda":
        torch.cuda.synchronize()
    grad_feat1 = img_feat.grad.clone().cpu() if img_feat.grad is not None else None
    img_feat.grad = None
    out2 = transformer2(projection_matrices, img_feat)
    loss2 = out2.sum()
    loss2.backward()
    if device == "cuda":
        torch.cuda.synchronize()
    grad_feat2 = img_feat.grad.clone().cpu() if img_feat.grad is not None else None
    metrics_feat = compute_difference_metrics(grad_feat1, grad_feat2) if (grad_feat1 is not None and grad_feat2 is not None) else None
    return {
        "method1": method1_config.get("name", "Method 1"),
        "method2": method2_config.get("name", "Method 2"),
        "features_pv": metrics_feat,
        "features_pv_none": (grad_feat1 is None, grad_feat2 is None),
    }


def print_gradient_comparison(grad_comparison: Dict, tolerance_mae: float = 1e-4, tolerance_cosine: float = 0.9999):
    print("\n" + "=" * 80)
    print("Gradient Comparison (same inputs, loss = output.sum(), backward)")
    print("=" * 80)
    print(f"Baseline grads: {grad_comparison['method1']}")
    print(f"Compared grads: {grad_comparison['method2']}\n")
    table_data = [
        ["Tensor", "MSE", "MAE", "Max Abs Diff", "Mean Rel Error", "Cosine Sim", "MAE Pass", "Cosine Pass"],
    ]
    for name, key in [("features_pv", "features_pv")]:
        m = grad_comparison.get(key)
        none1, none2 = grad_comparison.get(key + "_none", (False, False))
        if m is None or none1 or none2:
            status = "N/A"
            if none1 and none2:
                status = "no grad (both)"
            elif none1:
                status = "no grad (method1)"
            elif none2:
                status = "no grad (method2)"
            table_data.append([name, "-", "-", "-", "-", "-", "-", status])
            continue
        mae_ok = m["mae"] < tolerance_mae
        cos_ok = m["cosine_similarity"] > tolerance_cosine
        table_data.append([
            name,
            f"{m['mse']:.6e}",
            f"{m['mae']:.6e}",
            f"{m['max_abs_diff']:.6e}",
            f"{m['mean_relative_error']:.6e}",
            f"{m['cosine_similarity']:.6f}",
            "✓" if mae_ok else "✗",
            "✓" if cos_ok else "✗",
        ])
    print(tabulate(table_data, headers="firstrow", tablefmt="grid"))
    feat_ok = False
    if grad_comparison.get("features_pv") is not None:
        feat_ok = grad_comparison["features_pv"]["mae"] < tolerance_mae and grad_comparison["features_pv"]["cosine_similarity"] > tolerance_cosine
    has_feat = grad_comparison.get("features_pv") is not None
    overall = feat_ok if has_feat else False
    if overall:
        print("\n✅ Gradients MATCH within tolerances (MAE < {}, Cosine > {})".format(tolerance_mae, tolerance_cosine))
    else:
        print("\n❌ Gradients DO NOT MATCH within tolerances")
    print("=" * 80)


@hydra.main(version_base=None, config_path="config", config_name="config")
def main(cfg: DictConfig):
    """Main function to evaluate output differences."""
    print("=" * 80)
    print("Output Difference Evaluation")
    print("=" * 80)
    print(f"Config: {OmegaConf.to_yaml(cfg)}")
    
    if not cfg.methods:
        raise ValueError("No methods specified in config.methods!")
        
    grid_config = OmegaConf.to_container(cfg.grid_config, resolve=True)

    projection_matrices = None
    if cfg.load_calib is not None:
        projection_matrices = load_calibration_params(cfg.load_calib, device=cfg.device)


    img_feat = torch.randn(
        cfg.batch_size,
        cfg.num_cameras,
        cfg.in_channels,
        cfg.feature_h,
        cfg.feature_w,
        device=cfg.device,
        dtype=torch.float32,
    )
    
    methods = OmegaConf.to_container(cfg.methods, resolve=True)
    
    results, baseline_name = evaluate_methods(
        methods=methods,
        projection_matrices=projection_matrices,
        img_feat=img_feat,
        grid_config=grid_config,
        image_height=cfg.input_height,
        image_width=cfg.input_width,
        device=cfg.device,
        seed=cfg.seed,
    )
    
    print_results_table(results, baseline_name)
    
    if len(methods) == 2:
        method1_name = methods[0]["name"]
        method2_name = methods[1]["name"]
        
        if method1_name in results and method2_name in results:
            method1_output = results[method1_name]["output"]
            method2_output = results[method2_name]["output"]
            
            if method1_output is not None and method2_output is not None:
                comparison = compare_two_methods(
                    method1_output,
                    method2_output,
                    method1_name,
                    method2_name,
                    tolerance_mse=cfg.get("tolerance_mse", 1e-6),
                    tolerance_mae=cfg.get("tolerance_mae", 1e-5),
                    tolerance_mean_relative=cfg.get("tolerance_mean_relative", 1e-3),
                )
                print_two_method_comparison(comparison)

        print("\n" + "=" * 80)
        print("Evaluating Gradient Differences")
        print("=" * 80)
        try:
            grad_comparison = evaluate_gradient_differences(
                method1_config=methods[0],
                method2_config=methods[1],
                projection_matrices=projection_matrices,
                grid_config=grid_config,
                batch_size=cfg.batch_size,
                num_cameras=cfg.num_cameras,
                in_channels=cfg.in_channels,
                feature_h=cfg.feature_h,
                feature_w=cfg.feature_w,
                image_height=cfg.input_height,
                image_width=cfg.input_width,
                device=cfg.device,
                seed=cfg.seed,
            )
            print_gradient_comparison(
                grad_comparison,
                tolerance_mae=cfg.get("gradient_tolerance_mae", 1e-4),
                tolerance_cosine=cfg.get("gradient_tolerance_cosine", 0.9999),
            )
        except Exception as e:
            print(f"Gradient comparison failed: {e}")
            import traceback
            traceback.print_exc()
    
    if cfg.output_json is not None:
        save_results_json(results, baseline_name, cfg.output_json)


if __name__ == "__main__":
    main()
