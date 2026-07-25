import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot VT forward (and optional backward) speedup of FlashBEV over "
            "Tensorized Sampling-VT across multiple GPUs.\n\n"
            "Typical usage after collecting per-GPU vt_forward_backward_*.json files:\n"
            "  # Example with three GPUs:\n"
            "  uv run python tools/profile_vt_forward_backward.py \\\n"
            "      load_calib=inputs/projection_matrices_nuscenes.json \\\n"
            "      output_json=outputs/vt_forward_backward_A6000.json\n"
            "  uv run python tools/profile_vt_forward_backward.py \\\n"
            "      load_calib=inputs/projection_matrices_nuscenes.json \\\n"
            "      output_json=outputs/vt_forward_backward_RTX2060.json\n"
            "  uv run python tools/profile_vt_forward_backward.py \\\n"
            "      load_calib=inputs/projection_matrices_nuscenes.json \\\n"
            "      output_json=outputs/vt_forward_backward_RTX4060Ti.json\n"
            "  \n"
            "  # Then generate the cross-GPU speedup figure:\n"
            "  uv run python tools/plot_multigpu_speedup.py \\\n"
            '      --inputs outputs/vt_forward_backward_A6000.json \\\n'
            '               outputs/vt_forward_backward_RTX2060.json \\\n'
            '               outputs/vt_forward_backward_RTX4060Ti.json \\\n'
            "      --output assets/figures/latency_speedup_gpus.pdf"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="List of vt_forward_backward JSON files (one per GPU).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="assets/figures/latency_speedup_gpus.pdf",
        help="Output PDF path for the speedup figure.",
    )
    return parser.parse_args()


def load_speedup_records(paths: List[Path]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Input JSON not found: {path}")
        with path.open("r") as f:
            vt_results: List[Dict[str, Any]] = json.load(f)
        tensorized = next(
            (r for r in vt_results if r.get("method") in ["Tensorized Sampling-VT", "DenseSamplingVT"]),
            None,
        )
        flashbev = next(
            (r for r in vt_results if "FlashBEV" in str(r.get("method", ""))),
            None,
        )
        if tensorized is None or flashbev is None:
            raise ValueError(f"Could not find both methods in {path}")
        fwd_tensorized = float(tensorized["forward_latency_ms"])
        fwd_flash = float(flashbev["forward_latency_ms"])
        bwd_tensorized = float(tensorized.get("backward_latency_ms", 0.0) or 0.0)
        bwd_flash = float(flashbev.get("backward_latency_ms", 0.0) or 0.0)

        speedup: Dict[str, Any] = {
            "gpu": path.stem.replace("vt_forward_backward_", ""),
            "tensorized_forward_ms": fwd_tensorized,
            "flashbev_forward_ms": fwd_flash,
            "speedup_forward": fwd_tensorized / fwd_flash if fwd_flash > 0 else 0.0,
        }
        if bwd_tensorized > 0 and bwd_flash > 0:
            speedup.update(
                {
                    "tensorized_backward_ms": bwd_tensorized,
                    "flashbev_backward_ms": bwd_flash,
                    "speedup_backward": bwd_tensorized / bwd_flash,
                }
            )
        records.append(speedup)

    records_sorted = sorted(records, key=lambda r: str(r.get("gpu", "")))
    return records_sorted


def plot_speedup(
    records: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    gpu_names = [str(r.get("gpu", "")) for r in records]
    fwd_speedups = [float(r.get("speedup_forward", 0.0)) for r in records]
    bwd_speedups = [float(r.get("speedup_backward", 0.0)) for r in records]

    has_backward = any(s > 0 for s in bwd_speedups)

    x = list(range(len(gpu_names)))
    width = 0.35 if has_backward else 0.6

    plt.figure(figsize=(8, 4))
    colors = ["#1f77b4", "#ff7f0e"]

    if has_backward:
        plt.bar(
            [i - width / 2 for i in x],
            fwd_speedups,
            width=width,
            label="Forward",
            color=colors[0],
        )
        plt.bar(
            [i + width / 2 for i in x],
            bwd_speedups,
            width=width,
            label="Backward",
            color=colors[1],
        )
    else:
        plt.bar(x, fwd_speedups, width=width, label="Forward", color=colors[0])

    plt.xticks(x, gpu_names, rotation=20, ha="right")
    plt.ylabel("VT speedup (Tensorized / FlashBEV)")
    plt.xlabel("GPU")
    plt.title("VT speedup across GPUs at SimpleBEV reference config")
    plt.grid(axis="y", alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_kw = dict(dpi=300, bbox_inches="tight", format="pdf")
    plt.savefig(output_path, **save_kw)
    plt.close()


def main() -> None:
    args = parse_args()
    input_paths = [Path(p) for p in args.inputs]
    output_path = Path(args.output)

    records = load_speedup_records(input_paths)
    if not records:
        raise ValueError("No GPU records found from provided inputs")

    plot_speedup(records, output_path)


if __name__ == "__main__":
    main()

