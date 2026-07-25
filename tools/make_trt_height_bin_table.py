import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a TRT-only height-bin comparison table for latency, memory, and max error."
    )
    parser.add_argument("--flashbev-json", type=Path, required=True)
    parser.add_argument("--sampling-vt-json", type=Path, required=True)
    parser.add_argument(
        "--flashbev-max-error-json",
        type=Path,
        default=None,
        help="Optional verification JSON for FlashBEV TRT vs CUDA max error.",
    )
    parser.add_argument(
        "--sampling-vt-max-error-json",
        type=Path,
        default=None,
        help="Optional verification JSON for Tensorized Sampling-VT TRT vs PyTorch max error.",
    )
    parser.add_argument(
        "--z-values",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of height-bin values to include in the table.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("outputs/trt_height_bin_summary_table.md"),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/trt_height_bin_summary_table.csv"),
    )
    return parser.parse_args()


def load_results(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    return data["results"] if isinstance(data, dict) else data


def load_max_errors(path: Path | None) -> dict[tuple[str, int], float]:
    if path is None:
        return {}
    data = json.loads(path.read_text())
    results = data["results"] if isinstance(data, dict) else data
    lookup: dict[tuple[str, int], float] = {}
    for row in results:
        method = row.get("method", "")
        z = int(row["num_height_bins"])
        lookup[(method, z)] = float(row["max_abs_diff"])
    return lookup


def format_row(result: dict) -> dict[str, str]:
    return {
        "latency_ms": f"{result['latency_mean_ms']:.3f}",
        "external_peak_delta_gb": f"{result['external_gpu_memory_peak_delta_mb'] / 1024.0:.3f}",
    }


def main() -> None:
    args = parse_args()
    flashbev = {row["num_height_bins"]: row for row in load_results(args.flashbev_json)}
    sampling_vt = {row["num_height_bins"]: row for row in load_results(args.sampling_vt_json)}
    flashbev_max_error = load_max_errors(args.flashbev_max_error_json)
    sampling_vt_max_error = load_max_errors(args.sampling_vt_max_error_json)
    z_values = sorted(args.z_values or (set(flashbev) & set(sampling_vt)))

    rows = []
    csv_headers = ["Impl.", "Z", "Latency (ms)", "MemDelta (GB)", "MaxErr"]
    md_lines = [
        "| Impl. | Z | Latency (ms) | MemDelta (GB) | MaxErr |",
        "|---|---:|---:|---:|---:|",
    ]

    for z in z_values:
        tensorized = format_row(sampling_vt[z])
        flash = format_row(flashbev[z])
        tensorized_err = sampling_vt_max_error.get(("Tensorized Sampling-VT(TRT FP32)", z))
        flash_err = flashbev_max_error.get(("FlashBEV(TRT FP32)", z))

        tensorized_row = [
            "Tensorized TRT",
            str(z),
            tensorized["latency_ms"],
            tensorized["external_peak_delta_gb"],
            f"{tensorized_err:.6e}" if tensorized_err is not None else "N/A",
        ]
        flash_row = [
            "FlashBEV TRT",
            str(z),
            flash["latency_ms"],
            flash["external_peak_delta_gb"],
            f"{flash_err:.6e}" if flash_err is not None else "N/A",
        ]
        rows.extend([tensorized_row, flash_row])
        md_lines.append("| " + " | ".join(tensorized_row) + " |")
        md_lines.append("| " + " | ".join(flash_row) + " |")

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(md_lines) + "\n")

    with args.output_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)
        writer.writerows(rows)

    print(f"Saved {args.output_md}")
    print(f"Saved {args.output_csv}")


if __name__ == "__main__":
    main()
