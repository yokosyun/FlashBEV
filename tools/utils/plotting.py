from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt


def setup_output_directory() -> Path:
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    return outputs_dir


def get_plot_paths(
    plot_output: str,
    default_plot_name: str,
    latency_plot_name: str,
    outputs_dir: Path,
) -> Tuple[str, str]:
    if plot_output:
        plot_path = plot_output if "/" in plot_output or "\\" in plot_output else str(outputs_dir / plot_output)
        latency_plot_path = plot_path.replace("memory", "latency")
    else:
        plot_path = str(outputs_dir / default_plot_name)
        latency_plot_path = str(outputs_dir / latency_plot_name)
    
    return plot_path, latency_plot_path


def plot_memory_vs_x(
    memory_data: Dict,
    x_axis_label: str,
    plot_title: str,
    plot_output: str,
    has_height_bins_exp: bool,
    has_channels_exp: bool = False,
):
    print(f"Generating memory plot: {plot_output}...")
    plt.figure(figsize=(10, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    markers = ['o', 's', '^', 'D', 'v', 'p']
    
    all_x_values = set()
    for data in memory_data.values():
        if len(data[x_axis_label]) > 0:
            all_x_values.update(data[x_axis_label])
    all_x_values = sorted(all_x_values)
    
    has_multiple_runs = any("individual_runs" in data for data in memory_data.values())
    
    for idx, (method_name, data) in enumerate(memory_data.items()):
        if len(data[x_axis_label]) > 0:
            x_values = data[x_axis_label]
            memory_mb = data["memory_mb"]
            memory_gb = [mb / 1024.0 for mb in memory_mb]
            sorted_pairs = sorted(zip(x_values, memory_gb))
            x_sorted, memory_sorted = zip(*sorted_pairs)
            
            if has_multiple_runs and "memory_std" in data and len(data["memory_std"]) > 0:
                memory_std_mb = data["memory_std"]
                memory_std_gb = [mb / 1024.0 for mb in memory_std_mb]
                sorted_std_pairs = sorted(zip(x_values, memory_std_gb))
                _, memory_std_sorted = zip(*sorted_std_pairs)
                
                plt.errorbar(
                    x_sorted, memory_sorted, yerr=memory_std_sorted,
                    marker=markers[idx % len(markers)],
                    label=method_name,
                    linewidth=2,
                    markersize=8,
                    color=colors[idx % len(colors)],
                    capsize=4,
                    capthick=1.5,
                    elinewidth=1.5
                )
                
                if "individual_runs" in data and len(data["individual_runs"]) == len(x_values):
                    for x_val_idx, x_val in enumerate(x_sorted):
                        if x_val_idx < len(data["individual_runs"]) and data["individual_runs"][x_val_idx]:
                            run_memory_mb = [r["peak_memory_allocated_mb"] for r in data["individual_runs"][x_val_idx]]
                            run_memory_gb = [mb / 1024.0 for mb in run_memory_mb]
                            plt.scatter(
                                [x_val] * len(run_memory_gb), run_memory_gb,
                                alpha=0.3,
                                s=20,
                                color=colors[idx % len(colors)],
                                edgecolors='none',
                                zorder=0
                            )
            else:
                plt.plot(
                    x_sorted, memory_sorted,
                    marker=markers[idx % len(markers)],
                    label=method_name,
                    linewidth=2,
                    markersize=8,
                    color=colors[idx % len(colors)]
                )
    
    if has_height_bins_exp:
        xlabel = "Number of Height Bins (Z)"
    elif has_channels_exp:
        xlabel = "Number of Channels (C)"
    else:
        xlabel = "Num Cameras"
    
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel("Peak GPU Memory (GB)", fontsize=12)
    plt.title(plot_title, fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3, which='both')
    if len(all_x_values) > 0:
        plt.xticks(all_x_values)
    plt.tight_layout()
    save_kw = dict(dpi=300, bbox_inches='tight', format='pdf')
    plt.savefig(plot_output, **save_kw)
    plt.close()
    print(f"  ✓ Saved plot to {plot_output}")
    print()


def plot_latency_vs_x(
    memory_data: Dict,
    x_axis_label: str,
    latency_plot_title: str,
    latency_plot_output: str,
    has_height_bins_exp: bool,
    has_channels_exp: bool = False,
):
    print(f"Generating latency plot: {latency_plot_output}...")
    plt.figure(figsize=(10, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    markers = ['o', 's', '^', 'D', 'v', 'p']
    
    all_x_values = set()
    for data in memory_data.values():
        if len(data[x_axis_label]) > 0:
            all_x_values.update(data[x_axis_label])
    all_x_values = sorted(all_x_values)
    
    has_multiple_runs = any("individual_runs" in data for data in memory_data.values())
    
    for idx, (method_name, data) in enumerate(memory_data.items()):
        if len(data[x_axis_label]) > 0:
            x_values = data[x_axis_label]
            latency = data["latency_ms"]
            sorted_pairs = sorted(zip(x_values, latency))
            x_sorted, latency_sorted = zip(*sorted_pairs)
            
            if has_multiple_runs and "latency_std" in data and len(data["latency_std"]) > 0:
                latency_std = data["latency_std"]
                sorted_std_pairs = sorted(zip(x_values, latency_std))
                _, latency_std_sorted = zip(*sorted_std_pairs)
                
                plt.errorbar(
                    x_sorted, latency_sorted, yerr=latency_std_sorted,
                    marker=markers[idx % len(markers)],
                    label=method_name,
                    linewidth=2,
                    markersize=8,
                    color=colors[idx % len(colors)],
                    capsize=4,
                    capthick=1.5,
                    elinewidth=1.5
                )
                
                if "individual_runs" in data and len(data["individual_runs"]) == len(x_values):
                    for x_val_idx, x_val in enumerate(x_sorted):
                        if x_val_idx < len(data["individual_runs"]) and data["individual_runs"][x_val_idx]:
                            run_latency = [r["latency_mean_ms"] for r in data["individual_runs"][x_val_idx]]
                            plt.scatter(
                                [x_val] * len(run_latency), run_latency,
                                alpha=0.3,
                                s=20,
                                color=colors[idx % len(colors)],
                                edgecolors='none',  
                                zorder=0
                            )
            else:
                plt.plot(
                    x_sorted, latency_sorted,
                    marker=markers[idx % len(markers)],
                    label=method_name,
                    linewidth=2,
                    markersize=8,
                    color=colors[idx % len(colors)]
                )
    
    if has_height_bins_exp:
        xlabel = "Number of Height Bins (Z)"
    elif has_channels_exp:
        xlabel = "Number of Channels (C)"
    else:
        xlabel = "Num Cameras"
    
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel("Latency (ms)", fontsize=12)
    plt.title(latency_plot_title, fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    if len(all_x_values) > 0:
        plt.xticks(all_x_values)
    plt.tight_layout()
    save_kw = dict(dpi=300, bbox_inches='tight', format='pdf')
    plt.savefig(latency_plot_output, **save_kw)
    plt.close()
    print(f"  ✓ Saved plot to {latency_plot_output}")
    print()


def plot_memory_and_latency_vs_x(
    memory_data: Dict,
    x_axis_label: str,
    combined_plot_output: str,
    x_axis_title: str = "Number of Height Bins (Z)",
):
    """Generate one figure with two side-by-side panels: memory (left) and latency (right) vs x."""
    print(f"Generating combined memory+latency plot: {combined_plot_output}...")
    fig, (ax_mem, ax_lat) = plt.subplots(1, 2, figsize=(10, 4))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    markers = ['o', 's', '^', 'D', 'v', 'p']

    all_x_values = set()
    for data in memory_data.values():
        if len(data[x_axis_label]) > 0:
            all_x_values.update(data[x_axis_label])
    all_x_values = sorted(all_x_values)

    for idx, (method_name, data) in enumerate(memory_data.items()):
        if len(data[x_axis_label]) == 0:
            continue
        x_values = data[x_axis_label]
        # Left: memory (GB)
        memory_gb = [mb / 1024.0 for mb in data["memory_mb"]]
        sorted_pairs = sorted(zip(x_values, memory_gb))
        x_sorted, mem_sorted = zip(*sorted_pairs)
        ax_mem.plot(
            x_sorted, mem_sorted,
            marker=markers[idx % len(markers)],
            label=method_name,
            linewidth=2,
            markersize=6,
            color=colors[idx % len(colors)],
        )
        # Right: latency (ms)
        latency = data["latency_ms"]
        sorted_pairs = sorted(zip(x_values, latency))
        x_sorted, lat_sorted = zip(*sorted_pairs)
        ax_lat.plot(
            x_sorted, lat_sorted,
            marker=markers[idx % len(markers)],
            label=method_name,
            linewidth=2,
            markersize=6,
            color=colors[idx % len(colors)],
        )

    ax_mem.set_xlabel(x_axis_title, fontsize=11)
    ax_mem.set_ylabel("Peak GPU Memory (GB)", fontsize=11)
    ax_mem.set_title("(a) Peak GPU Memory", fontsize=12, fontweight='bold')
    ax_mem.legend(loc='best', fontsize=9)
    ax_mem.grid(True, alpha=0.3)
    if len(all_x_values) > 0:
        ax_mem.set_xticks(all_x_values)

    ax_lat.set_xlabel(x_axis_title, fontsize=11)
    ax_lat.set_ylabel("Latency (ms)", fontsize=11)
    ax_lat.set_title("(b) Inference Latency", fontsize=12, fontweight='bold')
    ax_lat.legend(loc='best', fontsize=9)
    ax_lat.grid(True, alpha=0.3)
    if len(all_x_values) > 0:
        ax_lat.set_xticks(all_x_values)

    plt.tight_layout()
    save_kw = dict(dpi=300, bbox_inches='tight', format='pdf')
    plt.savefig(combined_plot_output, **save_kw)
    plt.close()
    print(f"  ✓ Saved combined plot to {combined_plot_output}")
    print()

