"""Shared argparse blocks for the ONNX exporter tools."""
from pathlib import Path


def add_flashbev_export_args(parser) -> None:
    """CLI args shared by the FlashBEV and Tensorized Sampling-VT exporters."""
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--load-calib", dest="load_calib", type=str, required=True)
    parser.add_argument("--num-height-bins", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-cameras", type=int, default=6)
    parser.add_argument("--feature-h", type=int, default=56)
    parser.add_argument("--feature-w", type=int, default=100)
    parser.add_argument("--num-channels", type=int, default=128)
    parser.add_argument("--input-height", type=int, default=448)
    parser.add_argument("--input-width", type=int, default=800)
    parser.add_argument("--x-min", type=float, default=-50.0)
    parser.add_argument("--x-max", type=float, default=50.0)
    parser.add_argument("--x-step", type=float, default=0.5)
    parser.add_argument("--y-min", type=float, default=-50.0)
    parser.add_argument("--y-max", type=float, default=50.0)
    parser.add_argument("--y-step", type=float, default=0.5)
    parser.add_argument("--z-min", type=float, default=-5.0)
    parser.add_argument("--z-max", type=float, default=5.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--opset", type=int, default=17)


def add_sca_export_args(parser) -> None:
    """CLI args shared by the FlashSCA and BEVFormerSCA exporters."""
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-cameras", type=int, default=6)
    parser.add_argument("--num-channels", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-levels", type=int, default=2)
    parser.add_argument("--num-points-per-anchor", type=int, default=4)
    parser.add_argument("--num-z-anchors", type=int, default=4)
    parser.add_argument("--grid-x", type=int, default=100)
    parser.add_argument("--grid-y", type=int, default=100)
    parser.add_argument("--input-height", type=int, default=928)
    parser.add_argument("--input-width", type=int, default=1600)
    parser.add_argument("--feat-h0", type=int, default=58)
    parser.add_argument("--feat-w0", type=int, default=100)
    parser.add_argument("--x-min", type=float, default=-50.0)
    parser.add_argument("--x-max", type=float, default=50.0)
    parser.add_argument("--y-min", type=float, default=-50.0)
    parser.add_argument("--y-max", type=float, default=50.0)
    parser.add_argument("--z-min", type=float, default=-3.0)
    parser.add_argument("--z-max", type=float, default=5.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--opset", type=int, default=17)


def grid_config_from_args(args, z_res: float) -> dict:
    """Build the {x, y, z} grid_config dict from CLI args (z uses the given z_res)."""
    return {
        "x": [args.x_min, args.x_max, args.x_step],
        "y": [args.y_min, args.y_max, args.y_step],
        "z": [args.z_min, args.z_max, z_res],
    }
