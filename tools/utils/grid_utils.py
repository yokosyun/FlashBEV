from typing import Dict, List, Tuple


def grid_config_to_ints(grid_config: Dict) -> Tuple[int, int]:
    grid_x = int((float(grid_config["x"][1]) - float(grid_config["x"][0])) / float(grid_config["x"][2]))
    grid_y = int((float(grid_config["y"][1]) - float(grid_config["y"][0])) / float(grid_config["y"][2]))
    return grid_x, grid_y


def grid_config_to_roi_range(grid_config: Dict) -> List[float]:
    return [
        float(grid_config["x"][0]), float(grid_config["x"][1]),
        float(grid_config["y"][0]), float(grid_config["y"][1]),
        float(grid_config["z"][0]), float(grid_config["z"][1]),
    ]


def grid_config_to_z_params(grid_config: Dict) -> Tuple[int, float]:
    z_min, z_max = float(grid_config["z"][0]), float(grid_config["z"][1])
    z_range = z_max - z_min
    z_step = float(grid_config["z"][2])
    num_bins = int(round(z_range / z_step))
    z_res = z_range / float(num_bins)
    return num_bins, z_res


def copy_grid_with_z(grid_config: Dict, z_res: float) -> Dict:
    out = {k: list(v) if isinstance(v, list) else v for k, v in grid_config.items()}
    out["z"] = [float(grid_config["z"][0]), float(grid_config["z"][1]), z_res]
    return out


def copy_grid_with_xy(grid_config: Dict, x_res: float, y_res: float, z_res: float) -> Dict:
    return {
        "x": [float(grid_config["x"][0]), float(grid_config["x"][1]), x_res],
        "y": [float(grid_config["y"][0]), float(grid_config["y"][1]), y_res],
        "z": [float(grid_config["z"][0]), float(grid_config["z"][1]), z_res],
    }
