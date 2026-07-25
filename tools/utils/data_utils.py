import json
from typing import Dict

import torch


def load_calibration_params(input_path: str, device: str = "cuda") -> Dict[str, torch.Tensor]:
    """Load calibration parameters from JSON file."""
    with open(input_path, "r") as f:
        projection_matrices = json.load(f)
    projection_matrices = torch.tensor(projection_matrices, device=device, dtype=torch.float32)
    return projection_matrices
