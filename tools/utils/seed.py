"""Reproducibility seeding shared across the benchmark/verify tools."""
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python / NumPy / Torch RNGs and enable deterministic cuDNN."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
