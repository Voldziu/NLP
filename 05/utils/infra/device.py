"""Device selection and the random seed."""

import random

import numpy as np
import torch


def get_device(prefer: str | None = None) -> torch.device:
    """Returns `cuda`, then `mps` (Mac), and `cpu` as the last resort.

    `prefer` forces a device, e.g. `get_device("cpu")` when debugging.
    """
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Seeds `random`, `numpy` and `torch`."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
