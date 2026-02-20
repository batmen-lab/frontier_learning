# config.py

from dataclasses import dataclass
from typing import List


@dataclass
class ExperimentConfig:
    # -------------------------
    # Data size
    # -------------------------
    n: int = 10000          # sample size per replication
    d: int = 2              # dimension of X
    n_rep: int = 10         # number of replications

    # -------------------------
    # Random seed
    # -------------------------
    base_seed: int = 0

    # -------------------------
    # X distribution
    # X ~ N(x_mean, x_std^2)
    # -------------------------
    x_mean: float = 1.0
    x_std: float = 0.3

    # -------------------------
    # Noise
    # eps ~ N(0, sigma^2)
    # -------------------------
    sigma: float = 0.1

    # -------------------------
    # Label shift values
    # y_hat = y + eta
    # -------------------------
    etas: List[float] = (1.0, 0.5, 0.1)


def get_rep_seeds(cfg: ExperimentConfig):
    """
    Generate a list of seeds for each replication.
    """
    return [cfg.base_seed + i for i in range(cfg.n_rep)]