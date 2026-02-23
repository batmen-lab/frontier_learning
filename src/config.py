# config.py

from dataclasses import dataclass
from typing import List
from pathlib import Path


@dataclass
class ExperimentConfig:
    # -------------------------
    # Data size
    # -------------------------
    n: int = 10000          # sample(source) size per replication
    n_target: int = 10000
    d: int = 2              # dimension of X
    n_rep: int = 10         # number of replications



    # -------------------------
    # X distribution
    # X ~ N(x_mean, x_std^2)
    # -------------------------
    x_mean: float = 1.0
    x_std: float = 0.3
    cov_matrix_coeff: float = 0.5

    # -------------------------
    # Noise
    # eps ~ N(0, noise_std^2)
    # -------------------------
    noise_std: float = 0.1

    # -------------------------
    # Label shift values
    # y_hat = y + eta
    # -------------------------
    shift_coefficient: float = 1.5
    eta: float = 0.0

    # -------------------------
    # save path
    # -------------------------
    data_dir : Path = Path("datas")
    result_path : Path = Path("Results")


    frac_train: float = 0.8
    frac_val: float = 0.1
    frac_test: float = 0.1
    





@dataclass
class MLPConfig:
    input_dim: int
    hidden_dim: int = 64
    depth: int = 3
    output_dim: int = 1

    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 256
    epochs: int = 300

    freeze_m_layers: int = 0   