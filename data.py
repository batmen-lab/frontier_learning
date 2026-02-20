# data.py

import numpy as np
from config import ExperimentConfig


def generate_X(cfg: ExperimentConfig, rng: np.random.Generator):
    """
    Generate X ~ N(x_mean, x_std^2)
    Shape: (n, d)
    """
    X = rng.normal(
        loc=cfg.x_mean,
        scale=cfg.x_std,
        size=(cfg.n, cfg.d)
    )
    return X


def f_true(X: np.ndarray):
    """
    True function:
    f(X) = X1^2 + X2^2
    Assumes d >= 2
    """
    return X[:, 0]**2 + X[:, 1]**2


def generate_y(cfg: ExperimentConfig, X: np.ndarray, rng: np.random.Generator):
    """
    y = f(X) + eps
    eps ~ N(0, sigma^2)
    """
    f_val = f_true(X)

    eps = rng.normal(
        loc=0.0,
        scale=cfg.sigma,
        size=cfg.n
    )

    y = f_val + eps
    return y


def make_y_hat(y: np.ndarray, eta: float):
    """
    y_hat = y + eta
    """
    return y + eta


def generate_dataset(cfg: ExperimentConfig, seed: int):
    """
    Generate a full dataset (X, y)
    """
    rng = np.random.default_rng(seed)

    X = generate_X(cfg, rng)
    y = generate_y(cfg, X, rng)

    return {
        "X": X,
        "y": y
    }