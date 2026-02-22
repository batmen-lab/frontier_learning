# data.py
import os
from datetime import datetime
import numpy as np
from config import ExperimentConfig


def generate_X(cfg: ExperimentConfig, rng, n):
    return rng.normal(
        loc=cfg.x_mean,
        scale=cfg.x_std,
        size=(n, cfg.d)
    )


def f_source(X: np.ndarray, cfg: ExperimentConfig):
    """
    Default true function:
    f(X) = sum of X's all dimension square
    Assumes d >= 2
    """
    return np.sum(X**2, axis=1)

def f_target(X: np.ndarray, cfg: ExperimentConfig):
    """
    Default true function:
    f(X)_target = a*f_source + b
    Assumes d >= 2
    """
    a = cfg.shift_coefficient
    b = cfg.eta
    return a*f_source(X, cfg) + b


def generate_y(cfg: ExperimentConfig, X: np.ndarray, rng, f):
    """
    y = f(X) + eps
    eps ~ N(0, noise_std^2)
    """
    n = X.shape[0]
    f_val = f(X, cfg)#

    eps = rng.normal(
        loc=0.0,
        scale=cfg.noise_std,
        size=n
    )

    y = f_val + eps
  
    return y 



   
import matplotlib.pyplot as plt


def generate_dataset(cfg: ExperimentConfig, seed, debugmode: bool = False):
    """
    Generate once for all.
        - Unpaired but same distribution
    """

    rng = np.random.default_rng(seed)


    X_source = generate_X(cfg, rng, cfg.n)
    X_target = generate_X(cfg, rng, cfg.n_target)


    y_source = generate_y(cfg, X_source, rng, f_source)

    y_target = generate_y(cfg, X_target, rng, f_target)

    data = {
        "X_source": X_source,
        "y_source": y_source,
        "X_target": X_target,
        "y_target": y_target,
    }


    if debugmode:
        print("\n=== Debug Mode: Data Distribution ===")
        print(f"X_source[:,0] mean={X_source[:,0].mean():.4f}, std={X_source[:,0].std():.4f}")
        print(f"X_target[:,0] mean={X_target[:,0].mean():.4f}, std={X_target[:,0].std():.4f}")
        print(f"y_source mean={y_source.mean():.4f}, std={y_source.std():.4f}")
        print(f"y_target mean={y_target.mean():.4f}, std={y_target.std():.4f}")

        fig, axes = plt.subplots(1, 4, figsize=(20, 4))

        # X_source dim 0
        axes[0].hist(X_source[:, 0], bins=50, alpha=0.7)
        axes[0].set_title("Histogram of X_source[:,0]")
        axes[0].set_xlabel("X_source[:,0]")
        axes[0].set_ylabel("Frequency")

        # X_target dim 0
        axes[1].hist(X_target[:, 0], bins=50, alpha=0.7)
        axes[1].set_title("Histogram of X_target[:,0]")
        axes[1].set_xlabel("X_target[:,0]")

        #     y_source
        axes[2].hist(y_source, bins=50, alpha=0.7)
        axes[2].set_title("Histogram of y_source")
        axes[2].set_xlabel("y_source")

        #   y_target
        axes[3].hist(y_target, bins=50, alpha=0.7)
        axes[3].set_title("Histogram of y_target")
        axes[3].set_xlabel("y_target")

        plt.tight_layout()

      
        # Save to debuggraph
       
        debug_dir = "debuggraph"
        os.makedirs(debug_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")

        filename = (
            f"generate_dataset_"
            f"n{cfg.n}_d{cfg.d}_"
            f"eta{cfg.eta}_"
            f"shift{getattr(cfg, 'shift_coefficient', 'na')}_"
            f"seed{seed}_"
            f"{timestamp}.png"
        )

        path = os.path.join(debug_dir, filename)

        plt.savefig(path, dpi=200)
        plt.close(fig)

        print(f"Debug figure saved to: {path}")

    return data

def save_dataset(data: dict, cfg: ExperimentConfig, out_dir="toy_data"):
    """
    Save dataset 
    """

    os.makedirs(out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    def fmt(x):
        
        return str(x).replace("-", "m").replace(".", "p")

    filename = (
        f"data_"
        f"n{cfg.n}_"
        f"d{cfg.d}_"
        f"noise{fmt(cfg.noise_std)}_"
        f"eta{fmt(cfg.eta)}_"
        f"shift{fmt(cfg.shift_coefficient)}_"
        f"{timestamp}.npz"
    )

    path = os.path.join(out_dir, filename)
    np.savez(path, **data)
    print(f"Dataset saved to: {path}")

    return path


def load_dataset(path):

    loaded = np.load(path)

    data = {
        "X_source": loaded["X_source"],
        "X_target": loaded["X_target"],
        "y_source": loaded["y_source"],
        "y_target": loaded["y_target"]
    }

    print(f"Dataset Load from {path}")

    return data