# data.py
import os
from datetime import datetime
import numpy as np
from config import ExperimentConfig


from scipy.linalg import toeplitz

def generate_X(cfg, rng, n, debugmode= False):
    d = cfg.d
    CovCoeff = cfg.cov_matrix_coeff     
    sigma = cfg.x_std

    # [1, CovCoeff, CovCoeff^2, ...]
    first_col = CovCoeff ** np.arange(d)

    # a matrix where each descending diagonal from left to right is constant, defined by first_col
    Corr = toeplitz(first_col)

    # covariance matrix
    Sigma = sigma**2 * Corr

    mean = np.full(d, cfg.x_mean)

    X = rng.multivariate_normal(mean=mean, cov=Sigma, size=n)

    if debugmode:
        print("=" * 60)
        print("Theoretical Covariance Matrix (Sigma):")
        print(Sigma)
        print()

        empirical_cov = np.cov(X, rowvar=False)
        print("Empirical Covariance Matrix (from samples):")
        print(empirical_cov)
        print()

        print("Max abs diff between theoretical and empirical:")
        print(np.max(np.abs(empirical_cov - Sigma)))
        print("=" * 60)

    return X

def f_source_sqsum(X: np.ndarray, cfg: ExperimentConfig):

    # square terms
    sq_term = np.sum(X**2, axis=1)

    

    return sq_term

def f_source_sqmulsum(X: np.ndarray, cfg: ExperimentConfig):

    # square terms
    sq_term = np.sum(X**2, axis=1)

    # pairwise interaction terms: (0,1), (2,3), (4,5), ...
    cross_term = 0.0
    for i in range(0, X.shape[1] - 1, 2):
        cross_term += X[:, i] * X[:, i + 1]

    return sq_term + cross_term

def f_target_sqmulsum(X: np.ndarray, cfg: ExperimentConfig):

    a = cfg.shift_coefficient
    b = cfg.eta
    return a*f_source_sqmulsum(X, cfg) + b

def f_target_sqsum(X: np.ndarray, cfg: ExperimentConfig):

    a = cfg.shift_coefficient
    b = cfg.eta
    return a*f_source_sqsum(X, cfg) + b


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


def split_dataset(X, y, rng, n_train, n_val, n_test):
    """
    Split dataset based on fixed sample counts (not fractions).

    Parameters
    ----------
    X : ndarray
    y : ndarray
    rng : np.random.Generator
    n_train : int
    n_val   : int
    n_test  : int

    Returns
    -------
    dict with keys: train / val / test
    """

    n_total = X.shape[0]

    if n_train + n_val + n_test > n_total:
        raise ValueError(
            f"Requested {n_train+n_val+n_test} samples "
            f"but dataset only has {n_total}"
        )

    idx = np.arange(n_total)
    rng.shuffle(idx)

    train_idx = idx[:n_train]
    val_idx   = idx[n_train:n_train+n_val]
    test_idx  = idx[n_train+n_val:n_train+n_val+n_test]

    return {
        "train": {
            "X": X[train_idx],
            "y": y[train_idx]
        },
        "val": {
            "X": X[val_idx],
            "y": y[val_idx]
        },
        "test": {
            "X": X[test_idx],
            "y": y[test_idx]
        }
    }


   
import matplotlib.pyplot as plt

def generate_dataset(cfg: ExperimentConfig, seed: int, debugmode: bool = False):
    """
    Generate dataset with explicit target train/val/test splits (by counts).
    No backward-compatibility branches: always returns the same fields.

    Returned fields:
      - X_source, y_source
      - X_target, y_target           (full target pool)
      - target_splits: dict with train/val/test (each has X,y)
    """
    rng = np.random.default_rng(seed)

  
    X_source = generate_X(cfg, rng, cfg.n)
    X_target = generate_X(cfg, rng, cfg.n_target)

    y_source = generate_y(cfg, X_source, rng, f_source_sqmulsum)
    y_target = generate_y(cfg, X_target, rng, f_target_sqmulsum)

    # split target into train/val/test by counts (not fractions)
    need_source = int(cfg.n_source_train) + int(cfg.n_source_val) + int(cfg.n_source_test)
    need_target = int(cfg.n_target_train) + int(cfg.n_target_val) + int(cfg.n_target_test)
    if need_source > X_source.shape[0]:
        raise ValueError(
            f"Need n_train+n_val+n_test={need_source} but n_source={X_source.shape[0]} is smaller."
        )
    if need_target > X_target.shape[0]:
        raise ValueError(
            f"Need n_train+n_val+n_test={need_target} but n_target={X_target.shape[0]} is smaller."
        )
    # ----- split source by source-specific counts -----
    source_splits = split_dataset(
        X_source,
        y_source,
        rng,
        n_train=int(cfg.n_source_train),
        n_val=int(cfg.n_source_val),
        n_test=int(cfg.n_source_test),
    )

    # ----- split target by target-specific counts -----
    target_splits = split_dataset(
        X_target,
        y_target,
        rng,
        n_train=int(cfg.n_target_train),
        n_val=int(cfg.n_target_val),
        n_test=int(cfg.n_target_test),
    )

    data = {
        # full pools (backward compatibility for scripts that want the whole thing)
        "X_source": X_source,
        "y_source": y_source,
        "X_target": X_target,
        "y_target": y_target,

        # always present
        "source_splits": source_splits,
        "target_splits": target_splits,
    }
    

    if debugmode:
        print("\n=== Debug Mode: Data Distribution ===")
        print(f"X_source[:,0] mean={X_source[:,0].mean():.4f}, std={X_source[:,0].std():.4f}")
        print(f"X_target[:,0] mean={X_target[:,0].mean():.4f}, std={X_target[:,0].std():.4f}")
        print(f"y_source mean={y_source.mean():.4f}, std={y_source.std():.4f}")
        print(f"y_target mean={y_target.mean():.4f}, std={y_target.std():.4f}")

        # ---- splits: source ----
        s_train = data["source_splits"]["train"]["X"].shape[0]
        s_val   = data["source_splits"]["val"]["X"].shape[0]
        s_test  = data["source_splits"]["test"]["X"].shape[0]
        print(f"[splits] source train/val/test = {s_train}/{s_val}/{s_test}")

        # ---- splits: target ----
        t_train = data["target_splits"]["train"]["X"].shape[0]
        t_val   = data["target_splits"]["val"]["X"].shape[0]
        t_test  = data["target_splits"]["test"]["X"].shape[0]
        print(f"[splits] target train/val/test = {t_train}/{t_val}/{t_test}")

        # ---- histograms ----
        fig, axes = plt.subplots(2, 4, figsize=(20, 8))

        # row 0: full pools
        axes[0, 0].hist(X_source[:, 0], bins=50, alpha=0.7)
        axes[0, 0].set_title("Full pool: X_source[:,0]")
        axes[0, 0].set_xlabel("X_source[:,0]")
        axes[0, 0].set_ylabel("Frequency")

        axes[0, 1].hist(X_target[:, 0], bins=50, alpha=0.7)
        axes[0, 1].set_title("Full pool: X_target[:,0]")
        axes[0, 1].set_xlabel("X_target[:,0]")

        axes[0, 2].hist(y_source, bins=50, alpha=0.7)
        axes[0, 2].set_title("Full pool: y_source")
        axes[0, 2].set_xlabel("y_source")

        axes[0, 3].hist(y_target, bins=50, alpha=0.7)
        axes[0, 3].set_title("Full pool: y_target")
        axes[0, 3].set_xlabel("y_target")

        # row 1: splits (train distributions are usually most important)
        axes[1, 0].hist(data["source_splits"]["train"]["X"][:, 0], bins=50, alpha=0.7)
        axes[1, 0].set_title("Split(train): X_source[:,0]")
        axes[1, 0].set_xlabel("X_source_train[:,0]")
        axes[1, 0].set_ylabel("Frequency")

        axes[1, 1].hist(data["target_splits"]["train"]["X"][:, 0], bins=50, alpha=0.7)
        axes[1, 1].set_title("Split(train): X_target[:,0]")
        axes[1, 1].set_xlabel("X_target_train[:,0]")

        axes[1, 2].hist(data["source_splits"]["train"]["y"], bins=50, alpha=0.7)
        axes[1, 2].set_title("Split(train): y_source")
        axes[1, 2].set_xlabel("y_source_train")

        axes[1, 3].hist(data["target_splits"]["train"]["y"], bins=50, alpha=0.7)
        axes[1, 3].set_title("Split(train): y_target")
        axes[1, 3].set_xlabel("y_target_train")

        plt.tight_layout()

        # ---- save ----
        debug_dir = "debuggraph"
        os.makedirs(debug_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        filename = (
            f"generate_dataset_"
            f"srcN{getattr(cfg, 'n_source', getattr(cfg, 'n', 'na'))}_"
            f"tgtN{getattr(cfg, 'n_target', 'na')}_"
            f"srcSplit{s_train}-{s_val}-{s_test}_"
            f"tgtSplit{t_train}-{t_val}-{t_test}_"
            f"d{getattr(cfg, 'd', 'na')}_"
            f"eta{getattr(cfg, 'eta', 'na')}_"
            f"shift{getattr(cfg, 'shift_coefficient', 'na')}_"
            f"seed{seed}_"
            f"{timestamp}.png"
        )
        path = os.path.join(debug_dir, filename)

        plt.savefig(path, dpi=200)
        plt.close(fig)
        print(f"Debug figure saved to: {path}")

    return data

import os
from datetime import datetime
from pathlib import Path


from pathlib import Path
from datetime import datetime

from typing import Dict, Any, Optional

import numpy as np


def save_dataset(data: dict, cfg, seed: int, out_dir: Optional[str] = None) -> Dict[str, str]:
    """
    Save 4 files (npz):
      - X_source_...
      - X_target_...
      - Y_source_...
      - Y_target_...

    Improvements:
      1) Add generate_func_tag right after cov_tag in filenames (and also in Y filenames).
      2) Read cov_tag and generate_func_tag from cfg by same-name attributes.
      3) Control mean/std decimal length via cfg:
           - mean_ndigits (default 4)
           - std_ndigits  (default 4)
         (fallback: float_ndigits, then 4)
    """
    out_dir = Path(out_dir) if out_dir is not None else Path(getattr(cfg, "data_dir", "datas"))
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    # -----------------------
    # formatting helpers
    # -----------------------
    def _safe_str(x: Any) -> str:
        return str(x).replace("-", "m").replace(".", "p")

    def _ndigits(which: str) -> int:
        # which in {"mean", "std"}
        if which == "mean":
            return int(getattr(cfg, "mean_ndigits", getattr(cfg, "float_ndigits", 4)))
        if which == "std":
            return int(getattr(cfg, "std_ndigits", getattr(cfg, "float_ndigits", 4)))
        return int(getattr(cfg, "float_ndigits", 4))

    def _fmt_float(x: Any, nd: int) -> str:
        # Convert to float if possible, then round to nd digits, then sanitize for filename.
        try:
            xf = float(x)
        except Exception:
            return _safe_str(x)
        # Use fixed decimal so length is controlled; then strip trailing zeros/dot to avoid "1.0000"
        s = f"{xf:.{nd}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return _safe_str(s)

    # -----------------------
    # sizes / cfg tags
    # -----------------------
    n_source_total = int(getattr(cfg, "n_source", getattr(cfg, "n", 0)))
    n_target_total = int(getattr(cfg, "n_target", 0))

    s_tr = int(getattr(cfg, "n_source_train", 0))
    s_va = int(getattr(cfg, "n_source_val", 0))
    s_te = int(getattr(cfg, "n_source_test", 0))

    t_tr = int(getattr(cfg, "n_target_train", 0))
    t_va = int(getattr(cfg, "n_target_val", 0))
    t_te = int(getattr(cfg, "n_target_test", 0))

    d = int(getattr(cfg, "d", -1))

    # X distribution tags
    x_mean = _fmt_float(getattr(cfg, "x_mean", "na"), _ndigits("mean"))
    x_std = _fmt_float(getattr(cfg, "x_std", "na"), _ndigits("std"))
    cov_coeff = _fmt_float(getattr(cfg, "cov_matrix_coeff", "na"), _ndigits("std"))

    # shift / noise tags (keep as before; you can also control precision if you want)
    noise_std = _fmt_float(getattr(cfg, "noise_std", "na"), _ndigits("std"))
    eta = _fmt_float(getattr(cfg, "eta", "na"), _ndigits("std"))

    # NEW: read both tags from cfg (same-name attributes)
    cov_tag = _safe_str(getattr(cfg, "cov_tag", "Toeplitz"))
    generate_func_tag = _safe_str(getattr(cfg, "generate_func_tag", "na"))

    # -----------------------
    # filenames
    # -----------------------
    # Put generate_func_tag right after cov_tag in ALL filenames (X and Y)
    x_source_name = (
        f"X_source_"
        f"n{n_source_total}_"
        f"dim{d}_"
        f"train{s_tr}_val{s_va}_test{s_te}_"
        f"Mean{x_mean}_"
        f"Cov{cov_tag}_{generate_func_tag}_"
        f"std{x_std}_"
        f"CovCoeff{cov_coeff}_"
        f"seed{seed}_"
        f"{timestamp}.npz"
    )

    x_target_name = (
        f"X_target_"
        f"n{n_target_total}_"
        f"dim{d}_"
        f"train{t_tr}_val{t_va}_test{t_te}_"
        f"Mean{x_mean}_"
        f"Cov{cov_tag}_{generate_func_tag}_"
        f"std{x_std}_"
        f"CovCoeff{cov_coeff}_"
        f"seed{seed}_"
        f"{timestamp}.npz"
    )

    y_source_mean = _fmt_float(np.mean(data["y_source"]), _ndigits("mean"))
    y_source_std = _fmt_float(np.std(data["y_source"]), _ndigits("std"))

    y_source_name = (
        f"Y_source_"
        f"n{n_source_total}_"
        f"train{s_tr}_val{s_va}_test{s_te}_"
        f"Cov{cov_tag}_{generate_func_tag}_"
        f"Mean{y_source_mean}_"
        f"std{y_source_std}_"
        f"seed{seed}_"
        f"{timestamp}.npz"
    )

    y_target_mean = _fmt_float(np.mean(data["y_target"]), _ndigits("mean"))
    y_target_std = _fmt_float(np.std(data["y_target"]), _ndigits("std"))

    y_target_name = (
        f"Y_target_"
        f"n{n_target_total}_"
        f"eta{eta}_"
        f"train{t_tr}_val{t_va}_test{t_te}_"
        f"Cov{cov_tag}_{generate_func_tag}_"
        f"Mean{y_target_mean}_"
        f"std{y_target_std}_"
        f"seed{seed}_"
        f"{timestamp}.npz"
    )

    x_source_path = out_dir / x_source_name
    x_target_path = out_dir / x_target_name
    y_source_path = out_dir / y_source_name
    y_target_path = out_dir / y_target_name

    # ---- prepare payloads ----
    to_save_x_source = {"X_source": data["X_source"]}
    to_save_x_target = {"X_target": data["X_target"]}
    to_save_y_source = {"y_source": data["y_source"]}
    to_save_y_target = {"y_target": data["y_target"]}

    if "source_splits" in data:
        ss = data["source_splits"]
        for split in ["train", "val", "test"]:
            if split in ss:
                to_save_x_source[f"X_source_{split}"] = ss[split]["X"]
                to_save_y_source[f"y_source_{split}"] = ss[split]["y"]

    if "target_splits" in data:
        ts = data["target_splits"]
        for split in ["train", "val", "test"]:
            if split in ts:
                to_save_x_target[f"X_target_{split}"] = ts[split]["X"]
                to_save_y_target[f"y_target_{split}"] = ts[split]["y"]

    np.savez(x_source_path, **to_save_x_source)
    np.savez(x_target_path, **to_save_x_target)
    np.savez(y_source_path, **to_save_y_source)
    np.savez(y_target_path, **to_save_y_target)

    paths = {
        "X_source": str(x_source_path),
        "X_target": str(x_target_path),
        "Y_source": str(y_source_path),
        "Y_target": str(y_target_path),
    }

    print("Dataset saved to:")
    for k, v in paths.items():
        print(f"  - {k}: {v}")

    return paths


def load_dataset(paths: dict) -> dict:
    """
    Load from 4 npz paths (dict returned by save_dataset).
    Reconstructs:
      data["X_source"], data["y_source"], data["X_target"], data["y_target"]
      optionally data["source_splits"], data["target_splits"] if split arrays exist.
    """
    xs = np.load(paths["X_source"])
    xt = np.load(paths["X_target"])
    ys = np.load(paths["Y_source"])
    yt = np.load(paths["Y_target"])

    data = {
        "X_source": xs["X_source"],
        "y_source": ys["y_source"],
        "X_target": xt["X_target"],
        "y_target": yt["y_target"],
    }

    # --- reconstruct source_splits if present ---
    has_source_splits = (
        ("X_source_train" in xs) and ("y_source_train" in ys) and
        ("X_source_val" in xs)   and ("y_source_val" in ys) and
        ("X_source_test" in xs)  and ("y_source_test" in ys)
    )
    if has_source_splits:
        data["source_splits"] = {
            "train": {"X": xs["X_source_train"], "y": ys["y_source_train"]},
            "val":   {"X": xs["X_source_val"],   "y": ys["y_source_val"]},
            "test":  {"X": xs["X_source_test"],  "y": ys["y_source_test"]},
        }

    # --- reconstruct target_splits if present ---
    has_target_splits = (
        ("X_target_train" in xt) and ("y_target_train" in yt) and
        ("X_target_val" in xt)   and ("y_target_val" in yt) and
        ("X_target_test" in xt)  and ("y_target_test" in yt)
    )
    if has_target_splits:
        data["target_splits"] = {
            "train": {"X": xt["X_target_train"], "y": yt["y_target_train"]},
            "val":   {"X": xt["X_target_val"],   "y": yt["y_target_val"]},
            "test":  {"X": xt["X_target_test"],  "y": yt["y_target_test"]},
        }

    print("Dataset loaded from:")
    for k, v in paths.items():
        print(f"  - {k}: {v}")
    return data