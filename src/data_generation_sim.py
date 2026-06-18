from __future__ import annotations

import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import toeplitz


def parse_args():
    parser = argparse.ArgumentParser()

    # sample sizes
    parser.add_argument("--n_source", type=int, default=10000)
    parser.add_argument("--n_target", type=int, default=5000)

    parser.add_argument("--n_source_train", type=int, default=8000)
    parser.add_argument("--n_source_val", type=int, default=1000)
    parser.add_argument("--n_source_test", type=int, default=1000)

    parser.add_argument("--n_target_train", type=int, default=3000)
    parser.add_argument("--n_target_val", type=int, default=1000)
    parser.add_argument("--n_target_test", type=int, default=1000)

    # X distribution
    parser.add_argument("--d", type=int, default=30)
    parser.add_argument("--x_mean", type=float, default=0.0)
    parser.add_argument("--x_std", type=float, default=0.3)
    parser.add_argument("--cov_matrix_coeff", type=float, default=0.5)

    # Y generation
    parser.add_argument("--noise_std", type=float, default=0.1)
    parser.add_argument("--shift_coefficient", type=float, default=1.0)
    parser.add_argument("--eta", type=float, default=0.0)

    # output
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--debugmode", action="store_true")

    # naming + true function control
    parser.add_argument(
        "--generate_func_tag",
        type=str,
        default="sqmulsum",
        choices=["sqmulsum", "sqsum"],
    )
    parser.add_argument("--cov_tag", type=str, default="Toeplitz")
    parser.add_argument("--float_ndigits", type=int, default=4)
    parser.add_argument("--mean_ndigits", type=int, default=4)
    parser.add_argument("--std_ndigits", type=int, default=4)

    return parser.parse_args()


def generate_X(args, rng, n, debugmode=False):
    d = args.d
    rho = args.cov_matrix_coeff
    sigma = args.x_std

    first_col = rho ** np.arange(d)
    Corr = toeplitz(first_col)
    Sigma = sigma**2 * Corr

    mean = np.full(d, args.x_mean)

    X = rng.multivariate_normal(mean=mean, cov=Sigma, size=n)

    if debugmode:
        print("=" * 60)
        print("Theoretical Covariance Matrix (Sigma):")
        print(Sigma)

        empirical_cov = np.cov(X, rowvar=False)
        print("Empirical Covariance Matrix:")
        print(empirical_cov)

        print("Max abs diff:")
        print(np.max(np.abs(empirical_cov - Sigma)))
        print("=" * 60)

    return X


def f_source_sqsum(X: np.ndarray, args):
    return np.sum(X**2, axis=1)


def f_source_sqmulsum(X: np.ndarray, args):
    sq_term = np.sum(X**2, axis=1)

    cross_term = 0.0
    for i in range(0, X.shape[1] - 1, 2):
        cross_term += X[:, i] * X[:, i + 1]

    return sq_term + cross_term


def f_target_sqmulsum(X: np.ndarray, args):
    return args.shift_coefficient * f_source_sqmulsum(X, args) + args.eta


def f_target_sqsum(X: np.ndarray, args):
    return args.shift_coefficient * f_source_sqsum(X, args) + args.eta


def get_generation_functions(args):
    if args.generate_func_tag == "sqsum":
        return f_source_sqsum, f_target_sqsum

    if args.generate_func_tag == "sqmulsum":
        return f_source_sqmulsum, f_target_sqmulsum

    raise ValueError(
        f"Unknown generate_func_tag={args.generate_func_tag}. "
        "Expected one of ['sqsum', 'sqmulsum']."
    )


def generate_y(args, X: np.ndarray, rng, f):
    n = X.shape[0]
    f_val = f(X, args)

    eps = rng.normal(
        loc=0.0,
        scale=args.noise_std,
        size=n,
    )

    return f_val + eps


def split_dataset(X, y, rng, n_train, n_val, n_test):
    n_total = X.shape[0]

    if n_train + n_val + n_test > n_total:
        raise ValueError(
            f"Requested {n_train + n_val + n_test} samples, "
            f"but dataset only has {n_total}."
        )

    idx = np.arange(n_total)
    rng.shuffle(idx)

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:n_train + n_val + n_test]

    return {
        "train": {"X": X[train_idx], "y": y[train_idx]},
        "val": {"X": X[val_idx], "y": y[val_idx]},
        "test": {"X": X[test_idx], "y": y[test_idx]},
    }


def generate_dataset(args):
    rng = np.random.default_rng(args.seed)

    X_source = generate_X(args, rng, args.n_source)
    X_target = generate_X(args, rng, args.n_target)

    source_f, target_f = get_generation_functions(args)

    y_source = generate_y(args, X_source, rng, source_f)
    y_target = generate_y(args, X_target, rng, target_f)

    need_source = args.n_source_train + args.n_source_val + args.n_source_test
    need_target = args.n_target_train + args.n_target_val + args.n_target_test

    if need_source > X_source.shape[0]:
        raise ValueError(
            f"Need source split total={need_source}, "
            f"but n_source={X_source.shape[0]}."
        )

    if need_target > X_target.shape[0]:
        raise ValueError(
            f"Need target split total={need_target}, "
            f"but n_target={X_target.shape[0]}."
        )

    source_splits = split_dataset(
        X_source,
        y_source,
        rng,
        args.n_source_train,
        args.n_source_val,
        args.n_source_test,
    )

    target_splits = split_dataset(
        X_target,
        y_target,
        rng,
        args.n_target_train,
        args.n_target_val,
        args.n_target_test,
    )

    data = {
        "X_source": X_source,
        "y_source": y_source,
        "X_target": X_target,
        "y_target": y_target,
        "source_splits": source_splits,
        "target_splits": target_splits,
    }

    if args.debugmode:
        debug_dataset(data, args)

    return data


def debug_dataset(data, args):
    X_source = data["X_source"]
    X_target = data["X_target"]
    y_source = data["y_source"]
    y_target = data["y_target"]

    print("\n=== Debug Mode: Data Distribution ===")
    print(f"generate_func_tag={args.generate_func_tag}")
    print(f"X_source[:,0] mean={X_source[:,0].mean():.4f}, std={X_source[:,0].std():.4f}")
    print(f"X_target[:,0] mean={X_target[:,0].mean():.4f}, std={X_target[:,0].std():.4f}")
    print(f"y_source mean={y_source.mean():.4f}, std={y_source.std():.4f}")
    print(f"y_target mean={y_target.mean():.4f}, std={y_target.std():.4f}")

    s_train = data["source_splits"]["train"]["X"].shape[0]
    s_val = data["source_splits"]["val"]["X"].shape[0]
    s_test = data["source_splits"]["test"]["X"].shape[0]

    t_train = data["target_splits"]["train"]["X"].shape[0]
    t_val = data["target_splits"]["val"]["X"].shape[0]
    t_test = data["target_splits"]["test"]["X"].shape[0]

    print(f"[splits] source train/val/test = {s_train}/{s_val}/{s_test}")
    print(f"[splits] target train/val/test = {t_train}/{t_val}/{t_test}")

    fig, axes = plt.subplots(2, 4, figsize=(20, 8))

    axes[0, 0].hist(X_source[:, 0], bins=50, alpha=0.7)
    axes[0, 0].set_title("Full pool: X_source[:,0]")

    axes[0, 1].hist(X_target[:, 0], bins=50, alpha=0.7)
    axes[0, 1].set_title("Full pool: X_target[:,0]")

    axes[0, 2].hist(y_source, bins=50, alpha=0.7)
    axes[0, 2].set_title("Full pool: y_source")

    axes[0, 3].hist(y_target, bins=50, alpha=0.7)
    axes[0, 3].set_title("Full pool: y_target")

    axes[1, 0].hist(data["source_splits"]["train"]["X"][:, 0], bins=50, alpha=0.7)
    axes[1, 0].set_title("Split(train): X_source[:,0]")

    axes[1, 1].hist(data["target_splits"]["train"]["X"][:, 0], bins=50, alpha=0.7)
    axes[1, 1].set_title("Split(train): X_target[:,0]")

    axes[1, 2].hist(data["source_splits"]["train"]["y"], bins=50, alpha=0.7)
    axes[1, 2].set_title("Split(train): y_source")

    axes[1, 3].hist(data["target_splits"]["train"]["y"], bins=50, alpha=0.7)
    axes[1, 3].set_title("Split(train): y_target")

    plt.tight_layout()

    debug_dir = Path("debuggraph")
    debug_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    filename = (
        f"generate_dataset_"
        f"func{args.generate_func_tag}_"
        f"srcN{args.n_source}_"
        f"tgtN{args.n_target}_"
        f"srcSplit{s_train}-{s_val}-{s_test}_"
        f"tgtSplit{t_train}-{t_val}-{t_test}_"
        f"d{args.d}_"
        f"eta{args.eta}_"
        f"shift{args.shift_coefficient}_"
        f"seed{args.seed}_"
        f"{timestamp}.png"
    )

    path = debug_dir / filename
    plt.savefig(path, dpi=200)
    plt.close(fig)

    print(f"Debug figure saved to: {path}")


def save_dataset(data: dict, args, out_dir: Optional[str] = None) -> Dict[str, str]:
    if out_dir is None:
        project_root = Path(__file__).resolve().parents[1]
        out_dir = project_root / "Datasets" / "sim"
    else:
        out_dir = Path(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d")

    def _safe(x: Any) -> str:
        return str(x).replace("-", "m").replace(".", "p")

    def _nd(which: str) -> int:
        if which == "miu":
            return int(args.mean_ndigits)
        if which == "sig":
            return int(args.std_ndigits)
        return int(args.float_ndigits)

    def _fmt(x: Any, nd: int) -> str:
        try:
            xf = float(x)
        except Exception:
            return _safe(x)

        s = f"{xf:.{nd}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return _safe(s)

    s_tr = args.n_source_train
    s_va = args.n_source_val
    s_te = args.n_source_test

    t_tr = args.n_target_train
    t_va = args.n_target_val
    t_te = args.n_target_test

    d = args.d

    x_miu = _fmt(args.x_mean, _nd("miu"))
    x_sig = _fmt(args.x_std, _nd("sig"))
    rho = _fmt(args.cov_matrix_coeff, _nd("sig"))

    cov_tag = _safe(args.cov_tag)
    gen_tag = _safe(args.generate_func_tag)

    eta = _fmt(args.eta, _nd("sig"))

    base_src = (
        f"d{d}_"
        f"tr{s_tr}va{s_va}te{s_te}_"
        f"xmiu{x_miu}_xsig{x_sig}_"
        f"cov{cov_tag}_{gen_tag}_"
        f"rho{rho}_"
        f"seed{args.seed}"
    )

    base_tgt = (
        f"d{d}_"
        f"tr{t_tr}va{t_va}te{t_te}_"
        f"xmiu{x_miu}_xsig{x_sig}_"
        f"cov{cov_tag}_{gen_tag}_"
        f"rho{rho}_"
        f"seed{args.seed}"
    )

    x_src_name = f"X_src_{base_src}_ts{ts}.npz"
    x_tgt_name = f"X_tgt_{base_tgt}_ts{ts}.npz"
    y_src_name = f"Y_src_{base_src}_eta{eta}_ts{ts}.npz"
    y_tgt_name = f"Y_tgt_{base_tgt}_eta{eta}_ts{ts}.npz"

    x_src_path = out_dir / x_src_name
    x_tgt_path = out_dir / x_tgt_name
    y_src_path = out_dir / y_src_name
    y_tgt_path = out_dir / y_tgt_name

    to_save_x_src = {"X_src": data["X_source"]}
    to_save_x_tgt = {"X_tgt": data["X_target"]}
    to_save_y_src = {"y_src": data["y_source"]}
    to_save_y_tgt = {"y_tgt": data["y_target"]}

    for split in ["train", "val", "test"]:
        to_save_x_src[f"X_src_{split}"] = data["source_splits"][split]["X"]
        to_save_y_src[f"y_src_{split}"] = data["source_splits"][split]["y"]

        to_save_x_tgt[f"X_tgt_{split}"] = data["target_splits"][split]["X"]
        to_save_y_tgt[f"y_tgt_{split}"] = data["target_splits"][split]["y"]

    np.savez(x_src_path, **to_save_x_src)
    np.savez(x_tgt_path, **to_save_x_tgt)
    np.savez(y_src_path, **to_save_y_src)
    np.savez(y_tgt_path, **to_save_y_tgt)

    paths = {
        "X_src": str(x_src_path),
        "X_tgt": str(x_tgt_path),
        "Y_src": str(y_src_path),
        "Y_tgt": str(y_tgt_path),
    }

    print("Dataset saved to:")
    for k, v in paths.items():
        print(f"  - {k}: {v}")

    return paths


def load_dataset(paths: dict) -> dict:
    xs = np.load(paths["X_src"])
    xt = np.load(paths["X_tgt"])
    ys = np.load(paths["Y_src"])
    yt = np.load(paths["Y_tgt"])

    data = {
        "X_source": xs["X_src"],
        "y_source": ys["y_src"],
        "X_target": xt["X_tgt"],
        "y_target": yt["y_tgt"],
    }

    if all(k in xs for k in ["X_src_train", "X_src_val", "X_src_test"]) and all(
        k in ys for k in ["y_src_train", "y_src_val", "y_src_test"]
    ):
        data["source_splits"] = {
            "train": {"X": xs["X_src_train"], "y": ys["y_src_train"]},
            "val": {"X": xs["X_src_val"], "y": ys["y_src_val"]},
            "test": {"X": xs["X_src_test"], "y": ys["y_src_test"]},
        }

    if all(k in xt for k in ["X_tgt_train", "X_tgt_val", "X_tgt_test"]) and all(
        k in yt for k in ["y_tgt_train", "y_tgt_val", "y_tgt_test"]
    ):
        data["target_splits"] = {
            "train": {"X": xt["X_tgt_train"], "y": yt["y_tgt_train"]},
            "val": {"X": xt["X_tgt_val"], "y": yt["y_tgt_val"]},
            "test": {"X": xt["X_tgt_test"], "y": yt["y_tgt_test"]},
        }

    print("Dataset loaded from:")
    for k, v in paths.items():
        print(f"  - {k}: {v}")

    return data


def main():
    args = parse_args()

    data = generate_dataset(args)
    save_dataset(data, args, out_dir=args.out_dir)


if __name__ == "__main__":
    main()