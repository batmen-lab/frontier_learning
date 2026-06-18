from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, default=None)

    parser.add_argument("--x_src_path", type=str, default=None)
    parser.add_argument("--y_src_path", type=str, default=None)
    parser.add_argument("--x_tgt_path", type=str, default=None)
    parser.add_argument("--y_tgt_path", type=str, default=None)

    parser.add_argument(
        "--ridge_alphas",
        type=float,
        nargs="+",
        default=[0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0],
    )

    parser.add_argument("--out_dir", type=str, default=None)

    return parser.parse_args()


def find_latest_file(data_dir: Path, prefix: str) -> Path:
    files = sorted(data_dir.glob(f"{prefix}*.npz"), key=lambda p: p.stat().st_mtime)
    if len(files) == 0:
        raise FileNotFoundError(f"No file found with prefix {prefix} in {data_dir}")
    return files[-1]


def resolve_paths(args) -> Dict[str, Path]:
    project_root = Path(__file__).resolve().parents[1]

    data_dir = Path(args.data_dir) if args.data_dir is not None else project_root / "Datasets" / "sim"

    x_src_path = Path(args.x_src_path) if args.x_src_path else find_latest_file(data_dir, "X_src_")
    y_src_path = Path(args.y_src_path) if args.y_src_path else find_latest_file(data_dir, "Y_src_")
    x_tgt_path = Path(args.x_tgt_path) if args.x_tgt_path else find_latest_file(data_dir, "X_tgt_")
    y_tgt_path = Path(args.y_tgt_path) if args.y_tgt_path else find_latest_file(data_dir, "Y_tgt_")

    return {
        "X_src": x_src_path,
        "Y_src": y_src_path,
        "X_tgt": x_tgt_path,
        "Y_tgt": y_tgt_path,
    }


def load_sim_dataset(paths: Dict[str, Path]) -> dict:
    xs = np.load(paths["X_src"])
    ys = np.load(paths["Y_src"])
    xt = np.load(paths["X_tgt"])
    yt = np.load(paths["Y_tgt"])

    required = [
        "X_src_train", "X_src_val", "X_src_test",
        "y_src_train", "y_src_val", "y_src_test",
        "X_tgt_train", "X_tgt_val", "X_tgt_test",
        "y_tgt_train", "y_tgt_val", "y_tgt_test",
    ]

    available = set(xs.files) | set(ys.files) | set(xt.files) | set(yt.files)
    missing = [k for k in required if k not in available]
    if missing:
        raise KeyError(f"Missing split arrays in npz files: {missing}")

    data = {
        "source": {
            "train": {"X": xs["X_src_train"], "y": ys["y_src_train"]},
            "val": {"X": xs["X_src_val"], "y": ys["y_src_val"]},
            "test": {"X": xs["X_src_test"], "y": ys["y_src_test"]},
        },
        "target": {
            "train": {"X": xt["X_tgt_train"], "y": yt["y_tgt_train"]},
            "val": {"X": xt["X_tgt_val"], "y": yt["y_tgt_val"]},
            "test": {"X": xt["X_tgt_test"], "y": yt["y_tgt_test"]},
        },
    }

    return data


def evaluate_regression(y_true, y_pred) -> dict:
    return {
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def make_ensemble_model(alpha: float):
    if float(alpha) == 0.0:
        return LinearRegression()
    return Ridge(alpha=float(alpha))


def fit_best_ensemble(Z_train, y_train, Z_val, y_val, args):
    alpha_results = {}

    best_alpha = None
    best_val_mse = float("inf")
    best_model = None

    for alpha in args.ridge_alphas:
        model = make_ensemble_model(alpha)
        model.fit(Z_train, y_train)

        yhat_val = model.predict(Z_val)
        val_mse = mean_squared_error(y_val, yhat_val)

        alpha_results[str(alpha)] = {
            "val_mse": float(val_mse),
        }

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_alpha = float(alpha)
            best_model = model

    return best_model, best_alpha, best_val_mse, alpha_results


def get_active_dims(shared_n: int, domain: str):
    if shared_n == 0:
        source_dims = np.arange(0, 15)
        target_dims = np.arange(15, 30)
    elif shared_n == 10:
        source_dims = np.arange(0, 20)
        target_dims = np.arange(10, 30)
    elif shared_n == 20:
        source_dims = np.arange(0, 25)
        target_dims = np.arange(5, 30)
    elif shared_n == 30:
        source_dims = np.arange(0, 30)
        target_dims = np.arange(0, 30)
    else:
        raise ValueError("shared_n must be one of [0, 10, 20, 30].")

    if domain == "source":
        return source_dims
    elif domain == "target":
        return target_dims
    else:
        raise ValueError(f"Unknown domain: {domain}")


def build_ensemble_features(source_model, direct_model, X, source_dims, target_dims):
    yhat_source = source_model.predict(X[:, source_dims])
    yhat_direct = direct_model.predict(X[:, target_dims])

    Z = np.column_stack([
        yhat_source,
        yhat_direct,
    ])

    return Z, yhat_source, yhat_direct


def run_one_shared_n(args, paths, data, out_dir: Path, shared_n: int):
    Xs_train = data["source"]["train"]["X"]
    ys_train = data["source"]["train"]["y"]

    Xt_train = data["target"]["train"]["X"]
    yt_train = data["target"]["train"]["y"]

    Xt_val = data["target"]["val"]["X"]
    yt_val = data["target"]["val"]["y"]

    Xt_test = data["target"]["test"]["X"]
    yt_test = data["target"]["test"]["y"]

    source_dims = get_active_dims(shared_n, "source")
    target_dims = get_active_dims(shared_n, "target")

    # 1. Source OLS
    source_model = LinearRegression()
    source_model.fit(Xs_train[:, source_dims], ys_train)

    # 2. Target direct OLS
    direct_model = LinearRegression()
    direct_model.fit(Xt_train[:, target_dims], yt_train)

    # 3. Build ensemble features
    Z_train, yhat_source_train, yhat_direct_train = build_ensemble_features(
        source_model, direct_model, Xt_train, source_dims, target_dims
    )
    Z_val, yhat_source_val, yhat_direct_val = build_ensemble_features(
        source_model, direct_model, Xt_val, source_dims, target_dims
    )
    Z_test, yhat_source_test, yhat_direct_test = build_ensemble_features(
        source_model, direct_model, Xt_test, source_dims, target_dims
    )

    # 4. Select best ensemble regression by target val MSE
    ensemble_model, best_alpha, best_ensemble_val_mse, ensemble_alpha_results = fit_best_ensemble(
        Z_train,
        yt_train,
        Z_val,
        yt_val,
        args,
    )

    yhat_ensemble_train = ensemble_model.predict(Z_train)
    yhat_ensemble_val = ensemble_model.predict(Z_val)
    yhat_ensemble_test = ensemble_model.predict(Z_test)

    # 5. Evaluation
    results = {
        "shared_n": shared_n,
        "source_dims_1_indexed": [int(i + 1) for i in source_dims],
        "target_dims_1_indexed": [int(i + 1) for i in target_dims],
        "data_paths": {k: str(v) for k, v in paths.items()},
        "model": {
            "source_model": "LinearRegression trained on source train",
            "direct_model": "LinearRegression trained on target train",
            "ensemble_model": "LinearRegression" if best_alpha == 0.0 else "Ridge",
            "ridge_alphas_tried": [float(a) for a in args.ridge_alphas],
            "best_ridge_alpha": float(best_alpha),
            "best_ensemble_val_mse": float(best_ensemble_val_mse),
            "ensemble_alpha_results": ensemble_alpha_results,
            "ensemble_features": [
                "source_zeroshot_yhat",
                "target_direct_yhat",
            ],
        },
        "target_train": {
            "source_zeroshot": evaluate_regression(yt_train, yhat_source_train),
            "target_direct": evaluate_regression(yt_train, yhat_direct_train),
            "neuron_ensemble": evaluate_regression(yt_train, yhat_ensemble_train),
        },
        "target_val": {
            "source_zeroshot": evaluate_regression(yt_val, yhat_source_val),
            "target_direct": evaluate_regression(yt_val, yhat_direct_val),
            "neuron_ensemble": evaluate_regression(yt_val, yhat_ensemble_val),
        },
        "target_test": {
            "source_zeroshot": evaluate_regression(yt_test, yhat_source_test),
            "target_direct": evaluate_regression(yt_test, yhat_direct_test),
            "neuron_ensemble": evaluate_regression(yt_test, yhat_ensemble_test),
        },
        "ensemble_coefficients": {
            "intercept": float(ensemble_model.intercept_),
            "coef_source_zeroshot": float(ensemble_model.coef_[0]),
            "coef_target_direct": float(ensemble_model.coef_[1]),
        },
    }

    result_path = out_dir / f"linear_neuronensemble_results_shared{shared_n}.json"
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2)

    print("=" * 80)
    print(f"Linear neuron ensemble simulation | shared_n = {shared_n}")
    print("=" * 80)

    print("\nActive dimensions:")
    print(f"  source dims: {[int(i + 1) for i in source_dims]}")
    print(f"  target dims: {[int(i + 1) for i in target_dims]}")

    print("\nTarget test results:")
    for method, metrics in results["target_test"].items():
        print(
            f"  {method:20s} "
            f"MSE={metrics['mse']:.6f} "
            f"RMSE={metrics['rmse']:.6f} "
            f"MAE={metrics['mae']:.6f} "
            f"R2={metrics['r2']:.6f}"
        )

    print("\nBest ensemble alpha:")
    print(f"  best_alpha = {best_alpha}")
    print(f"  best_val_mse = {best_ensemble_val_mse:.6f}")

    print("\nEnsemble coefficients:")
    print(f"  intercept            = {results['ensemble_coefficients']['intercept']:.6f}")
    print(f"  coef_source_zeroshot = {results['ensemble_coefficients']['coef_source_zeroshot']:.6f}")
    print(f"  coef_target_direct   = {results['ensemble_coefficients']['coef_target_direct']:.6f}")

    print(f"\nSaved results to: {result_path}")

    return results


def main():
    args = parse_args()
    paths = resolve_paths(args)
    data = load_sim_dataset(paths)

    project_root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.out_dir) if args.out_dir else project_root / "results_neuronensemble_linear_sim"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\nData paths:")
    for k, v in paths.items():
        print(f"  {k}: {v}")

    print(f"\nRidge alphas tried: {args.ridge_alphas}")

    all_results = {}

    for shared_n in [0, 10, 20, 30]:
        results = run_one_shared_n(args, paths, data, out_dir, shared_n)
        all_results[f"shared_{shared_n}"] = results

    all_result_path = out_dir / "linear_neuronensemble_results_all_shared.json"
    with open(all_result_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print("=" * 80)
    print(f"Saved all shared_n results to: {all_result_path}")


if __name__ == "__main__":
    main()