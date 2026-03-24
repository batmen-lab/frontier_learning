from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

from config import RealDataConfighmp2toibd200
from real_data_hmp2toibd200 import generate_dataset
from util_models import ols


def fit_source(X, y, debugmode: bool = False):
    """
    Fit source linear model:
        y ~ gamma + X theta
    """
    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)

    n = X.shape[0]
    Z = np.column_stack([np.ones(n), X])

    b, y_pred, mse = ols(Z, y)

    gamma_source = b[0]
    theta_source = b[1:]
    r2 = r2_score(y, y_pred)

    thetaT_X_source = X @ theta_source

    if debugmode:
        fig = plt.figure(figsize=(6, 6))
        plt.scatter(y, y_pred, alpha=0.5)

        min_val = min(y.min(), y_pred.min())
        max_val = max(y.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")

        plt.xlabel("True y")
        plt.ylabel("Predicted y")
        plt.title("Source OLS (HMP2)")

        textstr = (
            f"Gamma_source = {gamma_source:.4f}\n"
            f"thetaT_X_source_mean = {float(thetaT_X_source.mean()):.4f}\n"
            f"MSE = {mse:.6f}\n"
            f"R² = {r2:.6f}"
        )

        plt.text(
            0.05, 0.95,
            textstr,
            transform=plt.gca().transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", alpha=0.3)
        )

        plt.gca().set_aspect("equal", adjustable="box")
        plt.tight_layout()

        debug_dir = "debuggraph"
        os.makedirs(debug_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        filename = f"fit_source_hmp2_n{len(y)}_{timestamp}.png"
        path = os.path.join(debug_dir, filename)

        plt.savefig(path, dpi=200)
        plt.close(fig)

        print(f"Debug scatter saved to: {path}")

    return gamma_source, theta_source, mse, thetaT_X_source


def fit_target(X, y, y_hat, debugmode: bool = False):
    """
    Fit target PPT-style linear model:
        y ~ gamma + X theta + beta * y_hat
    """
    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)
    y_hat = np.asarray(y_hat).reshape(-1)

    n = X.shape[0]
    Z = np.column_stack([np.ones(n), X, y_hat])

    b, y_pred, mse = ols(Z, y)

    gamma_target = b[0]
    theta_target = b[1:-1]
    beta_target = b[-1]
    r2 = r2_score(y, y_pred)

    thetaT_X_target = X @ theta_target

    if debugmode:
        fig = plt.figure(figsize=(6, 6))
        plt.scatter(y, y_pred, alpha=0.5)

        min_val = min(y.min(), y_pred.min())
        max_val = max(y.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")

        plt.xlabel("True y")
        plt.ylabel("Predicted y")
        plt.title("Target OLS-PPT (IBD200)")

        textstr = (
            f"Gamma_target = {gamma_target:.4f}\n"
            f"thetaT_X_target_mean = {float(thetaT_X_target.mean()):.4f}\n"
            f"Beta = {beta_target:.4f}\n"
            f"MSE = {mse:.6f}\n"
            f"R² = {r2:.6f}"
        )

        plt.text(
            0.05, 0.95,
            textstr,
            transform=plt.gca().transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", alpha=0.3)
        )

        plt.gca().set_aspect("equal", adjustable="box")
        plt.tight_layout()

        debug_dir = "debuggraph"
        os.makedirs(debug_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        filename = f"fit_target_ibd200_n{n}_beta{beta_target:.4f}_{timestamp}.png"
        path = os.path.join(debug_dir, filename)

        plt.savefig(path, dpi=200)
        plt.close(fig)

        print(f"Debug scatter saved to: {path}")

    return gamma_target, theta_target, beta_target, mse, thetaT_X_target


def save_results(df: pd.DataFrame, cfg, out_dir: str = "toy_result"):
    os.makedirs(out_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    align_mode = getattr(cfg, "align_mode", "intersection")

    n_source_real = int(df["n_source"].iloc[0])
    n_target_real = int(df["n_target"].iloc[0])
    d_aligned_real = int(df["d_aligned"].iloc[0])

    filename = (
        f"real_linear_hmp2toibd_"
        f"align{align_mode}_"
        f"nsource{n_source_real}_"
        f"ntarget{n_target_real}_"
        f"daligned{d_aligned_real}_"
        f"nrep{cfg.n_rep}_"
        f"{timestamp}.csv"
    )

    path = os.path.join(out_dir, filename)
    df.to_csv(path, index=False)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    cfg = RealDataConfighmp2toibd200(
        # split sizes only; total n is determined by loaded data
        n_source_train=800,
        n_source_val=200,
        n_source_test=0,

        n_target_train=100,
        n_target_val=37,
        n_target_test=37,

        # placeholders for compatibility
        n_rep=20,
        # d=0,
        # noise_std=0.0,
        # eta=0.0,
    )

    cfg.align_mode = "intersection"

    save_csv = True
    rows = []

    print("startpoint message ==>")
    print(
        f"source split=({cfg.n_source_train}, {cfg.n_source_val}, {cfg.n_source_test}), "
        f"target split=({cfg.n_target_train}, {cfg.n_target_val}, {cfg.n_target_test})"
    )
    print(f"n_rep={cfg.n_rep}, seed = rep number")
    print(f"align_mode={cfg.align_mode}")
    print("\n")

    for rep in range(cfg.n_rep):
        seed = rep

        D = generate_dataset(
            cfg,
            seed=seed,
            debugmode=(rep == 0),
            base_dir="Datasets",
        )

        X_source = D["X_source"]
        y_source = D["y_source"]
        X_target = D["X_target"]
        y_target = D["y_target"]

        if rep == 0:
            print("\n===== DATASET SUMMARY (ACTUAL LOADED DATA) =====")
            print(f"X_source shape: {X_source.shape}")
            print(f"y_source shape: {y_source.shape}")
            print(f"X_target shape: {X_target.shape}")
            print(f"y_target shape: {y_target.shape}")

            print("\n--- class balance ---")
            src_vals, src_cnts = np.unique(y_source, return_counts=True)
            tgt_vals, tgt_cnts = np.unique(y_target, return_counts=True)
            print(f"source y counts: {dict(zip(src_vals.astype(int), src_cnts.astype(int)))}")
            print(f"target y counts: {dict(zip(tgt_vals.astype(int), tgt_cnts.astype(int)))}")

            print("\n--- aligned feature sanity ---")
            print(f"aligned feature dim: {X_source.shape[1]}")
            print(f"source all-zero features: {int((X_source == 0).all(axis=0).sum())}")
            print(f"target all-zero features: {int((X_target == 0).all(axis=0).sum())}")

            print("\n--- split shapes ---")
            print(f"source train: {D['source_splits']['train']['X'].shape}, y: {D['source_splits']['train']['y'].shape}")
            print(f"source val:   {D['source_splits']['val']['X'].shape}, y: {D['source_splits']['val']['y'].shape}")
            print(f"source test:  {D['source_splits']['test']['X'].shape}, y: {D['source_splits']['test']['y'].shape}")
            print(f"target train: {D['target_splits']['train']['X'].shape}, y: {D['target_splits']['train']['y'].shape}")
            print(f"target val:   {D['target_splits']['val']['X'].shape}, y: {D['target_splits']['val']['y'].shape}")
            print(f"target test:  {D['target_splits']['test']['X'].shape}, y: {D['target_splits']['test']['y'].shape}")
            print("===============================================\n")

        debugmode = (rep == 0)

        gamma_source, theta_source, mse_s, theta_source_X_source = fit_source(
            X_source, y_source, debugmode=debugmode
        )

        y_target_hat = gamma_source + X_target @ theta_source

        gamma_target, theta_target, beta_target, mse_t, theta_target_X_target = fit_target(
            X_target, y_target, y_target_hat, debugmode=debugmode
        )

        row = {
            "rep": rep,
            "seed": seed,
            "gamma_source": float(gamma_source),
            "gamma_target": float(gamma_target),
            "beta_target": float(beta_target),
            "mse_source": float(mse_s),
            "mse_target": float(mse_t),
            "n_source": int(X_source.shape[0]),
            "n_target": int(X_target.shape[0]),
            "d_aligned": int(X_source.shape[1]),
        }

        row["theta_source_X_source_mean"] = float(theta_source_X_source.mean())
        row["theta_source_X_source_std"] = float(theta_source_X_source.std(ddof=1))
        row["theta_target_X_target_mean"] = float(theta_target_X_target.mean())
        row["theta_target_X_target_std"] = float(theta_target_X_target.std(ddof=1))
        row["beta_target_y_target_hat_mean"] = float((beta_target * y_target_hat).mean())
        row["beta_target_y_target_hat_std"] = float((beta_target * y_target_hat).std(ddof=1))

        for j in range(len(theta_source)):
            row[f"theta_source_{j}"] = float(theta_source[j])

        for j in range(len(theta_target)):
            row[f"theta_target_{j}"] = float(theta_target[j])

        for j in range(len(theta_target)):
            row[f"delta_theta_{j}"] = float(theta_target[j] - theta_source[j])

        rows.append(row)

        print(
            f"[rep {rep:02d} | seed {seed}] "
            f"beta_target={beta_target:.4f} | "
            f"mse_s={mse_s:.6f} | mse_t={mse_t:.6f} | "
            f"theta_target_X_target_mean={row['theta_target_X_target_mean']:.4f} | "
            f"theta_target_X_target_std={row['theta_target_X_target_std']:.4f}"
        )

    df = pd.DataFrame(rows)

    print("\n")
    print("Summary ===>")
    for col in ["beta_target", "mse_source", "mse_target"]:
        print(f"{col:24s}: {df[col].mean():.6f} ± {df[col].std(ddof=1):.6f}")

    print("\ntheta(source)")
    source_cols = sorted([c for c in df.columns if c.startswith("theta_source_")])
    for col in source_cols:
        print(f"{col:24s}: {df[col].mean():.6f} ± {df[col].std(ddof=1):.6f}")

    print("\ntheta(target)")
    target_cols = sorted([c for c in df.columns if c.startswith("theta_target_")])
    for col in target_cols:
        print(f"{col:24s}: {df[col].mean():.6f} ± {df[col].std(ddof=1):.6f}")

    if save_csv:
        save_results(df, cfg)