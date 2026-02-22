
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
import numpy as np

import pandas as pd
from config import ExperimentConfig
from data_generation_toy import generate_dataset
from util_models import ols

def fit_source(X, y, debugmode = False):#fit source
    """
    y ~ gamma + alpha^T X
    Return:
        gamma
        alpha
        mse
    """
    n = X.shape[0]
    Z = np.column_stack([np.ones(n), X])

    b, y_pred, mse = ols(Z, y)

    gamma = b[0]
    alpha = b[1:]
    r2 = r2_score(y, y_pred)

    import os
    from datetime import datetime

    if debugmode:
        fig = plt.figure(figsize=(6,6))
        plt.scatter(y, y_pred, alpha=0.4)

        min_val = min(y.min(), y_pred.min())
        max_val = max(y.max(), y_pred.max())
        plt.plot([min_val, max_val],
                [min_val, max_val],
                linestyle="--")

        plt.xlabel("True y")
        plt.ylabel("Predicted y")
        plt.title("source OLS")

        alpha_str = ", ".join([f"{a:.4f}" for a in alpha])

        textstr = (
            f"Gamma = {gamma:.4f}\n"
            f"Alpha = [{alpha[0]:.4f}, {alpha[1]:.4f}]\n"
            f"MSE = {mse:.4f}\n"
            f"R² = {r2:.4f}"
        )

        plt.text(
            0.05, 0.95,
            textstr,
            transform=plt.gca().transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", alpha=0.3)
        )

        plt.gca().set_aspect('equal', adjustable='box')
        plt.tight_layout()

        # ============================
        # Save to debuggraph folder
        # ============================

        debug_dir = "debuggraph"
        os.makedirs(debug_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")

        filename = (
            f"fit_source_"
            f"n{len(y)}_"
            f"{timestamp}.png"
        )

        path = os.path.join(debug_dir, filename)

        plt.savefig(path, dpi=200)
        plt.close(fig)

        print(f"Debug scatter saved to: {path}")

    return gamma, alpha, mse



def fit_target(X, y, y_hat, debugmode = False):#fit target
    """
    y ~ gamma' + alpha^T X + beta * y_hat
    Return:
        gamma2
        alpha2
        beta
        mse
    """
    n = X.shape[0]
    Z = np.column_stack([np.ones(n), X, y_hat])

    b, y_pred, mse = ols(Z, y)

    gamma2 = b[0]
    alpha2 = b[1:-1]
    beta = b[-1]
    r2 = r2_score(y, y_pred)

    import os
    from datetime import datetime

    if debugmode:
        fig = plt.figure(figsize=(6,6))
        plt.scatter(y, y_pred, alpha=0.4)

        min_val = min(y.min(), y_pred.min())
        max_val = max(y.max(), y_pred.max())
        plt.plot([min_val, max_val],
                [min_val, max_val],
                linestyle="--")

        plt.xlabel("True y")
        plt.ylabel("Predicted y")
        plt.title("Target OLS")

        alpha_str = ", ".join([f"{a:.4f}" for a in alpha2])

        textstr = (
            f"Gamma = {gamma2:.4f}\n"
            f"Alpha = [{alpha2[0]:.4f}, {alpha2[1]:.4f}]\n"
            f"Beta = {beta:.4f}\n"
            f"MSE = {mse:.4f}\n"
            f"R² = {r2:.4f}"
        )

        plt.text(
            0.05, 0.95,
            textstr,
            transform=plt.gca().transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", alpha=0.3)
        )

        plt.gca().set_aspect('equal', adjustable='box')
        plt.tight_layout()

        # ============================
        # Save to debuggraph folder
        # ============================

        debug_dir = "debuggraph"
        os.makedirs(debug_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")

        filename = (
            f"fit_target_"
            f"n{n}_"
            f"beta{beta:.4f}_"
            f"{timestamp}.png"
        )

        path = os.path.join(debug_dir, filename)

        plt.savefig(path, dpi=200)
        plt.close(fig)

        print(f"Debug scatter saved to: {path}")

    return gamma2, alpha2, beta, mse


import os
from datetime import datetime

def save_results(df, cfg, out_dir="toy_result"):
    """
    Save df to ./toy_result with informative filename.
    """

    os.makedirs(out_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    # Safe float formatting for filenames
    def fmt(x):
        return str(x).replace("-", "m").replace(".", "p")

    filename = (
        f"toy_"
        f"n{cfg.n}_"
        f"d{cfg.d}_"
        f"noise{fmt(cfg.noise_std)}_"
        f"eta{fmt(cfg.eta)}_"
        f"nrep{cfg.n_rep}_"
        f"{timestamp}.csv"
    )

    path = os.path.join(out_dir, filename)
    df.to_csv(path, index=False)

    print(f"\nSaved: {path}")




if __name__ == "__main__":
    cfg = ExperimentConfig(
        n=10000,
        d=20,
        noise_std=0.1,
        eta=0.0,
        n_rep=100,
    )

    save_csv = True
   

    rows = []

    print("startpoint message ==>")
    print(f"n={cfg.n}, d={cfg.d}, noise_std={cfg.noise_std}, eta={cfg.eta}")
    print("n_rep={cfg.n_rep}, seed = rep number")
    print("\n")

    for rep in range(cfg.n_rep):
        seed = rep

        D = generate_dataset(cfg, seed, debugmode=(rep==0))

        X_source = D["X_source"]
        X_target = D["X_target"]
        y_s = D["y_source"]
        y_t = D["y_target"]

        # Only open debug mode for first replication
        debugmode = (rep == 0)

        gamma1, a1, mse_s = fit_source(X_source, y_s, debugmode=debugmode)

        y_t_hat = gamma1 + X_target @ a1
        gamma2, a2, beta, mse_t = fit_target(X_target, y_t, y_t_hat, debugmode=debugmode)

        row = {
            "rep": rep,
            "seed": seed,
            "gamma_source": float(gamma1),
            "gamma_target": float(gamma2),
            "beta": float(beta),
            "mse_source": float(mse_s),
            "mse_target": float(mse_t),
        }

        for j in range(len(a1)):
            row[f"alpha_source_{j}"] = float(a1[j])

        for j in range(len(a2)):
            row[f"alpha_target_{j}"] = float(a2[j])

        for j in range(len(a1)):
            row[f"delta_alpha_{j}"] = float(a2[j] - a1[j])

        rows.append(row)

        print(
            f"[rep {rep:02d} | seed {seed}] "
            f"beta={beta:.4f} | mse_s={mse_s:.4f} | mse_t={mse_t:.4f}"
        )

    df = pd.DataFrame(rows)

    print("\n")
    print("Summary ===>")
    for col in ["beta", "mse_source", "mse_target"]:
        print(f"{col:16s}: {df[col].mean():.4f} ± {df[col].std(ddof=1):.4f}")

    print("\nAlpha(source)")
    source_cols = sorted([c for c in df.columns if c.startswith("alpha_source_")])
    for col in source_cols:
        print(f"{col:16s}: {df[col].mean():.4f} ± {df[col].std(ddof=1):.4f}")

    print("\nAlpha(target)")
    target_cols = sorted([c for c in df.columns if c.startswith("alpha_target_")])
    for col in target_cols:
        print(f"{col:16s}: {df[col].mean():.4f} ± {df[col].std(ddof=1):.4f}")

    if save_csv:
        save_results(df, cfg)