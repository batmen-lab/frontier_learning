
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
import numpy as np

import pandas as pd
from config import ExperimentConfig
from Archieved.data_generation_shortcut import f_source_sqmulsum, generate_dataset, save_dataset
from util_models import ols

def fit_source(X, y, debugmode = False):#fit source

    n = X.shape[0]
    Z = np.column_stack([np.ones(n), X])

    b, y_pred, mse = ols(Z, y)

    gamma_source = b[0]
    theta_source = b[1:]
    r2 = r2_score(y, y_pred)


    thetaT_X_source = X @ theta_source  # (n,)
    thetaT_X_source_mean = float(thetaT_X_source.mean())


    import os
    from datetime import datetime

    if debugmode:
        fig = plt.figure(figsize=(6,6))
        plt.scatter(y, y_pred, alpha=0.01)

        min_val = min(y.min(), y_pred.min())
        max_val = max(y.max(), y_pred.max())
        plt.plot([min_val, max_val],
                [min_val, max_val],
                linestyle="--")

        plt.xlabel("True y")
        plt.ylabel("Predicted y")
        plt.title("source OLS")

        theta_str = ", ".join([f"{a:.4f}" for a in theta_source])

        textstr = (
            f"Gamma_source = {gamma_source:.4f}\n"
            f"theta_source = [{theta_source[0]:.4f}, {theta_source[1]:.4f}]\n"
            f"thetaT_X_source_mean = {thetaT_X_source_mean:.4f}\n"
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

    return gamma_source, theta_source, mse, thetaT_X_source



def fit_target(X, y, y_hat, debugmode = False):

    n = X.shape[0]
    Z = np.column_stack([np.ones(n), X, y_hat])

    b, y_pred, mse = ols(Z, y)

    gamma_target = b[0]
    theta_target = b[1:-1]
    beta_target = b[-1]
    r2 = r2_score(y, y_pred)

    thetaT_X_target = X @ theta_target  # (n,)
    thetaT_X_target_mean = float(thetaT_X_target.mean())



    import os
    from datetime import datetime

    if debugmode:
        fig = plt.figure(figsize=(6,6))
        plt.scatter(y, y_pred, alpha=0.01)

        min_val = min(y.min(), y_pred.min())
        max_val = max(y.max(), y_pred.max())
        plt.plot([min_val, max_val],
                [min_val, max_val],
                linestyle="--")

        plt.xlabel("True y")
        plt.ylabel("Predicted y")
        plt.title("Target OLS")

        theta_str = ", ".join([f"{a:.4f}" for a in theta_target])

        textstr = (
            f"Gamma_target = {gamma_target:.4f}\n"
            f"theta_target = [{theta_target[0]:.4f}, {theta_target[1]:.4f}]\n"
            f"thetaT_X_target_mean = {thetaT_X_target_mean:.4f}\n"
            f"Beta = {beta_target:.4f}\n"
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
            f"beta_target{beta_target:.4f}_"
            f"{timestamp}.png"
        )

        path = os.path.join(debug_dir, filename)

        plt.savefig(path, dpi=200)
        plt.close(fig)

        print(f"Debug scatter saved to: {path}")

    return gamma_target, theta_target, beta_target, mse, thetaT_X_target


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
        d=30,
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
        y_source = D["y_source"]
        y_target = D["y_target"]

        

        # Only open debug mode for first replication
        debugmode = (rep == 0)

        if debugmode:
            save_dataset(D, cfg, seed=seed)


        gamma_source, theta_source, mse_s, theta_source_X_source = fit_source(X_source, y_source, debugmode=debugmode)

        y_target_hat = gamma_source + X_target @ theta_source
        # y_target_hat = f_source_sqmulsum(X_target, cfg)

        gamma_target, theta_target, beta_target, mse_t, theta_target_X_target = fit_target(X_target, y_target, y_target_hat, debugmode=debugmode)

        

        row = {
            "rep": rep,
            "seed": seed,
            "gamma_source": float(gamma_source),
            "gamma_target": float(gamma_target),
            "beta_target": float(beta_target),
            "mse_source": float(mse_s),
            "mse_target": float(mse_t),
        }

        row["theta_source_X_source_mean"] = float(theta_source_X_source.mean())
        row["theta_source_X_source_std"]  = float(theta_source_X_source.std(ddof=1))
        row["theta_target_X_target_mean"] = float(theta_target_X_target.mean())
        row["theta_target_X_target_std"]  = float(theta_target_X_target.std(ddof=1))
        row["beta_target_y_target_hat_mean"] = float((beta_target * y_target_hat).mean())
        row["beta_target_y_target_hat_std"] = float((beta_target * y_target_hat).std(ddof=1))

  
        for j in range(len(theta_source)):
            row[f"theta_source_{j}"] = float(theta_source[j])

        for j in range(len(theta_target)):
            row[f"theta_target_{j}"] = float(theta_target[j])

        for j in range(len(theta_source)):
            row[f"delta_theta_{j}"] = float(theta_target[j] - theta_source[j])

        rows.append(row)

        print(
            f"[rep {rep:02d} | seed {seed}] "
            f"beta_target={beta_target:.4f} | mse_s={mse_s:.4f} | mse_t={mse_t:.4f} | theta_target_X_target_mean={row['theta_target_X_target_mean']:.4f} | theta_target_X_target_std={row['theta_target_X_target_std']:.4f}"
        )

    df = pd.DataFrame(rows)

    print("\n")
    print("Summary ===>")
    for col in ["beta_target", "mse_source", "mse_target"]:
        print(f"{col:16s}: {df[col].mean():.4f} ± {df[col].std(ddof=1):.4f}")

    print("\ntheta(source)")
    source_cols = sorted([c for c in df.columns if c.startswith("theta_source_")])
    for col in source_cols:
        print(f"{col:16s}: {df[col].mean():.4f} ± {df[col].std(ddof=1):.4f}")

    print("\ntheta(target)")
    target_cols = sorted([c for c in df.columns if c.startswith("theta_target_")])
    for col in target_cols:
        print(f"{col:16s}: {df[col].mean():.4f} ± {df[col].std(ddof=1):.4f}")


    if save_csv:
        save_results(df, cfg)