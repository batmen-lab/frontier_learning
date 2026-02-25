# run.py

import numpy as np
import pandas as pd

from src.config import ExperimentConfig
from src.data_generation_toy import generate_dataset
from src.util_models import fit_baseline, fit_extended


def run(cfg: ExperimentConfig, save_csv: bool = True, csv_name: str = "results.csv"):

    rows = []

    print("startpoint message ==>")
    print(f"n={cfg.n}, d={cfg.d}, noise_std={cfg.noise_std}, eta={cfg.eta}")
    print(f"n_rep={cfg.n_rep}, seed = rep number")
    print("/n")

    for rep in range(cfg.n_rep):
        seed = rep

      
        D = generate_dataset(cfg, seed)
        X = D["X"]
        y_s = D["y_source"]
        y_t = D["y_target"]

      
        g1, a1, mse_s = fit_baseline(X, y_s)

      
        y_hat = y_s
        g2, a2, beta, mse_t = fit_extended(X, y_t, y_hat)

        

        # record
        row = {
            "rep": rep,
            "seed": seed,
            "beta": float(beta),
            "mse_source": float(mse_s),
            "mse_target": float(mse_t),
        }

        #source alpha
        for j in range(len(a1)):
            row[f"alpha_source_{j}"] = float(a1[j])

        # TTarget alpha
        for j in range(len(a2)):
            row[f"alpha_target_{j}"] = float(a2[j])

        # difference of each dim of alpha
        for j in range(len(a1)):
            row[f"delta_alpha_{j}"] = float(a2[j] - a1[j])


        rows.append(row)

        # print necessary info
        print(
            f"[rep {rep:02d} | seed {seed}] "
            f"beta={beta:.4f} | "
            f"mse_s={mse_s:.4f} | mse_t={mse_t:.4f} | "
           
        )

    df = pd.DataFrame(rows)

    print("/n")
    print("Summary ===>")
    for col in ["beta", "mse_source", "mse_target"]:
        print(f"{col:16s}: {df[col].mean():.4f} ± {df[col].std(ddof=1):.4f}")

    
    print("\nAlpha(source)")

    source_cols = sorted([c for c in df.columns if c.startswith("alpha_source_")])

    for col in source_cols:
        print(f"{col:16s}: {df[col].mean():.4f} ± {df[col].std(ddof=1):.4f}")

    print("\nAlphatarget")

    target_cols = sorted([c for c in df.columns if c.startswith("alpha_target_")])

    for col in target_cols:
        print(f"{col:16s}: {df[col].mean():.4f} ± {df[col].std(ddof=1):.4f}")




    if save_csv:
        df.to_csv(csv_name, index=False)
        print(f"\nSaved: {csv_name}")

  
    return df


if __name__ == "__main__":
    cfg = ExperimentConfig(
        n=20,
        d=2,
        noise_std=0.1,
        eta=1.0,
        n_rep=100,

    )

    run(cfg, save_csv=True, csv_name="results.csv")