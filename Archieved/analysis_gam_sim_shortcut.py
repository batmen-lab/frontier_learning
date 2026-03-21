import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

import statsmodels.api as sm
from statsmodels.gam.generalized_additive_model import GLMGam
from statsmodels.gam.smooth_basis import BSplines

from config import ExperimentConfig
from Archieved.data_generation_shortcut import generate_dataset


# ============================================================
# Helpers
# ============================================================

def make_knot_kwds(lb, ub):
    d = lb.shape[0]
    return [
        {
            "spacing": "quantile",
            "lower_bound": float(lb[j]),
            "upper_bound": float(ub[j]),
        }
        for j in range(d)
    ]


def scatter_debug(y, y_pred, title, textstr, filename):
    os.makedirs("debuggraph", exist_ok=True)
    fig = plt.figure(figsize=(6, 6))
    plt.scatter(y, y_pred, alpha=0.01)

    lo = float(min(y.min(), y_pred.min()))
    hi = float(max(y.max(), y_pred.max()))
    plt.plot([lo, hi], [lo, hi], linestyle="--")

    plt.xlabel("True y")
    plt.ylabel("Predicted y")
    plt.title(title)

    plt.text(
        0.05, 0.95, textstr,
        transform=plt.gca().transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", alpha=0.3),
    )

    plt.gca().set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close(fig)
    print(f"Debug scatter saved to: {filename}")


# ============================================================
# SOURCE GAM
# y = sum_j f_j(x_j)
# - spline basis include_intercept=False
# - overall intercept removed
# ============================================================

def fit_source_gam(
    X, y,
    n_splines=20,
    degree=3,
    lam=None,
    knot_lb=None,
    knot_ub=None,
    debugmode=False,
):
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    n, d = X.shape

    knot_kwds = make_knot_kwds(knot_lb, knot_ub)

    bs = BSplines(
        X,
        df=[n_splines] * d,
        degree=[degree] * d,
        include_intercept=False,
        knot_kwds=knot_kwds,
    )

    # they call x exogenous variables, so just use short exog0 as X0. 
    #and X-0 is for intercept term in model
    exog0 = np.zeros((n, 1))

    model = GLMGam(
        y,
        exog=exog0,
        smoother=bs,
        family=sm.families.Gaussian(),
        hasconst=False,
        alpha=lam,
    )

    res = model.fit()

    y_pred = res.predict(exog=exog0, exog_smooth=X)
    mse = float(np.mean((y - y_pred) ** 2))
    r2 = float(r2_score(y, y_pred))

    gamma = 0.0

    B = bs.transform(X)
    K = B.shape[1]
    smooth_params = res.params[-K:]  # robust extraction
    thetaX = B @ smooth_params

    if debugmode:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = f"debuggraph/source_{ts}.png"
        text = (
            f"gamma=0\n"
            f"MSE={mse:.4f}\n"
            f"R2={r2:.4f}\n"
            f"mean(thetaX)={thetaX.mean():.4f}"
        )
        scatter_debug(y, y_pred, "Source GAM", text, path)

    return gamma, mse, thetaX, y_pred, res


# ============================================================
# TARGET GAM
# y = beta*y_hat + sum_j f_j(x_j)
# - no intercept
# ============================================================

def fit_target_gam(
    X, y, y_hat,
    n_splines=20,
    degree=3,
    lam=None,
    knot_lb=None,
    knot_ub=None,
    debugmode=False,
):
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    y_hat = np.asarray(y_hat).ravel()
    n, d = X.shape

    knot_kwds = make_knot_kwds(knot_lb, knot_ub)

    bs = BSplines(
        X,
        df=[n_splines] * d,
        degree=[degree] * d,
        include_intercept=False,
        knot_kwds=knot_kwds,
    )

    exog = y_hat.reshape(-1, 1)

    model = GLMGam(
        y,
        exog=exog,
        smoother=bs,
        family=sm.families.Gaussian(),
        hasconst=False,
        alpha=lam,
    )

    res = model.fit()

    y_pred = res.predict(exog=exog, exog_smooth=X)
    mse = float(np.mean((y - y_pred) ** 2))
    r2 = float(r2_score(y, y_pred))

    gamma = 0.0
    beta = float(res.params[0])
    beta_yhat = beta * y_hat

    B = bs.transform(X)
    K = B.shape[1]
    smooth_params = res.params[-K:]
    thetaX = B @ smooth_params

    if debugmode:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = f"debuggraph/target_{ts}.png"
        text = (
            f"gamma=0\n"
            f"beta={beta:.4f}\n"
            f"MSE={mse:.4f}\n"
            f"R2={r2:.4f}"
        )
        scatter_debug(y, y_pred, "Target GAM", text, path)

    return gamma, beta, mse, thetaX, beta_yhat, y_pred, res


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    cfg = ExperimentConfig(
        n=10000,
        d=20,
        noise_std=0.1,
        eta=0.0,
        n_rep=10,
    )

    n_splines = 20
    lam = 0.6

    rows = []

    for rep in range(cfg.n_rep):
        seed = rep
        D = generate_dataset(cfg, seed, debugmode=(rep == 0))

        Xs = D["X_source"]
        Xt = D["X_target"]
        ys = D["y_source"]
        yt = D["y_target"]

        # pooled bounds to avoid knot error
        X_all = np.vstack([Xs, Xt])
        lb = X_all.min(axis=0) - 1e-6
        ub = X_all.max(axis=0) + 1e-6

        gamma_s, mse_s, thetaX_s, ypred_s, res_s = fit_source_gam(
            Xs, ys,
            n_splines=n_splines,
            lam=lam,
            knot_lb=lb,
            knot_ub=ub,
            debugmode=(rep == 0),
        )

        exog0 = np.zeros((Xt.shape[0], 1))
        y_hat_t = res_s.predict(exog=exog0, exog_smooth=Xt)

        gamma_t, beta_t, mse_t, thetaX_t, beta_yhat_t, ypred_t, res_t = fit_target_gam(
            Xt, yt, y_hat_t,
            n_splines=n_splines,
            lam=lam,
            knot_lb=lb,
            knot_ub=ub,
            debugmode=(rep == 0),
        )

        beta_yhat_t = beta_t * y_hat_t

        rows.append({
            "rep": rep,
            "beta_target": beta_t,
            "mse_source": mse_s,
            "mse_target": mse_t,
            "thetaX_target_mean": thetaX_t.mean(),
            "beta_yhat_target_mean": beta_yhat_t.mean(),
        })

        print(
            f"[rep {rep:02d}] "
            f"beta={beta_t:.4f} "
            f"mse_s={mse_s:.4f} "
            f"mse_t={mse_t:.4f}"
        )

    df = pd.DataFrame(rows)

    print("\nSummary ===>")
    print(df.mean())

    os.makedirs("toy_result", exist_ok=True)
    df.to_csv("toy_result/toy_gam_statsmodels.csv", index=False)