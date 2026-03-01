import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
import numpy as np
import pandas as pd

from config import ExperimentConfig
from data_generation_toy import generate_dataset, save_dataset
from util_models import gam


# =========================
# GAM utilities (no projection)
# =========================
def _ensure_pygam():
    try:
        from pygam import LinearGAM, s, l
        return LinearGAM, s, l
    except ImportError as e:
        raise ImportError("pyGAM is not installed. Install with: pip install pygam") from e


# def _term_contribution(model, X, term_idx: int) -> np.ndarray:
#     """
#     Return per-sample contribution of ONE term (term_idx) to the linear predictor.
#     Works for smooth terms s(j) and linear term l(j).
#     """
#     X = np.asarray(X)
#     M = model._modelmat(X)  # (n, n_coef)
#     coef_idx = model.terms.get_coef_indices(term_idx)
#     return M[:, coef_idx] @ model.coef_[coef_idx]


# def _intercept_contribution(model, X) -> np.ndarray:
#     """
#     Per-sample intercept contribution. In pyGAM, intercept is coef_[0] and the
#     corresponding design column is all ones in modelmat.
#     Safer to compute from modelmat col 0.
#     """
#     X = np.asarray(X)
#     M = model._modelmat(X)
#     return M[:, [0]] @ model.coef_[[0]]  # (n,1)


def fit_source_gam(X, y, n_splines: int = 20, lam: float = 0.6, debugmode: bool = False):
    LinearGAM, s, _ = _ensure_pygam()
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    n, d = X.shape

    terms = s(0, n_splines=n_splines)
    for j in range(1, d):
        terms += s(j, n_splines=n_splines)

    model = LinearGAM(terms, lam=lam).fit(X, y)

    y_pred_source = model.predict(X)
    mse = float(np.mean((y - y_pred_source) ** 2))
    r2 = float(r2_score(y, y_pred_source))

    # -----------------------------
    # OFFICIAL-STYLE extraction:
    #   gamma = intercept term coef
    #   thetaX = sum over smooth terms contributions
    # -----------------------------
    intercept_term_idx = None
    for k in range(len(model.terms)):
        if type(model.terms[k]).__name__ == "Intercept":
            intercept_term_idx = k
            break
    if intercept_term_idx is None:
        raise RuntimeError("Intercept term not found in model.terms")

    idx_int = model.terms.get_coef_indices(intercept_term_idx)
    if len(idx_int) != 1:
        raise RuntimeError(f"Expected 1 intercept coef, got {len(idx_int)}")
    gamma_source = float(model.coef_[idx_int[0]])

    # theta(X): sum contributions of smooth terms only (exclude intercept)
    M = model._modelmat(X)  # (n, n_coef)
    thetaX_source = np.zeros(n, dtype=float)

    for k in range(len(model.terms)):
        name = type(model.terms[k]).__name__
        if name == "SplineTerm":
            idx = model.terms.get_coef_indices(k)
            thetaX_source += (M[:, idx] @ model.coef_[idx])

    if debugmode:
        import os
        from datetime import datetime

        fig = plt.figure(figsize=(6, 6))
        plt.scatter(y, y_pred_source, alpha=0.01)
        min_val = float(min(y.min(), y_pred_source.min()))
        max_val = float(max(y.max(), y_pred_source.max()))
        plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")
        plt.xlabel("True y")
        plt.ylabel("Predicted y")
        plt.title("source GAM")

        textstr = (
            f"n_splines={n_splines}\n"
            f"lam={lam}\n"
            f"gamma(intercept)={gamma_source:.4f}\n"
            f"mean(thetaX_source)={thetaX_source.mean():.4f}\n"
            f"std(thetaX_source)={thetaX_source.std(ddof=1):.4f}\n"
            f"MSE={mse:.4f}\n"
            f"R²={r2:.4f}"
        )
        plt.text(
            0.05, 0.95, textstr,
            transform=plt.gca().transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", alpha=0.3),
        )
        plt.gca().set_aspect("equal", adjustable="box")
        plt.tight_layout()

        debug_dir = "debuggraph"
        os.makedirs(debug_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = os.path.join(debug_dir, f"fit_source_gam_n{n}_{timestamp}.png")
        plt.savefig(path, dpi=200)
        plt.close(fig)
        print(f"Debug scatter saved to: {path}")

    return gamma_source, mse, thetaX_source, y_pred_source, model




# baseline GAM
def fit_target_gam(X, y, y_hat, n_splines: int = 20, lam: float = 0.6, debugmode: bool = False):
    LinearGAM, s, l = _ensure_pygam()
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    y_hat = np.asarray(y_hat).ravel()
    n, d = X.shape

    X_stack_yhat = np.column_stack([X, y_hat])

    terms = s(0, n_splines=n_splines)
    for j in range(1, d):
        terms += s(j, n_splines=n_splines)
    terms += l(d)

    model = LinearGAM(terms, lam=lam).fit(X_stack_yhat, y)

    y_pred_target = model.predict(X_stack_yhat)
    mse = float(np.mean((y - y_pred_target) ** 2))
    r2 = float(r2_score(y, y_pred_target))

    # -----------------------------
    # OFFICIAL-STYLE extraction:
    #   gamma from Intercept term
    #   beta from LinearTerm(feature=d)
    #   thetaX from SplineTerm sums (only X terms)
    # -----------------------------
    intercept_term_idx = None
    linear_yhat_term_idx = None

    for k in range(len(model.terms)):
        t = model.terms[k]
        name = type(t).__name__
        if name == "Intercept":
            intercept_term_idx = k
        elif name == "LinearTerm" and getattr(t, "feature", None) == d:
            linear_yhat_term_idx = k

    if intercept_term_idx is None:
        raise RuntimeError("Intercept term not found in model.terms")
    if linear_yhat_term_idx is None:
        raise RuntimeError("LinearTerm for y_hat not found (feature=d)")

    idx_int = model.terms.get_coef_indices(intercept_term_idx)
    if len(idx_int) != 1:
        raise RuntimeError(f"Expected 1 intercept coef, got {len(idx_int)}")
    gamma_target = float(model.coef_[idx_int[0]])

    idx_beta = model.terms.get_coef_indices(linear_yhat_term_idx)
    if len(idx_beta) != 1:
        raise RuntimeError(f"Expected 1 beta coef, got {len(idx_beta)}")
    beta_target = float(model.coef_[idx_beta[0]])
    beta_yhat = beta_target * y_hat

    # theta(X): sum contributions of smooth terms only (exclude intercept, exclude y_hat linear)
    M = model._modelmat(X_stack_yhat)  # (n, n_coef)
    thetaX_target = np.zeros(n, dtype=float)
    for k in range(len(model.terms)):
        name = type(model.terms[k]).__name__
        if name == "SplineTerm":
            idx = model.terms.get_coef_indices(k)
            thetaX_target += (M[:, idx] @ model.coef_[idx])

    if debugmode:
        import os
        from datetime import datetime

        # finite-diff sanity check for beta
        delta = 1.0
        X_stack_yhat2 = X_stack_yhat.copy()
        X_stack_yhat2[:, d] += delta
        diff = model.predict(X_stack_yhat2) - model.predict(X_stack_yhat)
        print("beta extracted:", beta_target)
        print("mean diff:", float(diff.mean()))
        print("std diff:", float(diff.std(ddof=1)))

        print(model.terms)
        for k in range(len(model.terms)):
            idx = model.terms.get_coef_indices(k)
            print(k, type(model.terms[k]).__name__, idx, model.coef_[idx])

        fig = plt.figure(figsize=(6, 6))
        plt.scatter(y, y_pred_target, alpha=0.01)
        min_val = float(min(y.min(), y_pred_target.min()))
        max_val = float(max(y.max(), y_pred_target.max()))
        plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")
        plt.xlabel("True y")
        plt.ylabel("Predicted y")
        plt.title("target GAM (with beta*y_hat)")

        share = float(np.mean(np.abs(beta_yhat)) / (np.mean(np.abs(thetaX_target)) + 1e-12))
        textstr = (
            f"n_splines={n_splines}\n"
            f"lam={lam}\n"
            f"gamma(intercept)={gamma_target:.4f}\n"
            f"beta={beta_target:.4f}\n"
            f"mean(|beta*yhat|)/mean(|thetaX|)={share:.4f}\n"
            f"MSE={mse:.4f}\n"
            f"R²={r2:.4f}"
        )
        plt.text(
            0.05, 0.95, textstr,
            transform=plt.gca().transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", alpha=0.3),
        )
        plt.gca().set_aspect("equal", adjustable="box")
        plt.tight_layout()

        debug_dir = "debuggraph"
        os.makedirs(debug_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = os.path.join(debug_dir, f"fit_target_gam_n{n}_beta{beta_target:.4f}_{timestamp}.png")
        plt.savefig(path, dpi=200)
        plt.close(fig)
        print(f"Debug scatter saved to: {path}")

    return gamma_target, beta_target, mse, thetaX_target, beta_yhat, y_pred_target, model



def fit_target_gam_zero_thetaX_mean(
    X, y, y_hat, n_splines: int = 20, lam: float = 0.6, debugmode: bool = False
):
    """
    Same as fit_target_gam, but post-process the decomposition so that
        mean(thetaX_target) == 0
    by shifting the mean into gamma_target:
        gamma_target <- gamma_target + mean(thetaX_target)
        thetaX_target <- thetaX_target - mean(thetaX_target)

    IMPORTANT:
      - model predictions are NOT changed
      - only (gamma_target, thetaX_target) decomposition changes
      - beta_target and beta_yhat are unchanged
    """
    LinearGAM, s, l = _ensure_pygam()
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    y_hat = np.asarray(y_hat).ravel()
    n, d = X.shape

    X_stack_yhat = np.column_stack([X, y_hat])

    terms = s(0, n_splines=n_splines)
    for j in range(1, d):
        terms += s(j, n_splines=n_splines)
    terms += l(d)

    model = LinearGAM(terms, lam=lam).fit(X_stack_yhat, y)

    y_pred_target = model.predict(X_stack_yhat)
    mse = float(np.mean((y - y_pred_target) ** 2))
    r2 = float(r2_score(y, y_pred_target))

    # --- OFFICIAL-STYLE extraction ---
    intercept_term_idx = None
    linear_yhat_term_idx = None
    for k in range(len(model.terms)):
        t = model.terms[k]
        name = type(t).__name__
        if name == "Intercept":
            intercept_term_idx = k
        elif name == "LinearTerm" and getattr(t, "feature", None) == d:
            linear_yhat_term_idx = k

    if intercept_term_idx is None:
        raise RuntimeError("Intercept term not found in model.terms")
    if linear_yhat_term_idx is None:
        raise RuntimeError("LinearTerm for y_hat not found (feature=d)")

    idx_int = model.terms.get_coef_indices(intercept_term_idx)
    if len(idx_int) != 1:
        raise RuntimeError(f"Expected 1 intercept coef, got {len(idx_int)}")
    gamma_target = float(model.coef_[idx_int[0]])

    idx_beta = model.terms.get_coef_indices(linear_yhat_term_idx)
    if len(idx_beta) != 1:
        raise RuntimeError(f"Expected 1 beta coef, got {len(idx_beta)}")
    beta_target = float(model.coef_[idx_beta[0]])
    beta_yhat = beta_target * y_hat

    # theta(X): sum contributions of smooth terms only
    M = model._modelmat(X_stack_yhat)
    thetaX_target = np.zeros(n, dtype=float)
    for k in range(len(model.terms)):
        if type(model.terms[k]).__name__ == "SplineTerm":
            idx = model.terms.get_coef_indices(k)
            thetaX_target += (M[:, idx] @ model.coef_[idx])

    # -----------------------------
    # NEW: force mean(thetaX_target) == 0 in the decomposition
    # -----------------------------
    shift = float(thetaX_target.mean())
    thetaX_target = thetaX_target - shift
    gamma_target = gamma_target + shift

    if debugmode:
        import os
        from datetime import datetime

        # sanity check: mean thetaX should be ~0
        print("thetaX_target mean after centering:", float(thetaX_target.mean()))

        # finite-diff sanity check for beta
        delta = 1.0
        X_stack_yhat2 = X_stack_yhat.copy()
        X_stack_yhat2[:, d] += delta
        diff = model.predict(X_stack_yhat2) - model.predict(X_stack_yhat)
        print("beta extracted:", beta_target)
        print("mean diff:", float(diff.mean()))
        print("std diff:", float(diff.std(ddof=1)))

        fig = plt.figure(figsize=(6, 6))
        plt.scatter(y, y_pred_target, alpha=0.01)
        min_val = float(min(y.min(), y_pred_target.min()))
        max_val = float(max(y.max(), y_pred_target.max()))
        plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")
        plt.xlabel("True y")
        plt.ylabel("Predicted y")
        plt.title("target GAM (beta*y_hat, thetaX mean=0)")

        share = float(np.mean(np.abs(beta_yhat)) / (np.mean(np.abs(thetaX_target)) + 1e-12))
        textstr = (
            f"n_splines={n_splines}\n"
            f"lam={lam}\n"
            f"gamma(centered)={gamma_target:.4f}\n"
            f"beta={beta_target:.4f}\n"
            f"mean(thetaX)=0 by construction\n"
            f"mean(|beta*yhat|)/mean(|thetaX|)={share:.4f}\n"
            f"MSE={mse:.4f}\n"
            f"R²={r2:.4f}"
        )
        plt.text(
            0.05, 0.95, textstr,
            transform=plt.gca().transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", alpha=0.3),
        )
        plt.gca().set_aspect("equal", adjustable="box")
        plt.tight_layout()

        debug_dir = "debuggraph"
        os.makedirs(debug_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = os.path.join(debug_dir, f"fit_target_gam_zeroThetaMean_n{n}_beta{beta_target:.4f}_{timestamp}.png")
        plt.savefig(path, dpi=200)
        plt.close(fig)
        print(f"Debug scatter saved to: {path}")

    return gamma_target, beta_target, mse, thetaX_target, beta_yhat, y_pred_target, model



#GAM without intercept (force gamma=0)
def fit_target_gam_no_intercept(
    X, y, y_hat, n_splines: int = 20, lam: float = 0.6, debugmode: bool = False
):
    LinearGAM, s, l = _ensure_pygam()
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    y_hat = np.asarray(y_hat).ravel()
    n, d = X.shape

    X_stack_yhat = np.column_stack([X, y_hat])

    terms = s(0, n_splines=n_splines)
    for j in range(1, d):
        terms += s(j, n_splines=n_splines)
    terms += l(d)

    model = LinearGAM(terms, lam=lam, fit_intercept=False).fit(X_stack_yhat, y)

    y_pred_target = model.predict(X_stack_yhat)
    mse = float(np.mean((y - y_pred_target) ** 2))
    r2 = float(r2_score(y, y_pred_target))

    # gamma is forced to 0 when fit_intercept=False
    gamma_target = 0.0

    # beta: coefficient for LinearTerm(feature=d)
    linear_yhat_term_idx = None
    for k in range(len(model.terms)):
        t = model.terms[k]
        if type(t).__name__ == "LinearTerm" and getattr(t, "feature", None) == d:
            linear_yhat_term_idx = k
            break
    if linear_yhat_term_idx is None:
        raise RuntimeError("LinearTerm for y_hat not found (feature=d)")

    idx_beta = model.terms.get_coef_indices(linear_yhat_term_idx)
    if len(idx_beta) != 1:
        raise RuntimeError(f"Expected 1 beta coef, got {len(idx_beta)}")
    beta_target = float(model.coef_[idx_beta[0]])
    beta_yhat = beta_target * y_hat

    # theta(X): sum contributions of smooth terms only (no intercept term exists)
    M = model._modelmat(X_stack_yhat)  # (n, n_coef)
    thetaX_target = np.zeros(n, dtype=float)
    for k in range(len(model.terms)):
        if type(model.terms[k]).__name__ == "SplineTerm":
            idx = model.terms.get_coef_indices(k)
            thetaX_target += (M[:, idx] @ model.coef_[idx])

    if debugmode:
        # finite-diff sanity check for beta
        delta = 1.0
        X_stack_yhat2 = X_stack_yhat.copy()
        X_stack_yhat2[:, d] += delta
        diff = model.predict(X_stack_yhat2) - model.predict(X_stack_yhat)
        print("beta extracted:", beta_target)
        print("mean diff:", float(diff.mean()))
        print("std diff:", float(diff.std(ddof=1)))

        print(model.terms)
        for k in range(len(model.terms)):
            idx = model.terms.get_coef_indices(k)
            print(k, type(model.terms[k]).__name__, idx, model.coef_[idx])

        import os
        from datetime import datetime
        fig = plt.figure(figsize=(6, 6))
        plt.scatter(y, y_pred_target, alpha=0.01)
        min_val = float(min(y.min(), y_pred_target.min()))
        max_val = float(max(y.max(), y_pred_target.max()))
        plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")
        plt.xlabel("True y")
        plt.ylabel("Predicted y")
        plt.title("target GAM (no intercept, with beta*y_hat)")

        share = float(np.mean(np.abs(beta_yhat)) / (np.mean(np.abs(thetaX_target)) + 1e-12))
        textstr = (
            f"n_splines={n_splines}\n"
            f"lam={lam}\n"
            f"gamma(intercept)=0.0000\n"
            f"beta={beta_target:.4f}\n"
            f"mean(|beta*yhat|)/mean(|thetaX|)={share:.4f}\n"
            f"MSE={mse:.4f}\n"
            f"R²={r2:.4f}"
        )
        plt.text(
            0.05, 0.95, textstr,
            transform=plt.gca().transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", alpha=0.3),
        )
        plt.gca().set_aspect("equal", adjustable="box")
        plt.tight_layout()

        debug_dir = "debuggraph"
        os.makedirs(debug_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = os.path.join(debug_dir, f"fit_target_gam_no_intercept_n{n}_beta{beta_target:.4f}_{timestamp}.png")
        plt.savefig(path, dpi=200)
        plt.close(fig)
        print(f"Debug scatter saved to: {path}")

    return gamma_target, beta_target, mse, thetaX_target, beta_yhat, y_pred_target, model

#GAM with cross terms 
# def fit_target_gam(X, y, y_hat, n_splines: int = 20, lam: float = 0.6, debugmode: bool = False):
#     LinearGAM, s, l = _ensure_pygam()
#     # te 需要单独 import
#     from pygam import te

#     X = np.asarray(X)
#     y = np.asarray(y).ravel()
#     y_hat = np.asarray(y_hat).ravel()
#     n, d = X.shape
#     if d != 20:
#         raise ValueError(f"This cross-term spec assumes d=20, got d={d}")

#     X_stack_yhat = np.column_stack([X, y_hat])

#     # -----------------------------
#     # Terms:
#     #   sum_{j=0}^{19} s(j)           (main effects)
#     # + te(0,1)+te(2,3)+...+te(18,19) (10 pairwise interactions)
#     # + l(20)                         (plugin linear y_hat)
#     # + intercept (auto)
  

#     terms = s(0, n_splines=n_splines)
#     for j in range(1, d):
#         terms += s(j, n_splines=n_splines)

#     # cross-terms: (0,2),(1,3),...,(16,18),(17,19)
#     for block_start in range(0, d, 4):
#         if block_start + 3 >= d:
#             break
#         terms += te(block_start + 0, block_start + 2, n_splines=n_splines)
#         terms += te(block_start + 1, block_start + 3, n_splines=n_splines)

#     terms += l(d)

#     model = LinearGAM(terms, lam=lam).fit(X_stack_yhat, y)

#     y_pred_target = model.predict(X_stack_yhat)
#     mse = float(np.mean((y - y_pred_target) ** 2))
#     r2 = float(r2_score(y, y_pred_target))

#     # -----------------------------
#     # OFFICIAL-STYLE extraction:
#     #   gamma from Intercept term
#     #   beta from LinearTerm(feature=d)
#     #   thetaX from all smooth terms (SplineTerm + TensorTerm), exclude intercept and y_hat linear
#     # -----------------------------
#     intercept_term_idx = None
#     linear_yhat_term_idx = None

#     for k in range(len(model.terms)):
#         t = model.terms[k]
#         name = type(t).__name__
#         if name == "Intercept":
#             intercept_term_idx = k
#         elif name == "LinearTerm" and getattr(t, "feature", None) == d:
#             linear_yhat_term_idx = k

#     if intercept_term_idx is None:
#         raise RuntimeError("Intercept term not found in model.terms")
#     if linear_yhat_term_idx is None:
#         raise RuntimeError("LinearTerm for y_hat not found (feature=d)")

#     idx_int = model.terms.get_coef_indices(intercept_term_idx)
#     if len(idx_int) != 1:
#         raise RuntimeError(f"Expected 1 intercept coef, got {len(idx_int)}")
#     gamma_target = float(model.coef_[idx_int[0]])

#     idx_beta = model.terms.get_coef_indices(linear_yhat_term_idx)
#     if len(idx_beta) != 1:
#         raise RuntimeError(f"Expected 1 beta coef, got {len(idx_beta)}")
#     beta_target = float(model.coef_[idx_beta[0]])
#     beta_yhat = beta_target * y_hat

#     # theta(X): sum contributions of ALL smooth terms (1D + 2D), exclude intercept and y_hat linear
#     M = model._modelmat(X_stack_yhat)  # (n, n_coef)
#     thetaX_target = np.zeros(n, dtype=float)

#     for k in range(len(model.terms)):
#         name = type(model.terms[k]).__name__
#         if name in ("SplineTerm", "TensorTerm"):   # TensorTerm corresponds to te()
#             idx = model.terms.get_coef_indices(k)
#             thetaX_target += (M[:, idx] @ model.coef_[idx])

#     if debugmode:
#         import os
#         from datetime import datetime

#         # finite-diff sanity check for beta (should still hold)
#         delta = 1.0
#         X_stack_yhat2 = X_stack_yhat.copy()
#         X_stack_yhat2[:, d] += delta
#         diff = model.predict(X_stack_yhat2) - model.predict(X_stack_yhat)
#         print("beta extracted:", beta_target)
#         print("mean diff:", float(diff.mean()))
#         print("std diff:", float(diff.std(ddof=1)))

#         print(model.terms)
#         for k in range(len(model.terms)):
#             idx = model.terms.get_coef_indices(k)
#             print(k, type(model.terms[k]).__name__, idx, model.coef_[idx])

#         fig = plt.figure(figsize=(6, 6))
#         plt.scatter(y, y_pred_target, alpha=0.01)
#         min_val = float(min(y.min(), y_pred_target.min()))
#         max_val = float(max(y.max(), y_pred_target.max()))
#         plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")
#         plt.xlabel("True y")
#         plt.ylabel("Predicted y")
#         plt.title("target GAM (with beta*y_hat + te pairs)")

#         share = float(np.mean(np.abs(beta_yhat)) / (np.mean(np.abs(thetaX_target)) + 1e-12))
#         textstr = (
#             f"n_splines={n_splines}\n"
#             f"lam={lam}\n"
#             f"gamma(intercept)={gamma_target:.4f}\n"
#             f"beta={beta_target:.4f}\n"
#             f"mean(|beta*yhat|)/mean(|thetaX|)={share:.4f}\n"
#             f"MSE={mse:.4f}\n"
#             f"R²={r2:.4f}"
#         )
#         plt.text(
#             0.05, 0.95, textstr,
#             transform=plt.gca().transAxes,
#             verticalalignment="top",
#             bbox=dict(boxstyle="round", alpha=0.3),
#         )
#         plt.gca().set_aspect("equal", adjustable="box")
#         plt.tight_layout()

#         debug_dir = "debuggraph"
#         os.makedirs(debug_dir, exist_ok=True)
#         timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
#         path = os.path.join(debug_dir, f"fit_target_gam_te_n{n}_beta{beta_target:.4f}_{timestamp}.png")
#         plt.savefig(path, dpi=200)
#         plt.close(fig)
#         print(f"Debug scatter saved to: {path}")

#     return gamma_target, beta_target, mse, thetaX_target, beta_yhat, y_pred_target, model

# =========================
# Save results (same style)
# =========================
import os
from datetime import datetime

def save_results(df, cfg, out_dir="toy_result"):
    os.makedirs(out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    def fmt(x):
        return str(x).replace("-", "m").replace(".", "p")

    filename = (
        f"toy_gam_"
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


# =========================
# Main loop (same structure)
# =========================
if __name__ == "__main__":
    cfg = ExperimentConfig(
        n=10000,
        d=20,
        noise_std=0.1,
        eta=16.0,
        n_rep=10,
    )

    save_csv = True
    rows = []

    print("startpoint message ==>")
    print(f"n={cfg.n}, d={cfg.d}, noise_std={cfg.noise_std}, eta={cfg.eta}")
    print(f"n_rep={cfg.n_rep}, seed = rep number")
    print("\n")

    # GAM hyperparams
    n_splines = 20
    lam = 0.6

    for rep in range(cfg.n_rep):
        seed = rep
        D = generate_dataset(cfg, seed, debugmode=(rep == 0))

        X_source = D["X_source"]
        X_target = D["X_target"]
        y_source = D["y_source"]
        y_target = D["y_target"]

        debugmode = (rep == 0)
        # if debugmode:
        #     save_dataset(D, cfg, seed=seed)

        gamma_s, mse_s, thetaX_s, yhat_s, gam_s = fit_source_gam(
            X_source, y_source, n_splines=n_splines, lam=lam, debugmode=debugmode
        )

        # plugin y_hat from SOURCE model
        y_target_hat = gam_s.predict(X_target)

        gamma_t, beta_t, mse_t, thetaX_t, beta_yhat_t, ypred_t, gam_t = fit_target_gam_no_intercept(
            X_target, y_target, y_target_hat, n_splines=n_splines, lam=lam, debugmode=debugmode
        )

        row = {
            "rep": rep,
            "seed": seed,
            "gamma_source": float(gamma_s),
            "gamma_target": float(gamma_t),
            "beta_target": float(beta_t),
            "mse_source": float(mse_s),
            "mse_target": float(mse_t),
        }

        # theta(X) summary (this is your replacement for thetaT_X)
        row["thetaX_source_mean"] = float(thetaX_s.mean())
        row["thetaX_source_std"]  = float(thetaX_s.std(ddof=1))
        row["thetaX_target_mean"] = float(thetaX_t.mean())
        row["thetaX_target_std"]  = float(thetaX_t.std(ddof=1))

        # beta*yhat summary (same as before)
        row["beta_target_y_target_hat_mean"] = float(beta_yhat_t.mean())
        row["beta_target_y_target_hat_std"]  = float(beta_yhat_t.std(ddof=1))

        # "占比"（建议用 abs-mean 比，更稳）
        row["share_abs_betaYhat_over_thetaX"] = float(
            np.mean(np.abs(beta_yhat_t)) / (np.mean(np.abs(thetaX_t)) + 1e-12)
        )

        rows.append(row)

        # print(
        #     f"[rep {rep:02d} | seed {seed}] "
        #     f"beta_target={beta_t:.4f} | mse_s={mse_s:.4f} | mse_t={mse_t:.4f} | "
        #     f"thetaX_target_mean={row['thetaX_target_mean']:.4f} | "
        #     f"thetaX_target_std={row['thetaX_target_std']:.4f} | "
        #     f"share_abs={row['share_abs_betaYhat_over_thetaX']:.4f}"
        # )
        print(
            f"[rep {rep:02d} | seed {seed}] "
            f"gamma_s={gamma_s:.4f} | "
            f"gamma_t={gamma_t:.4f} | "
            f"beta_target={beta_t:.4f} | "
            f"mse_s={mse_s:.4f} | "
            f"mse_t={mse_t:.4f} | "
            f"thetaX_target_mean={row['thetaX_target_mean']:.4f} | "
            f"thetaX_target_std={row['thetaX_target_std']:.4f} | "
            f"share_abs={row['share_abs_betaYhat_over_thetaX']:.4f}"
        )

    df = pd.DataFrame(rows)

    print("\nSummary ===>")
    for col in ["beta_target", "mse_source", "mse_target", "share_abs_betaYhat_over_thetaX"]:
        print(f"{col:28s}: {df[col].mean():.4f} ± {df[col].std(ddof=1):.4f}")

    if save_csv:
        save_results(df, cfg)