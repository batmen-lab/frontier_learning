import numpy as np


def ols(Z, y):
    b, _, _, _ = np.linalg.lstsq(Z, y, rcond=None)
    y_pred = Z @ b
    mse = np.mean((y - y_pred)**2)

    return b, y_pred, mse


