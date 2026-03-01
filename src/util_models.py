from __future__ import annotations
import numpy as np

from typing import Optional, Dict, Any, Literal, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


def ols(Z, y):
    b, _, _, _ = np.linalg.lstsq(Z, y, rcond=None)
    y_pred = Z @ b
    mse = np.mean((y - y_pred)**2)

    return b, y_pred, mse



def gam(Z, y, n_splines: int = 20, lam: float = 0.6):
    """
    Fit a (linear) GAM for regression using pyGAM.
    Input convention matches your OLS:
      Z = [1, X]  (first column is intercept)
    Return:
      model, y_pred, mse
    """
    try:
        from pygam import LinearGAM, s
    except ImportError as e:
        raise ImportError("pyGAM is not installed. Try: pip install pygam") from e

    Z = np.asarray(Z)
    y = np.asarray(y).ravel()

    # Drop intercept column if Z is [1, X]
    if Z.ndim != 2:
        raise ValueError(f"Z must be 2D, got shape {Z.shape}")
    if np.allclose(Z[:, 0], 1.0):
        X = Z[:, 1:]
    else:
        X = Z

    d = X.shape[1]
    if d == 0:
        raise ValueError("No features found after dropping intercept column.")

    terms = sum((s(j, n_splines=n_splines) for j in range(d)))
    model = LinearGAM(terms, lam=lam).fit(X, y)

    y_pred = model.predict(X)
    mse = float(np.mean((y - y_pred) ** 2))

    return model, y_pred, mse






###########################################################################
###########################################################################

# MLP definitions


from typing import Optional, Tuple, Literal, Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from config import ExperimentConfig


class LayeredMLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.depth = cfg.depth
        self.freeze_m_layers = int(getattr(cfg, "freeze_m_layers", 0))

        layers = []
        d = cfg.input_dim

        self.blocks = nn.ModuleList()

        for i in range(cfg.depth):
            block = nn.Sequential(
                nn.Linear(d, cfg.hidden_dim),
                # nn.LayerNorm(cfg.hidden_dim),
                nn.ReLU()
            )
            self.blocks.append(block)
            d = cfg.hidden_dim

        self.head = nn.Linear(d, cfg.output_dim)

        if self.freeze_m_layers > 0:
            self._freeze_first_m_layers(self.freeze_m_layers)

    def _freeze_first_m_layers(self, m: int):
        for i in range(min(m, len(self.blocks))):
            for param in self.blocks[i].parameters():
                param.requires_grad = False

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)

#just in case.

def unfreeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True



#Training functions

# MLP training utils




Task = Literal["regression", "classification"]


def make_loader(
    X,
    y,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> DataLoader:

#    Convert numpy/torch arrays to a DataLoader.
#    y will be reshaped to (n,1) if given as (n,).

    X_torch = X if isinstance(X, torch.Tensor) else torch.as_tensor(X)
    y_torch = y if isinstance(y, torch.Tensor) else torch.as_tensor(y)

    X_torch = X_torch.to(device=device, dtype=dtype)
    y_torch = y_torch.to(device=device, dtype=dtype)
    if y_torch.ndim == 1:
        y_torch = y_torch.view(-1, 1)
    elif y_torch.ndim == 2 and y_torch.shape[1] == 1:
        pass
    else:
        raise ValueError(f"y must be shape (n,) or (n,1). got {tuple(y_torch.shape)}")

    ds = TensorDataset(X_torch, y_torch)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def get_Lossfunction(task: Task) -> nn.Module:
    
    #Regression: MSELoss
    #TODO: add classification loss functions in the future
    #Classification: BCEWithLogitsLoss (expects y in {0,1}, shape (n,1))

    if task == "regression":
        return nn.MSELoss()
    # if task == "classification":
    #     return None
    raise ValueError(f"Unknown task: {task}")


def make_optimizer(#only use optimizer for unfrozen parameters
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.0,
) -> optim.Optimizer:

    params = [p for p in model.parameters() if p.requires_grad]
    return optim.Adam(params, lr=lr, weight_decay=weight_decay)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
) -> float:

    model.train()
    total = 0.0
    n = 0

    for xb, yb in loader:
        optimizer.zero_grad(set_to_none=True)
        out = model(xb)

        # ensure output shape matches yb: (batch,1)
        if out.ndim == 1:
            out = out.view(-1, 1)

        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()

        bs = xb.size(0)
        total += float(loss.item()) * bs
        n += bs

    return total / max(n, 1)


@torch.no_grad()
def eval_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> float:

    model.eval()
    total = 0.0
    n = 0

    for xb, yb in loader:
        out = model(xb)
        if out.ndim == 1:
            out = out.view(-1, 1)

        loss = criterion(out, yb)
        bs = xb.size(0)
        total += float(loss.item()) * bs
        n += bs

    return total / max(n, 1)


@torch.no_grad()
def predict(model: nn.Module, X, device: Optional[torch.device] = None) -> torch.Tensor:

    if device is None:
        device = next(model.parameters()).device
    X_t = X if isinstance(X, torch.Tensor) else torch.as_tensor(X)
    X_t = X_t.to(device=device, dtype=next(model.parameters()).dtype)

    model.eval()
    out = model(X_t)
    return out

#debug use
def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


###########################################################################
###########################################################################