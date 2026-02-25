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


    def __init__(self, cfg: ExperimentConfig):
        super().__init__()
        self.cfg = cfg

        layers = []
        d = cfg.input_dim
        #for loop to add hidden layers
        for _ in range(cfg.depth):
            layers.append(nn.Linear(d, cfg.hidden_dim))
            layers.append(nn.ReLU())
            d = cfg.hidden_dim

        self.feature = nn.Sequential(*layers)
        self.head = nn.Linear(d, cfg.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.feature(x)
        return self.head(z)

    @property
    def num_hidden_blocks(self) -> int:
        return self.cfg.depth


#freezing and unfreezing functions

def freeze_first_m_layers(model: LayeredMLP, m: int) -> None:

    if m <= 0:
        return

    depth = model.num_hidden_blocks
    m = min(m, depth)

    for i in range(m):
        linear = model.feature[2 * i]#one hidden block has a linear layer and a ReLU layer, so the linear layer is at index 2*i
        if isinstance(linear, nn.Linear):
            for p in linear.parameters():
                p.requires_grad = False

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