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


Task = Literal["regression", "classification"]


def get_Lossfunction(
    task: Task,
    pos_weight: Optional[torch.Tensor] = None,
) -> nn.Module:
    """
    regression:
        MSELoss

    classification:
        BCEWithLogitsLoss
        expects model output = raw logits, y in {0,1}, shape (n,1)

    pos_weight:
        optional tensor for positive class weighting in binary classification
    """
    if task == "regression":
        return nn.MSELoss()

    if task == "classification":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    raise ValueError(f"Unknown task: {task}")


def make_pos_weight_binary(
    y,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Compute pos_weight = n_neg / n_pos for BCEWithLogitsLoss.
    y can be numpy array or torch tensor, shape (n,) or (n,1).
    """
    if isinstance(y, torch.Tensor):
        y_np = y.detach().cpu().numpy().reshape(-1)
    else:
        y_np = np.asarray(y).reshape(-1)

    n_pos = float((y_np == 1).sum())
    n_neg = float((y_np == 0).sum())

    if n_pos <= 0:
        w = 1.0
    else:
        w = n_neg / n_pos

    out = torch.tensor([w], dtype=dtype)
    if device is not None:
        out = out.to(device)
    return out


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
# Frontier Learning
import torch
import torch.nn as nn

class FrontierLearningModel(nn.Module):
    """
    y_pred = alpha * base(X) + beta * yhat + gamma
    base: theta-network
    alpha, beta, gamma: learnable scalars
    """
    def __init__(
        self,
        base: nn.Module,
        init_alpha: float = 0.0,
        init_beta: float = 1.0,
        init_gamma: float = 0.0,
    ):
        super().__init__()
        self.base = base
        self.alpha = nn.Parameter(torch.tensor([init_alpha], dtype=torch.float32))
        self.beta  = nn.Parameter(torch.tensor([init_beta],  dtype=torch.float32))
        self.gamma = nn.Parameter(torch.tensor([init_gamma], dtype=torch.float32))

    def forward(self, x, yhat):
        pred_base = self.base(x)  # (n,1)
        if yhat.ndim == 1:
            yhat = yhat.view(-1, 1)
        return self.alpha * pred_base + self.beta * yhat + self.gamma

def make_loader_frontier_learning(
    X,
    y,
    yhat,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> DataLoader:
    X_t = X if isinstance(X, torch.Tensor) else torch.as_tensor(X)
    y_t = y if isinstance(y, torch.Tensor) else torch.as_tensor(y)
    yhat_t = yhat if isinstance(yhat, torch.Tensor) else torch.as_tensor(yhat)

    X_t = X_t.to(device=device, dtype=dtype)
    y_t = y_t.to(device=device, dtype=dtype)
    yhat_t = yhat_t.to(device=device, dtype=dtype)

    if y_t.ndim == 1:
        y_t = y_t.view(-1, 1)
    if yhat_t.ndim == 1:
        yhat_t = yhat_t.view(-1, 1)

    if not (y_t.ndim == 2 and y_t.shape[1] == 1):
        raise ValueError(f"y must be (n,1) or (n,). got {tuple(y_t.shape)}")
    if not (yhat_t.ndim == 2 and yhat_t.shape[1] == 1):
        raise ValueError(f"yhat must be (n,1) or (n,). got {tuple(yhat_t.shape)}")

    ds = TensorDataset(X_t, y_t, yhat_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

def train_one_epoch_frontier_learning(model, loader, loss_fn, opt) -> float:
    model.train()
    total = 0.0
    n = 0
    for X, y, yhat in loader:
        opt.zero_grad(set_to_none=True)
        pred = model(X, yhat)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        bs = X.shape[0]
        total += float(loss.item()) * bs
        n += bs
    return total / max(n, 1)

@torch.no_grad()
def eval_one_epoch_frontier_learning(model, loader, loss_fn) -> float:
    model.eval()
    total = 0.0
    n = 0
    for X, y, yhat in loader:
        pred = model(X, yhat)
        loss = loss_fn(pred, y)
        bs = X.shape[0]
        total += float(loss.item()) * bs
        n += bs
    return total / max(n, 1)


@torch.no_grad()
def predict_yhat(source_model: torch.nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    source_model.eval()
    X_t = torch.from_numpy(np.asarray(X)).float().to(device)
    yhat = source_model(X_t).detach().cpu().numpy()
    return yhat.reshape(-1, 1)




#lora baseline
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALinear(nn.Module):
    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 4,
        lora_alpha: float = 8.0,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError("LoRALinear only supports nn.Linear")

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / max(self.r, 1)

        self.weight = nn.Parameter(base_linear.weight.detach().clone(), requires_grad=False)
        if base_linear.bias is not None:
            self.bias = nn.Parameter(base_linear.bias.detach().clone(), requires_grad=False)
        else:
            self.bias = None

        self.lora_dropout = nn.Dropout(p=float(lora_dropout))

        if self.r > 0:
            self.lora_A = nn.Parameter(torch.zeros(self.r, self.in_features))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r))

            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if self.r > 0:
            x_drop = self.lora_dropout(x)
            delta = F.linear(F.linear(x_drop, self.lora_A), self.lora_B) * self.scaling
            out = out + delta
        return out
    

def inject_lora_into_module(
    module: torch.nn.Module,
    r: int = 4,
    lora_alpha: float = 8.0,
    lora_dropout: float = 0.0,
):
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            setattr(
                module,
                name,
                LoRALinear(
                    base_linear=child,
                    r=r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                ),
            )
        else:
            inject_lora_into_module(
                child,
                r=r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )


def inject_lora_into_layeredmlp(
    model: LayeredMLP,
    freeze_m_layers: int = 0,
    r: int = 4,
    lora_alpha: float = 8.0,
    lora_dropout: float = 0.0,
):
    n_blocks = len(model.blocks) if hasattr(model, "blocks") else 0

    for i in range(n_blocks):
        if i < freeze_m_layers:
            for p in model.blocks[i].parameters():
                p.requires_grad = False
            model.blocks[i].eval()
        else:
            inject_lora_into_module(
                model.blocks[i],
                r=r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )

    # 如果你还有 blocks 之外的输出层，也可以选择性注入
    for name, child in list(model.named_children()):
        if name == "blocks":
            continue
        if isinstance(child, torch.nn.Linear):
            setattr(
                model,
                name,
                LoRALinear(
                    base_linear=child,
                    r=r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                ),
            )
        else:
            inject_lora_into_module(
                child,
                r=r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )

    return model


