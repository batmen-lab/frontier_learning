from __future__ import annotations
# from pyexpat import model
import random
import os
import copy
from dataclasses import asdict
from datetime import datetime
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import torch

from config import ExperimentConfig
from Archieved.data_generation_shortcut import generate_dataset

from util_models import (
    LayeredMLP,
    make_loader,
    get_Lossfunction,
    make_optimizer,
    train_one_epoch,
    eval_one_epoch,
    count_trainable_params,
    PPTransferModel,
    predict_yhat,
    make_loader_ppt,
    train_one_epoch_ppt,
    eval_one_epoch_ppt,
    LoRALinear,
    inject_lora_into_layeredmlp,
    inject_lora_into_module,
)


#helper functions for saving checkpoints and main training loop




def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def save_source_checkpoint(
    model: torch.nn.Module,
    info: Dict[str, Any],
    out_dir: str,
    tag: str,
) -> str:
    _ensure_dir(out_dir)
    ts = _now_ts()
    path = os.path.join(out_dir, f"{tag}_{ts}.pt")
    torch.save({"state_dict": model.state_dict(), "info": info}, path)
    print(f"Saved source checkpoint to: {path}")
    return path

#save target checkpoint 

def save_target_checkpoint(
    model: torch.nn.Module,
    info: Dict[str, Any],
    out_dir: str,
    tag: str,
) -> str:
    _ensure_dir(out_dir)
    ts = _now_ts()
    path = os.path.join(out_dir, f"{tag}_{ts}.pt")
    torch.save({"state_dict": model.state_dict(), "info": info}, path)
    print(f"Saved target checkpoint to: {path}")
    return path

def eval_regression_metrics(
    model: torch.nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    X = np.asarray(X)
    y = np.asarray(y)

    # y: (n,) or (n,1) -> (n,)
    if y.ndim == 2 and y.shape[1] == 1:
        y_true = y.reshape(-1)
    elif y.ndim == 1:
        y_true = y
    else:
        raise ValueError(f"y must be (n,) or (n,1). got {y.shape}")

    model.eval()
    with torch.no_grad():
        X_t = torch.from_numpy(X).float().to(device)
        y_pred = model(X_t).detach().cpu().numpy().reshape(-1)

    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))

    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / denom) if denom > 0 else float("nan")

    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}




@torch.no_grad()
def eval_regression_metrics_ppt(
    model: PPTransferModel,
    X: np.ndarray,
    y: np.ndarray,
    yhat: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    X = np.asarray(X)
    y = np.asarray(y)
    yhat = np.asarray(yhat)

    y_true = y.reshape(-1) if (y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1)) else None
    if y_true is None:
        raise ValueError(f"y must be (n,) or (n,1). got {y.shape}")

    X_t = torch.from_numpy(X).float().to(device)
    yhat_t = torch.from_numpy(yhat).float().to(device)
    if yhat_t.ndim == 1:
        yhat_t = yhat_t.view(-1, 1)

    model.eval()
    y_pred = model(X_t, yhat_t).detach().cpu().numpy().reshape(-1)

    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / denom) if denom > 0 else float("nan")
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}

#train Source model and save chekpoint with best epoch

def train_source_model(
    source_splits: Dict[str, Dict[str, np.ndarray]],
    cfg: ExperimentConfig,
    seed: int,
    device: Optional[torch.device] = None,
    debugmode: bool = False,
) -> Tuple[LayeredMLP, Dict[str, Any]]:

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Check that source split sizes are consistent with available data
    need = int(cfg.n_source_train) + int(cfg.n_source_val) + int(cfg.n_source_test)
    if need > cfg.n_source:
        raise ValueError(
            f"Source split too large: n_source_train+n_source_val+n_source_test={need} "
            f"but X_source has n={cfg.n_source}."
        )

  
    rng = np.random.default_rng(seed)
    
    X_tr, y_tr = source_splits["train"]["X"], source_splits["train"]["y"]
    X_va, y_va = source_splits["val"]["X"], source_splits["val"]["y"]


    # shape / dtype sanity checks
    X_tr = np.asarray(X_tr)
    y_tr = np.asarray(y_tr)
    X_va = np.asarray(X_va)
    y_va = np.asarray(y_va)

    # X must be 2D: (n, d)
    if X_tr.ndim != 2:
        raise ValueError(f"X_tr must be 2D (n,d), got {X_tr.shape}")
    if X_va.ndim != 2:
        raise ValueError(f"X_va must be 2D (n,d), got {X_va.shape}")

    # feature dim must match cfg.input_dim
    if X_tr.shape[1] != int(cfg.input_dim):
        raise ValueError(f"X_tr feature dim mismatch: {X_tr.shape[1]} vs cfg.input_dim={cfg.input_dim}")
    if X_va.shape[1] != int(cfg.input_dim):
        raise ValueError(f"X_va feature dim mismatch: {X_va.shape[1]} vs cfg.input_dim={cfg.input_dim}")

    # y can be (n,) or (n,1); force to (n,1) for regression
    if y_tr.ndim == 1:
        y_tr = y_tr.reshape(-1, 1)
    if y_va.ndim == 1:
        y_va = y_va.reshape(-1, 1)

    if not (y_tr.ndim == 2 and y_tr.shape[1] == 1):
        raise ValueError(f"y_tr must be (n,1), got {y_tr.shape}")
    if not (y_va.ndim == 2 and y_va.shape[1] == 1):
        raise ValueError(f"y_va must be (n,1), got {y_va.shape}")

    # sample size must match
    if X_tr.shape[0] != y_tr.shape[0]:
        raise ValueError(f"train n mismatch: X_tr {X_tr.shape[0]} vs y_tr {y_tr.shape[0]}")
    if X_va.shape[0] != y_va.shape[0]:
        raise ValueError(f"val n mismatch: X_va {X_va.shape[0]} vs y_va {y_va.shape[0]}")

    print(f"[shape] X_tr={X_tr.shape} y_tr={y_tr.shape} | X_va={X_va.shape} y_va={y_va.shape}")

    train_loader = make_loader(
        X_tr, y_tr,
        batch_size=int(cfg.batch_size),
        shuffle=True,
        device=device,
        dtype=torch.float32,
    )
    val_loader = make_loader(
        X_va, y_va,
        batch_size=int(cfg.batch_size),
        shuffle=False,
        device=device,
        dtype=torch.float32,
    )

  
    model = LayeredMLP(cfg).to(device)

    loss_fn = get_Lossfunction(task="regression")

    #muon
    use_muon = bool(getattr(cfg, "use_muon", True))
    #muon
    lr_muon = float(getattr(cfg, "muon_lr_model", float(cfg.lr)))
    #muon
    lr_adamw = float(getattr(cfg, "adamw_lr_model", float(cfg.lr)))

    #muon
    if use_muon and hasattr(torch.optim, "Muon"):
        opt_muon, opt_adamw = make_muon_adamw_for_model(
            model=model,
            lr_muon=lr_muon,
            lr_adamw=lr_adamw,
            weight_decay_muon=float(cfg.weight_decay),
            weight_decay_adamw=float(cfg.weight_decay),
        )
    else:
        opt_muon = None
        opt_adamw = make_optimizer(
            model,
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
        )

    scheduler_muon = None
    scheduler_adamw = None

    if opt_muon is not None:
        scheduler_muon = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_muon,
            T_max=int(getattr(cfg, "epochs", 300)),
        )

    if opt_adamw is not None:
        scheduler_adamw = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_adamw,
            T_max=int(getattr(cfg, "epochs", 300)),
        )


    train_loss_hist: List[float] = []
    val_loss_hist: List[float] = []

    best_val = float("inf")
    best_epoch = -1
    best_state = None

    min_delta = float(getattr(cfg, "min_delta", 0.0))
    restore_best = bool(getattr(cfg, "restore_best", True))
    verbose_every = int(getattr(cfg, "verbose_every", 10))
    epochs = int(getattr(cfg, "epochs", 300))

    for epoch in range(epochs):
        #muon
        if use_muon and hasattr(torch.optim, "Muon"):
            model.train()
            running_loss = 0.0
            n_batches = 0

            for xb, yb in train_loader:
                if opt_muon is not None:
                    opt_muon.zero_grad()
                if opt_adamw is not None:
                    opt_adamw.zero_grad()

                pred = model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()

                if opt_muon is not None:
                    opt_muon.step()
                if opt_adamw is not None:
                    opt_adamw.step()

                running_loss += float(loss.item())
                n_batches += 1

            tr_loss = running_loss / max(n_batches, 1)
        else:
            tr_loss = float(train_one_epoch(model, train_loader, loss_fn, opt_adamw))

        va_loss = float(eval_one_epoch(model, val_loader, loss_fn))

        if scheduler_muon is not None:
            scheduler_muon.step()
        if scheduler_adamw is not None:
            scheduler_adamw.step()

        train_loss_hist.append(tr_loss)
        val_loss_hist.append(va_loss)

        if (best_val - va_loss) > min_delta:
            best_val = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if verbose_every > 0 and (epoch % verbose_every == 0 or epoch == epochs - 1):
            print(
                f"[source][seed={seed}] epoch {epoch:4d}/{epochs} | "
                f"train={tr_loss:.6f} | val={va_loss:.6f} | "
                f"best_epoch={best_epoch} best_val={best_val:.6f} | "
                f"use_muon={use_muon and hasattr(torch.optim, 'Muon')}"
            )

    if restore_best and best_state is not None:
        model.load_state_dict(best_state)
    
    # ----------------------------
    # debug: save loss curves
    # ----------------------------
    if debugmode:
        import matplotlib.pyplot as plt

        debug_dir = "debuggraph"
        _ensure_dir(debug_dir)

        fig = plt.figure(figsize=(7, 5))
        plt.plot(train_loss_hist, label="train_loss")
        plt.plot(val_loss_hist, label="val_loss")

        if best_epoch >= 0:
            plt.axvline(best_epoch, linestyle="--", linewidth=1,
                        label=f"best_epoch={best_epoch}")
            
        plt.yscale("log") # source loss can be large, set y limit for better visualization

        plt.xlabel("epoch")
        plt.ylabel("loss")

       
        plt.title(f"Source training loss curves (seed={seed})")
        plt.legend()

        ts = _now_ts()
        out_path = os.path.join(
            debug_dir,
            f"loss_curve_source_seed{seed}_{ts}.png"
        )

        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close(fig)

        print(f"[debug] saved loss curve to: {out_path}")

    info = {
        "stage": "source_train",
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "min_delta": float(min_delta),
        "restore_best": bool(restore_best),
        "train_loss_history": train_loss_hist,
        "val_loss_history": val_loss_hist,
        "trainable_params": int(count_trainable_params(model)),
        "device": str(device),
        "source_split_sizes": {
            "n_source_train": int(X_tr.shape[0]),
            "n_source_val": int(X_va.shape[0]),
            "n_source_test": int(cfg.n_source_test),
        },
        "cfg": asdict(cfg) if hasattr(cfg, "__dict__") else None,
        "use_muon": bool(use_muon and hasattr(torch.optim, "Muon")),
    }
    return model, info


#muon
def make_muon_adamw_for_model(
    model: torch.nn.Module,
    lr_muon: float,
    lr_adamw: float,
    weight_decay_muon: float = 0.0,
    weight_decay_adamw: float = 0.0,
):
    muon_named = []
    adamw_named = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        if p.ndim == 2 and "weight" in name.lower():
            muon_named.append((name, p))
        else:
            adamw_named.append((name, p))

    opt_muon = None
    if len(muon_named) > 0:
        opt_muon = torch.optim.Muon(
            muon_named,
            lr=lr_muon,
            weight_decay=weight_decay_muon,
            momentum=0.95,
            nesterov=True,
            adjust_lr_fn="match_rms_adamw",
        )

    opt_adamw = None
    if len(adamw_named) > 0:
        opt_adamw = torch.optim.AdamW(
            adamw_named,
            lr=lr_adamw,
            weight_decay=weight_decay_adamw,
        )

    return opt_muon, opt_adamw



def _train_on_splits(
    *,
    model: LayeredMLP,
    splits: Dict[str, Dict[str, np.ndarray]],
    cfg: ExperimentConfig,
    seed: int,
    device: torch.device,
    stage: str,
    debugmode: bool = False,
) -> Tuple[LayeredMLP, Dict[str, Any]]:

    X_tr, y_tr = splits["train"]["X"], splits["train"]["y"]
    X_va, y_va = splits["val"]["X"], splits["val"]["y"]

    X_tr = np.asarray(X_tr)
    y_tr = np.asarray(y_tr)
    X_va = np.asarray(X_va)
    y_va = np.asarray(y_va)

    if y_tr.ndim == 1:
        y_tr = y_tr.reshape(-1, 1)
    if y_va.ndim == 1:
        y_va = y_va.reshape(-1, 1)

    train_loader = make_loader(
        X_tr, y_tr,
        batch_size=int(cfg.batch_size),
        shuffle=True,
        device=device,
        dtype=torch.float32,
    )
    val_loader = make_loader(
        X_va, y_va,
        batch_size=int(cfg.batch_size),
        shuffle=False,
        device=device,
        dtype=torch.float32,
    )

    loss_fn = get_Lossfunction(task="regression")

    #muon
    use_muon = bool(getattr(cfg, "use_muon", True))
    #muon
    lr_muon = float(getattr(cfg, "muon_lr_model", float(cfg.lr)))
    #muon
    lr_adamw = float(getattr(cfg, "adamw_lr_model", float(cfg.lr)))

    #muon
    if use_muon and hasattr(torch.optim, "Muon"):
        opt_muon, opt_adamw = make_muon_adamw_for_model(
            model=model,
            lr_muon=lr_muon,
            lr_adamw=lr_adamw,
            weight_decay_muon=float(cfg.weight_decay),
            weight_decay_adamw=float(cfg.weight_decay),
        )
    else:
        opt_muon = None
        opt_adamw = make_optimizer(
            model,
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
        )

    scheduler_muon = None
    scheduler_adamw = None

    if opt_muon is not None:
        scheduler_muon = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_muon,
            T_max=int(getattr(cfg, "epochs", 300)),
        )

    if opt_adamw is not None:
        scheduler_adamw = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_adamw,
            T_max=int(getattr(cfg, "epochs", 300)),
        )

    train_loss_hist: List[float] = []
    val_loss_hist: List[float] = []

    best_val = float("inf")
    best_epoch = -1
    best_state = None

    min_delta = float(getattr(cfg, "min_delta", 0.0))
    restore_best = bool(getattr(cfg, "restore_best", True))
    verbose_every = int(getattr(cfg, "verbose_every", 10))
    epochs = int(getattr(cfg, "epochs", 300))

    for epoch in range(epochs):
        #muon
        if use_muon and hasattr(torch.optim, "Muon"):
            model.train()
            running_loss = 0.0
            n_batches = 0

            for xb, yb in train_loader:
                if opt_muon is not None:
                    opt_muon.zero_grad()
                if opt_adamw is not None:
                    opt_adamw.zero_grad()

                pred = model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()

                if opt_muon is not None:
                    opt_muon.step()
                if opt_adamw is not None:
                    opt_adamw.step()

                running_loss += float(loss.item())
                n_batches += 1

            tr_loss = running_loss / max(n_batches, 1)
        else:
            tr_loss = float(train_one_epoch(model, train_loader, loss_fn, opt_adamw))

        va_loss = float(eval_one_epoch(model, val_loader, loss_fn))

        if scheduler_muon is not None:
            scheduler_muon.step()
        if scheduler_adamw is not None:
            scheduler_adamw.step()


        train_loss_hist.append(tr_loss)
        val_loss_hist.append(va_loss)

        if (best_val - va_loss) > min_delta:
            best_val = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if verbose_every > 0 and (epoch % verbose_every == 0 or epoch == epochs - 1):
            print(
                f"[{stage}][seed={seed}] epoch {epoch:4d}/{epochs} | "
                f"train={tr_loss:.6f} | val={va_loss:.6f} | "
                f"best_epoch={best_epoch} best_val={best_val:.6f} | "
                f"use_muon={use_muon and hasattr(torch.optim, 'Muon')}"
            )

    if restore_best and best_state is not None:
        model.load_state_dict(best_state)

    # =====================================================
    # debug: loss curve + scatter plot
    # =====================================================
    if debugmode:
        import matplotlib.pyplot as plt
        debug_dir = "debuggraph"
        _ensure_dir(debug_dir)

       
        # Loss curve
     
        fig = plt.figure(figsize=(7, 5))
        plt.plot(train_loss_hist, label="train_loss")
        plt.plot(val_loss_hist, label="val_loss")

        if best_epoch >= 0:
            plt.axvline(best_epoch, linestyle="--", linewidth=1,
                        label=f"best_epoch={best_epoch}")
            
        if stage == "target_direct": plt.yscale("log") #plt.ylim(0, max(train_loss_hist))  # target loss can be large, set y limit for better visualization
        if stage.startswith("target_finetune_freeze"): plt.yscale("log")  # target loss can be large, set y limit for better visualization

        plt.xlabel("epoch")
        plt.ylabel("loss")
        # plt.ylim(0,10)
        plt.title(
            f"{stage} loss curves\n"
            f"seed={seed} | depth={cfg.depth} | hidden={cfg.hidden_dim} | "
            f"freeze_m={getattr(cfg, 'freeze_m_layers', 0)}"
        )
        plt.legend()
        plt.tight_layout()

        ts = _now_ts()
        out_path = os.path.join(
            debug_dir,
            f"loss_curve_{stage}_seed{seed}_{ts}.png"
        )
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[debug] saved loss curve to: {out_path}")

    
        # Scatter plot (val set)
     
        model.eval()
        with torch.no_grad():
            X_va_tensor = torch.from_numpy(X_va).float().to(device)
            y_va_tensor = torch.from_numpy(y_va).float().to(device)

            y_pred_tensor = model(X_va_tensor)

        y_true = y_va_tensor.detach().cpu().numpy().reshape(-1)
        y_pred = y_pred_tensor.detach().cpu().numpy().reshape(-1)

        mse = float(np.mean((y_true - y_pred) ** 2))
        r2 = 1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)

        fig = plt.figure(figsize=(6, 6))
        plt.scatter(y_true, y_pred, alpha=0.05)

        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        line = np.linspace(lo, hi, 100)
        plt.plot(line, line, "k--", linewidth=1)

        

        plt.xlabel("True y (val)")
        plt.ylabel("Predicted y (val)")
        plt.title(
            f"{stage} predictions (val)\n"
            f"seed={seed} | depth={cfg.depth} | hidden={cfg.hidden_dim} | "
            f"freeze_m={getattr(cfg, 'freeze_m_layers', 0)}"
        )

        plt.text(
            0.05, 0.95,
            f"MSE={mse:.6f}\nR2={r2:.6f}\nBestEpoch={best_epoch}",
            transform=plt.gca().transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", alpha=0.3),
        )

        plt.grid(True)
        plt.tight_layout()

        out_path = os.path.join(
            debug_dir,
            f"scatter_{stage}_seed{seed}_{ts}.png"
        )
        plt.savefig(out_path, dpi=150)
        plt.close(fig)

        print(f"[debug] saved scatter to: {out_path}")
        # ----------------------------
    # test metrics: ONLY for target
    # ----------------------------
    test_metrics = None
    if stage.startswith("target_") and ("test" in splits) and (splits["test"] is not None):
        X_te = splits["test"]["X"]
        y_te = splits["test"]["y"]
        if X_te is not None and y_te is not None and len(X_te) > 0:
            test_metrics = eval_regression_metrics(model, X_te, y_te, device)

    # ----------------------------
    # pack info
    # ----------------------------
    info = {
        "stage": stage,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "min_delta": float(min_delta),
        "restore_best": bool(restore_best),
        "train_loss_history": train_loss_hist,
        "val_loss_history": val_loss_hist,
        "trainable_params": int(count_trainable_params(model)),
        "device": str(device),
        "split_sizes": {
            "train": int(X_tr.shape[0]),
            "val": int(X_va.shape[0]),
            "test": int(splits["test"]["X"].shape[0]) if ("test" in splits and splits["test"] is not None and splits["test"]["X"] is not None) else 0,
        },
        "val_scatter_metrics": {
            "mse": float(mse) if debugmode else None,
            "r2": float(r2) if debugmode else None,
        },
        "test_metrics": test_metrics,   # 只对 target 计算，否则为 None
        "cfg": asdict(cfg) if hasattr(cfg, "__dict__") else None,
        "use_muon": bool(use_muon and hasattr(torch.optim, "Muon")),
    }

    return model, info






def train_target_direct(
    target_splits: Dict[str, Dict[str, np.ndarray]],
    cfg: ExperimentConfig,
    seed: int,
    device: Optional[torch.device] = None,
    debugmode: bool = False,
) -> Tuple[LayeredMLP, Dict[str, Any]]:

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LayeredMLP(cfg).to(device)  # 随机初始化
    cfg_direct = copy.copy(cfg)
    # cfg_direct.muon_lr_model = float(cfg_direct.lr) * 5  # target 训练时 Muon 学习率可以适当调小
    # cfg_direct.adamw_lr_model = float(cfg_direct.lr)  # target 训练时 AdamW 学习率可以适当调小
    model, info = _train_on_splits(
        model=model,
        splits=target_splits,
        cfg=cfg_direct,
        seed=seed,
        device=device,
        stage="target_direct",
        debugmode=debugmode,
    )
    return model, info


def train_target_finetune(
    target_splits: Dict[str, Dict[str, np.ndarray]],
    cfg: ExperimentConfig,
    seed: int,
    source_state_dict: Dict[str, torch.Tensor],
    freeze_m_layers: int = 4,
    device: Optional[torch.device] = None,
    debugmode: bool = False,
) -> Tuple[LayeredMLP, Dict[str, Any]]:

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 复制 cfg，专门给 finetune 用（避免污染全局 cfg）
    cfg_ft = copy.copy(cfg)
    setattr(cfg_ft, "freeze_m_layers", int(freeze_m_layers))

    model = LayeredMLP(cfg_ft).to(device)
    model.load_state_dict(source_state_dict, strict=True)  # 用 source 权重初始化

    if freeze_m_layers > 0:
        for i in range(min(freeze_m_layers, len(model.blocks))):
            model.blocks[i].eval()
            for p in model.blocks[i].parameters():
                p.requires_grad = False

    model, info = _train_on_splits(
        model=model,
        splits=target_splits,
        cfg=cfg_ft,
        seed=seed,
        device=device,
        stage=f"target_finetune_freeze{freeze_m_layers}",
        debugmode=debugmode,
    )
    return model, info


def set_all_seeds(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        # 让 PyTorch 尽量确定性（可能会稍慢）
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass


#muon
def make_muon_adamw_for_ppt(
    model: PPTransferModel,
    lr_muon: float,
    lr_adamw: float,
    weight_decay_muon: float = 0.0,
    weight_decay_adamw: float = 0.0,
):
    muon_named = []
    adamw_named = []

    for name, p in model.base.named_parameters():
        if not p.requires_grad:
            continue

        if p.ndim == 2 and "weight" in name.lower():
            muon_named.append((f"base.{name}", p))
        else:
            adamw_named.append((f"base.{name}", p))

    adamw_named.extend([
        ("alpha", model.alpha),
        ("beta", model.beta),
        #ban gamma
        # ("gamma", model.gamma),
    ])

    opt_muon = None
    if len(muon_named) > 0:
        opt_muon = torch.optim.Muon(
            muon_named,
            lr=lr_muon,
            weight_decay=weight_decay_muon,
            momentum=0.95,
            nesterov=True,
            adjust_lr_fn="match_rms_adamw",
        )

    opt_adamw = None
    if len(adamw_named) > 0:
        opt_adamw = torch.optim.AdamW(
            adamw_named,
            lr=lr_adamw,
            weight_decay=weight_decay_adamw,
        )

    return opt_muon, opt_adamw


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)

    if a.size != b.size:
        raise ValueError(f"corr size mismatch: {a.size} vs {b.size}")

    a_std = float(np.std(a))
    b_std = float(np.std(b))
    if a_std == 0.0 or b_std == 0.0:
        return 0.0

    return float(np.corrcoef(a, b)[0, 1])


def _normalize_two_weights(w1: float, w2: float, eps: float = 1e-12) -> Tuple[float, float]:
    # 用绝对值更稳，避免负相关导致初始化成负权重
    w1 = abs(float(w1))
    w2 = abs(float(w2))

    s = w1 + w2
    if s < eps:
        return 0.5, 0.5

    return w1 / s, w2 / s



def train_target_ppt(
    target_splits: Dict[str, Dict[str, np.ndarray]],
    cfg: ExperimentConfig,
    seed: int,
    source_model: LayeredMLP,
    init_from_source: bool = True,
    freeze_m_layers: int = 0,
    device: Optional[torch.device] = None,
    debugmode: bool = False,
) -> Tuple[PPTransferModel, Dict[str, Any]]:

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -----------------------
    # 1) data + yhat (fixed)
    # -----------------------
    X_tr = np.asarray(target_splits["train"]["X"])
    y_tr = np.asarray(target_splits["train"]["y"])
    X_va = np.asarray(target_splits["val"]["X"])
    y_va = np.asarray(target_splits["val"]["y"])

    yhat_tr = predict_yhat(source_model, X_tr, device)  # (n,1)
    yhat_va = predict_yhat(source_model, X_va, device)

    has_test = (
        ("test" in target_splits)
        and (target_splits["test"] is not None)
        and (target_splits["test"]["X"] is not None)
        and (len(target_splits["test"]["X"]) > 0)
    )
    if has_test:
        X_te = np.asarray(target_splits["test"]["X"])
        y_te = np.asarray(target_splits["test"]["y"])
        yhat_te = predict_yhat(source_model, X_te, device)
    else:
        X_te = y_te = yhat_te = None

    # -----------------------
    # 2) base model (theta)
    # -----------------------
    cfg_ppt = copy.copy(cfg)
    setattr(cfg_ppt, "freeze_m_layers", int(freeze_m_layers))

    base = LayeredMLP(cfg_ppt).to(device)
    if init_from_source:
        base.load_state_dict(source_model.state_dict(), strict=True)


    epochs = int(getattr(cfg, "epochs", 300))
    verbose_every = int(getattr(cfg, "verbose_every", 10))
    min_delta = float(getattr(cfg, "min_delta", 0.0))
    restore_best = bool(getattr(cfg, "restore_best", True))

    lr_base = float(getattr(cfg, "ppt_lr_base", float(cfg.lr)))
    lr_scal = float(getattr(cfg, "ppt_lr_scalars", float(cfg.lr) * 10))
    warmup_epochs = int(getattr(cfg, "ppt_warmup_epochs", 30))
    warmup_lr = float(getattr(cfg, "ppt_warmup_lr", lr_base))

    
    if freeze_m_layers > 0: 
        for i in range(min(freeze_m_layers, len(base.blocks))):
            base.blocks[i].eval()
            for p in base.blocks[i].parameters():
                p.requires_grad = False


    # -----------------------
    # 2.5) warm-up finetune base f(x)
    # -----------------------
    if y_tr.ndim == 1:
        y_tr = y_tr.reshape(-1, 1)
    if y_va.ndim == 1:
        y_va = y_va.reshape(-1, 1)

    warmup_train_loader = make_loader(
        X_tr, y_tr,
        batch_size=int(cfg.batch_size),
        shuffle=True,
        device=device,
        dtype=torch.float32,
    )
    warmup_val_loader = make_loader(
        X_va, y_va,
        batch_size=int(cfg.batch_size),
        shuffle=False,
        device=device,
        dtype=torch.float32,
    )

    warmup_loss_fn = get_Lossfunction(task="regression")
    warmup_opt = torch.optim.AdamW(
        [p for p in base.parameters() if p.requires_grad],
        lr=warmup_lr,
        weight_decay=float(cfg.weight_decay),
    )

    warmup_best_val = float("inf")
    warmup_best_state = None
    warmup_best_epoch = -1

    for ep in range(warmup_epochs):
        tr_loss_warm = float(train_one_epoch(base, warmup_train_loader, warmup_loss_fn, warmup_opt))
        va_loss_warm = float(eval_one_epoch(base, warmup_val_loader, warmup_loss_fn))

        if va_loss_warm < warmup_best_val:
            warmup_best_val = va_loss_warm
            warmup_best_epoch = ep
            warmup_best_state = copy.deepcopy(base.state_dict())

        if verbose_every > 0 and (ep % verbose_every == 0 or ep == warmup_epochs - 1):
            print(
                f"[target_ppt_warmup][seed={seed}] epoch {ep:4d}/{warmup_epochs} | "
                f"train={tr_loss_warm:.6f} | val={va_loss_warm:.6f} | "
                f"best_epoch={warmup_best_epoch} best_val={warmup_best_val:.6f}"
            )

    if warmup_best_state is not None:
        base.load_state_dict(warmup_best_state)

    # -----------------------
    # 2.6) initialize alpha/beta from correlation on target train
    # -----------------------
    base.eval()
    with torch.no_grad():
        X_tr_t = torch.from_numpy(X_tr).float().to(device)
        fx_tr = base(X_tr_t).detach().cpu().numpy().reshape(-1)

    y_tr_np = y_tr.reshape(-1)
    yhat_tr_np = yhat_tr.reshape(-1)

    corr_fx_y = _safe_corr(fx_tr, y_tr_np)
    corr_yhat_y = _safe_corr(yhat_tr_np, y_tr_np)

    init_alpha, init_beta = _normalize_two_weights(corr_fx_y, corr_yhat_y)
    init_gamma = float(getattr(cfg, "ppt_init_gamma", 0.0))

    print(
        f"[target_ppt_init][seed={seed}] "
        f"corr(fx,y)={corr_fx_y:.6f} | corr(yhat,y)={corr_yhat_y:.6f} | "
        f"init_alpha={init_alpha:.6f} | init_beta={init_beta:.6f}"
    )






    # -----------------------
    # 3) PPT model (alpha,beta,gamma)
    # -----------------------
    # init_alpha = float(getattr(cfg, "ppt_init_alpha", 0.0))
    # init_beta  = float(getattr(cfg, "ppt_init_beta", 1.0))
    # init_gamma = float(getattr(cfg, "ppt_init_gamma", 0.0))

    model = PPTransferModel(
        base=base,
        init_alpha=init_alpha,
        init_beta=init_beta,
        init_gamma=init_gamma,
    ).to(device)


#ban gamma from training (keep it always 0)
    with torch.no_grad():
        model.gamma.zero_()

    model.gamma.requires_grad_(False)

    # -----------------------
    # 4) loaders
    # -----------------------
    if y_tr.ndim == 1: y_tr = y_tr.reshape(-1, 1)
    if y_va.ndim == 1: y_va = y_va.reshape(-1, 1)

    train_loader = make_loader_ppt(X_tr, y_tr, yhat_tr, int(cfg.batch_size), True, device)
    val_loader   = make_loader_ppt(X_va, y_va, yhat_va, int(cfg.batch_size), False, device)

    # -----------------------
    # 5) optimizers + schedule
    # -----------------------
    loss_fn = get_Lossfunction(task="regression")

    

    #muon
    use_muon = bool(getattr(cfg, "use_muon", True))
    #muon
    if use_muon and hasattr(torch.optim, "Muon"):
        opt_muon, opt_adamw = make_muon_adamw_for_ppt(
            model=model,
            lr_muon=lr_base,
            lr_adamw=lr_scal,
            weight_decay_muon=float(cfg.weight_decay),
            weight_decay_adamw=0.0,
        )
    else:
        opt_muon = None
        opt_adamw = torch.optim.AdamW(
            [
                {
                    "params": [p for p in model.base.parameters() if p.requires_grad],
                    "lr": lr_base,
                    "weight_decay": float(cfg.weight_decay),
                },
                {
                    "params": [model.alpha, model.beta],  # gamma is not trained
                    "lr": lr_scal,
                    "weight_decay": 0.0,
                },
            ]
        )

    scheduler_muon = None
    scheduler_adamw = None

    if opt_muon is not None:
        scheduler_muon = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_muon,
            T_max=epochs,
        )

    if opt_adamw is not None:
        scheduler_adamw = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_adamw,
            T_max=epochs,
        )

    train_loss_hist, val_loss_hist = [], []
    best_val, best_epoch, best_state = float("inf"), -1, None

    # -----------------------
    # 6) train loop
    # -----------------------
    for epoch in range(epochs):
        model.train()

        if freeze_m_layers > 0:
            for i in range(min(freeze_m_layers, len(model.base.blocks))):
                model.base.blocks[i].eval()

        running_loss = 0.0
        n_batches = 0

        #muon
        for xb, yb, yhatb in train_loader:
            if opt_muon is not None:
                opt_muon.zero_grad()
            if opt_adamw is not None:
                opt_adamw.zero_grad()

            pred = model(xb, yhatb)
            loss = loss_fn(pred, yb)
            loss.backward()

            if opt_muon is not None:
                opt_muon.step()
            if opt_adamw is not None:
                opt_adamw.step()

            running_loss += float(loss.item())
            n_batches += 1

        tr_loss = running_loss / max(n_batches, 1)
        va_loss = float(eval_one_epoch_ppt(model, val_loader, loss_fn))

        if scheduler_muon is not None:
            scheduler_muon.step()
        if scheduler_adamw is not None:
            scheduler_adamw.step()

        train_loss_hist.append(tr_loss)
        val_loss_hist.append(va_loss)

        if (best_val - va_loss) > min_delta:
            best_val = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if verbose_every > 0 and (epoch % verbose_every == 0 or epoch == epochs - 1):
            print(
                f"[target_ppt][seed={seed}] epoch {epoch:4d}/{epochs} | "
                f"train={tr_loss:.6f} | val={va_loss:.6f} | "
                f"alpha={float(model.alpha.item()):.6f} "
                f"beta={float(model.beta.item()):.6f} "
                f"gamma={float(model.gamma.item()):.6f} | "
                f"best_epoch={best_epoch} best_val={best_val:.6f} | "
                f"lr_base={lr_base:.2e} lr_scal={lr_scal:.2e} | "
                f"use_muon={use_muon and hasattr(torch.optim, 'Muon')}"
            )

    if restore_best and best_state is not None:
        model.load_state_dict(best_state)

    # -----------------------
    # 7) debug plots
    # -----------------------
    if debugmode:
        import matplotlib.pyplot as plt

        debug_dir = "debuggraph"
        _ensure_dir(debug_dir)
        ts = _now_ts()

        # loss curve
        fig = plt.figure(figsize=(7, 5))
        plt.plot(train_loss_hist, label="train_loss")
        plt.plot(val_loss_hist, label="val_loss")
        if best_epoch >= 0:
            plt.axvline(best_epoch, linestyle="--", linewidth=1, label=f"best_epoch={best_epoch}")

        # 你要改 loss 的 ylim，就改这里
        # ppt_loss_ylim = getattr(cfg, "ppt_loss_ylim", None)
        # if ppt_loss_ylim is not None:
        #     lo, hi = ppt_loss_ylim
        #     plt.ylim(0, float(hi))

        plt.yscale("log")

        # plt.ylim(0, 1.5)  
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.title(
            f"target_ppt loss curves\n"
            f"seed={seed}| freeze_m={freeze_m_layers} | init_from_source={init_from_source}"
        )
        plt.legend()
        plt.tight_layout()
        out_path = os.path.join(debug_dir, f"loss_curve_target_ppt_seed{seed}_{ts}.png")
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[debug] saved ppt loss curve to: {out_path}")

        # scatter (val) + components
        model.eval()
        with torch.no_grad():
            X_va_t = torch.from_numpy(X_va).float().to(device)
            y_va_t = torch.from_numpy(y_va.reshape(-1, 1) if y_va.ndim == 1 else y_va).float().to(device)
            yhat_va_t = torch.from_numpy(yhat_va).float().to(device)

            thetaX = model.base(X_va_t)
            alpha_theta = model.alpha * thetaX
            beta_yhat = model.beta * yhat_va_t
            y_pred_t = alpha_theta + beta_yhat + model.gamma

        y_true = y_va_t.detach().cpu().numpy().reshape(-1)
        y_pred = y_pred_t.detach().cpu().numpy().reshape(-1)

        mse_val = float(np.mean((y_true - y_pred) ** 2))
        denom = float(np.sum((y_true - y_true.mean()) ** 2))
        r2_val = float(1.0 - np.sum((y_true - y_pred) ** 2) / denom) if denom > 0 else float("nan")

        alpha_val = float(model.alpha.item())
        beta_val  = float(model.beta.item())
        gamma_val = float(model.gamma.item())
        mean_thetaX = float(thetaX.mean().item())
        mean_alpha_theta = float(alpha_theta.mean().item())
        mean_beta_yhat = float(beta_yhat.mean().item())

        fig = plt.figure(figsize=(6, 6))
        plt.scatter(y_true, y_pred, alpha=0.05)
        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        line = np.linspace(lo, hi, 100)
        plt.plot(line, line, "k--", linewidth=1)

        plt.xlabel("True y (val)")
        plt.ylabel("Predicted y (val)")
        plt.title(f"target_ppt predictions (val) | seed={seed}")

        plt.text(
            0.05, 0.95,
            f"MSE={mse_val:.6f}\nR2={r2_val:.6f}\n"
            f"alpha={alpha_val:.6f}\n"
            f"beta={beta_val:.6f}\n"
            f"gamma={gamma_val:.6f}\n"
            f"mean(thetaX)={mean_thetaX:.6f}\n"
            f"mean(alpha*thetaX)={mean_alpha_theta:.6f}\n"
            f"mean(beta*yhat)={mean_beta_yhat:.6f}\n"
            f"BestEpoch={best_epoch}",
            transform=plt.gca().transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", alpha=0.3),
        )

        plt.grid(True)
        plt.tight_layout()
        out_path = os.path.join(debug_dir, f"scatter_target_ppt_seed{seed}_{ts}.png")
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[debug] saved ppt scatter to: {out_path}")

    # -----------------------
    # 8) test metrics
    # -----------------------
    test_metrics = None
    if has_test:
        test_metrics = eval_regression_metrics_ppt(model, X_te, y_te, yhat_te, device)

    info = {
        "stage": "target_ppt",
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "alpha": float(model.alpha.item()),
        "beta": float(model.beta.item()),
        "gamma": float(model.gamma.item()),
        "init_from_source": bool(init_from_source),
        "freeze_m_layers": int(freeze_m_layers),
        #muon
        "use_muon": bool(use_muon and hasattr(torch.optim, "Muon")),
        "train_loss_history": train_loss_hist,
        "val_loss_history": val_loss_hist,
        "test_metrics": test_metrics,
        "trainable_params": int(count_trainable_params(model)),
        "cfg": asdict(cfg) if hasattr(cfg, "__dict__") else None,
    }
    return model, info


def make_muon_adamw_for_lora_model(
    model: torch.nn.Module,
    lr_muon: float,
    lr_adamw: float,
    weight_decay_muon: float = 0.0,
    weight_decay_adamw: float = 0.0,
):
    muon_named = []
    adamw_named = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        if p.ndim == 2:
            muon_named.append((name, p))
        else:
            adamw_named.append((name, p))

    opt_muon = None
    if len(muon_named) > 0:
        opt_muon = torch.optim.Muon(
            muon_named,
            lr=lr_muon,
            weight_decay=weight_decay_muon,
            momentum=0.95,
            nesterov=True,
            adjust_lr_fn="match_rms_adamw",
        )

    opt_adamw = None
    if len(adamw_named) > 0:
        opt_adamw = torch.optim.AdamW(
            adamw_named,
            lr=lr_adamw,
            weight_decay=weight_decay_adamw,
        )

    return opt_muon, opt_adamw


def train_target_lora(
    target_splits: Dict[str, Dict[str, np.ndarray]],
    cfg: ExperimentConfig,
    seed: int,
    source_state_dict: Dict[str, torch.Tensor],
    freeze_m_layers: int = 4,
    device: Optional[torch.device] = None,
    debugmode: bool = False,
) -> Tuple[LayeredMLP, Dict[str, Any]]:

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg_lora = copy.copy(cfg)
    setattr(cfg_lora, "freeze_m_layers", int(freeze_m_layers))

    model = LayeredMLP(cfg_lora).to(device)
    model.load_state_dict(source_state_dict, strict=True)

    lora_r = int(getattr(cfg, "lora_r", 4))
    lora_alpha = float(getattr(cfg, "lora_alpha", 8.0))
    lora_dropout = float(getattr(cfg, "lora_dropout", 0.0))

    model = inject_lora_into_layeredmlp(
        model,
        freeze_m_layers=freeze_m_layers,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )
    #muon
    model = model.to(device)

    X_tr, y_tr = target_splits["train"]["X"], target_splits["train"]["y"]
    X_va, y_va = target_splits["val"]["X"], target_splits["val"]["y"]

    X_tr = np.asarray(X_tr)
    y_tr = np.asarray(y_tr)
    X_va = np.asarray(X_va)
    y_va = np.asarray(y_va)

    if y_tr.ndim == 1:
        y_tr = y_tr.reshape(-1, 1)
    if y_va.ndim == 1:
        y_va = y_va.reshape(-1, 1)

    train_loader = make_loader(
        X_tr, y_tr,
        batch_size=int(cfg.batch_size),
        shuffle=True,
        device=device,
        dtype=torch.float32,
    )
    val_loader = make_loader(
        X_va, y_va,
        batch_size=int(cfg.batch_size),
        shuffle=False,
        device=device,
        dtype=torch.float32,
    )

    loss_fn = get_Lossfunction(task="regression")

    use_muon = bool(getattr(cfg, "use_muon", True))
    lr_muon = float(getattr(cfg, "lora_lr_muon", float(cfg.lr)))
    lr_adamw = float(getattr(cfg, "lora_lr_adamw", float(cfg.lr)))

    if use_muon and hasattr(torch.optim, "Muon"):
        opt_muon, opt_adamw = make_muon_adamw_for_lora_model(
            model=model,
            lr_muon=lr_muon,
            lr_adamw=lr_adamw,
            weight_decay_muon=float(cfg.weight_decay),
            weight_decay_adamw=float(cfg.weight_decay),
        )
    else:
        opt_muon = None
        opt_adamw = make_optimizer(model, lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))


    

    train_loss_hist, val_loss_hist = [], []
    best_val, best_epoch, best_state = float("inf"), -1, None

    min_delta = float(getattr(cfg, "min_delta", 0.0))
    restore_best = bool(getattr(cfg, "restore_best", True))
    verbose_every = int(getattr(cfg, "verbose_every", 10))
    epochs = int(getattr(cfg, "epochs", 300))



    scheduler_muon = None
    scheduler_adamw = None

    if opt_muon is not None:
        scheduler_muon = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_muon,
            T_max=epochs,
        )

    if opt_adamw is not None:
        scheduler_adamw = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_adamw,
            T_max=epochs,
        )

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for xb, yb in train_loader:
            if opt_muon is not None:
                opt_muon.zero_grad()
            if opt_adamw is not None:
                opt_adamw.zero_grad()

            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()

            if opt_muon is not None:
                opt_muon.step()
            if opt_adamw is not None:
                opt_adamw.step()

            running_loss += float(loss.item())
            n_batches += 1

        tr_loss = running_loss / max(n_batches, 1)
        va_loss = float(eval_one_epoch(model, val_loader, loss_fn))

        if scheduler_muon is not None:
            scheduler_muon.step()
        if scheduler_adamw is not None:
            scheduler_adamw.step()

        train_loss_hist.append(tr_loss)
        val_loss_hist.append(va_loss)

        if (best_val - va_loss) > min_delta:
            best_val = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if verbose_every > 0 and (epoch % verbose_every == 0 or epoch == epochs - 1):
            print(
                f"[target_lora][seed={seed}] epoch {epoch:4d}/{epochs} | "
                f"train={tr_loss:.6f} | val={va_loss:.6f} | "
                f"best_epoch={best_epoch} best_val={best_val:.6f} | "
                f"use_muon={use_muon and hasattr(torch.optim, 'Muon')}"
            )

    if restore_best and best_state is not None:
        model.load_state_dict(best_state)


    # =====================================================
    # debug: loss curve + scatter plot
    # =====================================================
    if debugmode:
        import matplotlib.pyplot as plt

        debug_dir = "debuggraph"
        _ensure_dir(debug_dir)
        ts = _now_ts()

        # -------------------------
        # 1) loss curve
        # -------------------------
        fig = plt.figure(figsize=(7, 5))
        plt.plot(train_loss_hist, label="train_loss")
        plt.plot(val_loss_hist, label="val_loss")

        if best_epoch >= 0:
            plt.axvline(
                best_epoch,
                linestyle="--",
                linewidth=1,
                label=f"best_epoch={best_epoch}",
            )

        plt.xlabel("epoch")
        plt.ylabel("loss")


        plt.yscale("log")  # target loss can be large, set y scale to log for better visualization
        plt.title(
            f"target_lora loss curves\n"
            f"seed={seed} | freeze_m={freeze_m_layers} | "
            f"r={lora_r} | alpha={lora_alpha} | dropout={lora_dropout}"
        )
        plt.legend()
        plt.tight_layout()

        out_path = os.path.join(
            debug_dir,
            f"loss_curve_target_lora_seed{seed}_{ts}.png"
        )
        plt.savefig(out_path, dpi=150)
        plt.close(fig)

        print(f"[debug] saved lora loss curve to: {out_path}")

        # -------------------------
        # 2) scatter plot on val
        # -------------------------
        model.eval()
        with torch.no_grad():
            X_va_tensor = torch.from_numpy(X_va).float().to(device)
            y_va_tensor = torch.from_numpy(y_va).float().to(device)

            y_pred_tensor = model(X_va_tensor)

        y_true = y_va_tensor.detach().cpu().numpy().reshape(-1)
        y_pred = y_pred_tensor.detach().cpu().numpy().reshape(-1)

        mse = float(np.mean((y_true - y_pred) ** 2))
        denom = float(np.sum((y_true - y_true.mean()) ** 2))
        r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / denom) if denom > 0 else float("nan")

        fig = plt.figure(figsize=(6, 6))
        plt.scatter(y_true, y_pred, alpha=0.05)

        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        line = np.linspace(lo, hi, 100)
        plt.plot(line, line, "k--", linewidth=1)

        plt.xlabel("True y (val)")
        plt.ylabel("Predicted y (val)")
        plt.title(
            f"target_lora predictions (val)\n"
            f"seed={seed} | freeze_m={freeze_m_layers} | "
            f"r={lora_r} | alpha={lora_alpha}"
        )

        plt.text(
            0.05, 0.95,
            f"MSE={mse:.6f}\nR2={r2:.6f}\nBestEpoch={best_epoch}",
            transform=plt.gca().transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", alpha=0.3),
        )

        plt.grid(True)
        plt.tight_layout()

        out_path = os.path.join(
            debug_dir,
            f"scatter_target_lora_seed{seed}_{ts}.png"
        )
        plt.savefig(out_path, dpi=150)
        plt.close(fig)

        print(f"[debug] saved lora scatter to: {out_path}")

    test_metrics = None
    if ("test" in target_splits) and (target_splits["test"] is not None):
        X_te = target_splits["test"]["X"]
        y_te = target_splits["test"]["y"]
        if X_te is not None and y_te is not None and len(X_te) > 0:
            test_metrics = eval_regression_metrics(model, X_te, y_te, device)

    info = {
        "stage": "target_lora",
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "freeze_m_layers": int(freeze_m_layers),
        "lora_r": int(lora_r),
        "lora_alpha": float(lora_alpha),
        "lora_dropout": float(lora_dropout),
        "use_muon": bool(use_muon and hasattr(torch.optim, "Muon")),
        "train_loss_history": train_loss_hist,
        "val_loss_history": val_loss_hist,
        "test_metrics": test_metrics,
        "trainable_params": int(count_trainable_params(model)),
        "cfg": asdict(cfg) if hasattr(cfg, "__dict__") else None,
    }
    return model, info



def save_loss_history(
    info: Dict[str, Any],
    out_dir: str = "loss_hist",
    tag: Optional[str] = None,
) -> str:
    _ensure_dir(out_dir)

    stage = str(info.get("stage", "unknown_stage"))
    seed = int(info.get("seed", -1))
    ts = _now_ts()

    if tag is None:
        filename = f"{stage}_seed{seed}_{ts}.npz"
    else:
        filename = f"{tag}_{ts}.npz"

    path = os.path.join(out_dir, filename)

    train_loss = np.asarray(info.get("train_loss_history", []), dtype=float)
    val_loss = np.asarray(info.get("val_loss_history", []), dtype=float)

    np.savez(
        path,
        stage=stage,
        seed=seed,
        best_epoch=int(info.get("best_epoch", -1)),
        best_val_loss=float(info.get("best_val_loss", np.nan)),
        train_loss=train_loss,
        val_loss=val_loss,
    )

    print(f"[saved] loss history: {path}")
    return path








def save_results_csv(rows: List[Dict[str, Any]], out_dir: str = "toy_result", tag: str = "ppt") -> str:
    import pandas as pd
    _ensure_dir(out_dir)
    ts = _now_ts()
    path = os.path.join(out_dir, f"{tag}_{ts}.csv")
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"[saved] results csv: {path}")
    return path

# ============================================================
# Main script
# ============================================================

def main():


    cfg = ExperimentConfig(
        # replication control
        
        n_rep=10,

        # data sizes
        n_source=10000,          # source pool size 
        n_target=10000,

        # split sizes (by counts)
        n_source_train = 8000,
        n_source_val = 2000,
        n_source_test = 0,

        n_target_train  = 512,
        n_target_val  = 2000,
        n_target_test = 2000,

        # data distribution
        d=30,
        x_mean=1.0,
        x_std=0.3,
        cov_matrix_coeff=0.5,
        noise_std=0.1,
        shift_coefficient=1.0,
        eta=0.0,

     
        # model/training hyperparams
        input_dim=30,
        hidden_dim=128,
        depth=8,
        output_dim=1,
        lr=5e-3,
        weight_decay=0.0,
        batch_size=1024,
        epochs=500,
        freeze_m_layers=0,

        #muon
        ppt_lr_base=5e-3,
        #muon
        ppt_lr_scalars=5e-2,
        #muon
        use_muon=False,

        # keep best
        min_delta=0.0,
        restore_best=True,
        verbose_every=10,

        # paths
        source_ckpt_dir="source_checkpoints",
    )


    

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    results = []

    for rep in range(int(cfg.n_rep)):
        seed = rep
        set_all_seeds(seed, deterministic=True)
        # generate data (must use cfg.n_source / cfg.n_target inside generate_dataset)
        data = generate_dataset(cfg, seed=seed, debugmode=False)
        model, info = train_source_model(
            source_splits=data["source_splits"],
            cfg=cfg,
            seed=seed,
            device=device,
            debugmode=True,
        )

        if rep == 0:
            import matplotlib.pyplot as plt
            import numpy as np

            X_va = data["source_splits"]["val"]["X"]
            y_va = data["source_splits"]["val"]["y"]

            model.eval()
            with torch.no_grad():
                X_va_tensor = torch.from_numpy(X_va).float().to(device)
                y_va_tensor = torch.from_numpy(y_va).float().to(device)

                y_va_pred_tensor = model(X_va_tensor)

            # ---- 统一转换为 numpy + 防广播 reshape ----
            y_true = y_va_tensor.detach().cpu().numpy().reshape(-1)
            y_pred = y_va_pred_tensor.detach().cpu().numpy().reshape(-1)

            # ---- 正确计算 MSE ----
            mse = np.mean((y_true - y_pred) ** 2)

            # ---- 作图 ----
            fig = plt.figure(figsize=(6, 6))
            plt.scatter(y_true, y_pred, alpha=0.05)

            # y = x reference line
            lo = min(y_true.min(), y_pred.min())
            hi = max(y_true.max(), y_pred.max())
            line = np.linspace(lo, hi, 100)
            plt.plot(line, line, color="black", linestyle="--", linewidth=1)

            
            plt.xlabel("True y (val)")
            plt.ylabel("Predicted y (val)")
            plt.title(f"Source model predictions vs true (seed={seed})")
            plt.grid(True)

            # 在图中打印 MSE
            plt.text(
                0.05, 0.95,
                f"MSE={mse:.6f}",
                transform=plt.gca().transAxes,
                verticalalignment="top",
                bbox=dict(boxstyle="round", alpha=0.3),
            )

            plt.tight_layout()

            ts = _now_ts()
            out_path = os.path.join(
                "debuggraph",
                f"pred_vs_true_source_seed{seed}_{ts}.png"
            )

            plt.savefig(out_path, dpi=150)
            plt.close(fig)

            print(f"[debug] saved pred vs true scatter to: {out_path}")
            print(f"[debug] validation MSE: {mse:.6f}")
            
        save_loss_history(
                info,
                out_dir="loss_hist",
                tag=f"source_seed{seed}",
        )    


        # 1) target direct
        target_direct_model, target_direct_info = train_target_direct(
            target_splits=data["target_splits"],   
            cfg=cfg,
            seed=seed,
            device=device,
            debugmode=True,
        )

        save_target_checkpoint(
            model=target_direct_model,
            info=target_direct_info,
            out_dir="target_checkpoints",
            tag=f"target_direct_seed{seed}",
        )

        save_loss_history(
            target_direct_info,
            out_dir="loss_hist",
            tag=f"target_direct_seed{seed}",
        )

        # 2) target finetune (freeze 4 layers)
        target_ft_model, target_ft_info = train_target_finetune(
            target_splits=data["target_splits"],
            cfg=cfg,
            seed=seed,
            source_state_dict=model.state_dict(),  # 直接用 source 训练完（已 restore_best 后）的权重
            freeze_m_layers=4,
            device=device,
            debugmode=True,
        )

        save_target_checkpoint(
            model=target_ft_model,
            info=target_ft_info,
            out_dir="target_checkpoints",
            tag=f"target_finetune_freeze4_seed{seed}",
        )

        save_loss_history(
            target_ft_info,
            out_dir="loss_hist",
            tag=f"target_finetune_freeze4_seed{seed}",
        )


        



        target_lora_model, target_lora_info = train_target_lora(
            target_splits=data["target_splits"],
            cfg=cfg,
            seed=seed,
            source_state_dict=model.state_dict(),
            freeze_m_layers=4,
            device=device,
            debugmode=True,
        )

        save_target_checkpoint(
            model=target_lora_model,
            info=target_lora_info,
            out_dir="target_checkpoints",
            tag=f"target_lora_freeze4_seed{seed}",
        )

        save_loss_history(
            target_lora_info,
            out_dir="loss_hist",
            tag=f"target_lora_freeze4_seed{seed}",
        )









        # 3) target PPT (Prediction-Powered Transfer)
        target_ppt_model, target_ppt_info = train_target_ppt(
            target_splits=data["target_splits"],
            cfg=cfg,
            seed=seed,
            source_model=model,         
            init_from_source=True,      
            freeze_m_layers=4,           
            device=device,
            debugmode=True,
        )

        save_target_checkpoint(
            model=target_ppt_model,
            info=target_ppt_info,
            out_dir="target_checkpoints",
            tag=f"target_ppt_freeze4_seed{seed}",
        )

        save_loss_history(
            target_ppt_info,
            out_dir="loss_hist",
            tag=f"target_ppt_freeze4_seed{seed}",
        )

       
        print("target_lora test:", target_lora_info["test_metrics"])
        print("target_direct test:", target_direct_info["test_metrics"])
        print("target_finetune test:", target_ft_info["test_metrics"])
        print("target_ppt test:", target_ppt_info["test_metrics"])

        # save checkpoint
        ckpt_dir = str(getattr(cfg, "source_ckpt_dir", "source_checkpoints"))
        save_source_checkpoint(
            model=model,
            info=info,
            out_dir=ckpt_dir,
            tag=f"source_seed{seed}",
        )


        # ===== compute required summary numbers on TARGET VAL =====
        X_va = np.asarray(data["target_splits"]["val"]["X"])
        y_va = np.asarray(data["target_splits"]["val"]["y"])
        if y_va.ndim == 1:
            y_va = y_va.reshape(-1, 1)

        # yhat from source on target val
        yhat_va = predict_yhat(model, X_va, device)  # (n,1)

        # thetaX = base(X_va)
        target_ppt_model.eval()
        with torch.no_grad():
            X_va_t = torch.from_numpy(X_va).float().to(device)
            y_va_t = torch.from_numpy(y_va).float().to(device)
            yhat_va_t = torch.from_numpy(yhat_va).float().to(device)

            thetaX = target_ppt_model.base(X_va_t)  # (n,1)
            alpha_theta = target_ppt_model.alpha * thetaX
            beta_yhat = target_ppt_model.beta * yhat_va_t
            y_pred = alpha_theta + beta_yhat + target_ppt_model.gamma

        # mse_target on target val
        y_true_np = y_va_t.detach().cpu().numpy().reshape(-1)
        y_pred_np = y_pred.detach().cpu().numpy().reshape(-1)
        mse_target = float(np.mean((y_true_np - y_pred_np) ** 2))

        # mean components on target val
        mean_alpha_theta = float(alpha_theta.mean().item())
        mean_beta_yhat = float(beta_yhat.mean().item())

        # ===== mse_source on SOURCE VAL =====
        X_sva = np.asarray(data["source_splits"]["val"]["X"])
        y_sva = np.asarray(data["source_splits"]["val"]["y"])
        y_sva = y_sva.reshape(-1) if (y_sva.ndim == 1 or (y_sva.ndim == 2 and y_sva.shape[1] == 1)) else y_sva.reshape(-1)

        model.eval()
        with torch.no_grad():
            X_sva_t = torch.from_numpy(X_sva).float().to(device)
            y_sva_pred = model(X_sva_t).detach().cpu().numpy().reshape(-1)
        mse_source = float(np.mean((y_sva - y_sva_pred) ** 2))

        # ===== beta_target =====
        beta_target = float(target_ppt_model.beta.item())
        alpha_target = float(target_ppt_model.alpha.item())
        gamma_target = float(target_ppt_model.gamma.item())




        best_epoch_source = int(info["best_epoch"])
        best_epoch_direct = int(target_direct_info["best_epoch"])
        best_epoch_finetune = int(target_ft_info["best_epoch"])
        best_epoch_lora = int(target_lora_info["best_epoch"])
        best_epoch_ppt = int(target_ppt_info["best_epoch"])


        # ===== extract metrics safely =====

        def get_metric(info, key):
            if info["test_metrics"] is None:
                return None
            return float(info["test_metrics"].get(key, None))

        direct_mse = get_metric(target_direct_info, "mse")
        direct_rmse = get_metric(target_direct_info, "rmse")
        direct_mae = get_metric(target_direct_info, "mae")
        direct_r2 = get_metric(target_direct_info, "r2")

        finetune_mse = get_metric(target_ft_info, "mse")
        finetune_rmse = get_metric(target_ft_info, "rmse")
        finetune_mae = get_metric(target_ft_info, "mae")
        finetune_r2 = get_metric(target_ft_info, "r2")

        lora_mse = get_metric(target_lora_info, "mse")
        lora_rmse = get_metric(target_lora_info, "rmse")
        lora_mae = get_metric(target_lora_info, "mae")
        lora_r2 = get_metric(target_lora_info, "r2")

        ppt_mse = get_metric(target_ppt_info, "mse")
        ppt_rmse = get_metric(target_ppt_info, "rmse")
        ppt_mae = get_metric(target_ppt_info, "mae")
        ppt_r2 = get_metric(target_ppt_info, "r2")

        results.append({
            "seed": int(seed),
            "eta": float(cfg.eta),
            "beta_target": beta_target,
            "alpha_target": alpha_target,
            "mse_source": mse_source,
            "mse_target": mse_target,
            "mean_alpha_thetaX": mean_alpha_theta,
            "mean_beta_yhat": mean_beta_yhat,
            "gamma_target": gamma_target,



            # best epochs
            "best_epoch_source": best_epoch_source,
            "best_epoch_direct": best_epoch_direct,
            "best_epoch_finetune": best_epoch_finetune,
            "best_epoch_lora": best_epoch_lora,
            "best_epoch_ppt": best_epoch_ppt,



            # ===== target methods =====

            # direct
            "direct_mse": direct_mse,
            "direct_rmse": direct_rmse,
            "direct_mae": direct_mae,
            "direct_r2": direct_r2,

            # finetune
            "finetune_mse": finetune_mse,
            "finetune_rmse": finetune_rmse,
            "finetune_mae": finetune_mae,
            "finetune_r2": finetune_r2,

            # lora
            "lora_mse": lora_mse,
            "lora_rmse": lora_rmse,
            "lora_mae": lora_mae,
            "lora_r2": lora_r2,

            # ppt
            "ppt_mse": ppt_mse,
            "ppt_rmse": ppt_rmse,
            "ppt_mae": ppt_mae,
            "ppt_r2": ppt_r2,
            #muon
            "use_muon": bool(getattr(cfg, "use_muon", True)),
            
        })

    save_results_csv(results, out_dir="toy_result", tag=f"summary_eta{cfg.eta}_freeze{4}")
if __name__ == "__main__":
    main()