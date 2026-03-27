from __future__ import annotations

import random
import os
import copy
from dataclasses import asdict
from datetime import datetime
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import torch
import matplotlib.pyplot as plt

from config import RealDataConfighmp2toibd200
from real_data_hmp2toibd200 import generate_dataset

from util_models import (
    LayeredMLP,
    make_loader,
    get_Lossfunction,
    make_pos_weight_binary,
    make_optimizer,
    train_one_epoch,
    eval_one_epoch,
    count_trainable_params,
    PPTransferModel,
    predict_yhat,
    make_loader_ppt,
    train_one_epoch_ppt,
    eval_one_epoch_ppt,
    inject_lora_into_layeredmlp,
)


# ============================================================
# helpers
# ============================================================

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


def save_loss_history(
    info: Dict[str, Any],
    out_dir: str = "loss_hist_real",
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


def save_results_csv(
    rows: List[Dict[str, Any]],
    out_dir: str = "real_result",
    tag: str = "hmp2_to_ibd200",
) -> str:
    import pandas as pd
    _ensure_dir(out_dir)
    ts = _now_ts()
    path = os.path.join(out_dir, f"{tag}_{ts}.csv")
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"[saved] results csv: {path}")
    return path


def set_all_seeds(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass


def save_loss_curve_plot(
    info: Dict[str, Any],
    out_dir: str = "debuggraph",
    tag: Optional[str] = None,
) -> str:
    _ensure_dir(out_dir)

    stage = str(info.get("stage", "unknown_stage"))
    seed = int(info.get("seed", -1))
    ts = _now_ts()

    if tag is None:
        filename = f"{stage}_seed{seed}_{ts}.png"
    else:
        filename = f"{tag}_{ts}.png"

    path = os.path.join(out_dir, filename)

    train_loss = np.asarray(info.get("train_loss_history", []), dtype=float)
    val_loss = np.asarray(info.get("val_loss_history", []), dtype=float)

    eps = 1e-12
    train_loss = np.maximum(train_loss, eps)
    val_loss = np.maximum(val_loss, eps)

    plt.figure(figsize=(8, 6))
    if len(train_loss) > 0:
        plt.plot(train_loss, label="train_loss")
    if len(val_loss) > 0:
        plt.plot(val_loss, label="val_loss")

    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{stage} loss curve (seed={seed})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"[saved] loss curve: {path}")
    return path


def print_data_distribution_once(data: Dict[str, Any]) -> None:
    def _summarize_binary_y(name: str, y: np.ndarray) -> None:
        y = np.asarray(y).reshape(-1)
        vals, cnts = np.unique(y, return_counts=True)
        total = len(y)
        parts = []
        for v, c in zip(vals, cnts):
            parts.append(f"class={int(v)}: {int(c)} ({c / total:.4f})")
        print(f"[data dist] {name}: n={total} | " + " | ".join(parts))

    print("\n================ DATA DISTRIBUTION (PRINT ONCE) ================")
    _summarize_binary_y("source_full", data["y_source"])
    _summarize_binary_y("target_full", data["y_target"])

    for domain_name, splits_key in [("source", "source_splits"), ("target", "target_splits")]:
        splits = data[splits_key]
        for split_name in ["train", "val", "test"]:
            if split_name in splits and splits[split_name] is not None:
                X = splits[split_name]["X"]
                y = splits[split_name]["y"]
                print(f"[data dist] {domain_name}_{split_name}: X_shape={np.asarray(X).shape}, y_shape={np.asarray(y).shape}")
                _summarize_binary_y(f"{domain_name}_{split_name}", y)
    print("===============================================================\n")


# ============================================================
# metrics
# ============================================================

@torch.no_grad()
def eval_classification_metrics(
    model: torch.nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).reshape(-1)

    model.eval()
    X_t = torch.from_numpy(X).float().to(device)
    logits = model(X_t).detach().cpu().numpy().reshape(-1)
    # probs = 1.0 / (1.0 + np.exp(-logits))
    # preds = (probs >= threshold).astype(np.float32)
    probs = logits   # for auc / auprc
    preds = (logits >= 0).astype(np.float32)

    out = {
        "acc": float(accuracy_score(y, preds)),
        "f1": float(f1_score(y, preds, zero_division=0)),
    }

    if len(np.unique(y)) >= 2:
        out["auroc"] = float(roc_auc_score(y, probs))
        out["auprc"] = float(average_precision_score(y, probs))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")

    return out


@torch.no_grad()
def eval_classification_metrics_ppt(
    model: PPTransferModel,
    X: np.ndarray,
    y: np.ndarray,
    yhat: np.ndarray,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).reshape(-1)
    yhat = np.asarray(yhat, dtype=np.float32)

    X_t = torch.from_numpy(X).float().to(device)
    yhat_t = torch.from_numpy(yhat).float().to(device)
    if yhat_t.ndim == 1:
        yhat_t = yhat_t.view(-1, 1)

    model.eval()
    logits = model(X_t, yhat_t).detach().cpu().numpy().reshape(-1)
    # probs = 1.0 / (1.0 + np.exp(-logits))
    # preds = (probs >= threshold).astype(np.float32)
    probs = logits   # for auc / auprc
    preds = (logits >= 0).astype(np.float32)

    out = {
        "acc": float(accuracy_score(y, preds)),
        "f1": float(f1_score(y, preds, zero_division=0)),
    }

    if len(np.unique(y)) >= 2:
        out["auroc"] = float(roc_auc_score(y, probs))
        out["auprc"] = float(average_precision_score(y, probs))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")

    return out


# ============================================================
# source training
# ============================================================

def train_source_model(
    source_splits: Dict[str, Dict[str, np.ndarray]],
    cfg: RealDataConfighmp2toibd200,
    seed: int,
    device: Optional[torch.device] = None,
    debugmode: bool = False,
) -> Tuple[LayeredMLP, Dict[str, Any]]:

    del debugmode

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr, y_tr = source_splits["train"]["X"], source_splits["train"]["y"]
    X_va, y_va = source_splits["val"]["X"], source_splits["val"]["y"]

    X_tr = np.asarray(X_tr, dtype=np.float32)
    y_tr = np.asarray(y_tr, dtype=np.float32)
    X_va = np.asarray(X_va, dtype=np.float32)
    y_va = np.asarray(y_va, dtype=np.float32)

    if y_tr.ndim == 1:
        y_tr = y_tr.reshape(-1, 1)
    if y_va.ndim == 1:
        y_va = y_va.reshape(-1, 1)

    print(f"[source shape] X_tr={X_tr.shape} y_tr={y_tr.shape} | X_va={X_va.shape} y_va={y_va.shape}")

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

    pos_weight = make_pos_weight_binary(y_tr, device=device)
    loss_fn = get_Lossfunction(task="classification", pos_weight=pos_weight)

    opt = make_optimizer(
        model,
        lr=float(cfg.lr),
        weight_decay=float(cfg.weight_decay),
    )

    train_loss_hist: List[float] = []
    val_loss_hist: List[float] = []

    best_val = float("inf")
    best_epoch = -1
    best_state = None

    min_delta = float(getattr(cfg, "min_delta", 0.0))
    restore_best = bool(getattr(cfg, "restore_best", True))
    verbose_every = int(getattr(cfg, "verbose_every", 10))
    epochs = int(getattr(cfg, "epochs", 200))

    for epoch in range(epochs):
        tr_loss = float(train_one_epoch(model, train_loader, loss_fn, opt))
        va_loss = float(eval_one_epoch(model, val_loader, loss_fn))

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
                f"best_epoch={best_epoch} best_val={best_val:.6f}"
            )

    if restore_best and best_state is not None:
        model.load_state_dict(best_state)

    val_metrics = eval_classification_metrics(model, X_va, y_va.reshape(-1), device)

    info = {
        "stage": "source_train",
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "train_loss_history": train_loss_hist,
        "val_loss_history": val_loss_hist,
        "trainable_params": int(count_trainable_params(model)),
        "device": str(device),
        "val_metrics": val_metrics,
        "cfg": asdict(cfg) if hasattr(cfg, "__dict__") else None,
    }
    return model, info


# ============================================================
# generic target classifier training
# ============================================================

def _train_on_splits(
    *,
    model: LayeredMLP,
    splits: Dict[str, Dict[str, np.ndarray]],
    cfg: RealDataConfighmp2toibd200,
    seed: int,
    device: torch.device,
    stage: str,
    debugmode: bool = False,
) -> Tuple[LayeredMLP, Dict[str, Any]]:

    del debugmode

    X_tr, y_tr = splits["train"]["X"], splits["train"]["y"]
    X_va, y_va = splits["val"]["X"], splits["val"]["y"]

    X_tr = np.asarray(X_tr, dtype=np.float32)
    y_tr = np.asarray(y_tr, dtype=np.float32)
    X_va = np.asarray(X_va, dtype=np.float32)
    y_va = np.asarray(y_va, dtype=np.float32)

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

    pos_weight = make_pos_weight_binary(y_tr, device=device)
    loss_fn = get_Lossfunction(task="classification", pos_weight=pos_weight)

    opt = make_optimizer(
        model,
        lr=float(cfg.lr),
        weight_decay=float(cfg.weight_decay),
    )

    train_loss_hist: List[float] = []
    val_loss_hist: List[float] = []

    best_val = float("inf")
    best_epoch = -1
    best_state = None

    min_delta = float(getattr(cfg, "min_delta", 0.0))
    restore_best = bool(getattr(cfg, "restore_best", True))
    verbose_every = int(getattr(cfg, "verbose_every", 10))
    epochs = int(getattr(cfg, "epochs", 200))

    for epoch in range(epochs):
        tr_loss = float(train_one_epoch(model, train_loader, loss_fn, opt))
        va_loss = float(eval_one_epoch(model, val_loader, loss_fn))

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
                f"best_epoch={best_epoch} best_val={best_val:.6f}"
            )

    if restore_best and best_state is not None:
        model.load_state_dict(best_state)

    val_metrics = eval_classification_metrics(model, X_va, y_va.reshape(-1), device)

    test_metrics = None
    if stage.startswith("target_") and ("test" in splits) and (splits["test"] is not None):
        X_te = splits["test"]["X"]
        y_te = splits["test"]["y"]
        if X_te is not None and y_te is not None and len(X_te) > 0:
            test_metrics = eval_classification_metrics(model, X_te, y_te, device)

    info = {
        "stage": stage,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "train_loss_history": train_loss_hist,
        "val_loss_history": val_loss_hist,
        "trainable_params": int(count_trainable_params(model)),
        "device": str(device),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "cfg": asdict(cfg) if hasattr(cfg, "__dict__") else None,
    }

    return model, info


# ============================================================
# baselines
# ============================================================

def train_target_direct(
    target_splits: Dict[str, Dict[str, np.ndarray]],
    cfg: RealDataConfighmp2toibd200,
    seed: int,
    device: Optional[torch.device] = None,
    debugmode: bool = False,
) -> Tuple[LayeredMLP, Dict[str, Any]]:

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LayeredMLP(cfg).to(device)

    model, info = _train_on_splits(
        model=model,
        splits=target_splits,
        cfg=cfg,
        seed=seed,
        device=device,
        stage="target_direct",
        debugmode=debugmode,
    )
    return model, info


def train_target_finetune(
    target_splits: Dict[str, Dict[str, np.ndarray]],
    cfg: RealDataConfighmp2toibd200,
    seed: int,
    source_state_dict: Dict[str, torch.Tensor],
    freeze_m_layers: int = 4,
    device: Optional[torch.device] = None,
    debugmode: bool = False,
) -> Tuple[LayeredMLP, Dict[str, Any]]:

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg_ft = copy.copy(cfg)
    setattr(cfg_ft, "freeze_m_layers", int(freeze_m_layers))

    model = LayeredMLP(cfg_ft).to(device)
    model.load_state_dict(source_state_dict, strict=True)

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


def train_target_lora(
    target_splits: Dict[str, Dict[str, np.ndarray]],
    cfg: RealDataConfighmp2toibd200,
    seed: int,
    source_state_dict: Dict[str, torch.Tensor],
    freeze_m_layers: int = 4,
    device: Optional[torch.device] = None,
    debugmode: bool = False,
) -> Tuple[LayeredMLP, Dict[str, Any]]:

    del debugmode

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
    model = model.to(device)

    X_tr, y_tr = target_splits["train"]["X"], target_splits["train"]["y"]
    X_va, y_va = target_splits["val"]["X"], target_splits["val"]["y"]

    X_tr = np.asarray(X_tr, dtype=np.float32)
    y_tr = np.asarray(y_tr, dtype=np.float32)
    X_va = np.asarray(X_va, dtype=np.float32)
    y_va = np.asarray(y_va, dtype=np.float32)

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

    pos_weight = make_pos_weight_binary(y_tr, device=device)
    loss_fn = get_Lossfunction(task="classification", pos_weight=pos_weight)

    opt = make_optimizer(
        model,
        lr=float(cfg.lr),
        weight_decay=float(cfg.weight_decay),
    )

    train_loss_hist, val_loss_hist = [], []
    best_val, best_epoch, best_state = float("inf"), -1, None

    min_delta = float(getattr(cfg, "min_delta", 0.0))
    restore_best = bool(getattr(cfg, "restore_best", True))
    verbose_every = int(getattr(cfg, "verbose_every", 10))
    epochs = int(getattr(cfg, "epochs", 200))

    for epoch in range(epochs):
        tr_loss = float(train_one_epoch(model, train_loader, loss_fn, opt))
        va_loss = float(eval_one_epoch(model, val_loader, loss_fn))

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
                f"best_epoch={best_epoch} best_val={best_val:.6f}"
            )

    if restore_best and best_state is not None:
        model.load_state_dict(best_state)

    val_metrics = eval_classification_metrics(model, X_va, y_va.reshape(-1), device)

    test_metrics = None
    if ("test" in target_splits) and (target_splits["test"] is not None):
        X_te = target_splits["test"]["X"]
        y_te = target_splits["test"]["y"]
        if X_te is not None and y_te is not None and len(X_te) > 0:
            test_metrics = eval_classification_metrics(model, X_te, y_te, device)

    info = {
        "stage": "target_lora",
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "freeze_m_layers": int(freeze_m_layers),
        "lora_r": int(lora_r),
        "lora_alpha": float(lora_alpha),
        "lora_dropout": float(lora_dropout),
        "train_loss_history": train_loss_hist,
        "val_loss_history": val_loss_hist,
        "test_metrics": test_metrics,
        "val_metrics": val_metrics,
        "trainable_params": int(count_trainable_params(model)),
        "cfg": asdict(cfg) if hasattr(cfg, "__dict__") else None,
    }
    return model, info


def train_target_ppt(
    target_splits: Dict[str, Dict[str, np.ndarray]],
    cfg: RealDataConfighmp2toibd200,
    seed: int,
    source_model: LayeredMLP,
    init_from_source: bool = True,
    freeze_m_layers: int = 0,
    device: Optional[torch.device] = None,
    debugmode: bool = False,
) -> Tuple[PPTransferModel, Dict[str, Any]]:

    del debugmode

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr = np.asarray(target_splits["train"]["X"], dtype=np.float32)
    y_tr = np.asarray(target_splits["train"]["y"], dtype=np.float32)
    X_va = np.asarray(target_splits["val"]["X"], dtype=np.float32)
    y_va = np.asarray(target_splits["val"]["y"], dtype=np.float32)

    yhat_tr = predict_yhat(source_model, X_tr, device)
    yhat_va = predict_yhat(source_model, X_va, device)

    has_test = (
        ("test" in target_splits)
        and (target_splits["test"] is not None)
        and (target_splits["test"]["X"] is not None)
        and (len(target_splits["test"]["X"]) > 0)
    )
    if has_test:
        X_te = np.asarray(target_splits["test"]["X"], dtype=np.float32)
        y_te = np.asarray(target_splits["test"]["y"], dtype=np.float32)
        yhat_te = predict_yhat(source_model, X_te, device)
    else:
        X_te = y_te = yhat_te = None

    cfg_ppt = copy.copy(cfg)
    setattr(cfg_ppt, "freeze_m_layers", int(freeze_m_layers))

    base = LayeredMLP(cfg_ppt).to(device)
    if init_from_source:
        base.load_state_dict(source_model.state_dict(), strict=True)

    if freeze_m_layers > 0:
        for i in range(min(freeze_m_layers, len(base.blocks))):
            for p in base.blocks[i].parameters():
                p.requires_grad = False
            base.blocks[i].eval()

    init_alpha = float(getattr(cfg, "ppt_init_alpha", 0.0))
    init_beta = float(getattr(cfg, "ppt_init_beta", 1.0))
    init_gamma = float(getattr(cfg, "ppt_init_gamma", 0.0))

    model = PPTransferModel(
        base=base,
        init_alpha=init_alpha,
        init_beta=init_beta,
        init_gamma=init_gamma,
    ).to(device)

    if y_tr.ndim == 1:
        y_tr = y_tr.reshape(-1, 1)
    if y_va.ndim == 1:
        y_va = y_va.reshape(-1, 1)

    train_loader = make_loader_ppt(X_tr, y_tr, yhat_tr, int(cfg.batch_size), True, device)
    val_loader = make_loader_ppt(X_va, y_va, yhat_va, int(cfg.batch_size), False, device)

    pos_weight = make_pos_weight_binary(y_tr, device=device)
    loss_fn = get_Lossfunction(task="classification", pos_weight=pos_weight)

    lr_base = float(getattr(cfg, "ppt_lr_base", float(cfg.lr)))
    lr_scal = float(getattr(cfg, "ppt_lr_scalars", float(cfg.lr) * 10))

    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.base.parameters() if p.requires_grad],
                "lr": lr_base,
                "weight_decay": float(cfg.weight_decay),
            },
            {
                "params": [model.alpha, model.beta, model.gamma],
                "lr": lr_scal,
                "weight_decay": 0.0,
            },
        ]
    )

    train_loss_hist, val_loss_hist = [], []
    best_val, best_epoch, best_state = float("inf"), -1, None

    epochs = int(getattr(cfg, "epochs", 200))
    verbose_every = int(getattr(cfg, "verbose_every", 10))
    min_delta = float(getattr(cfg, "min_delta", 0.0))
    restore_best = bool(getattr(cfg, "restore_best", True))

    for epoch in range(epochs):
        model.train()

        if freeze_m_layers > 0:
            for i in range(min(freeze_m_layers, len(model.base.blocks))):
                model.base.blocks[i].eval()

        tr_loss = float(train_one_epoch_ppt(model, train_loader, loss_fn, opt))
        va_loss = float(eval_one_epoch_ppt(model, val_loader, loss_fn))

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
                f"best_epoch={best_epoch} best_val={best_val:.6f}"
            )

    if restore_best and best_state is not None:
        model.load_state_dict(best_state)

    val_metrics = eval_classification_metrics_ppt(model, X_va, y_va.reshape(-1), yhat_va, device)

    test_metrics = None
    if has_test:
        test_metrics = eval_classification_metrics_ppt(model, X_te, y_te.reshape(-1), yhat_te, device)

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
        "train_loss_history": train_loss_hist,
        "val_loss_history": val_loss_hist,
        "test_metrics": test_metrics,
        "val_metrics": val_metrics,
        "trainable_params": int(count_trainable_params(model)),
        "cfg": asdict(cfg) if hasattr(cfg, "__dict__") else None,
    }
    return model, info


# ============================================================
# main
# ============================================================

def main():
    cfg = RealDataConfighmp2toibd200(
        n_rep=10,

        # these must be <= actual available sample counts
        n_source_train=1000,
        n_source_val=79,
        n_source_test=79,

        n_target_train=100,
        n_target_val=37,
        n_target_test=37,

        seed=0,

        input_dim=0,      # filled after loading data
        hidden_dim=128,
        depth=8,
        output_dim=1,

        lr=5e-5,
        weight_decay=1e-5,
        batch_size=64,
        epochs=200,
        freeze_m_layers=0,

        ppt_init_alpha=0.0,
        ppt_init_beta=1.0,
        ppt_init_gamma=0.0,
        ppt_lr_base=5e-5,
        ppt_lr_scalars=5e-4,

        lora_r=4,
        lora_alpha=8.0,
        lora_dropout=0.0,

        min_delta=0.0,
        restore_best=True,
        verbose_every=10,

        source_ckpt_dir="source_checkpoints_real",
        target_ckpt_dir="target_checkpoints_real",
        loss_hist_dir="loss_hist_real",
        result_dir="real_result",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = []

    for rep in range(int(cfg.n_rep)):
        seed = int(cfg.seed) + rep
        set_all_seeds(seed, deterministic=True)

        data = generate_dataset(cfg, seed=seed, debugmode=False, base_dir=str(cfg.data_root))

        if rep == 0:
            print_data_distribution_once(data)

        cfg.input_dim = int(data["X_source"].shape[1])
        print(f"\n[rep={rep}] input_dim={cfg.input_dim}")

        # 1) source
        source_model, source_info = train_source_model(
            source_splits=data["source_splits"],
            cfg=cfg,
            seed=seed,
            device=device,
            debugmode=False,
        )

        save_source_checkpoint(
            model=source_model,
            info=source_info,
            out_dir=str(cfg.source_ckpt_dir),
            tag=f"source_seed{seed}",
        )
        save_loss_history(
            source_info,
            out_dir=str(cfg.loss_hist_dir),
            tag=f"source_seed{seed}",
        )
        save_loss_curve_plot(
            source_info,
            out_dir="debuggraph",
            tag=f"source_seed{seed}",
        )

        # 2) direct
        target_direct_model, target_direct_info = train_target_direct(
            target_splits=data["target_splits"],
            cfg=cfg,
            seed=seed,
            device=device,
            debugmode=False,
        )

        save_target_checkpoint(
            model=target_direct_model,
            info=target_direct_info,
            out_dir=str(cfg.target_ckpt_dir),
            tag=f"target_direct_seed{seed}",
        )
        save_loss_history(
            target_direct_info,
            out_dir=str(cfg.loss_hist_dir),
            tag=f"target_direct_seed{seed}",
        )
        save_loss_curve_plot(
            target_direct_info,
            out_dir="debuggraph",
            tag=f"target_direct_seed{seed}",
        )

        # 3) finetune
        target_ft_model, target_ft_info = train_target_finetune(
            target_splits=data["target_splits"],
            cfg=cfg,
            seed=seed,
            source_state_dict=source_model.state_dict(),
            freeze_m_layers=4,
            device=device,
            debugmode=False,
        )

        save_target_checkpoint(
            model=target_ft_model,
            info=target_ft_info,
            out_dir=str(cfg.target_ckpt_dir),
            tag=f"target_finetune_freeze4_seed{seed}",
        )
        save_loss_history(
            target_ft_info,
            out_dir=str(cfg.loss_hist_dir),
            tag=f"target_finetune_freeze4_seed{seed}",
        )
        save_loss_curve_plot(
            target_ft_info,
            out_dir="debuggraph",
            tag=f"target_finetune_freeze4_seed{seed}",
        )

        # 4) lora
        target_lora_model, target_lora_info = train_target_lora(
            target_splits=data["target_splits"],
            cfg=cfg,
            seed=seed,
            source_state_dict=source_model.state_dict(),
            freeze_m_layers=4,
            device=device,
            debugmode=False,
        )

        save_target_checkpoint(
            model=target_lora_model,
            info=target_lora_info,
            out_dir=str(cfg.target_ckpt_dir),
            tag=f"target_lora_freeze4_seed{seed}",
        )
        save_loss_history(
            target_lora_info,
            out_dir=str(cfg.loss_hist_dir),
            tag=f"target_lora_freeze4_seed{seed}",
        )
        save_loss_curve_plot(
            target_lora_info,
            out_dir="debuggraph",
            tag=f"target_lora_freeze4_seed{seed}",
        )

        # 5) ppt
        target_ppt_model, target_ppt_info = train_target_ppt(
            target_splits=data["target_splits"],
            cfg=cfg,
            seed=seed,
            source_model=source_model,
            init_from_source=True,
            freeze_m_layers=4,
            device=device,
            debugmode=False,
        )

        save_target_checkpoint(
            model=target_ppt_model,
            info=target_ppt_info,
            out_dir=str(cfg.target_ckpt_dir),
            tag=f"target_ppt_freeze4_seed{seed}",
        )
        save_loss_history(
            target_ppt_info,
            out_dir=str(cfg.loss_hist_dir),
            tag=f"target_ppt_freeze4_seed{seed}",
        )
        save_loss_curve_plot(
            target_ppt_info,
            out_dir="debuggraph",
            tag=f"target_ppt_freeze4_seed{seed}",
        )

        print("target_direct test:", target_direct_info["test_metrics"])
        print("target_finetune test:", target_ft_info["test_metrics"])
        print("target_lora test:", target_lora_info["test_metrics"])
        print("target_ppt test:", target_ppt_info["test_metrics"])

        def get_metric(info, key):
            if info["test_metrics"] is None:
                return None
            return float(info["test_metrics"].get(key, np.nan))

        results.append({
            "seed": int(seed),
            "input_dim": int(cfg.input_dim),

            "best_epoch_source": int(source_info["best_epoch"]),
            "best_epoch_direct": int(target_direct_info["best_epoch"]),
            "best_epoch_finetune": int(target_ft_info["best_epoch"]),
            "best_epoch_lora": int(target_lora_info["best_epoch"]),
            "best_epoch_ppt": int(target_ppt_info["best_epoch"]),

            "source_val_acc": float(source_info["val_metrics"]["acc"]),
            "source_val_f1": float(source_info["val_metrics"]["f1"]),
            "source_val_auroc": float(source_info["val_metrics"]["auroc"]),
            "source_val_auprc": float(source_info["val_metrics"]["auprc"]),

            "direct_acc": get_metric(target_direct_info, "acc"),
            "direct_f1": get_metric(target_direct_info, "f1"),
            "direct_auroc": get_metric(target_direct_info, "auroc"),
            "direct_auprc": get_metric(target_direct_info, "auprc"),

            "finetune_acc": get_metric(target_ft_info, "acc"),
            "finetune_f1": get_metric(target_ft_info, "f1"),
            "finetune_auroc": get_metric(target_ft_info, "auroc"),
            "finetune_auprc": get_metric(target_ft_info, "auprc"),

            "lora_acc": get_metric(target_lora_info, "acc"),
            "lora_f1": get_metric(target_lora_info, "f1"),
            "lora_auroc": get_metric(target_lora_info, "auroc"),
            "lora_auprc": get_metric(target_lora_info, "auprc"),

            "ppt_acc": get_metric(target_ppt_info, "acc"),
            "ppt_f1": get_metric(target_ppt_info, "f1"),
            "ppt_auroc": get_metric(target_ppt_info, "auroc"),
            "ppt_auprc": get_metric(target_ppt_info, "auprc"),

            "ppt_alpha": float(target_ppt_info["alpha"]),
            "ppt_beta": float(target_ppt_info["beta"]),
            "ppt_gamma": float(target_ppt_info["gamma"]),
        })

    save_results_csv(
        results,
        out_dir=str(cfg.result_dir),
        tag=f"hmp2_to_ibd200_ntr{cfg.n_target_train}",
    )


if __name__ == "__main__":
    main()