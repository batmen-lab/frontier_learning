from __future__ import annotations
import random
import os
import copy
from dataclasses import asdict
from datetime import datetime
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import torch

from config import ExperimentConfig
from data_generation_toy import generate_dataset, split_dataset

from util_models import (
    LayeredMLP,
    make_loader,
    get_Lossfunction,
    make_optimizer,
    train_one_epoch,
    eval_one_epoch,
    count_trainable_params,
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
    opt = make_optimizer(model, lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))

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

        plt.xlabel("epoch")
        plt.ylabel("loss")

        plt.ylim(0,10)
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
    }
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

        # data distribution
        d=20,
        x_mean=1.0,
        x_std=0.3,
        cov_matrix_coeff=0.5,
        noise_std=0.1,
        shift_coefficient=1.0,
        eta=0.0,

        # source split sizes
        n_source_train=8000,
        n_source_val=2000,
        n_source_test=0,

        # model/training hyperparams
        input_dim=20,
        hidden_dim=32,
        depth=8,
        output_dim=1,
        lr=1e-3,
        weight_decay=0.0,
        batch_size=256,
        epochs=300,
        freeze_m_layers=0,

        # keep best
        min_delta=0.0,
        restore_best=True,
        verbose_every=10,

        # paths
        source_ckpt_dir="source_checkpoints",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

            

        # save checkpoint
        ckpt_dir = str(getattr(cfg, "source_ckpt_dir", "source_checkpoints"))
        save_source_checkpoint(
            model=model,
            info=info,
            out_dir=ckpt_dir,
            tag=f"source_seed{seed}",
        )


if __name__ == "__main__":
    main()