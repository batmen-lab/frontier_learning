from __future__ import annotations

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


#train Source model and save chekpoint with best epoch

def train_source_model(
    X_source: np.ndarray,
    y_source: np.ndarray,
    cfg: ExperimentConfig,
    seed: int,
    device: Optional[torch.device] = None,
) -> Tuple[LayeredMLP, Dict[str, Any]]:

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Check that source split sizes are consistent with available data
    need = int(cfg.n_source_train) + int(cfg.n_source_val) + int(cfg.n_source_test)
    if need > X_source.shape[0]:
        raise ValueError(
            f"Source split too large: n_source_train+n_source_val+n_source_test={need} "
            f"but X_source has n={X_source.shape[0]}."
        )

  
    rng = np.random.default_rng(seed)
    splits = split_dataset(
        X_source,
        y_source,
        rng,
        n_train=int(cfg.n_source_train),
        n_val=int(cfg.n_source_val),
        n_test=int(cfg.n_source_test),
    )
    X_tr, y_tr = splits["train"]["X"], splits["train"]["y"]
    X_va, y_va = splits["val"]["X"], splits["val"]["y"]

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
        x_mean=0.0,
        x_std=1.0,
        cov_matrix_coeff=0.0,
        noise_std=1.0,
        shift_coefficient=1.0,
        eta=0.0,

        # source split sizes
        n_source_train=8000,
        n_source_val=2000,
        n_source_test=0,

        # model/training hyperparams
        input_dim=20,
        hidden_dim=64,
        depth=3,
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
        ckpt_dir="checkpoints",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for rep in range(int(cfg.n_rep)):
        seed = rep

        # generate data (must use cfg.n / cfg.n_target inside generate_dataset)
        data = generate_dataset(cfg, seed=seed, debugmode=False)
        X_source = data["X_source"]
        y_source = data["y_source"]

        # train source
        model, info = train_source_model(
            X_source=X_source,
            y_source=y_source,
            cfg=cfg,
            seed=seed,
            device=device,
        )

        # save checkpoint
        ckpt_dir = str(getattr(cfg, "ckpt_dir", "checkpoints"))
        save_source_checkpoint(
            model=model,
            info=info,
            out_dir=ckpt_dir,
            tag=f"source_seed{seed}",
        )


if __name__ == "__main__":
    main()