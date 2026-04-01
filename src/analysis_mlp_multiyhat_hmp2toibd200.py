from __future__ import annotations

import copy
from dataclasses import asdict
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import RealDataConfighmp2toibd200
from real_data_hmp2toibd200 import generate_dataset

from util_models import (
    LayeredMLP,
    get_Lossfunction,
    make_pos_weight_binary,
    train_one_epoch_ppt,
    eval_one_epoch_ppt,
    count_trainable_params,
    predict_yhat,
)

from analysis_mlp_hmp2toibd200 import (
    set_all_seeds,
    print_data_distribution_once,
    save_source_checkpoint,
    save_target_checkpoint,
    save_loss_history,
    save_loss_curve_plot,
    save_results_csv,
    train_source_model,
    train_target_direct,
    train_target_finetune,
    train_target_lora,
)

from analysis_rf_hmp2toibd200 import fit_random_forest
from analysis_svc_hmp2toibd200 import fit_linear_svc


# ============================================================
# multi-yhat PPT model
# ============================================================

class MultiYhatPPTransferModel(nn.Module):
    """
    y_pred = alpha * base(X) + sum_j beta_j * yhat_j + gamma

    Here yhat has shape (n, k). For this script we use k=3:
        1) source MLP logit
        2) source RF logit(prob)
        3) source LinearSVC decision score
    """

    def __init__(
        self,
        base: nn.Module,
        n_yhat: int,
        init_alpha: float = 0.0,
        init_beta: Optional[List[float]] = None,
        init_gamma: float = 0.0,
    ):
        super().__init__()
        self.base = base
        self.n_yhat = int(n_yhat)

        if init_beta is None:
            init_beta = [1.0 / self.n_yhat] * self.n_yhat
        init_beta = np.asarray(init_beta, dtype=np.float32).reshape(-1)
        if init_beta.shape[0] != self.n_yhat:
            raise ValueError(
                f"init_beta length must equal n_yhat={self.n_yhat}, got {init_beta.shape[0]}"
            )

        self.alpha = nn.Parameter(torch.tensor([init_alpha], dtype=torch.float32))
        self.beta = nn.Parameter(torch.tensor(init_beta, dtype=torch.float32))
        self.gamma = nn.Parameter(torch.tensor([init_gamma], dtype=torch.float32))

    def forward(self, x: torch.Tensor, yhat: torch.Tensor) -> torch.Tensor:
        pred_base = self.base(x)
        if pred_base.ndim == 1:
            pred_base = pred_base.view(-1, 1)

        if yhat.ndim == 1:
            yhat = yhat.view(-1, 1)
        if yhat.ndim != 2:
            raise ValueError(f"yhat must be 2D, got shape {tuple(yhat.shape)}")
        if yhat.shape[1] != self.n_yhat:
            raise ValueError(
                f"expected yhat second dim = {self.n_yhat}, got {yhat.shape[1]}"
            )

        beta_col = self.beta.view(-1, 1)
        yhat_term = yhat @ beta_col
        return self.alpha * pred_base + yhat_term + self.gamma


# ============================================================
# helpers
# ============================================================

def _make_loader_ppt_multi(
    X,
    y,
    yhat_mat,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> DataLoader:
    X_t = X if isinstance(X, torch.Tensor) else torch.as_tensor(X)
    y_t = y if isinstance(y, torch.Tensor) else torch.as_tensor(y)
    yhat_t = yhat_mat if isinstance(yhat_mat, torch.Tensor) else torch.as_tensor(yhat_mat)

    X_t = X_t.to(device=device, dtype=dtype)
    y_t = y_t.to(device=device, dtype=dtype)
    yhat_t = yhat_t.to(device=device, dtype=dtype)

    if y_t.ndim == 1:
        y_t = y_t.view(-1, 1)
    if yhat_t.ndim == 1:
        yhat_t = yhat_t.view(-1, 1)

    if not (y_t.ndim == 2 and y_t.shape[1] == 1):
        raise ValueError(f"y must be (n,1) or (n,), got {tuple(y_t.shape)}")
    if yhat_t.ndim != 2:
        raise ValueError(f"yhat_mat must be 2D, got {tuple(yhat_t.shape)}")
    if X_t.shape[0] != y_t.shape[0] or X_t.shape[0] != yhat_t.shape[0]:
        raise ValueError(
            f"batch dimensions do not match: X={tuple(X_t.shape)}, y={tuple(y_t.shape)}, yhat={tuple(yhat_t.shape)}"
        )

    ds = TensorDataset(X_t, y_t, yhat_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _rf_score_logit(clf, X: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    prob = clf.predict_proba(np.asarray(X, dtype=float))[:, 1]
    prob = np.clip(prob, eps, 1.0 - eps)
    score = np.log(prob / (1.0 - prob))
    return score.reshape(-1, 1).astype(np.float32)


def _svc_score(clf, X: np.ndarray) -> np.ndarray:
    score = clf.decision_function(np.asarray(X, dtype=float))
    return np.asarray(score, dtype=np.float32).reshape(-1, 1)


@torch.no_grad()
def eval_classification_metrics_ppt_multi(
    model: MultiYhatPPTransferModel,
    X: np.ndarray,
    y: np.ndarray,
    yhat_mat: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).reshape(-1)
    yhat_mat = np.asarray(yhat_mat, dtype=np.float32)

    X_t = torch.from_numpy(X).float().to(device)
    yhat_t = torch.from_numpy(yhat_mat).float().to(device)

    model.eval()
    logits = model(X_t, yhat_t).detach().cpu().numpy().reshape(-1)
    preds = (logits >= 0).astype(np.float32)

    out = {
        "acc": float(accuracy_score(y, preds)),
        "f1": float(f1_score(y, preds, zero_division=0)),
    }

    if len(np.unique(y)) >= 2:
        out["auroc"] = float(roc_auc_score(y, logits))
        out["auprc"] = float(average_precision_score(y, logits))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    return out


def _collect_multiyhat_from_sources(
    *,
    X: np.ndarray,
    source_mlp: LayeredMLP,
    source_rf,
    source_svc,
    device: torch.device,
) -> np.ndarray:
    yhat_mlp = predict_yhat(source_mlp, X, device=device).astype(np.float32)
    yhat_rf = _rf_score_logit(source_rf, X)
    yhat_svc = _svc_score(source_svc, X)
    yhat_mat = np.concatenate([yhat_mlp, yhat_rf, yhat_svc], axis=1)
    return yhat_mat.astype(np.float32)


# ============================================================
# train source RF/SVC
# ============================================================

def train_source_rf(
    source_splits: Dict[str, Dict[str, np.ndarray]],
    seed: int,
):
    X_tr = np.asarray(source_splits["train"]["X"], dtype=np.float32)
    y_tr = np.asarray(source_splits["train"]["y"]).reshape(-1).astype(int)
    clf = fit_random_forest(
        X_tr,
        y_tr,
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )
    return clf


def train_source_svc(
    source_splits: Dict[str, Dict[str, np.ndarray]],
):
    X_tr = np.asarray(source_splits["train"]["X"], dtype=np.float32)
    y_tr = np.asarray(source_splits["train"]["y"]).reshape(-1).astype(int)
    clf = fit_linear_svc(X_tr, y_tr, C=1.0, max_iter=20000)
    return clf


# ============================================================
# target multi-yhat PPT
# ============================================================

def train_target_ppt_multiyhat(
    target_splits: Dict[str, Dict[str, np.ndarray]],
    cfg: RealDataConfighmp2toibd200,
    seed: int,
    source_mlp: LayeredMLP,
    source_rf,
    source_svc,
    init_from_source: bool = True,
    freeze_m_layers: int = 0,
    device: Optional[torch.device] = None,
    debugmode: bool = False,
) -> Tuple[MultiYhatPPTransferModel, Dict[str, Any]]:
    del debugmode

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr = np.asarray(target_splits["train"]["X"], dtype=np.float32)
    y_tr = np.asarray(target_splits["train"]["y"], dtype=np.float32)
    X_va = np.asarray(target_splits["val"]["X"], dtype=np.float32)
    y_va = np.asarray(target_splits["val"]["y"], dtype=np.float32)

    yhat_tr = _collect_multiyhat_from_sources(
        X=X_tr,
        source_mlp=source_mlp,
        source_rf=source_rf,
        source_svc=source_svc,
        device=device,
    )
    yhat_va = _collect_multiyhat_from_sources(
        X=X_va,
        source_mlp=source_mlp,
        source_rf=source_rf,
        source_svc=source_svc,
        device=device,
    )


    has_test = (
        ("test" in target_splits)
        and (target_splits["test"] is not None)
        and (target_splits["test"]["X"] is not None)
        and (len(target_splits["test"]["X"]) > 0)
    )
    if has_test:
        X_te = np.asarray(target_splits["test"]["X"], dtype=np.float32)
        y_te = np.asarray(target_splits["test"]["y"], dtype=np.float32)
        yhat_te = _collect_multiyhat_from_sources(
            X=X_te,
            source_mlp=source_mlp,
            source_rf=source_rf,
            source_svc=source_svc,
            device=device,
        )
    else:
        X_te = y_te = yhat_te = None

    # ============================================================
    # 1) single yhat metrics
    # ============================================================

    yhat_names = ["mlp", "rf", "svc"]

    single_yhat_metrics_val = {}
    for i, name in enumerate(yhat_names):
        m = eval_single_yhat_metrics(yhat_va[:, i], y_va.reshape(-1))
        single_yhat_metrics_val[name] = m

    # ============================================================
    # 2) ensemble baseline
    # ============================================================

    ensemble_clf = fit_linear_ensemble(yhat_tr, y_tr.reshape(-1))
    ensemble_val_metrics = eval_linear_ensemble(
        ensemble_clf, yhat_va, y_va.reshape(-1)
    )

    if has_test:
        ensemble_test_metrics = eval_linear_ensemble(
            ensemble_clf, yhat_te, y_te.reshape(-1)
        )
    else:
        ensemble_test_metrics = None

    

    cfg_ppt = copy.copy(cfg)
    setattr(cfg_ppt, "freeze_m_layers", int(freeze_m_layers))

    base = LayeredMLP(cfg_ppt).to(device)
    if init_from_source:
        base.load_state_dict(source_mlp.state_dict(), strict=True)

    if freeze_m_layers > 0:
        for i in range(min(freeze_m_layers, len(base.blocks))):
            for p in base.blocks[i].parameters():
                p.requires_grad = False
            base.blocks[i].eval()

    init_alpha = float(getattr(cfg, "ppt_init_alpha", 0.0))
    init_gamma = float(getattr(cfg, "ppt_init_gamma", 0.0))
    init_beta = list(getattr(cfg, "ppt_init_beta_vec", [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]))

    model = MultiYhatPPTransferModel(
        base=base,
        n_yhat=3,
        init_alpha=init_alpha,
        init_beta=init_beta,
        init_gamma=init_gamma,
    ).to(device)

    if y_tr.ndim == 1:
        y_tr = y_tr.reshape(-1, 1)
    if y_va.ndim == 1:
        y_va = y_va.reshape(-1, 1)

    train_loader = _make_loader_ppt_multi(X_tr, y_tr, yhat_tr, int(cfg.batch_size), True, device)
    val_loader = _make_loader_ppt_multi(X_va, y_va, yhat_va, int(cfg.batch_size), False, device)

    pos_weight = make_pos_weight_binary(y_tr, device=device)
    loss_fn = get_Lossfunction(task="classification", pos_weight=pos_weight)

    lr_base = float(getattr(cfg, "ppt_lr_base", float(cfg.lr)))
    lr_scal = float(getattr(cfg, "ppt_lr_scalars", float(cfg.lr) * 10.0))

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

    train_loss_hist: List[float] = []
    val_loss_hist: List[float] = []
    best_val = float("inf")
    best_epoch = -1
    best_state = None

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
            beta_vals = model.beta.detach().cpu().numpy().reshape(-1)
            print(
                f"[target_ppt_multiyhat][seed={seed}] epoch {epoch:4d}/{epochs} | "
                f"train={tr_loss:.6f} | val={va_loss:.6f} | "
                f"alpha={float(model.alpha.item()):.6f} "
                f"beta1={float(beta_vals[0]):.6f} "
                f"beta2={float(beta_vals[1]):.6f} "
                f"beta3={float(beta_vals[2]):.6f} "
                f"gamma={float(model.gamma.item()):.6f} | "
                f"best_epoch={best_epoch} best_val={best_val:.6f}"
            )

    if restore_best and best_state is not None:
        model.load_state_dict(best_state)

    val_metrics = eval_classification_metrics_ppt_multi(model, X_va, y_va.reshape(-1), yhat_va, device)

    test_metrics = None
    if has_test:
        test_metrics = eval_classification_metrics_ppt_multi(model, X_te, y_te.reshape(-1), yhat_te, device)

    beta_final = model.beta.detach().cpu().numpy().reshape(-1)
    info = {
        "stage": "target_ppt_multiyhat",
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "alpha": float(model.alpha.item()),
        "beta1": float(beta_final[0]),
        "beta2": float(beta_final[1]),
        "beta3": float(beta_final[2]),
        "beta_vec": beta_final.tolist(),
        "gamma": float(model.gamma.item()),
        "init_from_source": bool(init_from_source),
        "freeze_m_layers": int(freeze_m_layers),
        "train_loss_history": train_loss_hist,
        "val_loss_history": val_loss_hist,
        "test_metrics": test_metrics,
        "val_metrics": val_metrics,
        "trainable_params": int(count_trainable_params(model)),
        "cfg": asdict(cfg) if hasattr(cfg, "__dict__") else None,

        "yhat_mlp_val_acc": float(single_yhat_metrics_val["mlp"]["acc"]),
        "yhat_mlp_val_auprc": float(single_yhat_metrics_val["mlp"]["auprc"]),

        "yhat_rf_val_acc": float(single_yhat_metrics_val["rf"]["acc"]),
        "yhat_rf_val_auprc": float(single_yhat_metrics_val["rf"]["auprc"]),

        "yhat_svc_val_acc": float(single_yhat_metrics_val["svc"]["acc"]),
        "yhat_svc_val_auprc": float(single_yhat_metrics_val["svc"]["auprc"]),

        "ensemble_val_acc": float(ensemble_val_metrics["acc"]),
        "ensemble_val_auprc": float(ensemble_val_metrics["auprc"]),

        "ensemble_test_metrics": ensemble_test_metrics,
    }
    return model, info







@torch.no_grad()
def eval_single_yhat_metrics(yhat: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score

    y = np.asarray(y).reshape(-1)
    yhat = np.asarray(yhat).reshape(-1)

    preds = (yhat >= 0).astype(np.float32)

    out = {
        "acc": float(accuracy_score(y, preds)),
        "f1": float(f1_score(y, preds, zero_division=0)),
    }

    if len(np.unique(y)) >= 2:
        out["auroc"] = float(roc_auc_score(y, yhat))
        out["auprc"] = float(average_precision_score(y, yhat))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")

    return out

def fit_linear_ensemble(yhat_tr: np.ndarray, y_tr: np.ndarray):
    """
    Fit: logit = beta^T yhat + gamma
    """
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(fit_intercept=True, max_iter=1000)
    clf.fit(yhat_tr, y_tr.reshape(-1))

    return clf


def eval_linear_ensemble(clf, yhat: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score

    logits = clf.decision_function(yhat)
    preds = (logits >= 0).astype(np.float32)

    out = {
        "acc": float(accuracy_score(y, preds)),
        "f1": float(f1_score(y, preds, zero_division=0)),
    }

    if len(np.unique(y)) >= 2:
        out["auroc"] = float(roc_auc_score(y, logits))
        out["auprc"] = float(average_precision_score(y, logits))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")

    return out


# ============================================================
# main
# ============================================================

def main():
    cfg = RealDataConfighmp2toibd200(
        n_rep=10,
        n_source_train=1000,
        n_source_val=79,
        n_source_test=79,
        n_target_train=100,
        n_target_val=37,
        n_target_test=37,
        seed=0,
        input_dim=0,
        hidden_dim=128,
        depth=8,
        output_dim=1,
        lr=1e-4,
        weight_decay=1e-5,
        batch_size=64,
        epochs=200,
        freeze_m_layers=0,
        ppt_init_alpha=0.0,
        ppt_init_gamma=0.0,
        ppt_lr_base=1e-4,
        ppt_lr_scalars=1e-3,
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

    # explicit multi-yhat init: beta1=beta2=beta3=1/3
    setattr(cfg, "ppt_init_beta_vec", [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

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

        # 1) train all source models from scratch in this run
        source_mlp_model, source_mlp_info = train_source_model(
            source_splits=data["source_splits"],
            cfg=cfg,
            seed=seed,
            device=device,
            debugmode=False,
        )
        source_rf_model = train_source_rf(data["source_splits"], seed=seed)
        source_svc_model = train_source_svc(data["source_splits"])

        print("\n[source_mlp_model architecture]")
        print(source_mlp_model)

        if hasattr(source_mlp_model, "blocks"):
            print(f"[source_mlp_model] depth_from_model = {len(source_mlp_model.blocks)}")
            hidden_list = []
            for blk in source_mlp_model.blocks:
                if hasattr(blk, "linear"):
                    hidden_list.append(blk.linear.out_features)
                elif hasattr(blk, "out_features"):
                    hidden_list.append(blk.out_features)
            print(f"[source_mlp_model] hidden_from_model = {hidden_list}")

        save_source_checkpoint(
            model=source_mlp_model,
            info=source_mlp_info,
            out_dir=str(cfg.source_ckpt_dir),
            tag=f"source_mlp_seed{seed}",
        )
        save_loss_history(
            source_mlp_info,
            out_dir=str(cfg.loss_hist_dir),
            tag=f"source_mlp_seed{seed}",
        )
        save_loss_curve_plot(
            source_mlp_info,
            out_dir="debuggraph",
            tag=f"source_mlp_seed{seed}",
        )

        # 2) same baselines as analysis_mlp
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
        save_loss_history(target_direct_info, out_dir=str(cfg.loss_hist_dir), tag=f"target_direct_seed{seed}")
        save_loss_curve_plot(target_direct_info, out_dir="debuggraph", tag=f"target_direct_seed{seed}")

        target_ft_model, target_ft_info = train_target_finetune(
            target_splits=data["target_splits"],
            cfg=cfg,
            seed=seed,
            source_state_dict=source_mlp_model.state_dict(),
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
        save_loss_history(target_ft_info, out_dir=str(cfg.loss_hist_dir), tag=f"target_finetune_freeze4_seed{seed}")
        save_loss_curve_plot(target_ft_info, out_dir="debuggraph", tag=f"target_finetune_freeze4_seed{seed}")

        target_lora_model, target_lora_info = train_target_lora(
            target_splits=data["target_splits"],
            cfg=cfg,
            seed=seed,
            source_state_dict=source_mlp_model.state_dict(),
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
        save_loss_history(target_lora_info, out_dir=str(cfg.loss_hist_dir), tag=f"target_lora_freeze4_seed{seed}")
        save_loss_curve_plot(target_lora_info, out_dir="debuggraph", tag=f"target_lora_freeze4_seed{seed}")

        # 3) multi-yhat PPT
        target_ppt_multi_model, target_ppt_multi_info = train_target_ppt_multiyhat(
            target_splits=data["target_splits"],
            cfg=cfg,
            seed=seed,
            source_mlp=source_mlp_model,
            source_rf=source_rf_model,
            source_svc=source_svc_model,
            init_from_source=False,
            freeze_m_layers=0,
            device=device,
            debugmode=False,
        )
        save_target_checkpoint(
            model=target_ppt_multi_model,
            info=target_ppt_multi_info,
            out_dir=str(cfg.target_ckpt_dir),
            tag=f"target_ppt_multiyhat_freeze4_seed{seed}",
        )
        save_loss_history(
            target_ppt_multi_info,
            out_dir=str(cfg.loss_hist_dir),
            tag=f"target_ppt_multiyhat_freeze4_seed{seed}",
        )
        save_loss_curve_plot(
            target_ppt_multi_info,
            out_dir="debuggraph",
            tag=f"target_ppt_multiyhat_freeze4_seed{seed}",
        )

        print("target_direct test:", target_direct_info["test_metrics"])
        print("target_finetune test:", target_ft_info["test_metrics"])
        print("target_lora test:", target_lora_info["test_metrics"])
        print("target_ppt_multiyhat test:", target_ppt_multi_info["test_metrics"])

        def get_metric(info: Dict[str, Any], key: str):
            if info["test_metrics"] is None:
                return None
            return float(info["test_metrics"].get(key, np.nan))

        results.append(
            {
                "seed": int(seed),
                "input_dim": int(cfg.input_dim),
                "best_epoch_source": int(source_mlp_info["best_epoch"]),
                "best_epoch_direct": int(target_direct_info["best_epoch"]),
                "best_epoch_finetune": int(target_ft_info["best_epoch"]),
                "best_epoch_lora": int(target_lora_info["best_epoch"]),
                "best_epoch_ppt_multiyhat": int(target_ppt_multi_info["best_epoch"]),
                "source_val_acc": float(source_mlp_info["val_metrics"]["acc"]),
                "source_val_f1": float(source_mlp_info["val_metrics"]["f1"]),
                "source_val_auroc": float(source_mlp_info["val_metrics"]["auroc"]),
                "source_val_auprc": float(source_mlp_info["val_metrics"]["auprc"]),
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
                "ppt_multiyhat_acc": get_metric(target_ppt_multi_info, "acc"),
                "ppt_multiyhat_f1": get_metric(target_ppt_multi_info, "f1"),
                "ppt_multiyhat_auroc": get_metric(target_ppt_multi_info, "auroc"),
                "ppt_multiyhat_auprc": get_metric(target_ppt_multi_info, "auprc"),
                "ppt_multiyhat_alpha": float(target_ppt_multi_info["alpha"]),
                "ppt_multiyhat_beta1": float(target_ppt_multi_info["beta1"]),
                "ppt_multiyhat_beta2": float(target_ppt_multi_info["beta2"]),
                "ppt_multiyhat_beta3": float(target_ppt_multi_info["beta3"]),
                "ppt_multiyhat_gamma": float(target_ppt_multi_info["gamma"]),


                "yhat_mlp_val_acc": float(target_ppt_multi_info["yhat_mlp_val_acc"]),
                "yhat_mlp_val_auprc": float(target_ppt_multi_info["yhat_mlp_val_auprc"]),

                "yhat_rf_val_acc": float(target_ppt_multi_info["yhat_rf_val_acc"]),
                "yhat_rf_val_auprc": float(target_ppt_multi_info["yhat_rf_val_auprc"]),

                "yhat_svc_val_acc": float(target_ppt_multi_info["yhat_svc_val_acc"]),
                "yhat_svc_val_auprc": float(target_ppt_multi_info["yhat_svc_val_auprc"]),

                "ensemble_val_acc": float(target_ppt_multi_info["ensemble_val_acc"]),
                "ensemble_val_auprc": float(target_ppt_multi_info["ensemble_val_auprc"]),
            }
        )

    save_results_csv(
        results,
        out_dir=str(cfg.result_dir),
        tag=f"hmp2_to_ibd200_multiyhat_ntr{cfg.n_target_train}",
    )


if __name__ == "__main__":
    main()
