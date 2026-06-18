from __future__ import annotations

import json
import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from util_models_neuronensemble import ClinicalBERTChunkTransformer


DOMAINS = ["MICU", "CVICU", "SICU", "CCU", "TSICU"]


class FocalBCEWithLogitsLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        targets = targets.float()

        bce = nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
        )

        prob = torch.sigmoid(logits)
        p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)

        loss = alpha_t * (1.0 - p_t).pow(self.gamma) * bce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ChunkEmbeddingDataset(Dataset):
    def __init__(
        self,
        X: torch.Tensor,
        mask: torch.Tensor,
        y: torch.Tensor,
        indices: np.ndarray,
    ):
        self.X = X
        self.mask = mask
        self.y = y
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        j = self.indices[idx]
        return {
            "X": self.X[j].float(),
            "mask": self.mask[j],
            "y": self.y[j],
        }


def make_splits(
    y: np.ndarray,
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(y))

    train_idx, temp_idx = train_test_split(
        idx,
        train_size=train_ratio,
        random_state=seed,
        stratify=y,
    )

    temp_y = y[temp_idx]
    val_size_in_temp = val_ratio / (1.0 - train_ratio)

    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=val_size_in_temp,
        random_state=seed,
        stratify=temp_y,
    )

    return train_idx, val_idx, test_idx


def find_cache_path(
    source_root: Path,
    domain: str,
    max_chunks: int,
    max_length: int,
) -> Path:
    domain_dir = source_root / domain
    exact = domain_dir / f"clinicalbert_chunks_maxC{max_chunks}_L{max_length}.pt"

    if exact.exists():
        return exact

    candidates = sorted(domain_dir.glob("clinicalbert_chunks_maxC*_L*.pt"))
    if len(candidates) == 0:
        raise FileNotFoundError(f"No embedding cache found under {domain_dir}")

    print(f"[WARN] exact cache not found. Using: {candidates[0]}")
    return candidates[0]


def load_target_cache(args) -> Dict[str, torch.Tensor]:
    source_root = Path(args.source_root)
    if not source_root.is_absolute():
        source_root = Path(args.project_root) / source_root

    cache_path = find_cache_path(
        source_root=source_root,
        domain=args.target_domain,
        max_chunks=args.max_chunks,
        max_length=args.max_length,
    )

    print("Loading target cache:", cache_path)
    cache = torch.load(cache_path, map_location="cpu")

    required = ["X", "mask", "y"]
    for k in required:
        if k not in cache:
            raise KeyError(f"Cache missing key: {k}")

    print("X:", tuple(cache["X"].shape))
    print("mask:", tuple(cache["mask"].shape))
    print("y:", tuple(cache["y"].shape))
    print("positive rate:", float(cache["y"].numpy().mean()))

    return cache


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> nn.Module:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    saved_args = ckpt.get("args", {})

    model = ClinicalBERTChunkTransformer(
        input_dim=768,
        d_model=int(saved_args.get("d_model", 256)),
        nhead=int(saved_args.get("nhead", 4)),
        num_layers=int(saved_args.get("num_layers", 1)),
        dim_feedforward=int(saved_args.get("dim_feedforward", 512)),
        dropout=float(saved_args.get("dropout", 0.1)),
    )

    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    return model


def build_criterion(args, y_train: np.ndarray, device: torch.device):
    n_pos = float(y_train.sum())
    n_neg = float(len(y_train) - n_pos)

    if args.loss_type == "bce":
        criterion = nn.BCEWithLogitsLoss()
        pos_weight_value = 1.0

    elif args.loss_type == "weighted_bce":
        pos_weight_value = n_neg / max(n_pos, 1.0)
        pos_weight_value *= args.pos_weight_scale
        pos_weight = torch.tensor([pos_weight_value], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    elif args.loss_type == "focal":
        criterion = FocalBCEWithLogitsLoss(
            alpha=args.focal_alpha,
            gamma=args.focal_gamma,
            reduction="mean",
        )
        pos_weight_value = None

    else:
        raise ValueError(f"Unknown loss_type: {args.loss_type}")

    return criterion, pos_weight_value


@torch.no_grad()
def evaluate_adapter(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion,
) -> Dict[str, float]:
    model.eval()

    all_logits = []
    all_y = []
    total_loss = 0.0
    total_n = 0

    for batch in loader:
        X = batch["X"].to(device)
        mask = batch["mask"].to(device)
        y = batch["y"].to(device)

        logits = model(X, mask)
        loss = criterion(logits, y)

        total_loss += loss.item() * y.shape[0]
        total_n += y.shape[0]

        all_logits.append(logits.detach().cpu())
        all_y.append(y.detach().cpu())

    logits = torch.cat(all_logits).numpy()
    y_true = torch.cat(all_y).numpy().astype(int)

    prob = 1.0 / (1.0 + np.exp(-logits))
    pred = (prob >= 0.5).astype(int)

    return {
        "loss": total_loss / max(total_n, 1),
        "acc": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "auroc": roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan,
        "auprc": average_precision_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan,
    }


def make_chunk_loader_from_indices(
    cache: Dict[str, torch.Tensor],
    indices: np.ndarray,
    batch_size: int,
    num_workers: int,
    shuffle: bool = False,
) -> DataLoader:
    ds = ChunkEmbeddingDataset(
        X=cache["X"],
        mask=cache["mask"],
        y=cache["y"],
        indices=indices,
    )

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )


def evaluate_individual_models_on_splits(
    args,
    feature_model_specs: List[Dict[str, str]],
    cache: Dict[str, torch.Tensor],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Dict[str, Dict[str, float]]]:

    print("\n===== Evaluate individual source/component models on target splits =====")

    y_np = cache["y"].numpy().astype(int)
    criterion, _ = build_criterion(args, y_np[train_idx], device)

    split_loaders = {
        "train": make_chunk_loader_from_indices(
            cache, train_idx, args.batch_size, args.num_workers, shuffle=False
        ),
        "val": make_chunk_loader_from_indices(
            cache, val_idx, args.batch_size, args.num_workers, shuffle=False
        ),
        "test": make_chunk_loader_from_indices(
            cache, test_idx, args.batch_size, args.num_workers, shuffle=False
        ),
    }

    individual_results = {}
    rows = []

    for spec in feature_model_specs:
        name = spec["name"]
        ckpt_path = Path(spec["ckpt_path"])

        if not ckpt_path.is_absolute():
            ckpt_path = Path(args.project_root) / ckpt_path

        print(f"\nEvaluating individual model: {name}")
        print("ckpt:", ckpt_path)

        model = load_model_from_ckpt(ckpt_path, device)

        individual_results[name] = {}

        for split_name, loader in split_loaders.items():
            metrics = evaluate_adapter(
                model=model,
                loader=loader,
                device=device,
                criterion=criterion,
            )

            individual_results[name][split_name] = metrics

            row = {
                "model": name,
                "split": split_name,
                **metrics,
            }
            rows.append(row)

            print(
                f"  {split_name} | "
                f"AUROC={metrics['auroc']:.4f} "
                f"AUPRC={metrics['auprc']:.4f} "
                f"ACC={metrics['acc']:.4f} "
                f"F1={metrics['f1']:.4f}"
            )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pd.DataFrame(rows).to_csv(
        out_dir / "individual_model_metrics.csv",
        index=False,
    )

    with open(out_dir / "individual_model_metrics.json", "w") as f:
        json.dump(individual_results, f, indent=2)

    return individual_results


def finetune_micu_to_cvicU(
    args,
    cache: Dict[str, torch.Tensor],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
) -> Path:
    project_root = Path(args.project_root)

    out_dir = project_root / args.finetune_root / "MICU_to_CVICU"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = out_dir / "source_clinicalbert_chunk_transformer_best.pt"

    if ckpt_path.exists() and args.reuse_finetune:
        print(f"[reuse] Found MICU->CVICU finetuned checkpoint: {ckpt_path}")
        return ckpt_path

    source_ckpt = (
        project_root
        / args.source_root
        / "MICU"
        / "source_clinicalbert_chunk_transformer_best.pt"
    )

    print("\n===== Fine-tune MICU -> CVICU =====")
    print("source:", source_ckpt)
    print("save to:", ckpt_path)

    model = load_model_from_ckpt(source_ckpt, device)

    train_ds = ChunkEmbeddingDataset(cache["X"], cache["mask"], cache["y"], train_idx)
    val_ds = ChunkEmbeddingDataset(cache["X"], cache["mask"], cache["y"], val_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    y_np = cache["y"].numpy().astype(int)
    criterion, pos_weight_value = build_criterion(args, y_np[train_idx], device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.finetune_lr,
        weight_decay=args.finetune_weight_decay,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.finetune_epochs,
        eta_min=args.min_lr,
    )

    best_val_auprc = -1.0
    best_state = None
    history = []

    print("finetune loss_type:", args.loss_type)
    print("finetune pos_weight:", pos_weight_value)

    for epoch in range(1, args.finetune_epochs + 1):
        model.train()

        total_loss = 0.0
        total_n = 0
        current_lr = optimizer.param_groups[0]["lr"]

        for batch in train_loader:
            X = batch["X"].to(device)
            mask = batch["mask"].to(device)
            y = batch["y"].to(device)

            logits = model(X, mask)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            optimizer.step()

            total_loss += loss.item() * y.shape[0]
            total_n += y.shape[0]

        train_loss_loop = total_loss / max(total_n, 1)

        train_metrics = evaluate_adapter(model, train_loader, device, criterion)
        val_metrics = evaluate_adapter(model, val_loader, device, criterion)

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss_loop": train_loss_loop,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)

        print(
            f"Finetune epoch {epoch:03d} | "
            f"lr {current_lr:.2e} | "
            f"train auroc {train_metrics['auroc']:.4f} "
            f"auprc {train_metrics['auprc']:.4f} | "
            f"val auroc {val_metrics['auroc']:.4f} "
            f"auprc {val_metrics['auprc']:.4f}"
        )

        if val_metrics["auprc"] > best_val_auprc:
            best_val_auprc = val_metrics["auprc"]
            best_state = {
                "model": {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                },
                "epoch": epoch,
                "val_metrics": val_metrics,
                "train_metrics": train_metrics,
                "args": vars(args),
                "source_domain": "MICU",
                "target_domain": "CVICU",
                "finetune": True,
                "loss_type": args.loss_type,
                "pos_weight_value": pos_weight_value,
            }

        scheduler.step()

    if best_state is None:
        raise RuntimeError("No MICU->CVICU finetune checkpoint saved.")

    torch.save(best_state, ckpt_path)
    pd.DataFrame(history).to_csv(out_dir / "finetune_history.csv", index=False)

    with open(out_dir / "finetune_results.json", "w") as f:
        json.dump(
            {
                "best_epoch": best_state["epoch"],
                "best_val_metrics": best_state["val_metrics"],
                "source_domain": "MICU",
                "target_domain": "CVICU",
                "loss_type": args.loss_type,
                "pos_weight_value": pos_weight_value,
            },
            f,
            indent=2,
        )

    print(f"Saved MICU->CVICU finetuned checkpoint to: {ckpt_path}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return ckpt_path


def train_cvicU_direct_reduced20(
    args,
    cache: Dict[str, torch.Tensor],
    device: torch.device,
) -> Path:
    project_root = Path(args.project_root)

    out_dir = project_root / args.direct_reduced20_root / "CVICU_direct_reduced20"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = out_dir / "source_clinicalbert_chunk_transformer_best.pt"

    if ckpt_path.exists() and args.reuse_direct_reduced20:
        print(f"[reuse] Found CVICU_direct_reduced20 checkpoint: {ckpt_path}")
        return ckpt_path

    y_np = cache["y"].numpy().astype(int)

    train_idx, val_idx, test_idx = make_splits(
        y=y_np,
        seed=args.seed,
        train_ratio=0.2,
        val_ratio=0.1,
    )

    print("\n===== Train CVICU direct from scratch with 20/10/50 split =====")
    print("save to:", ckpt_path)
    print("train:", len(train_idx), "pos:", y_np[train_idx].mean())
    print("val:", len(val_idx), "pos:", y_np[val_idx].mean())
    print("test:", len(test_idx), "pos:", y_np[test_idx].mean())

    model = ClinicalBERTChunkTransformer(
        input_dim=768,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
    ).to(device)

    train_ds = ChunkEmbeddingDataset(cache["X"], cache["mask"], cache["y"], train_idx)
    val_ds = ChunkEmbeddingDataset(cache["X"], cache["mask"], cache["y"], val_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    criterion, pos_weight_value = build_criterion(args, y_np[train_idx], device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.direct_reduced20_lr,
        weight_decay=args.direct_reduced20_weight_decay,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.direct_reduced20_epochs,
        eta_min=args.min_lr,
    )

    best_val_auprc = -1.0
    best_state = None
    history = []

    print("direct_reduced20 loss_type:", args.loss_type)
    print("direct_reduced20 pos_weight:", pos_weight_value)

    for epoch in range(1, args.direct_reduced20_epochs + 1):
        model.train()

        total_loss = 0.0
        total_n = 0
        current_lr = optimizer.param_groups[0]["lr"]

        for batch in train_loader:
            X = batch["X"].to(device)
            mask = batch["mask"].to(device)
            y = batch["y"].to(device)

            logits = model(X, mask)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            optimizer.step()

            total_loss += loss.item() * y.shape[0]
            total_n += y.shape[0]

        train_loss_loop = total_loss / max(total_n, 1)

        train_metrics = evaluate_adapter(model, train_loader, device, criterion)
        val_metrics = evaluate_adapter(model, val_loader, device, criterion)

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss_loop": train_loss_loop,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)

        print(
            f"DirectReduced20 epoch {epoch:03d} | "
            f"lr {current_lr:.2e} | "
            f"train auroc {train_metrics['auroc']:.4f} "
            f"auprc {train_metrics['auprc']:.4f} | "
            f"val auroc {val_metrics['auroc']:.4f} "
            f"auprc {val_metrics['auprc']:.4f}"
        )

        if val_metrics["auprc"] > best_val_auprc:
            best_val_auprc = val_metrics["auprc"]
            best_state = {
                "model": {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                },
                "epoch": epoch,
                "val_metrics": val_metrics,
                "train_metrics": train_metrics,
                "args": vars(args),
                "source_domain": "CVICU",
                "target_domain": "CVICU",
                "direct_reduced20": True,
                "split": "20/10/50",
                "loss_type": args.loss_type,
                "pos_weight_value": pos_weight_value,
            }

        scheduler.step()

    if best_state is None:
        raise RuntimeError("No CVICU_direct_reduced20 checkpoint saved.")

    torch.save(best_state, ckpt_path)
    pd.DataFrame(history).to_csv(out_dir / "direct_reduced20_history.csv", index=False)

    with open(out_dir / "direct_reduced20_results.json", "w") as f:
        json.dump(
            {
                "best_epoch": best_state["epoch"],
                "best_val_metrics": best_state["val_metrics"],
                "target_domain": "CVICU",
                "split": "20/10/50",
                "loss_type": args.loss_type,
                "pos_weight_value": pos_weight_value,
            },
            f,
            indent=2,
        )

    print(f"Saved CVICU_direct_reduced20 checkpoint to: {ckpt_path}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return ckpt_path

@torch.no_grad()
def extract_feature_from_model(
    model: nn.Module,
    chunk_embeds: torch.Tensor,
    chunk_mask: torch.Tensor,
) -> torch.Tensor:
    x = model.proj(chunk_embeds)

    if chunk_mask is not None:
        key_padding_mask = chunk_mask == 0
    else:
        key_padding_mask = None

    x = model.transformer(
        x,
        src_key_padding_mask=key_padding_mask,
    )

    attn_scores = model.attn_pool(x).squeeze(-1)

    if chunk_mask is not None:
        attn_scores = attn_scores.masked_fill(chunk_mask == 0, -1e9)

    attn_weights = torch.softmax(attn_scores, dim=1)
    pooled = torch.sum(x * attn_weights.unsqueeze(-1), dim=1)

    return pooled


@torch.no_grad()
def extract_stacked_features(
    args,
    model_specs: List[Dict[str, str]],
    cache: Dict[str, torch.Tensor],
    indices: np.ndarray,
    device: torch.device,
    split_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    ds = ChunkEmbeddingDataset(
        X=cache["X"],
        mask=cache["mask"],
        y=cache["y"],
        indices=indices,
    )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    all_model_features = []
    y_ref = None

    for spec in model_specs:
        name = spec["name"]
        ckpt_path = Path(spec["ckpt_path"])

        if not ckpt_path.is_absolute():
            ckpt_path = Path(args.project_root) / ckpt_path

        print(f"\nExtracting {split_name} features from: {name}")
        print("ckpt:", ckpt_path)

        model = load_model_from_ckpt(ckpt_path, device)

        feat_blocks = []
        y_blocks = []

        for batch in loader:
            X = batch["X"].to(device)
            mask = batch["mask"].to(device)
            y = batch["y"]

            h = extract_feature_from_model(model, X, mask)

            feat_blocks.append(h.detach().cpu().numpy())
            y_blocks.append(y.numpy())

        H = np.concatenate(feat_blocks, axis=0)
        y_cur = np.concatenate(y_blocks, axis=0).astype(int)

        if y_ref is None:
            y_ref = y_cur
        else:
            assert np.array_equal(y_ref, y_cur), "Label order mismatch."

        print(f"{name} feature shape:", H.shape)
        all_model_features.append(H)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    X_stack = np.concatenate(all_model_features, axis=1).astype(np.float32)

    print(f"\n{split_name} stacked feature shape:", X_stack.shape)
    print(f"{split_name} y shape:", y_ref.shape)
    print(f"{split_name} positive rate:", y_ref.mean())

    return X_stack, y_ref


class LogisticHead(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.fc = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.fc(x).squeeze(-1)


def make_feature_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)

    return DataLoader(
        TensorDataset(X_tensor, y_tensor),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
    )


@torch.no_grad()
def evaluate_head(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion,
) -> Dict[str, float]:
    model.eval()

    all_logits = []
    all_y = []
    total_loss = 0.0
    total_n = 0

    for X, y in loader:
        X = X.to(device)
        y = y.to(device)

        logits = model(X)
        loss = criterion(logits, y)

        total_loss += loss.item() * y.shape[0]
        total_n += y.shape[0]

        all_logits.append(logits.detach().cpu())
        all_y.append(y.detach().cpu())

    logits = torch.cat(all_logits).numpy()
    y_true = torch.cat(all_y).numpy().astype(int)

    prob = 1.0 / (1.0 + np.exp(-logits))
    pred = (prob >= 0.5).astype(int)

    return {
        "loss": total_loss / max(total_n, 1),
        "acc": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "auroc": roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan,
        "auprc": average_precision_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan,
    }


def train_one_logistic_head(
    args,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    weight_decay: float,
) -> Tuple[nn.Module, Dict[str, object]]:
    train_loader = make_feature_loader(X_train, y_train, args.head_batch_size, shuffle=True)
    val_loader = make_feature_loader(X_val, y_val, args.head_batch_size, shuffle=False)

    model = LogisticHead(input_dim=X_train.shape[1]).to(device)

    criterion, pos_weight_value = build_criterion(args, y_train, device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=weight_decay,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.min_lr,
    )

    best_val_auprc = -1.0
    best_state = None
    history = []

    print("\n===== Train neuron ensemble head =====")
    print("weight_decay:", weight_decay)
    print("input_dim:", X_train.shape[1])
    print("loss_type:", args.loss_type)
    print("pos_weight:", pos_weight_value)

    for epoch in range(1, args.epochs + 1):
        model.train()

        total_loss = 0.0
        total_n = 0
        current_lr = optimizer.param_groups[0]["lr"]

        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)

            logits = model(X)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            optimizer.step()

            total_loss += loss.item() * y.shape[0]
            total_n += y.shape[0]

        train_loss_loop = total_loss / max(total_n, 1)

        train_metrics = evaluate_head(model, train_loader, device, criterion)
        val_metrics = evaluate_head(model, val_loader, device, criterion)

        row = {
            "epoch": epoch,
            "weight_decay": weight_decay,
            "lr": current_lr,
            "train_loss_loop": train_loss_loop,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)

        print(
            f"wd={weight_decay:g} | "
            f"epoch {epoch:03d} | "
            f"lr {current_lr:.2e} | "
            f"train auroc {train_metrics['auroc']:.4f} "
            f"auprc {train_metrics['auprc']:.4f} | "
            f"val auroc {val_metrics['auroc']:.4f} "
            f"auprc {val_metrics['auprc']:.4f}"
        )

        if val_metrics["auprc"] > best_val_auprc:
            best_val_auprc = val_metrics["auprc"]
            best_state = {
                "model": {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                },
                "epoch": epoch,
                "weight_decay": weight_decay,
                "val_metrics": val_metrics,
                "train_metrics": train_metrics,
                "args": vars(args),
                "loss_type": args.loss_type,
                "pos_weight_value": pos_weight_value,
            }

        scheduler.step()

    if best_state is None:
        raise RuntimeError("No best checkpoint saved.")

    model.load_state_dict(best_state["model"])

    result = {
        "weight_decay": weight_decay,
        "best_epoch": best_state["epoch"],
        "best_val_auprc": best_state["val_metrics"]["auprc"],
        "best_val_auroc": best_state["val_metrics"]["auroc"],
        "best_val_acc": best_state["val_metrics"]["acc"],
        "best_val_f1": best_state["val_metrics"]["f1"],
        "history": history,
        "best_state": best_state,
    }

    return model, result


def search_weight_decay_and_evaluate(
    args,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
    out_dir: Path,
    feature_model_specs: List[Dict[str, str]],
    individual_results: Dict[str, Dict[str, Dict[str, float]]] | None = None,
) -> Dict[str, object]:
    test_loader = make_feature_loader(X_test, y_test, args.head_batch_size, shuffle=False)

    all_records = []
    all_history = []

    best_model = None
    best_result = None
    best_val_auprc = -1.0

    for wd in args.head_weight_decays:
        model, result = train_one_logistic_head(
            args=args,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            device=device,
            weight_decay=wd,
        )

        record = {
            "weight_decay": wd,
            "best_epoch": result["best_epoch"],
            "best_val_auprc": result["best_val_auprc"],
            "best_val_auroc": result["best_val_auroc"],
            "best_val_acc": result["best_val_acc"],
            "best_val_f1": result["best_val_f1"],
        }
        all_records.append(record)
        all_history.extend(result["history"])

        if result["best_val_auprc"] > best_val_auprc:
            best_val_auprc = result["best_val_auprc"]
            best_result = result
            best_model = LogisticHead(input_dim=X_train.shape[1]).to(device)
            best_model.load_state_dict(result["best_state"]["model"])

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if best_model is None or best_result is None:
        raise RuntimeError("No best model selected.")

    criterion, pos_weight_value = build_criterion(args, y_train, device)

    train_loader = make_feature_loader(X_train, y_train, args.head_batch_size, shuffle=False)
    val_loader = make_feature_loader(X_val, y_val, args.head_batch_size, shuffle=False)

    train_metrics = evaluate_head(best_model, train_loader, device, criterion)
    val_metrics = evaluate_head(best_model, val_loader, device, criterion)
    test_metrics = evaluate_head(best_model, test_loader, device, criterion)

    torch.save(
        best_result["best_state"],
        out_dir / "neuronensemble_logistic_head_best.pt",
    )

    pd.DataFrame(all_records).to_csv(out_dir / "weight_decay_search.csv", index=False)
    pd.DataFrame(all_history).to_csv(out_dir / "neuronensemble_training_history_all_wd.csv", index=False)

    final_results = {
        "target_domain": args.target_domain,
        "feature_models": [m["name"] for m in feature_model_specs],
        "input_dim": int(X_train.shape[1]),
        "selection_metric": "val_auprc",
        "best_weight_decay": float(best_result["weight_decay"]),
        "best_epoch": int(best_result["best_epoch"]),
        "loss_type": args.loss_type,
        "pos_weight_value": pos_weight_value,
        "focal_alpha": args.focal_alpha if args.loss_type == "focal" else None,
        "focal_gamma": args.focal_gamma if args.loss_type == "focal" else None,
        "individual_models": individual_results,
        "ensemble": {
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
        },
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_val": float(y_val.mean()),
        "positive_rate_test": float(y_test.mean()),
        "weight_decay_records": all_records,
    }

    with open(out_dir / "neuronensemble_results.json", "w") as f:
        json.dump(final_results, f, indent=2)

    print("\n===== Weight decay search summary =====")
    print(pd.DataFrame(all_records).to_string(index=False))

    print("\n===== Best final results =====")
    print(json.dumps(final_results, indent=2))

    return final_results


def main(args):
    set_seed(args.seed)

    project_root = Path(args.project_root).resolve()
    args.project_root = str(project_root)

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print("PROJECT_ROOT:", project_root)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = load_target_cache(args)
    y_np = cache["y"].numpy().astype(int)

    train_idx, val_idx, test_idx = make_splits(
        y=y_np,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

    print("\n===== Target split =====")
    print("target:", args.target_domain)
    print("train:", len(train_idx), "pos:", y_np[train_idx].mean())
    print("val:", len(val_idx), "pos:", y_np[val_idx].mean())
    print("test:", len(test_idx), "pos:", y_np[test_idx].mean())

    micu_to_cvicU_ckpt = finetune_micu_to_cvicU(
        args=args,
        cache=cache,
        train_idx=train_idx,
        val_idx=val_idx,
        device=device,
    )

    cvicu_direct_reduced20_ckpt = train_cvicU_direct_reduced20(
        args=args,
        cache=cache,
        device=device,
    )

    feature_model_specs = [
        {
            "name": "MICU_to_CVICU_finetune",
            "ckpt_path": str(micu_to_cvicU_ckpt),
        },
        {
            "name": "SICU_zeroshot",
            "ckpt_path": str(
                project_root
                / args.source_root
                / "SICU"
                / "source_clinicalbert_chunk_transformer_best.pt"
            ),
        },
        {
            "name": "CCU_zeroshot",
            "ckpt_path": str(
                project_root
                / args.source_root
                / "CCU"
                / "source_clinicalbert_chunk_transformer_best.pt"
            ),
        },
        {
            "name": "CVICU_direct_reduced20",
            "ckpt_path": str(cvicu_direct_reduced20_ckpt),
        },
    ]

    individual_results = evaluate_individual_models_on_splits(
        args=args,
        feature_model_specs=feature_model_specs,
        cache=cache,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        device=device,
        out_dir=out_dir,
    )

    feature_cache = out_dir / f"features_{args.target_domain}_neuronensemble_direct_reduced20.npz"

    if feature_cache.exists() and args.reuse_features:
        print("\n[reuse] Loading stacked features:", feature_cache)
        data = np.load(feature_cache)
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_val = data["X_val"]
        y_val = data["y_val"]
        X_test = data["X_test"]
        y_test = data["y_test"]
    else:
        X_train, y_train = extract_stacked_features(
            args,
            feature_model_specs,
            cache,
            train_idx,
            device,
            split_name="train",
        )

        X_val, y_val = extract_stacked_features(
            args,
            feature_model_specs,
            cache,
            val_idx,
            device,
            split_name="val",
        )

        X_test, y_test = extract_stacked_features(
            args,
            feature_model_specs,
            cache,
            test_idx,
            device,
            split_name="test",
        )

        np.savez(
            feature_cache,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            feature_model_names=np.array([m["name"] for m in feature_model_specs]),
        )

    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train).astype(np.float32)
    X_val_std = scaler.transform(X_val).astype(np.float32)
    X_test_std = scaler.transform(X_test).astype(np.float32)

    np.savez(
        out_dir / "features_standardized.npz",
        X_train=X_train_std,
        y_train=y_train,
        X_val=X_val_std,
        y_val=y_val,
        X_test=X_test_std,
        y_test=y_test,
    )

    search_weight_decay_and_evaluate(
        args,
        X_train_std,
        y_train,
        X_val_std,
        y_val,
        X_test_std,
        y_test,
        device,
        out_dir,
        feature_model_specs,
        individual_results,
    )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--direct_reduced20_root",
        type=str,
        default="results_clinicalbert_chunk_direct_reduced20",
    )

    parser.add_argument("--direct_reduced20_epochs", type=int, default=100)
    parser.add_argument("--direct_reduced20_lr", type=float, default=2e-5)
    parser.add_argument("--direct_reduced20_weight_decay", type=float, default=1e-2)
    parser.add_argument("--reuse_direct_reduced20", action="store_true")

    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dim_feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument(
        "--project_root",
        type=str,
        default=str(Path(__file__).resolve().parents[1]),
    )

    parser.add_argument(
        "--source_root",
        type=str,
        default="results_clinicalbert_chunk_source",
    )

    parser.add_argument(
        "--finetune_root",
        type=str,
        default="results_clinicalbert_chunk_finetune",
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default="results_mimiciv_neuronensemble_cvicU",
    )

    parser.add_argument(
        "--target_domain",
        type=str,
        default="CVICU",
        choices=DOMAINS,
    )

    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_chunks", type=int, default=8)

    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)

    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--head_batch_size", type=int, default=1024)

    parser.add_argument("--finetune_epochs", type=int, default=100)
    parser.add_argument("--finetune_lr", type=float, default=2e-5)
    parser.add_argument("--finetune_weight_decay", type=float, default=1e-2)
    parser.add_argument("--reuse_finetune", action="store_true")

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument(
        "--head_weight_decays",
        type=float,
        nargs="+",
        default=[1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4],
    )

    parser.add_argument(
        "--loss_type",
        type=str,
        default="weighted_bce",
        choices=["bce", "weighted_bce", "focal"],
    )
    parser.add_argument("--pos_weight_scale", type=float, default=1.0)
    parser.add_argument("--focal_alpha", type=float, default=0.75)
    parser.add_argument("--focal_gamma", type=float, default=2.0)

    parser.add_argument("--reuse_features", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)