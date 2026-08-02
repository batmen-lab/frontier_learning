from __future__ import annotations

import os
import json
import argparse
import pickle
import random
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from transformers import AutoTokenizer, AutoModel

from util_models_frontier_learning import ClinicalBERTChunkTransformer


DOMAIN_CHOICES = ["MICU", "CVICU", "SICU", "CCU", "TSICU"]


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
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_domain_dataframe(domain_dir: Path) -> pd.DataFrame:
    icu_path = domain_dir / "icustays_matched_notes.csv.gz"
    adm_path = domain_dir / "admissions.csv.gz"
    notes_path = domain_dir / "notes.csv.gz"

    if not icu_path.exists():
        raise FileNotFoundError(f"Missing {icu_path}")
    if not adm_path.exists():
        raise FileNotFoundError(f"Missing {adm_path}")
    if not notes_path.exists():
        raise FileNotFoundError(f"Missing {notes_path}")

    icu = pd.read_csv(icu_path)
    adm = pd.read_csv(adm_path)
    notes = pd.read_csv(notes_path)

    icu = icu[["stay_id", "subject_id", "hadm_id", "first_careunit"]].copy()
    adm = adm[["subject_id", "hadm_id", "hospital_expire_flag"]].copy()

    notes = notes[notes["hadm_id"].notna()].copy()
    notes["hadm_id"] = notes["hadm_id"].astype(int)

    if "charttime" in notes.columns:
        notes["charttime"] = pd.to_datetime(notes["charttime"], errors="coerce")
        notes = notes.sort_values(["hadm_id", "charttime"])

    notes["text"] = notes["text"].fillna("").astype(str)

    note_text = (
        notes.groupby("hadm_id")["text"]
        .apply(lambda x: "\n\n".join(x.tolist()))
        .reset_index()
        .rename(columns={"text": "note_text"})
    )

    df = (
        icu.merge(adm, on=["subject_id", "hadm_id"], how="inner")
        .merge(note_text, on="hadm_id", how="inner")
    )

    df = df[df["hospital_expire_flag"].notna()].copy()
    df["hospital_expire_flag"] = df["hospital_expire_flag"].astype(int)
    df["note_text"] = df["note_text"].fillna("").astype(str)
    df = df[df["note_text"].str.len() > 0].copy()

    df = df.drop_duplicates(subset=["stay_id"]).reset_index(drop=True)

    return df


def make_chunks(
    text: str,
    tokenizer,
    max_length: int = 512,
    max_chunks: int = 8,
) -> List[Dict[str, torch.Tensor]]:
    ids = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
    )["input_ids"]

    chunk_size = max_length - 2
    chunks = []

    for start in range(0, len(ids), chunk_size):
        piece = ids[start:start + chunk_size]

        input_ids = (
            [tokenizer.cls_token_id]
            + piece
            + [tokenizer.sep_token_id]
        )

        attention_mask = [1] * len(input_ids)

        pad_len = max_length - len(input_ids)
        input_ids += [tokenizer.pad_token_id] * pad_len
        attention_mask += [0] * pad_len

        chunks.append(
            {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }
        )

        if len(chunks) >= max_chunks:
            break

    if len(chunks) == 0:
        input_ids = [tokenizer.cls_token_id, tokenizer.sep_token_id]
        attention_mask = [1, 1]

        pad_len = max_length - len(input_ids)
        input_ids += [tokenizer.pad_token_id] * pad_len
        attention_mask += [0] * pad_len

        chunks.append(
            {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }
        )

    return chunks


@torch.no_grad()
def build_or_load_embedding_cache(
    df: pd.DataFrame,
    cache_path: Path,
    bert_name: str,
    device: torch.device,
    max_length: int,
    max_chunks: int,
    bert_batch_size: int,
) -> Dict[str, torch.Tensor]:
    if cache_path.exists():
        print(f"Loading cached embeddings from {cache_path}")
        return torch.load(cache_path, map_location="cpu")

    print("Building ClinicalBERT chunk embedding cache...")
    print("BERT:", bert_name)

    tokenizer = AutoTokenizer.from_pretrained(bert_name)
    bert = AutoModel.from_pretrained(bert_name)
    bert.to(device)
    bert.eval()

    all_chunk_embeds = []
    all_chunk_masks = []

    for i, row in df.iterrows():
        if (i + 1) % 200 == 0:
            print(f"  processed {i + 1}/{len(df)} samples")

        chunks = make_chunks(
            row["note_text"],
            tokenizer=tokenizer,
            max_length=max_length,
            max_chunks=max_chunks,
        )

        chunk_embeds = []

        for start in range(0, len(chunks), bert_batch_size):
            batch_chunks = chunks[start:start + bert_batch_size]

            input_ids = torch.stack([c["input_ids"] for c in batch_chunks]).to(device)
            attention_mask = torch.stack([c["attention_mask"] for c in batch_chunks]).to(device)

            out = bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            cls_embed = out.last_hidden_state[:, 0, :]
            chunk_embeds.append(cls_embed.cpu())

        chunk_embeds = torch.cat(chunk_embeds, dim=0)

        n_valid = chunk_embeds.shape[0]

        if n_valid < max_chunks:
            pad = torch.zeros(max_chunks - n_valid, chunk_embeds.shape[1])
            chunk_embeds = torch.cat([chunk_embeds, pad], dim=0)

        chunk_mask = torch.zeros(max_chunks, dtype=torch.long)
        chunk_mask[:n_valid] = 1

        all_chunk_embeds.append(chunk_embeds.unsqueeze(0))
        all_chunk_masks.append(chunk_mask.unsqueeze(0))

    X = torch.cat(all_chunk_embeds, dim=0).half()
    mask = torch.cat(all_chunk_masks, dim=0)
    y = torch.tensor(df["hospital_expire_flag"].values, dtype=torch.float32)

    stay_ids = torch.tensor(df["stay_id"].values, dtype=torch.long)
    hadm_ids = torch.tensor(df["hadm_id"].values, dtype=torch.long)
    subject_ids = torch.tensor(df["subject_id"].values, dtype=torch.long)

    cache = {
        "X": X,
        "mask": mask,
        "y": y,
        "stay_ids": stay_ids,
        "hadm_ids": hadm_ids,
        "subject_ids": subject_ids,
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)

    print(f"Saved cache to {cache_path}")
    print("X:", X.shape)
    print("mask:", mask.shape)
    print("y:", y.shape)

    return cache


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


def evaluate(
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

    with torch.no_grad():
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
    y_true = torch.cat(all_y).numpy()

    prob = 1.0 / (1.0 + np.exp(-logits))
    pred = (prob >= 0.5).astype(int)

    metrics = {
        "loss": total_loss / max(total_n, 1),
        "acc": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "auroc": roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan,
        "auprc": average_precision_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan,
    }

    return metrics


def build_criterion(args, y_np: np.ndarray, train_idx: np.ndarray, device: torch.device):
    n_pos = float(y_np[train_idx].sum())
    n_neg = float(len(train_idx) - n_pos)

    if args.loss_type == "bce":
        criterion = nn.BCEWithLogitsLoss()
        pos_weight_value = 1.0

    elif args.loss_type == "weighted_bce":
        pos_weight_value = n_neg / max(n_pos, 1.0)
        pos_weight_value *= args.pos_weight_scale
        pos_weight = torch.tensor([pos_weight_value], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    elif args.loss_type == "focal":
        pos_weight_value = None
        criterion = FocalBCEWithLogitsLoss(
            alpha=args.focal_alpha,
            gamma=args.focal_gamma,
            reduction="mean",
        )

    else:
        raise ValueError(f"Unknown loss_type: {args.loss_type}")

    return criterion, pos_weight_value


def train_source(args):
    set_seed(args.seed)

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    data_root = Path(args.data_root)
    domain_dir = data_root / args.source_domain

    out_dir = Path(args.out_root) / args.source_domain
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_domain_dataframe(domain_dir)

    print("\n===== Source domain data =====")
    print("source domain:", args.source_domain)
    print("n samples:", len(df))
    print("positive rate:", df["hospital_expire_flag"].mean())
    print("unique hadm:", df["hadm_id"].nunique())
    print("unique stay:", df["stay_id"].nunique())
    print("unique subject:", df["subject_id"].nunique())

    cache_path = out_dir / f"clinicalbert_chunks_maxC{args.max_chunks}_L{args.max_length}.pt"

    cache = build_or_load_embedding_cache(
        df=df,
        cache_path=cache_path,
        bert_name=args.bert_name,
        device=device,
        max_length=args.max_length,
        max_chunks=args.max_chunks,
        bert_batch_size=args.bert_batch_size,
    )

    X = cache["X"]
    mask = cache["mask"]
    y = cache["y"]
    y_np = y.numpy().astype(int)

    train_idx, val_idx, test_idx = make_splits(
        y=y_np,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

    print("\n===== Split =====")
    print("train:", len(train_idx), "pos rate:", y_np[train_idx].mean())
    print("val:", len(val_idx), "pos rate:", y_np[val_idx].mean())
    print("test:", len(test_idx), "pos rate:", y_np[test_idx].mean())

    train_ds = ChunkEmbeddingDataset(X, mask, y, train_idx)
    val_ds = ChunkEmbeddingDataset(X, mask, y, val_idx)
    test_ds = ChunkEmbeddingDataset(X, mask, y, test_idx)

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
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = ClinicalBERTChunkTransformer(
        input_dim=768,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
    ).to(device)

    criterion, pos_weight_value = build_criterion(args, y_np, train_idx, device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.min_lr,
    )

    best_val_auprc = -1.0
    best_state = None
    history = []

    print("\n===== Training =====")
    print("loss_type:", args.loss_type)
    print("pos_weight:", pos_weight_value)
    if args.loss_type == "focal":
        print("focal_alpha:", args.focal_alpha)
        print("focal_gamma:", args.focal_gamma)

    for epoch in range(1, args.epochs + 1):
        model.train()

        total_loss = 0.0
        total_n = 0

        current_lr = optimizer.param_groups[0]["lr"]

        for batch in train_loader:
            Xb = batch["X"].to(device)
            mb = batch["mask"].to(device)
            yb = batch["y"].to(device)

            logits = model(Xb, mb)
            loss = criterion(logits, yb)

            optimizer.zero_grad()
            loss.backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            optimizer.step()

            total_loss += loss.item() * yb.shape[0]
            total_n += yb.shape[0]

        train_loss = total_loss / max(total_n, 1)

        train_metrics = evaluate(model, train_loader, device, criterion)
        val_metrics = evaluate(model, val_loader, device, criterion)

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss_loop": train_loss,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)

        print(
            f"Epoch {epoch:03d} | "
            f"lr {current_lr:.2e} | "
            f"train loss {train_metrics['loss']:.4f} "
            f"auroc {train_metrics['auroc']:.4f} "
            f"auprc {train_metrics['auprc']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} "
            f"auroc {val_metrics['auroc']:.4f} "
            f"auprc {val_metrics['auprc']:.4f}"
        )

        score = val_metrics["auprc"]
        if score > best_val_auprc:
            best_val_auprc = score
            best_state = {
                "model": model.state_dict(),
                "epoch": epoch,
                "val_metrics": val_metrics,
                "args": vars(args),
                "loss_type": args.loss_type,
                "pos_weight_value": pos_weight_value,
                "focal_alpha": args.focal_alpha,
                "focal_gamma": args.focal_gamma,
            }

        scheduler.step()

    if best_state is None:
        raise RuntimeError("No best checkpoint was saved.")

    ckpt_path = out_dir / "source_clinicalbert_chunk_transformer_best.pt"
    torch.save(best_state, ckpt_path)

    model.load_state_dict(best_state["model"])

    train_metrics = evaluate(model, train_loader, device, criterion)
    val_metrics = evaluate(model, val_loader, device, criterion)
    test_metrics = evaluate(model, test_loader, device, criterion)

    final_results = {
        "source_domain": args.source_domain,
        "best_epoch": best_state["epoch"],
        "loss_type": args.loss_type,
        "pos_weight_value": pos_weight_value,
        "focal_alpha": args.focal_alpha if args.loss_type == "focal" else None,
        "focal_gamma": args.focal_gamma if args.loss_type == "focal" else None,
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
        "positive_rate_train": float(y_np[train_idx].mean()),
        "positive_rate_val": float(y_np[val_idx].mean()),
        "positive_rate_test": float(y_np[test_idx].mean()),
    }

    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)

    import matplotlib.pyplot as plt

    history_df = pd.DataFrame(history)

    plt.figure(figsize=(6, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="train")
    plt.plot(history_df["epoch"], history_df["val_loss"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.plot(history_df["epoch"], history_df["train_auprc"], label="train")
    plt.plot(history_df["epoch"], history_df["val_auprc"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("AUPRC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "auprc_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.plot(history_df["epoch"], history_df["train_auroc"], label="train")
    plt.plot(history_df["epoch"], history_df["val_auroc"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("AUROC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "auroc_curve.png", dpi=300)
    plt.close()

    with open(out_dir / "source_results.json", "w") as f:
        json.dump(final_results, f, indent=2)

    np.savez(
        out_dir / "splits.npz",
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )

    print("\n===== Final results =====")
    print(json.dumps(final_results, indent=2))
    print("\nSaved checkpoint:", ckpt_path)
    print("Saved results:", out_dir / "source_results.json")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_root",
        type=str,
        default="Datasets/mimiciv_icu_domains_with_notes",
    )
    parser.add_argument(
        "--out_root",
        type=str,
        default="results_clinicalbert_chunk_source",
    )
    parser.add_argument(
        "--source_domain",
        type=str,
        choices=DOMAIN_CHOICES,
        default="MICU",
    )

    parser.add_argument(
        "--bert_name",
        type=str,
        default="emilyalsentzer/Bio_ClinicalBERT",
    )

    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_chunks", type=int, default=8)
    parser.add_argument("--bert_batch_size", type=int, default=1024)

    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)

    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument(
        "--loss_type",
        type=str,
        default="weighted_bce",
        choices=["bce", "weighted_bce", "focal"],
    )
    parser.add_argument("--pos_weight_scale", type=float, default=1.0)
    parser.add_argument("--focal_alpha", type=float, default=0.75)
    parser.add_argument("--focal_gamma", type=float, default=2.0)

    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dim_feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_source(args)