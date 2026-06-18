from __future__ import annotations

import argparse
import json
import random
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score


class MortalityDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_length):
        self.df = pd.read_csv(csv_path)
        self.texts = self.df["text"].astype(str).tolist()
        self.labels = self.df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.float),
        }


class ClinicalBERTBinaryClassifier(nn.Module):
    def __init__(self, model_name, dropout=0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(
            model_name,
            use_safetensors=True,
        )
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        logits = self.classifier(self.dropout(cls)).squeeze(-1)
        return logits


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true, logits):
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "acc": accuracy_score(y_true, preds),
        "f1": f1_score(y_true, preds, zero_division=0),
    }

    if len(np.unique(y_true)) == 2:
        metrics["auroc"] = roc_auc_score(y_true, probs)
        metrics["auprc"] = average_precision_score(y_true, probs)
    else:
        metrics["auroc"] = None
        metrics["auprc"] = None

    return metrics


def run_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scheduler,
    device,
    train=True,
    use_amp=True,
):
    model.train() if train else model.eval()

    total_loss = 0.0
    all_logits = []
    all_labels = []

    scaler = torch.cuda.amp.GradScaler(enabled=(train and use_amp))

    mode = "Train" if train else "Eval"
    pbar = tqdm(loader, desc=mode, dynamic_ncols=True)

    start_time = time.time()

    for step, batch in enumerate(pbar, start=1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size

        all_logits.append(logits.detach().float().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

        avg_loss_so_far = total_loss / (step * batch_size)
        elapsed = time.time() - start_time
        steps_per_sec = step / max(elapsed, 1e-8)

        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            avg_loss=f"{avg_loss_so_far:.4f}",
            step_per_s=f"{steps_per_sec:.2f}",
        )

    avg_loss = total_loss / len(loader.dataset)
    all_logits = np.concatenate(all_logits)
    all_labels = np.concatenate(all_labels).astype(int)

    metrics = compute_metrics(all_labels, all_logits)
    metrics["loss"] = avg_loss
    metrics["elapsed_sec"] = time.time() - start_time

    return metrics


def save_loss_curve(history, out_dir):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["val_loss"], label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("ClinicalBERT Mortality Finetune Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=300)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_dir",
        type=str,
        default="Datasets/mimiciv_note_mortality_discharge",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="emilyalsentzer/Bio_ClinicalBERT",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="results_clinicalbert_mortality_finetune",
    )

    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--no_amp", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_csv = data_dir / "train.csv"
    val_csv = data_dir / "val.csv"
    test_csv = data_dir / "test.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("Device:", device)
    if torch.cuda.is_available():
        print("CUDA device count:", torch.cuda.device_count())
        print("Current CUDA device:", torch.cuda.current_device())
        print("CUDA device name:", torch.cuda.get_device_name(0))

    print("Model:", args.model_name)
    print("Data dir:", data_dir.resolve())
    print("Output dir:", out_dir.resolve())
    print("Batch size:", args.batch_size)
    print("AMP:", not args.no_amp)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_ds = MortalityDataset(train_csv, tokenizer, args.max_length)
    val_ds = MortalityDataset(val_csv, tokenizer, args.max_length)
    test_ds = MortalityDataset(test_csv, tokenizer, args.max_length)

    train_df = pd.read_csv(train_csv)
    neg = int((train_df["label"] == 0).sum())
    pos = int((train_df["label"] == 1).sum())
    pos_weight_value = neg / max(pos, 1)

    print("Train negative:", neg)
    print("Train positive:", pos)
    print("pos_weight:", pos_weight_value)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )

    model = ClinicalBERTBinaryClassifier(
        model_name=args.model_name,
        dropout=args.dropout,
    ).to(device)

    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_auroc": [],
        "val_auroc": [],
        "train_auprc": [],
        "val_auprc": [],
    }

    best_val_auprc = -1.0
    best_path = out_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        print(f"\n===== Epoch {epoch}/{args.epochs} =====")

        train_metrics = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            train=True,
            use_amp=not args.no_amp,
        )

        val_metrics = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=None,
            scheduler=None,
            device=device,
            train=False,
            use_amp=not args.no_amp,
        )

        print("Train:", train_metrics)
        print("Val:  ", val_metrics)

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_auroc"].append(train_metrics["auroc"])
        history["val_auroc"].append(val_metrics["auroc"])
        history["train_auprc"].append(train_metrics["auprc"])
        history["val_auprc"].append(val_metrics["auprc"])

        if val_metrics["auprc"] is not None and val_metrics["auprc"] > best_val_auprc:
            best_val_auprc = val_metrics["auprc"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "pos_weight": pos_weight_value,
                },
                best_path,
            )
            print(f"[Saved best model] {best_path}")

        with open(out_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

        save_loss_curve(history, out_dir)

    print("\n===== Loading best model for test =====")
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    test_metrics = run_one_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        optimizer=None,
        scheduler=None,
        device=device,
        train=False,
        use_amp=not args.no_amp,
    )

    print("Test:", test_metrics)

    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    with open(out_dir / "run_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    save_loss_curve(history, out_dir)

    print("\nSaved outputs:")
    print(out_dir / "best_model.pt")
    print(out_dir / "history.json")
    print(out_dir / "test_metrics.json")
    print(out_dir / "loss_curve.png")


if __name__ == "__main__":
    main()