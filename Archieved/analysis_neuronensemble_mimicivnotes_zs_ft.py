from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler


class NoteDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_length):
        df = pd.read_csv(csv_path)
        self.note_ids = df["note_id"].astype(str).tolist()
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].astype(int).to_numpy()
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
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class ClinicalBERTBinaryClassifier(nn.Module):
    """
    Must match the class used in train_clinicalBERT_mortality_finetune.py
    so that best_model.pt can be loaded.
    """
    def __init__(self, model_name, dropout=0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name, use_safetensors=True)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        logits = self.classifier(self.dropout(cls)).squeeze(-1)
        return logits


class TorchLogisticRegression(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true, logits):
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)

    return {
        "acc": accuracy_score(y_true, preds),
        "f1": f1_score(y_true, preds, zero_division=0),
        "auroc": roc_auc_score(y_true, probs),
        "auprc": average_precision_score(y_true, probs),
    }


def load_finetuned_bert_encoder(model_name, ckpt_path, device):
    model = ClinicalBERTBinaryClassifier(model_name=model_name)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model.bert


def load_pretrained_bert_encoder(model_name, device):
    model = AutoModel.from_pretrained(model_name, use_safetensors=True)
    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def extract_cls_features(
    encoder,
    dataset,
    batch_size,
    num_workers,
    device,
    cache_path,
    use_amp=True,
):
    cache_path = Path(cache_path)

    if cache_path.exists():
        print(f"[Load cache] {cache_path}")
        data = np.load(cache_path)
        return data["X"], data["y"]

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    all_feats = []
    all_labels = []

    pbar = tqdm(loader, desc=f"Extract {cache_path.stem}", dynamic_ncols=True)
    for batch in pbar:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            out = encoder(input_ids=input_ids, attention_mask=attention_mask)
            cls = out.last_hidden_state[:, 0, :]

        all_feats.append(cls.detach().float().cpu().numpy())
        all_labels.append(batch["label"].numpy())

    X = np.concatenate(all_feats, axis=0)
    y = np.concatenate(all_labels, axis=0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X, y=y)
    print(f"[Saved cache] {cache_path} X={X.shape}, y={y.shape}")

    return X, y


def train_eval_logreg(
    X_train,
    y_train,
    X_val,
    y_val,
    l2,
    lr,
    epochs,
    batch_size,
    device,
    pos_weight_value,
):
    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = TorchLogisticRegression(X_train.shape[1]).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=l2,
    )

    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)
            loss = criterion(logits, yb)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * yb.size(0)

        avg_loss = total_loss / len(train_ds)

        model.eval()
        with torch.no_grad():
            val_logits = model(torch.tensor(X_val, dtype=torch.float32, device=device))
            val_logits_np = val_logits.detach().cpu().numpy()

        val_metrics = compute_metrics(y_val, val_logits_np)
        val_metrics["loss"] = avg_loss
        val_metrics["l2"] = l2
        val_metrics["epoch"] = epoch
        history.append(val_metrics)

    best = max(history, key=lambda d: d["auprc"])
    return model, best, history


@torch.no_grad()
def eval_logreg(model, X, y, device):
    model.eval()
    logits = model(torch.tensor(X, dtype=torch.float32, device=device))
    logits_np = logits.detach().cpu().numpy()
    return compute_metrics(y, logits_np), logits_np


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
        "--finetuned_ckpt",
        type=str,
        default="results_clinicalbert_mortality_finetune/best_model.pt",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="results_neuronensemble_mimicivnotes_zs_ft",
    )

    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--extract_batch_size", type=int, default=32)
    parser.add_argument("--logreg_batch_size", type=int, default=4096)
    parser.add_argument("--num_workers", type=int, default=8)

    parser.add_argument("--logreg_epochs", type=int, default=100)
    parser.add_argument("--logreg_lr", type=float, default=1e-3)
    parser.add_argument(
        "--l2_grid",
        type=str,
        default="0,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--force_reextract", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "feature_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and torch.cuda.is_available()

    print("Device:", device)
    print("Data dir:", data_dir.resolve())
    print("Finetuned ckpt:", Path(args.finetuned_ckpt).resolve())
    print("Out dir:", out_dir.resolve())
    print("Use AMP:", use_amp)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_ds = NoteDataset(data_dir / "train.csv", tokenizer, args.max_length)
    val_ds = NoteDataset(data_dir / "val.csv", tokenizer, args.max_length)
    test_ds = NoteDataset(data_dir / "test.csv", tokenizer, args.max_length)

    for p in cache_dir.glob("*.npz"):
        if args.force_reextract:
            p.unlink()

    print("\n===== Load pretrained ClinicalBERT encoder =====")
    zs_encoder = load_pretrained_bert_encoder(args.model_name, device)

    Xtr_zs, y_train = extract_cls_features(
        zs_encoder,
        train_ds,
        args.extract_batch_size,
        args.num_workers,
        device,
        cache_dir / "train_zs_cls.npz",
        use_amp,
    )
    Xva_zs, y_val = extract_cls_features(
        zs_encoder,
        val_ds,
        args.extract_batch_size,
        args.num_workers,
        device,
        cache_dir / "val_zs_cls.npz",
        use_amp,
    )
    Xte_zs, y_test = extract_cls_features(
        zs_encoder,
        test_ds,
        args.extract_batch_size,
        args.num_workers,
        device,
        cache_dir / "test_zs_cls.npz",
        use_amp,
    )

    del zs_encoder
    torch.cuda.empty_cache()

    print("\n===== Load finetuned ClinicalBERT encoder =====")
    ft_encoder = load_finetuned_bert_encoder(args.model_name, args.finetuned_ckpt, device)

    Xtr_ft, y_train2 = extract_cls_features(
        ft_encoder,
        train_ds,
        args.extract_batch_size,
        args.num_workers,
        device,
        cache_dir / "train_ft_cls.npz",
        use_amp,
    )
    Xva_ft, y_val2 = extract_cls_features(
        ft_encoder,
        val_ds,
        args.extract_batch_size,
        args.num_workers,
        device,
        cache_dir / "val_ft_cls.npz",
        use_amp,
    )
    Xte_ft, y_test2 = extract_cls_features(
        ft_encoder,
        test_ds,
        args.extract_batch_size,
        args.num_workers,
        device,
        cache_dir / "test_ft_cls.npz",
        use_amp,
    )

    assert np.array_equal(y_train, y_train2)
    assert np.array_equal(y_val, y_val2)
    assert np.array_equal(y_test, y_test2)

    print("\n===== Concatenate features =====")
    X_train = np.concatenate([Xtr_zs, Xtr_ft], axis=1)
    X_val = np.concatenate([Xva_zs, Xva_ft], axis=1)
    X_test = np.concatenate([Xte_zs, Xte_ft], axis=1)

    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)
    print("Feature dim should be 1536 = 768 pretrained + 768 finetuned.")

    print("\n===== Standardize features =====")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    pos_weight_value = neg / max(pos, 1)

    print("Train neg:", neg)
    print("Train pos:", pos)
    print("pos_weight:", pos_weight_value)

    l2_grid = [float(x) for x in args.l2_grid.split(",")]

    all_results = []
    best_model = None
    best_val = None
    best_l2 = None

    print("\n===== Train PyTorch Logistic Regression over L2 grid =====")
    for l2 in l2_grid:
        print(f"\n--- L2 / weight_decay = {l2} ---")
        start = time.time()

        model, best, hist = train_eval_logreg(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            l2=l2,
            lr=args.logreg_lr,
            epochs=args.logreg_epochs,
            batch_size=args.logreg_batch_size,
            device=device,
            pos_weight_value=pos_weight_value,
        )

        print("Best val:", best)
        print("Elapsed sec:", time.time() - start)

        result = {
            "l2": l2,
            "best_val": best,
            "history": hist,
        }
        all_results.append(result)

        if best_val is None or best["auprc"] > best_val["auprc"]:
            best_val = best
            best_l2 = l2
            best_model = model

    print("\n===== Evaluate best model on test =====")
    val_metrics, val_logits = eval_logreg(best_model, X_val, y_val, device)
    test_metrics, test_logits = eval_logreg(best_model, X_test, y_test, device)

    print("Best L2:", best_l2)
    print("Val metrics:", val_metrics)
    print("Test metrics:", test_metrics)

    torch.save(
        {
            "model_state_dict": best_model.state_dict(),
            "input_dim": X_train.shape[1],
            "best_l2": best_l2,
            "args": vars(args),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        },
        out_dir / "best_logreg.pt",
    )

    with open(out_dir / "l2_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(
            {
                "best_l2": best_l2,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "feature_dim": int(X_train.shape[1]),
                "pos_weight": pos_weight_value,
            },
            f,
            indent=2,
        )

    np.savez_compressed(
        out_dir / "val_test_logits.npz",
        val_logits=val_logits,
        val_y=y_val,
        test_logits=test_logits,
        test_y=y_test,
    )

    print("\nSaved:")
    print(out_dir / "best_logreg.pt")
    print(out_dir / "l2_results.json")
    print(out_dir / "summary.json")
    print(out_dir / "val_test_logits.npz")


if __name__ == "__main__":
    main()