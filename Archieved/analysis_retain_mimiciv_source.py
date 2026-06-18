from __future__ import annotations

import argparse
import json
import math
import pickle
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


# ============================================================
# Config
# ============================================================

@dataclass
class TrainConfig:
    data_root: str
    domain: str
    out_root: str = "results_mimiciv_retain"
    seed: int = 42

    # same shared model/training params across MLP / BaseRNN / RETAIN
    emb_dim: int = 128
    hidden_dim: int = 128
    batch_size: int = 128
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.5

    # split
    test_size: float = 0.2
    val_size: float = 0.1  # fraction of full data

    # runtime
    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    patient_disjoint_split: bool = True


# ============================================================
# Utilities
# ============================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def save_pickle(obj, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)



def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)



def safe_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


# ============================================================
# Dataset loading
# ============================================================


class RetainSampleDataset(Dataset):
    def __init__(self, seqs, labels, pids, stay_ids, hadm_ids, dates=None):
        self.seqs = seqs
        self.labels = labels
        self.pids = pids
        self.stay_ids = stay_ids
        self.hadm_ids = hadm_ids
        self.dates = dates

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        item = {
            "seq": self.seqs[idx],
            "label": int(self.labels[idx]),
            "pid": int(self.pids[idx]),
            "stay_id": int(self.stay_ids[idx]),
            "hadm_id": int(self.hadm_ids[idx]),
        }
        if self.dates is not None:
            item["dates"] = self.dates[idx]
        return item



def load_domain_dataset(data_root: Path, domain: str) -> Tuple[RetainSampleDataset, int]:
    prefix = data_root / domain / "retain_visitlevel"
    seqs = load_pickle(prefix.with_suffix(".seqs"))
    labels = load_pickle(prefix.with_suffix(".labels"))
    pids = load_pickle(prefix.with_suffix(".pids"))
    stay_ids = load_pickle(prefix.with_suffix(".stay_ids"))
    hadm_ids = load_pickle(prefix.with_suffix(".hadm_ids"))
    dates_path = prefix.with_suffix(".dates")
    dates = load_pickle(dates_path) if dates_path.exists() else None
    types = load_pickle(prefix.with_suffix(".types"))
    dataset = RetainSampleDataset(seqs, labels, pids, stay_ids, hadm_ids, dates)
    input_dim = len(types)
    return dataset, input_dim



def split_indices(dataset: RetainSampleDataset, cfg: TrainConfig) -> Tuple[List[int], List[int], List[int]]:
    n = len(dataset)
    indices = np.arange(n)

    if cfg.patient_disjoint_split:
        unique_pids = np.array(sorted(set(dataset.pids)))
        trainval_pids, test_pids = train_test_split(
            unique_pids,
            test_size=cfg.test_size,
            random_state=cfg.seed,
        )
        val_ratio_within_trainval = cfg.val_size / (1.0 - cfg.test_size)
        train_pids, val_pids = train_test_split(
            trainval_pids,
            test_size=val_ratio_within_trainval,
            random_state=cfg.seed,
        )
        train_set = set(train_pids.tolist())
        val_set = set(val_pids.tolist())
        test_set = set(test_pids.tolist())
        train_idx = [i for i, pid in enumerate(dataset.pids) if pid in train_set]
        val_idx = [i for i, pid in enumerate(dataset.pids) if pid in val_set]
        test_idx = [i for i, pid in enumerate(dataset.pids) if pid in test_set]
    else:
        trainval_idx, test_idx = train_test_split(indices, test_size=cfg.test_size, random_state=cfg.seed)
        val_ratio_within_trainval = cfg.val_size / (1.0 - cfg.test_size)
        train_idx, val_idx = train_test_split(trainval_idx, test_size=val_ratio_within_trainval, random_state=cfg.seed)
        train_idx = train_idx.tolist()
        val_idx = val_idx.tolist()
        test_idx = test_idx.tolist()

    return train_idx, val_idx, test_idx


# ============================================================
# Collate functions
# ============================================================


class SequenceCollator:
    def __init__(self, input_dim: int):
        self.input_dim = input_dim

    def __call__(self, batch: List[Dict]):
        seqs = [item["seq"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
        lengths = torch.tensor([len(seq) for seq in seqs], dtype=torch.long)
        maxlen = int(lengths.max().item())
        bsz = len(batch)

        x = torch.zeros(maxlen, bsz, self.input_dim, dtype=torch.float32)
        for i, seq in enumerate(seqs):
            for t, visit in enumerate(seq):
                if len(visit) > 0:
                    x[t, i, visit] = 1.0
        return {
            "x": x,
            "lengths": lengths,
            "y": labels,
        }


class MlpCollator:
    def __init__(self, input_dim: int):
        self.input_dim = input_dim

    def __call__(self, batch: List[Dict]):
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
        x = torch.zeros(len(batch), self.input_dim, dtype=torch.float32)
        for i, item in enumerate(batch):
            # custom aggregation change: sum counts over all visits
            for visit in item["seq"]:
                if len(visit) > 0:
                    x[i, visit] += 1.0
        return {"x": x, "y": labels}


# ============================================================
# Models
# ============================================================


class MLPBaseline(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class BaseRNN(nn.Module):
    def __init__(self, input_dim: int, emb_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.emb = nn.Parameter(torch.empty(input_dim, emb_dim))
        nn.init.uniform_(self.emb, -0.1, 0.1)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=False)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = torch.einsum("tbi,ie->tbe", x, self.emb)
        emb = self.dropout(emb)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), enforce_sorted=False)
        packed_out, h = self.gru(packed)
        logits = self.out(h[-1]).squeeze(-1)
        return logits


class RETAIN(nn.Module):
    def __init__(self, input_dim: int, emb_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.emb = nn.Parameter(torch.empty(input_dim, emb_dim))
        nn.init.uniform_(self.emb, -0.1, 0.1)
        self.emb_dropout = nn.Dropout(dropout)
        self.context_dropout = nn.Dropout(dropout)

        self.gru_alpha = nn.GRU(emb_dim, hidden_dim, batch_first=False)
        self.gru_beta = nn.GRU(emb_dim, hidden_dim, batch_first=False)
        self.alpha_fc = nn.Linear(hidden_dim, 1)
        self.beta_fc = nn.Linear(hidden_dim, emb_dim)
        self.out = nn.Linear(emb_dim, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # x: [T, B, input_dim]
        emb = torch.einsum("tbi,ie->tbe", x, self.emb)
        emb = self.emb_dropout(emb)
        T, B, E = emb.shape

        c_all = []
        for att_timesteps in range(1, T + 1):
            prefix = emb[:att_timesteps]  # [t, B, E]
            reverse_prefix = torch.flip(prefix, dims=[0])

            reverse_h_a, _ = self.gru_alpha(reverse_prefix)
            reverse_h_b, _ = self.gru_beta(reverse_prefix)

            reverse_h_a = torch.flip(reverse_h_a, dims=[0]) * 0.5
            reverse_h_b = torch.flip(reverse_h_b, dims=[0]) * 0.5

            pre_alpha = self.alpha_fc(reverse_h_a).squeeze(-1)  # [t, B]
            alpha = torch.softmax(pre_alpha.transpose(0, 1), dim=1).transpose(0, 1)  # [t, B]
            beta = torch.tanh(self.beta_fc(reverse_h_b))  # [t, B, E]
            c_t = (alpha.unsqueeze(-1) * beta * prefix).sum(dim=0)  # [B, E]
            c_all.append(c_t)

        c = torch.stack(c_all, dim=0)  # [T, B, E]
        c = self.context_dropout(c)
        logits_all = self.out(c).squeeze(-1)  # [T, B]

        batch_idx = torch.arange(B, device=lengths.device)
        last_idx = lengths - 1
        logits = logits_all[last_idx, batch_idx]
        return logits


# ============================================================
# Training / evaluation
# ============================================================


def maybe_to_device(batch: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion, device: str, is_sequence: bool) -> Dict[str, float]:
    model.eval()
    losses = []
    ys = []
    probs = []

    for batch in loader:
        batch = maybe_to_device(batch, device)
        if is_sequence:
            logits = model(batch["x"], batch["lengths"])
        else:
            logits = model(batch["x"])
        loss = criterion(logits, batch["y"])
        losses.append(float(loss.item()) * len(batch["y"]))
        ys.extend(batch["y"].detach().cpu().numpy().tolist())
        probs.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())

    n = len(loader.dataset)
    return {
        "loss": sum(losses) / max(n, 1),
        "auc": safe_auc(ys, probs),
    }



def train_one_model(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    cfg: TrainConfig,
    out_dir: Path,
    is_sequence: bool,
) -> Dict[str, float]:
    device = cfg.device
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    history = []
    best_val_auc = -math.inf
    best_epoch = -1
    best_test_auc = float("nan")

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{model_name}_train_log.csv"

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("epoch,train_loss,val_loss,val_auc,test_loss,test_auc\n")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0

        for batch in train_loader:
            batch = maybe_to_device(batch, device)
            optimizer.zero_grad()
            if is_sequence:
                logits = model(batch["x"], batch["lengths"])
            else:
                logits = model(batch["x"])
            loss = criterion(logits, batch["y"])
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item()) * len(batch["y"])
            train_n += len(batch["y"])

        train_loss = train_loss_sum / max(train_n, 1)
        val_metrics = evaluate(model, val_loader, criterion, device, is_sequence)
        test_metrics = evaluate(model, test_loader, criterion, device, is_sequence)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_auc": val_metrics["auc"],
            "test_loss": test_metrics["loss"],
            "test_auc": test_metrics["auc"],
        }
        history.append(row)

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                f"{epoch},{train_loss:.8f},{val_metrics['loss']:.8f},{val_metrics['auc']:.8f},{test_metrics['loss']:.8f},{test_metrics['auc']:.8f}\n"
            )

        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            best_test_auc = test_metrics["auc"]
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_dir / f"{model_name}_best.pt")

        print(
            f"[{model_name}] epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_auc={val_metrics['auc']:.4f} "
            f"test_loss={test_metrics['loss']:.4f} test_auc={test_metrics['auc']:.4f}"
        )

    # save final weights too
    torch.save(model.state_dict(), ckpt_dir / f"{model_name}_last.pt")

    # save history json
    with open(out_dir / f"{model_name}_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # loss graph
    epochs = [r["epoch"] for r in history]
    train_losses = [r["train_loss"] for r in history]
    val_losses = [r["val_loss"] for r in history]
    test_losses = [r["test_loss"] for r in history]

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, train_losses, label="train_loss")
    plt.plot(epochs, val_losses, label="val_loss")
    plt.plot(epochs, test_losses, label="test_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{model_name} Loss Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"{model_name}_loss_curve.png", dpi=200)
    plt.close()

    # auc graph
    val_aucs = [r["val_auc"] for r in history]
    test_aucs = [r["test_auc"] for r in history]
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, val_aucs, label="val_auc")
    plt.plot(epochs, test_aucs, label="test_auc")
    plt.xlabel("Epoch")
    plt.ylabel("AUC")
    plt.title(f"{model_name} AUC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"{model_name}_auc_curve.png", dpi=200)
    plt.close()

    return {
        "best_epoch": best_epoch,
        "best_val_auc": best_val_auc,
        "best_test_auc": best_test_auc,
    }


# ============================================================
# Main
# ============================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True, help="Folder containing domain subfolders with retain_visitlevel.*")
    parser.add_argument("--domain", type=str, required=True, choices=["MICU", "CVICU", "SICU", "CCU", "TSICU"])
    parser.add_argument("--out_root", type=str, default="results_mimiciv_retain")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--patient_disjoint_split", action="store_true")
    args = parser.parse_args()

    cfg = TrainConfig(**vars(args))
    set_seed(cfg.seed)

    data_root = Path(cfg.data_root)
    out_root = Path(cfg.out_root) / cfg.domain
    out_root.mkdir(parents=True, exist_ok=True)

    dataset, input_dim = load_domain_dataset(data_root, cfg.domain)
    train_idx, val_idx, test_idx = split_indices(dataset, cfg)

    with open(out_root / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    with open(out_root / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_total": len(dataset),
                "n_train": len(train_idx),
                "n_val": len(val_idx),
                "n_test": len(test_idx),
                "input_dim": input_dim,
            },
            f,
            indent=2,
        )

    train_data = torch.utils.data.Subset(dataset, train_idx)
    val_data = torch.utils.data.Subset(dataset, val_idx)
    test_data = torch.utils.data.Subset(dataset, test_idx)

    seq_collator = SequenceCollator(input_dim)
    mlp_collator = MlpCollator(input_dim)

    mlp_train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, collate_fn=mlp_collator)
    mlp_val_loader = DataLoader(val_data, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, collate_fn=mlp_collator)
    mlp_test_loader = DataLoader(test_data, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, collate_fn=mlp_collator)

    seq_train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, collate_fn=seq_collator)
    seq_val_loader = DataLoader(val_data, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, collate_fn=seq_collator)
    seq_test_loader = DataLoader(test_data, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, collate_fn=seq_collator)

    results = {}

    mlp_dir = out_root / "MLP"
    mlp_dir.mkdir(parents=True, exist_ok=True)
    mlp = MLPBaseline(input_dim=input_dim, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout)
    results["MLP"] = train_one_model("MLP", mlp, mlp_train_loader, mlp_val_loader, mlp_test_loader, cfg, mlp_dir, is_sequence=False)

    rnn_dir = out_root / "BaseRNN"
    rnn_dir.mkdir(parents=True, exist_ok=True)
    base_rnn = BaseRNN(input_dim=input_dim, emb_dim=cfg.emb_dim, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout)
    results["BaseRNN"] = train_one_model("BaseRNN", base_rnn, seq_train_loader, seq_val_loader, seq_test_loader, cfg, rnn_dir, is_sequence=True)

    retain_dir = out_root / "RETAIN"
    retain_dir.mkdir(parents=True, exist_ok=True)
    retain = RETAIN(input_dim=input_dim, emb_dim=cfg.emb_dim, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout)
    results["RETAIN"] = train_one_model("RETAIN", retain, seq_train_loader, seq_val_loader, seq_test_loader, cfg, retain_dir, is_sequence=True)

    with open(out_root / "final_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nFinal results:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
