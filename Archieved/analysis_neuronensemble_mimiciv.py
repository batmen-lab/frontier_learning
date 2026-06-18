from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from util_models_neuronensemble import (
    MLPBaseline,
    BaseRNN,
    RETAIN,
    load_pickle,
    save_json,
    extract_logits_and_reps,
    save_extracted,
    fit_eval_ensemble_with_pca_logistic_search,
    binary_metrics,
)


@dataclass
class Config:
    data_root: str
    source_results_root: str
    source_domain: str
    target_domain: str
    out_root: str = "results_mimiciv_neuronensemble"
    seed: int = 42

    emb_dim: int = 128
    hidden_dim: int = 128
    batch_size: int = 64
    epochs: int = 20
    lr: float = 1e-4
    weight_decay: float = 1e-4
    dropout: float = 0.5

    test_size: float = 0.2
    val_size: float = 0.1
    patient_disjoint_split: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    lambda_grid: str = "1e-3,1e-2,1e-1,1,3,10,30,100,300,1000"
    pca_grid: str = "16,32,64,128,256"


class RetainSampleDataset(Dataset):
    def __init__(self, seqs, labels, pids, stay_ids, hadm_ids):
        self.seqs = seqs
        self.labels = labels
        self.pids = pids
        self.stay_ids = stay_ids
        self.hadm_ids = hadm_ids

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "seq": self.seqs[idx],
            "label": int(self.labels[idx]),
            "pid": int(self.pids[idx]),
            "stay_id": int(self.stay_ids[idx]),
            "hadm_id": int(self.hadm_ids[idx]),
        }


class SequenceCollator:
    def __init__(self, input_dim: int):
        self.input_dim = input_dim

    def __call__(self, batch):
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

        return {"x": x, "lengths": lengths, "y": labels}


class MlpCollator:
    def __init__(self, input_dim: int):
        self.input_dim = input_dim

    def __call__(self, batch):
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
        x = torch.zeros(len(batch), self.input_dim, dtype=torch.float32)

        for i, item in enumerate(batch):
            for visit in item["seq"]:
                if len(visit) > 0:
                    x[i, visit] += 1.0

        return {"x": x, "y": labels}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_lambda_grid(s: str):
    vals = [float(x.strip()) for x in s.split(",") if x.strip()]
    vals = sorted(set(vals))
    if len(vals) == 0:
        raise ValueError("lambda_grid is empty")
    return vals


def parse_pca_grid(s: str):
    vals = [int(x.strip()) for x in s.split(",") if x.strip()]
    vals = sorted(set(vals))
    if len(vals) == 0:
        raise ValueError("pca_grid is empty")
    return vals


def load_domain(data_root: Path, domain: str):
    prefix = data_root / domain / "retain_visitlevel"
    seqs = load_pickle(prefix.with_suffix(".seqs"))
    labels = load_pickle(prefix.with_suffix(".labels"))
    pids = load_pickle(prefix.with_suffix(".pids"))
    stay_ids = load_pickle(prefix.with_suffix(".stay_ids"))
    hadm_ids = load_pickle(prefix.with_suffix(".hadm_ids"))
    types = load_pickle(prefix.with_suffix(".types"))
    return seqs, labels, pids, stay_ids, hadm_ids, types


def remap_target_to_source_vocab(tgt_seqs, tgt_types, src_types):
    inv_tgt = {v: k for k, v in tgt_types.items()}
    remapped = []
    kept_codes = 0
    dropped_codes = 0

    for patient in tgt_seqs:
        new_patient = []
        for visit in patient:
            new_visit = []
            for old_idx in visit:
                code = inv_tgt.get(int(old_idx))
                if code in src_types:
                    new_visit.append(src_types[code])
                    kept_codes += 1
                else:
                    dropped_codes += 1
            new_patient.append(new_visit)
        remapped.append(new_patient)

    return remapped, {"kept_codes": kept_codes, "dropped_codes": dropped_codes}


def filter_empty_samples(seqs, labels, pids, stay_ids, hadm_ids, min_visits=1):
    new_seqs, new_labels, new_pids, new_stay_ids, new_hadm_ids = [], [], [], [], []
    dropped = 0

    for seq, y, pid, sid, hid in zip(seqs, labels, pids, stay_ids, hadm_ids):
        nonempty = [visit for visit in seq if len(visit) > 0]
        if len(nonempty) < min_visits:
            dropped += 1
            continue

        new_seqs.append(nonempty)
        new_labels.append(y)
        new_pids.append(pid)
        new_stay_ids.append(sid)
        new_hadm_ids.append(hid)

    return (
        new_seqs,
        new_labels,
        new_pids,
        new_stay_ids,
        new_hadm_ids,
        {"dropped_samples": dropped, "kept_samples": len(new_labels)},
    )


def split_indices(dataset: RetainSampleDataset, cfg: Config):
    indices = np.arange(len(dataset))

    if cfg.patient_disjoint_split:
        unique_pids = np.array(sorted(set(dataset.pids)))

        trainval_pids, test_pids = train_test_split(
            unique_pids,
            test_size=cfg.test_size,
            random_state=cfg.seed,
        )

        val_ratio = cfg.val_size / (1.0 - cfg.test_size)

        train_pids, val_pids = train_test_split(
            trainval_pids,
            test_size=val_ratio,
            random_state=cfg.seed,
        )

        train_set = set(train_pids.tolist())
        val_set = set(val_pids.tolist())
        test_set = set(test_pids.tolist())

        train_idx = [i for i, pid in enumerate(dataset.pids) if pid in train_set]
        val_idx = [i for i, pid in enumerate(dataset.pids) if pid in val_set]
        test_idx = [i for i, pid in enumerate(dataset.pids) if pid in test_set]

    else:
        trainval_idx, test_idx = train_test_split(
            indices,
            test_size=cfg.test_size,
            random_state=cfg.seed,
        )

        val_ratio = cfg.val_size / (1.0 - cfg.test_size)

        train_idx, val_idx = train_test_split(
            trainval_idx,
            test_size=val_ratio,
            random_state=cfg.seed,
        )

        train_idx = train_idx.tolist()
        val_idx = val_idx.tolist()
        test_idx = test_idx.tolist()

    return train_idx, val_idx, test_idx


def build_loaders(dataset, train_idx, val_idx, test_idx, input_dim, batch_size, kind):
    train_data = torch.utils.data.Subset(dataset, train_idx)
    val_data = torch.utils.data.Subset(dataset, val_idx)
    test_data = torch.utils.data.Subset(dataset, test_idx)

    collate = MlpCollator(input_dim) if kind == "mlp" else SequenceCollator(input_dim)

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    train_eval_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    return train_loader, train_eval_loader, val_loader, test_loader


def train_model(model, train_loader, val_loader, test_loader, cfg, is_sequence, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = model.to(cfg.device)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    best_val_auc = -1.0
    best_epoch = -1
    history = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0

        for batch in train_loader:
            batch = {k: v.to(cfg.device) for k, v in batch.items()}
            optimizer.zero_grad()

            if is_sequence:
                logits = model(batch["x"], batch["lengths"])
            else:
                logits = model(batch["x"])

            loss = criterion(logits, batch["y"])
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch["y"])
            total_n += len(batch["y"])

        train_loss = total_loss / max(total_n, 1)

        val_logits, _, val_y = extract_logits_and_reps(
            model, val_loader, cfg.device, is_sequence
        )
        test_logits, _, test_y = extract_logits_and_reps(
            model, test_loader, cfg.device, is_sequence
        )

        val_metrics = binary_metrics(val_y, val_logits)
        test_metrics = binary_metrics(test_y, test_logits)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_auc": val_metrics["auc"],
            "test_auc": test_metrics["auc"],
            "val_auprc": val_metrics["auprc"],
            "test_auprc": test_metrics["auprc"],
            "val_acc": val_metrics["acc"],
            "test_acc": test_metrics["acc"],
            "val_f1": val_metrics["f1"],
            "test_f1": test_metrics["f1"],
        }
        history.append(row)

        print(
            f"[{name}] epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} "
            f"val_auc={val_metrics['auc']:.4f} "
            f"test_auc={test_metrics['auc']:.4f}"
        )

        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_dir / f"{name}_best.pt")

    torch.save(model.state_dict(), ckpt_dir / f"{name}_last.pt")
    save_json(history, out_dir / f"{name}_history.json")

    return {
        "best_epoch": best_epoch,
        "best_val_auc": best_val_auc,
    }


def evaluate_and_save_model_outputs(
    model_name,
    model,
    split_loaders,
    device,
    is_sequence,
    out_root,
):
    results = {}

    for split, loader in split_loaders.items():
        logits, reps, y = extract_logits_and_reps(
            model=model,
            loader=loader,
            device=device,
            is_sequence=is_sequence,
        )

        save_extracted(
            out_root / model_name / f"{model_name}_{split}",
            logits,
            reps,
            y,
        )

        results[split] = binary_metrics(y, logits)

    save_json(results, out_root / model_name / f"{model_name}_metrics.json")
    return results


def fit_eval_no_pca_logistic_search(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    lambda_grid,
    out_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    best_val_auc = -1.0
    best_result = None
    tuning_log = []

    for lam in lambda_grid:
        clf = LogisticRegression(
            penalty="l2",
            C=1.0 / lam,
            max_iter=5000,
            solver="lbfgs",
            class_weight="balanced",
        )

        clf.fit(X_train_s, y_train)

        train_logits = clf.decision_function(X_train_s)
        val_logits = clf.decision_function(X_val_s)
        test_logits = clf.decision_function(X_test_s)

        train_metrics = binary_metrics(y_train, train_logits)
        val_metrics = binary_metrics(y_val, val_logits)
        test_metrics = binary_metrics(y_test, test_logits)

        row = {
            "lambda": float(lam),
            "C": float(1.0 / lam),
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
        }
        tuning_log.append(row)

        print(
            f"[NoPCA+LR] lambda={lam:<8g} "
            f"train_auc={train_metrics['auc']:.4f} "
            f"val_auc={val_metrics['auc']:.4f} "
            f"test_auc={test_metrics['auc']:.4f}"
        )

        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            best_result = row
            best_model = clf
            best_train_logits = train_logits
            best_val_logits = val_logits
            best_test_logits = test_logits

    np.save(out_dir / "ensemble_train_logits.npy", best_train_logits)
    np.save(out_dir / "ensemble_val_logits.npy", best_val_logits)
    np.save(out_dir / "ensemble_test_logits.npy", best_test_logits)

    np.save(out_dir / "best_logistic_coef.npy", best_model.coef_)
    np.save(out_dir / "best_logistic_intercept.npy", best_model.intercept_)
    np.save(out_dir / "scaler_mean.npy", scaler.mean_)
    np.save(out_dir / "scaler_scale.npy", scaler.scale_)

    save_json(tuning_log, out_dir / "no_pca_logistic_tuning_log.json")
    save_json(best_result, out_dir / "ensemble_metrics.json")

    return {
        "selected": best_result,
        "n_candidates": len(tuning_log),
    }


def load_state(model, path: Path):
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    return model


def load_saved_reps(out_root: Path, model_name: str):
    reps = {}
    ys = {}

    for split in ["train", "val", "test"]:
        reps[split] = np.load(out_root / model_name / f"{model_name}_{split}_rep.npy")
        ys[split] = np.load(out_root / model_name / f"{model_name}_{split}_y.npy")

    return reps, ys


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--source_results_root", type=str, required=True)
    parser.add_argument(
        "--source_domain",
        type=str,
        required=True,
        choices=["MICU", "CVICU", "SICU", "CCU", "TSICU"],
    )
    parser.add_argument(
        "--target_domain",
        type=str,
        required=True,
        choices=["MICU", "CVICU", "SICU", "CCU", "TSICU"],
    )

    parser.add_argument("--out_root", type=str, default="results_mimiciv_neuronensemble")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.5)

    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--patient_disjoint_split", action="store_true")

    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--lambda_grid",
        type=str,
        default="1e-3,1e-2,1e-1,1,3,10,30,100,300,1000",
    )
    parser.add_argument(
        "--pca_grid",
        type=str,
        default="16,32,64,128,256",
    )

    args = parser.parse_args()
    cfg = Config(**vars(args))
    set_seed(cfg.seed)

    out_root = Path(cfg.out_root) / f"{cfg.source_domain}_to_{cfg.target_domain}"
    out_root.mkdir(parents=True, exist_ok=True)
    save_json(asdict(cfg), out_root / "config.json")

    data_root = Path(cfg.data_root)

    _, _, _, _, _, src_types = load_domain(data_root, cfg.source_domain)
    tgt_seqs, tgt_labels, tgt_pids, tgt_stay_ids, tgt_hadm_ids, tgt_types = load_domain(
        data_root, cfg.target_domain
    )

    tgt_seqs_src_vocab, remap_info = remap_target_to_source_vocab(
        tgt_seqs, tgt_types, src_types
    )

    (
        src_vocab_seqs,
        labels,
        pids,
        stay_ids,
        hadm_ids,
        filter_info,
    ) = filter_empty_samples(
        tgt_seqs_src_vocab,
        tgt_labels,
        tgt_pids,
        tgt_stay_ids,
        tgt_hadm_ids,
        min_visits=1,
    )

    source_vocab_dataset = RetainSampleDataset(
        src_vocab_seqs, labels, pids, stay_ids, hadm_ids
    )

    kept_hadm_set = set(hadm_ids)
    target_keep_idx = [i for i, hid in enumerate(tgt_hadm_ids) if hid in kept_hadm_set]

    target_dataset = RetainSampleDataset(
        [tgt_seqs[i] for i in target_keep_idx],
        [tgt_labels[i] for i in target_keep_idx],
        [tgt_pids[i] for i in target_keep_idx],
        [tgt_stay_ids[i] for i in target_keep_idx],
        [tgt_hadm_ids[i] for i in target_keep_idx],
    )

    assert len(source_vocab_dataset) == len(target_dataset)
    assert list(source_vocab_dataset.hadm_ids) == list(target_dataset.hadm_ids)

    save_json(
        {
            "remap_info": remap_info,
            "filter_info": filter_info,
            "source_vocab_dim": len(src_types),
            "target_vocab_dim": len(tgt_types),
            "n_target_after_filter": len(source_vocab_dataset),
            "note": "For source one-shot and fine-tuning, target ICD codes unseen in source vocabulary are dropped.",
        },
        out_root / "data_alignment_summary.json",
    )

    train_idx, val_idx, test_idx = split_indices(source_vocab_dataset, cfg)

    save_json(
        {
            "n_total": len(source_vocab_dataset),
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "n_test": len(test_idx),
        },
        out_root / "split_summary.json",
    )

    mlp_train, mlp_train_eval, mlp_val, mlp_test = build_loaders(
        source_vocab_dataset,
        train_idx,
        val_idx,
        test_idx,
        len(src_types),
        cfg.batch_size,
        "mlp",
    )

    seq_train, seq_train_eval, seq_val, seq_test = build_loaders(
        source_vocab_dataset,
        train_idx,
        val_idx,
        test_idx,
        len(src_types),
        cfg.batch_size,
        "seq",
    )

    tgt_seq_train, tgt_seq_train_eval, tgt_seq_val, tgt_seq_test = build_loaders(
        target_dataset,
        train_idx,
        val_idx,
        test_idx,
        len(tgt_types),
        cfg.batch_size,
        "seq",
    )

    source_ckpt_root = Path(cfg.source_results_root) / cfg.source_domain

    extracted = {"train": [], "val": [], "test": []}
    y_ref = {}
    individual_results = {}

    print("\n===== Source one-shot MLP =====")
    source_mlp = MLPBaseline(len(src_types), cfg.hidden_dim, cfg.dropout)
    source_mlp = load_state(
        source_mlp,
        source_ckpt_root / "MLP" / "checkpoints" / "MLP_best.pt",
    ).to(cfg.device)

    individual_results["source_MLP"] = evaluate_and_save_model_outputs(
        model_name="source_MLP",
        model=source_mlp,
        split_loaders={"train": mlp_train_eval, "val": mlp_val, "test": mlp_test},
        device=cfg.device,
        is_sequence=False,
        out_root=out_root,
    )

    reps_dict, y_dict = load_saved_reps(out_root, "source_MLP")
    for split in ["train", "val", "test"]:
        extracted[split].append(reps_dict[split])
        y_ref[split] = y_dict[split]

    print("\n===== Source one-shot BaseRNN =====")
    source_rnn = BaseRNN(len(src_types), cfg.emb_dim, cfg.hidden_dim, cfg.dropout)
    source_rnn = load_state(
        source_rnn,
        source_ckpt_root / "BaseRNN" / "checkpoints" / "BaseRNN_best.pt",
    ).to(cfg.device)

    individual_results["source_BaseRNN"] = evaluate_and_save_model_outputs(
        model_name="source_BaseRNN",
        model=source_rnn,
        split_loaders={"train": seq_train_eval, "val": seq_val, "test": seq_test},
        device=cfg.device,
        is_sequence=True,
        out_root=out_root,
    )

    reps_dict, _ = load_saved_reps(out_root, "source_BaseRNN")
    for split in ["train", "val", "test"]:
        extracted[split].append(reps_dict[split])

    print("\n===== Source one-shot RETAIN =====")
    source_retain = RETAIN(len(src_types), cfg.emb_dim, cfg.hidden_dim, cfg.dropout)
    source_retain = load_state(
        source_retain,
        source_ckpt_root / "RETAIN" / "checkpoints" / "RETAIN_best.pt",
    ).to(cfg.device)

    individual_results["source_RETAIN"] = evaluate_and_save_model_outputs(
        model_name="source_RETAIN",
        model=source_retain,
        split_loaders={"train": seq_train_eval, "val": seq_val, "test": seq_test},
        device=cfg.device,
        is_sequence=True,
        out_root=out_root,
    )

    reps_dict, _ = load_saved_reps(out_root, "source_RETAIN")
    for split in ["train", "val", "test"]:
        extracted[split].append(reps_dict[split])

    print("\n===== Fine-tune MLP =====")
    ft_mlp = MLPBaseline(len(src_types), cfg.hidden_dim, cfg.dropout)
    ft_mlp = load_state(
        ft_mlp,
        source_ckpt_root / "MLP" / "checkpoints" / "MLP_best.pt",
    )

    ft_mlp_dir = out_root / "finetune_MLP"
    individual_results["finetune_MLP"] = train_model(
        ft_mlp,
        mlp_train,
        mlp_val,
        mlp_test,
        cfg,
        False,
        ft_mlp_dir,
        "finetune_MLP",
    )

    ft_mlp = MLPBaseline(len(src_types), cfg.hidden_dim, cfg.dropout)
    ft_mlp = load_state(
        ft_mlp,
        ft_mlp_dir / "checkpoints" / "finetune_MLP_best.pt",
    ).to(cfg.device)

    individual_results["finetune_MLP"]["metrics"] = evaluate_and_save_model_outputs(
        model_name="finetune_MLP",
        model=ft_mlp,
        split_loaders={"train": mlp_train_eval, "val": mlp_val, "test": mlp_test},
        device=cfg.device,
        is_sequence=False,
        out_root=out_root,
    )

    reps_dict, _ = load_saved_reps(out_root, "finetune_MLP")
    for split in ["train", "val", "test"]:
        extracted[split].append(reps_dict[split])

    print("\n===== Fine-tune BaseRNN =====")
    ft_rnn = BaseRNN(len(src_types), cfg.emb_dim, cfg.hidden_dim, cfg.dropout)
    ft_rnn = load_state(
        ft_rnn,
        source_ckpt_root / "BaseRNN" / "checkpoints" / "BaseRNN_best.pt",
    )

    ft_rnn_dir = out_root / "finetune_BaseRNN"
    individual_results["finetune_BaseRNN"] = train_model(
        ft_rnn,
        seq_train,
        seq_val,
        seq_test,
        cfg,
        True,
        ft_rnn_dir,
        "finetune_BaseRNN",
    )

    ft_rnn = BaseRNN(len(src_types), cfg.emb_dim, cfg.hidden_dim, cfg.dropout)
    ft_rnn = load_state(
        ft_rnn,
        ft_rnn_dir / "checkpoints" / "finetune_BaseRNN_best.pt",
    ).to(cfg.device)

    individual_results["finetune_BaseRNN"]["metrics"] = evaluate_and_save_model_outputs(
        model_name="finetune_BaseRNN",
        model=ft_rnn,
        split_loaders={"train": seq_train_eval, "val": seq_val, "test": seq_test},
        device=cfg.device,
        is_sequence=True,
        out_root=out_root,
    )

    reps_dict, _ = load_saved_reps(out_root, "finetune_BaseRNN")
    for split in ["train", "val", "test"]:
        extracted[split].append(reps_dict[split])

    print("\n===== Scratch RETAIN =====")
    scratch_retain = RETAIN(len(tgt_types), cfg.emb_dim, cfg.hidden_dim, cfg.dropout)
    scratch_dir = out_root / "scratch_RETAIN"

    individual_results["scratch_RETAIN"] = train_model(
        scratch_retain,
        tgt_seq_train,
        tgt_seq_val,
        tgt_seq_test,
        cfg,
        True,
        scratch_dir,
        "scratch_RETAIN",
    )

    scratch_retain = RETAIN(len(tgt_types), cfg.emb_dim, cfg.hidden_dim, cfg.dropout)
    scratch_retain = load_state(
        scratch_retain,
        scratch_dir / "checkpoints" / "scratch_RETAIN_best.pt",
    ).to(cfg.device)

    individual_results["scratch_RETAIN"]["metrics"] = evaluate_and_save_model_outputs(
        model_name="scratch_RETAIN",
        model=scratch_retain,
        split_loaders={"train": tgt_seq_train_eval, "val": tgt_seq_val, "test": tgt_seq_test},
        device=cfg.device,
        is_sequence=True,
        out_root=out_root,
    )

    reps_dict, _ = load_saved_reps(out_root, "scratch_RETAIN")
    for split in ["train", "val", "test"]:
        extracted[split].append(reps_dict[split])

    X_train = np.concatenate(extracted["train"], axis=1)
    X_val = np.concatenate(extracted["val"], axis=1)
    X_test = np.concatenate(extracted["test"], axis=1)

    y_train = y_ref["train"]
    y_val = y_ref["val"]
    y_test = y_ref["test"]

    np.save(out_root / "ensemble_train_features.npy", X_train)
    np.save(out_root / "ensemble_val_features.npy", X_val)
    np.save(out_root / "ensemble_test_features.npy", X_test)
    np.save(out_root / "ensemble_train_y.npy", y_train)
    np.save(out_root / "ensemble_val_y.npy", y_val)
    np.save(out_root / "ensemble_test_y.npy", y_test)

    lambda_grid = parse_lambda_grid(cfg.lambda_grid)
    pca_grid = parse_pca_grid(cfg.pca_grid)

    no_pca_results = fit_eval_no_pca_logistic_search(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        lambda_grid=lambda_grid,
        out_dir=out_root / "neuron_ensemble_no_pca",
    )

    pca_results = fit_eval_ensemble_with_pca_logistic_search(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        lambda_grid=lambda_grid,
        pca_grid=pca_grid,
        out_dir=out_root / "neuron_ensemble_pca",
    )

    comparison = {
        "source_MLP": individual_results["source_MLP"]["test"],
        "source_BaseRNN": individual_results["source_BaseRNN"]["test"],
        "source_RETAIN": individual_results["source_RETAIN"]["test"],
        "finetune_MLP": individual_results["finetune_MLP"]["metrics"]["test"],
        "finetune_BaseRNN": individual_results["finetune_BaseRNN"]["metrics"]["test"],
        "scratch_RETAIN": individual_results["scratch_RETAIN"]["metrics"]["test"],
        "ensemble_no_pca": no_pca_results["selected"]["test"],
        "ensemble_pca": pca_results["selected"]["test"],
    }

    final_results = {
        "individual_results": individual_results,
        "ensemble_results": {
            "no_pca_logistic": no_pca_results,
            "pca_logistic": pca_results,
        },
        "comparison_test_metrics": comparison,
    }

    save_json(final_results, out_root / "final_results.json")
    save_json(comparison, out_root / "comparison_test_metrics.json")

    print("\nFinal results:")
    print(json.dumps(final_results, indent=2))


if __name__ == "__main__":
    main()