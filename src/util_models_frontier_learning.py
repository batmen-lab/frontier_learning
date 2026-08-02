from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def safe_auc(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_auprc(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def binary_metrics(y_true, logits) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    logits = np.asarray(logits).reshape(-1)
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)

    return {
        "acc": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "auc": safe_auc(y_true, probs),
        "auprc": safe_auprc(y_true, probs),
    }


class MLPBaseline(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def extract_rep(self, x):
        return self.net[:-1](x)


class BaseRNN(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim, dropout):
        super().__init__()
        self.emb = nn.Parameter(torch.empty(input_dim, emb_dim))
        nn.init.uniform_(self.emb, -0.1, 0.1)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=False)
        self.out = nn.Linear(hidden_dim, 1)

    def _rep(self, x, lengths):
        emb = torch.einsum("tbi,ie->tbe", x, self.emb)
        emb = self.dropout(emb)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), enforce_sorted=False
        )
        _, h = self.gru(packed)
        return h[-1]

    def forward(self, x, lengths):
        rep = self._rep(x, lengths)
        return self.out(rep).squeeze(-1)

    def extract_rep(self, x, lengths):
        return self._rep(x, lengths)


class RETAIN(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim, dropout):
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

    def _rep(self, x, lengths):
        emb = torch.einsum("tbi,ie->tbe", x, self.emb)
        emb = self.emb_dropout(emb)

        T, B, _ = emb.shape
        device = emb.device

        rev = torch.flip(emb, dims=[0])
        rev_a, _ = self.gru_alpha(rev)
        rev_b, _ = self.gru_beta(rev)

        h_a = torch.flip(rev_a, dims=[0]) * 0.5
        h_b = torch.flip(rev_b, dims=[0]) * 0.5

        pre_alpha = self.alpha_fc(h_a).squeeze(-1)

        mask = torch.arange(T, device=device).unsqueeze(1) < lengths.unsqueeze(0)
        pre_alpha = pre_alpha.masked_fill(~mask, float("-inf"))

        alpha = torch.softmax(pre_alpha.transpose(0, 1), dim=1).transpose(0, 1)
        beta = torch.tanh(self.beta_fc(h_b)) * mask.unsqueeze(-1)

        rep = (alpha.unsqueeze(-1) * beta * emb).sum(dim=0)
        rep = self.context_dropout(rep)
        return rep

    def forward(self, x, lengths):
        rep = self._rep(x, lengths)
        return self.out(rep).squeeze(-1)

    def extract_rep(self, x, lengths):
        return self._rep(x, lengths)


@torch.no_grad()
def extract_logits_and_reps(model, loader, device, is_sequence):
    model.eval()
    logits_list, reps_list, ys = [], [], []

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}

        if is_sequence:
            logits = model(batch["x"], batch["lengths"])
            reps = model.extract_rep(batch["x"], batch["lengths"])
        else:
            logits = model(batch["x"])
            reps = model.extract_rep(batch["x"])

        logits_list.append(logits.detach().cpu())
        reps_list.append(reps.detach().cpu())
        ys.append(batch["y"].detach().cpu())

    return (
        torch.cat(logits_list).numpy(),
        torch.cat(reps_list).numpy(),
        torch.cat(ys).numpy(),
    )


def save_extracted(prefix: Path, logits, reps, y):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(prefix) + "_logits.npy", logits)
    np.save(str(prefix) + "_rep.npy", reps)
    np.save(str(prefix) + "_y.npy", y)


def fit_eval_ensemble_with_pca_logistic_search(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    lambda_grid,
    pca_grid,
    out_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    best_val_auc = -math.inf
    best_result = None
    best_model = None
    best_pca = None
    tuning_log = []

    for n_components in pca_grid:
        max_allowed = min(X_train_s.shape[0], X_train_s.shape[1])
        if n_components <= 0 or n_components > max_allowed:
            print(f"[skip] PCA n_components={n_components}, max_allowed={max_allowed}")
            continue

        pca = PCA(n_components=n_components, random_state=0)
        X_train_p = pca.fit_transform(X_train_s)
        X_val_p = pca.transform(X_val_s)
        X_test_p = pca.transform(X_test_s)

        for lam in lambda_grid:
            if lam <= 0:
                raise ValueError(f"lambda must be positive, got {lam}")

            clf = LogisticRegression(
                penalty="l2",
                C=1.0 / lam,
                max_iter=5000,
                solver="lbfgs",
                class_weight="balanced",
            )
            clf.fit(X_train_p, y_train)

            train_logits = clf.decision_function(X_train_p)
            val_logits = clf.decision_function(X_val_p)
            test_logits = clf.decision_function(X_test_p)

            train_metrics = binary_metrics(y_train, train_logits)
            val_metrics = binary_metrics(y_val, val_logits)
            test_metrics = binary_metrics(y_test, test_logits)

            row = {
                "pca_components": int(n_components),
                "lambda": float(lam),
                "C": float(1.0 / lam),
                "explained_variance_ratio_sum": float(
                    pca.explained_variance_ratio_.sum()
                ),
                "train_auc": train_metrics["auc"],
                "train_auprc": train_metrics["auprc"],
                "train_acc": train_metrics["acc"],
                "train_f1": train_metrics["f1"],
                "val_auc": val_metrics["auc"],
                "val_auprc": val_metrics["auprc"],
                "val_acc": val_metrics["acc"],
                "val_f1": val_metrics["f1"],
                "test_auc": test_metrics["auc"],
                "test_auprc": test_metrics["auprc"],
                "test_acc": test_metrics["acc"],
                "test_f1": test_metrics["f1"],
            }
            tuning_log.append(row)

            print(
                f"[PCA+LR] pca={n_components:4d} "
                f"lambda={lam:<8g} "
                f"train_auc={train_metrics['auc']:.4f} "
                f"val_auc={val_metrics['auc']:.4f} "
                f"test_auc={test_metrics['auc']:.4f}"
            )

            if val_metrics["auc"] > best_val_auc:
                best_val_auc = val_metrics["auc"]
                best_result = {
                    "pca_components": int(n_components),
                    "lambda": float(lam),
                    "C": float(1.0 / lam),
                    "explained_variance_ratio_sum": float(
                        pca.explained_variance_ratio_.sum()
                    ),
                    "train": train_metrics,
                    "val": val_metrics,
                    "test": test_metrics,
                }
                best_model = clf
                best_pca = pca
                best_train_logits = train_logits
                best_val_logits = val_logits
                best_test_logits = test_logits

    if best_result is None:
        raise RuntimeError("No valid PCA+logistic configuration was trained.")

    try:
        import pandas as pd

        pd.DataFrame(tuning_log).to_csv(
            out_dir / "pca_logistic_tuning_log.csv", index=False
        )
    except Exception:
        pass

    save_json(tuning_log, out_dir / "pca_logistic_tuning_log.json")

    np.save(out_dir / "ensemble_train_logits.npy", best_train_logits)
    np.save(out_dir / "ensemble_val_logits.npy", best_val_logits)
    np.save(out_dir / "ensemble_test_logits.npy", best_test_logits)

    np.save(out_dir / "best_logistic_coef.npy", best_model.coef_)
    np.save(out_dir / "best_logistic_intercept.npy", best_model.intercept_)

    np.save(out_dir / "scaler_mean.npy", scaler.mean_)
    np.save(out_dir / "scaler_scale.npy", scaler.scale_)

    np.save(out_dir / "pca_components.npy", best_pca.components_)
    np.save(out_dir / "pca_mean.npy", best_pca.mean_)
    np.save(
        out_dir / "pca_explained_variance_ratio.npy",
        best_pca.explained_variance_ratio_,
    )

    save_json(best_result, out_dir / "ensemble_metrics.json")

    return {
        "selected": best_result,
        "n_candidates": len(tuning_log),
    }


    import torch
import torch.nn as nn


class ClinicalBERTChunkTransformer(nn.Module):
    """
    Frozen ClinicalBERT chunk embeddings -> projection -> small Transformer
    -> attention pooling -> sigmoid/logit classifier.

    Input:
        chunk_embeds: Tensor, shape [B, C, 768]
            B = batch size
            C = number of chunks per sample
            768 = ClinicalBERT hidden size

        chunk_mask: Tensor, shape [B, C], optional
            1 = valid chunk
            0 = padded chunk

    Output:
        logits: Tensor, shape [B]
    """

    def __init__(
        self,
        input_dim=768,
        d_model=256,
        nhead=4,
        num_layers=1,
        dim_feedforward=512,
        dropout=0.1,
    ):
        super().__init__()

        self.proj = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.attn_pool = nn.Linear(d_model, 1)

        self.classifier = nn.Linear(d_model, 1)

    def forward(self, chunk_embeds, chunk_mask=None):
        """
        chunk_embeds: [B, C, 768]
        chunk_mask:   [B, C], 1 for real chunk, 0 for padding
        """

        x = self.proj(chunk_embeds)  # [B, C, d_model]

        if chunk_mask is not None:
            key_padding_mask = chunk_mask == 0  # True means ignore
        else:
            key_padding_mask = None

        x = self.transformer(
            x,
            src_key_padding_mask=key_padding_mask,
        )  # [B, C, d_model]

        attn_scores = self.attn_pool(x).squeeze(-1)  # [B, C]

        if chunk_mask is not None:
            attn_scores = attn_scores.masked_fill(chunk_mask == 0, -1e9)

        attn_weights = torch.softmax(attn_scores, dim=1)  # [B, C]

        pooled = torch.sum(x * attn_weights.unsqueeze(-1), dim=1)  # [B, d_model]

        logits = self.classifier(pooled).squeeze(-1)  # [B]

        return logits