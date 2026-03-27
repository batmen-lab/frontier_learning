from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from config import RealDataConfighmp2toibd200
from real_data_hmp2toibd200 import generate_dataset


def compute_metrics(y_true, y_pred, y_score):
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    y_pred = np.asarray(y_pred).reshape(-1).astype(int)
    y_score = np.asarray(y_score).reshape(-1)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        auroc = np.nan
        auprc = np.nan
    else:
        auroc = roc_auc_score(y_true, y_score)
        auprc = average_precision_score(y_true, y_score)

    return {
        "acc": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "auroc": float(auroc) if not np.isnan(auroc) else np.nan,
        "auprc": float(auprc) if not np.isnan(auprc) else np.nan,
    }


def fit_linear_svc(X_train, y_train, C=1.0, max_iter=20000):
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train).reshape(-1).astype(int)

    clf = LinearSVC(C=C, dual=False, max_iter=max_iter)
    clf.fit(X_train, y_train)
    return clf


def eval_linear_svc(
    clf,
    X_test,
    y_test,
    dataset_name="dataset",
    debugmode=False,
    C=1.0,
):
    X_test = np.asarray(X_test, dtype=float)
    y_test = np.asarray(y_test).reshape(-1).astype(int)

    y_pred = clf.predict(X_test)
    y_score = clf.decision_function(X_test)

    metrics = compute_metrics(y_test, y_pred, y_score)
    coef = clf.coef_.reshape(-1)

    if debugmode:
        debug_dir = "debuggraph"
        os.makedirs(debug_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")

        fig = plt.figure(figsize=(7, 5))
        plt.hist(y_score[y_test == 0], bins=25, alpha=0.6, label="class 0")
        plt.hist(y_score[y_test == 1], bins=25, alpha=0.6, label="class 1")
        plt.axvline(0.0, linestyle="--")

        plt.xlabel("Decision score (test)")
        plt.ylabel("Count")
        plt.title(f"{dataset_name} SVM test scores")

        textstr = (
            f"C = {C:.4f}\n"
            f"acc = {metrics['acc']:.4f}\n"
            f"precision = {metrics['precision']:.4f}\n"
            f"recall = {metrics['recall']:.4f}\n"
            f"f1 = {metrics['f1']:.4f}\n"
            f"auroc = {metrics['auroc']:.4f}\n"
            f"auprc = {metrics['auprc']:.4f}"
        )

        plt.text(
            0.05, 0.95,
            textstr,
            transform=plt.gca().transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", alpha=0.3)
        )

        plt.legend()
        plt.tight_layout()

        path = os.path.join(debug_dir, f"svm_{dataset_name}_{timestamp}.png")
        plt.savefig(path, dpi=200)
        plt.close(fig)

        print(f"Debug plot saved to: {path}")

    return {
        "acc": float(metrics["acc"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "auroc": float(metrics["auroc"]) if not np.isnan(metrics["auroc"]) else np.nan,
        "auprc": float(metrics["auprc"]) if not np.isnan(metrics["auprc"]) else np.nan,
        "score_mean": float(y_score.mean()),
        "score_std": float(y_score.std(ddof=1)) if len(y_score) > 1 else 0.0,
        "coef": coef.copy(),
    }


def fit_and_eval_svm(
    X_train,
    y_train,
    X_test,
    y_test,
    dataset_name="dataset",
    debugmode=False,
    C=1.0,
    max_iter=20000,
):
    clf = fit_linear_svc(X_train, y_train, C=C, max_iter=max_iter)
    res = eval_linear_svc(
        clf,
        X_test,
        y_test,
        dataset_name=dataset_name,
        debugmode=debugmode,
        C=C,
    )
    return clf, res


def append_one_feature(X, extra_feature):
    X = np.asarray(X, dtype=float)
    extra_feature = np.asarray(extra_feature, dtype=float).reshape(-1, 1)
    return np.concatenate([X, extra_feature], axis=1)


def save_results(df, cfg, out_dir="toy_result"):
    os.makedirs(out_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    align_mode = getattr(cfg, "align_mode", "intersection")

    filename = (
        f"real_svm_hmp2toibd_"
        f"align{align_mode}_"
        f"nrep{cfg.n_rep}_"
        f"{timestamp}.csv"
    )

    path = os.path.join(out_dir, filename)
    df.to_csv(path, index=False)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    cfg = RealDataConfighmp2toibd200(
        n_source_train=1000,
        n_source_val=0,
        n_source_test=158,

        n_target_train=100,
        n_target_val=0,
        n_target_test=74,

        n_rep=20,
    )

    cfg.align_mode = "intersection"

    rows = []

    C_source = 1.0
    C_target = 1.0
    C_target_plus_yhat = 1.0

    print("startpoint message ==>")
    print(f"n_rep={cfg.n_rep}")
    print(f"C_source={C_source}, C_target={C_target}, C_target_plus_yhat={C_target_plus_yhat}")
    print("Evaluation: TEST ONLY\n")

    for rep in range(cfg.n_rep):
        seed = rep

        D = generate_dataset(
            cfg,
            seed=seed,
            debugmode=(rep == 0),
            base_dir="Datasets",
        )

        source_train = D["source_splits"]["train"]
        source_test = D["source_splits"]["test"]

        target_train = D["target_splits"]["train"]
        target_test = D["target_splits"]["test"]

        debugmode = (rep == 0)

        source_clf, source_res = fit_and_eval_svm(
            source_train["X"],
            source_train["y"],
            source_test["X"],
            source_test["y"],
            dataset_name="source",
            debugmode=debugmode,
            C=C_source,
        )

        target_clf, target_res = fit_and_eval_svm(
            target_train["X"],
            target_train["y"],
            target_test["X"],
            target_test["y"],
            dataset_name="target_plain",
            debugmode=debugmode,
            C=C_target,
        )

        yhat_target_train = source_clf.decision_function(target_train["X"])
        yhat_target_test = source_clf.decision_function(target_test["X"])

        X_target_train_aug = append_one_feature(target_train["X"], yhat_target_train)
        X_target_test_aug = append_one_feature(target_test["X"], yhat_target_test)

        target_plus_yhat_clf, target_plus_yhat_res = fit_and_eval_svm(
            X_target_train_aug,
            target_train["y"],
            X_target_test_aug,
            target_test["y"],
            dataset_name="target_plus_source_yhat",
            debugmode=debugmode,
            C=C_target_plus_yhat,
        )

        target_coef = target_res["coef"]
        target_plus_yhat_coef = target_plus_yhat_res["coef"]

        target_x_coef_mean = float(np.mean(target_coef))
        target_plus_yhat_x_coef_mean = float(np.mean(target_plus_yhat_coef[:-1]))
        target_plus_yhat_coef_yhat = float(target_plus_yhat_coef[-1])

        row = {
            "rep": rep,
            "seed": seed,

            "source_test_acc": source_res["acc"],
            "source_test_precision": source_res["precision"],
            "source_test_recall": source_res["recall"],
            "source_test_f1": source_res["f1"],
            "source_test_auroc": source_res["auroc"],
            "source_test_auprc": source_res["auprc"],

            "target_test_acc": target_res["acc"],
            "target_test_precision": target_res["precision"],
            "target_test_recall": target_res["recall"],
            "target_test_f1": target_res["f1"],
            "target_test_auroc": target_res["auroc"],
            "target_test_auprc": target_res["auprc"],

            "target_plus_yhat_test_acc": target_plus_yhat_res["acc"],
            "target_plus_yhat_test_precision": target_plus_yhat_res["precision"],
            "target_plus_yhat_test_recall": target_plus_yhat_res["recall"],
            "target_plus_yhat_test_f1": target_plus_yhat_res["f1"],
            "target_plus_yhat_test_auroc": target_plus_yhat_res["auroc"],
            "target_plus_yhat_test_auprc": target_plus_yhat_res["auprc"],

            "source_score_mean": source_res["score_mean"],
            "source_score_std": source_res["score_std"],
            "target_score_mean": target_res["score_mean"],
            "target_score_std": target_res["score_std"],
            "target_plus_yhat_score_mean": target_plus_yhat_res["score_mean"],
            "target_plus_yhat_score_std": target_plus_yhat_res["score_std"],

            "source_yhat_on_target_train_mean": float(np.mean(yhat_target_train)),
            "source_yhat_on_target_train_std": float(np.std(yhat_target_train, ddof=1)) if len(yhat_target_train) > 1 else 0.0,
            "source_yhat_on_target_test_mean": float(np.mean(yhat_target_test)),
            "source_yhat_on_target_test_std": float(np.std(yhat_target_test, ddof=1)) if len(yhat_target_test) > 1 else 0.0,

            "target_x_coef_mean": target_x_coef_mean,
            "target_plus_yhat_x_coef_mean": target_plus_yhat_x_coef_mean,
            "target_plus_yhat_coef_yhat": target_plus_yhat_coef_yhat,
        }

        for j in range(len(target_coef)):
            row[f"target_coef_{j}"] = float(target_coef[j])

        for j in range(len(target_plus_yhat_coef) - 1):
            row[f"target_plus_yhat_xcoef_{j}"] = float(target_plus_yhat_coef[j])

        rows.append(row)

        print(
            f"[rep {rep:02d}] "
            f"source_acc={row['source_test_acc']:.4f} | "
            f"target_acc={row['target_test_acc']:.4f} | "
            f"target+Yhat_acc={row['target_plus_yhat_test_acc']:.4f} | "
            f"target_auprc={row['target_test_auprc']:.4f} | "
            f"target+Yhat_auprc={row['target_plus_yhat_test_auprc']:.4f} | "
            f"coef_yhat={row['target_plus_yhat_coef_yhat']:.4f}"
        )

    df = pd.DataFrame(rows)

    print("\nSummary ===>")
    for col in df.columns:
        if col not in ["rep", "seed"] and not col.startswith("target_coef_") and not col.startswith("target_plus_yhat_xcoef_"):
            print(f"{col:32s}: {df[col].mean():.6f} ± {df[col].std(ddof=1):.6f}")

    print("\nMean target x coefficients across reps ===>")
    target_coef_cols = sorted([c for c in df.columns if c.startswith("target_coef_")], key=lambda x: int(x.split("_")[-1]))
    for col in target_coef_cols:
        print(f"{col:32s}: {df[col].mean():.6f} ± {df[col].std(ddof=1):.6f}")

    print("\nMean target+Yhat x coefficients across reps ===>")
    target_plus_cols = sorted(
        [c for c in df.columns if c.startswith("target_plus_yhat_xcoef_")],
        key=lambda x: int(x.split("_")[-1])
    )
    for col in target_plus_cols:
        print(f"{col:32s}: {df[col].mean():.6f} ± {df[col].std(ddof=1):.6f}")

    print("\nYhat coefficient ===>")
    print(
        f"{'target_plus_yhat_coef_yhat':32s}: "
        f"{df['target_plus_yhat_coef_yhat'].mean():.6f} ± {df['target_plus_yhat_coef_yhat'].std(ddof=1):.6f}"
    )

    save_results(df, cfg)