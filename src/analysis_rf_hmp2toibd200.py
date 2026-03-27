from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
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


def fit_random_forest(
    X_train,
    y_train,
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    max_features="sqrt",
    random_state=0,
    n_jobs=-1,
):
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train).reshape(-1).astype(int)

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    clf.fit(X_train, y_train)
    return clf


def eval_random_forest(
    clf,
    X_test,
    y_test,
    dataset_name="dataset",
    debugmode=False,
    n_estimators=300,
):
    X_test = np.asarray(X_test, dtype=float)
    y_test = np.asarray(y_test).reshape(-1).astype(int)

    y_pred = clf.predict(X_test)
    y_score = clf.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(y_test, y_pred, y_score)
    feature_importance = clf.feature_importances_.reshape(-1)

    if debugmode:
        debug_dir = "debuggraph"
        os.makedirs(debug_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")

        fig = plt.figure(figsize=(7, 5))
        plt.hist(y_score[y_test == 0], bins=25, alpha=0.6, label="class 0")
        plt.hist(y_score[y_test == 1], bins=25, alpha=0.6, label="class 1")
        plt.axvline(0.5, linestyle="--")

        plt.xlabel("Predicted probability (test)")
        plt.ylabel("Count")
        plt.title(f"{dataset_name} Random Forest test scores")

        textstr = (
            f"n_estimators = {n_estimators}\n"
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

        path = os.path.join(debug_dir, f"rf_{dataset_name}_{timestamp}.png")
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
        "feature_importance": feature_importance.copy(),
    }


def fit_and_eval_rf(
    X_train,
    y_train,
    X_test,
    y_test,
    dataset_name="dataset",
    debugmode=False,
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    max_features="sqrt",
    random_state=0,
    n_jobs=-1,
):
    clf = fit_random_forest(
        X_train,
        y_train,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    res = eval_random_forest(
        clf,
        X_test,
        y_test,
        dataset_name=dataset_name,
        debugmode=debugmode,
        n_estimators=n_estimators,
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
        f"real_rf_hmp2toibd_"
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

    rf_source_n_estimators = 300
    rf_target_n_estimators = 300
    rf_target_plus_yhat_n_estimators = 300

    rf_max_depth = None
    rf_min_samples_leaf = 1
    rf_max_features = "sqrt"

    print("startpoint message ==>")
    print(f"n_rep={cfg.n_rep}")
    print(
        f"rf_source_n_estimators={rf_source_n_estimators}, "
        f"rf_target_n_estimators={rf_target_n_estimators}, "
        f"rf_target_plus_yhat_n_estimators={rf_target_plus_yhat_n_estimators}"
    )
    print(
        f"rf_max_depth={rf_max_depth}, "
        f"rf_min_samples_leaf={rf_min_samples_leaf}, "
        f"rf_max_features={rf_max_features}"
    )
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

        source_clf, source_res = fit_and_eval_rf(
            source_train["X"],
            source_train["y"],
            source_test["X"],
            source_test["y"],
            dataset_name="source",
            debugmode=debugmode,
            n_estimators=rf_source_n_estimators,
            max_depth=rf_max_depth,
            min_samples_leaf=rf_min_samples_leaf,
            max_features=rf_max_features,
            random_state=seed,
        )

        target_clf, target_res = fit_and_eval_rf(
            target_train["X"],
            target_train["y"],
            target_test["X"],
            target_test["y"],
            dataset_name="target_plain",
            debugmode=debugmode,
            n_estimators=rf_target_n_estimators,
            max_depth=rf_max_depth,
            min_samples_leaf=rf_min_samples_leaf,
            max_features=rf_max_features,
            random_state=seed,
        )

        yhat_target_train = source_clf.predict_proba(target_train["X"])[:, 1]
        yhat_target_test = source_clf.predict_proba(target_test["X"])[:, 1]

        X_target_train_aug = append_one_feature(target_train["X"], yhat_target_train)
        X_target_test_aug = append_one_feature(target_test["X"], yhat_target_test)

        target_plus_yhat_clf, target_plus_yhat_res = fit_and_eval_rf(
            X_target_train_aug,
            target_train["y"],
            X_target_test_aug,
            target_test["y"],
            dataset_name="target_plus_source_yhat",
            debugmode=debugmode,
            n_estimators=rf_target_plus_yhat_n_estimators,
            max_depth=rf_max_depth,
            min_samples_leaf=rf_min_samples_leaf,
            max_features=rf_max_features,
            random_state=seed,
        )

        target_plus_yhat_importance = target_plus_yhat_res["feature_importance"]
        target_plus_yhat_importance_yhat = float(target_plus_yhat_importance[-1])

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

            "target_plus_yhat_importance_yhat": target_plus_yhat_importance_yhat,
        }

        rows.append(row)

        print(
            f"[rep {rep:02d}] "
            f"source_acc={row['source_test_acc']:.4f} | "
            f"target_acc={row['target_test_acc']:.4f} | "
            f"target+Yhat_acc={row['target_plus_yhat_test_acc']:.4f} | "
            f"target_auprc={row['target_test_auprc']:.4f} | "
            f"target+Yhat_auprc={row['target_plus_yhat_test_auprc']:.4f} | "
            f"importance_yhat={row['target_plus_yhat_importance_yhat']:.4f}"
        )

    df = pd.DataFrame(rows)

    print("\nSummary ===>")
    for col in df.columns:
        if col not in ["rep", "seed"]:
            print(f"{col:36s}: {df[col].mean():.6f} ± {df[col].std(ddof=1):.6f}")

    print("\nYhat importance ===>")
    print(
        f"{'target_plus_yhat_importance_yhat':36s}: "
        f"{df['target_plus_yhat_importance_yhat'].mean():.6f} ± {df['target_plus_yhat_importance_yhat'].std(ddof=1):.6f}"
    )

    save_results(df, cfg)