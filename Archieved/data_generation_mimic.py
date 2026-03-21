from __future__ import annotations

import os
from typing import Dict, Any

import numpy as np
import pandas as pd


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    n_train: int,
    n_val: int,
    n_test: int,
) -> Dict[str, Dict[str, np.ndarray]]:
    n_total = X.shape[0]

    if n_train + n_val + n_test > n_total:
        raise ValueError(
            f"Requested {n_train+n_val+n_test} samples but dataset only has {n_total}"
        )

    idx = np.arange(n_total)
    rng.shuffle(idx)

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:n_train + n_val + n_test]

    return {
        "train": {"X": X[train_idx], "y": y[train_idx]},
        "val": {"X": X[val_idx], "y": y[val_idx]},
        "test": {"X": X[test_idx], "y": y[test_idx]},
    }


def generate_dataset(cfg, seed: int, debugmode: bool = False) -> Dict[str, Any]:
    """
    Build a real-data dataset from MIMIC-IV with the SAME output structure as the simulation version.

    Returns
    -------
    data : dict
        {
            "X_source": ...,
            "y_source": ...,
            "X_target": ...,
            "y_target": ...,
            "source_splits": {
                "train": {"X": ..., "y": ...},
                "val":   {"X": ..., "y": ...},
                "test":  {"X": ..., "y": ...},
            },
            "target_splits": {
                "train": {"X": ..., "y": ...},
                "val":   {"X": ..., "y": ...},
                "test":  {"X": ..., "y": ...},
            },
        }
    """

    rng = np.random.default_rng(seed)

    # =========================================================
    # paths
    # =========================================================
    ROOT = cfg.mimic_root
    HOSP = os.path.join(ROOT, "hosp")
    ICU = os.path.join(ROOT, "icu")

    # =========================================================
    # read core tables
    # =========================================================
    patients = pd.read_csv(
        os.path.join(HOSP, "patients.csv.gz"),
        compression="gzip",
        usecols=["subject_id", "gender", "anchor_age"],
    )

    admissions = pd.read_csv(
        os.path.join(HOSP, "admissions.csv.gz"),
        compression="gzip",
        usecols=[
            "subject_id",
            "hadm_id",
            "admittime",
            "admission_type",
            "insurance",
            "marital_status",
            "race",
        ],
        parse_dates=["admittime"],
    )

    icustays = pd.read_csv(
        os.path.join(ICU, "icustays.csv.gz"),
        compression="gzip",
        usecols=[
            "subject_id",
            "hadm_id",
            "stay_id",
            "first_careunit",
            "last_careunit",
            "intime",
            "outtime",
        ],
        parse_dates=["intime", "outtime"],
    )

    # =========================================================
    # cohort: first ICU stay per patient
    # =========================================================
    icustays = icustays.sort_values(["subject_id", "intime"])
    first_icu = icustays.groupby("subject_id", as_index=False).first()

    data = (
        first_icu.merge(admissions, on=["subject_id", "hadm_id"], how="inner")
        .merge(patients, on="subject_id", how="left")
    )

    # adult only
    data = data[data["anchor_age"] >= 18].copy()

    # =========================================================
    # y: log(1 + ICU length of stay in hours)
    # =========================================================
    data["icu_los_hours"] = (
        data["outtime"] - data["intime"]
    ).dt.total_seconds() / 3600.0
    data = data[data["icu_los_hours"].notna() & (data["icu_los_hours"] > 0)].copy()
    data["y"] = np.log1p(data["icu_los_hours"]).astype(np.float32)

    # =========================================================
    # 10-dim X
    # =========================================================
    data["admit_hour"] = data["admittime"].dt.hour
    data["weekday"] = data["admittime"].dt.dayofweek

    cat_cols = [
        "gender",
        "admission_type",
        "insurance",
        "marital_status",
        "race",
        "first_careunit",
        "last_careunit",
    ]

    for c in cat_cols:
        data[c] = data[c].fillna("MISSING").astype(str)
        data[c + "_code"] = pd.Categorical(data[c]).codes.astype(np.int64)

    feature_cols = [
        "anchor_age",
        "admit_hour",
        "weekday",
        "gender_code",
        "admission_type_code",
        "insurance_code",
        "marital_status_code",
        "race_code",
        "first_careunit_code",
        "last_careunit_code",
    ]

    X = data[feature_cols].to_numpy(dtype=np.float32)
    y = data["y"].to_numpy(dtype=np.float32)

    # =========================================================
    # source / target split
    # target = pure MICU
    # source = everything else
    # =========================================================
    target_unit = "Medical Intensive Care Unit (MICU)"
    target_mask = (data["first_careunit"] == target_unit).to_numpy()
    source_mask = ~target_mask

    X_source = X[source_mask]
    y_source = y[source_mask]

    X_target = X[target_mask]
    y_target = y[target_mask]

    # =========================================================
    # sanity checks for split sizes
    # =========================================================
    need_source = int(cfg.n_source_train) + int(cfg.n_source_val) + int(cfg.n_source_test)
    need_target = int(cfg.n_target_train) + int(cfg.n_target_val) + int(cfg.n_target_test)

    if need_source > X_source.shape[0]:
        raise ValueError(
            f"Need source {need_source} samples but only have {X_source.shape[0]}."
        )
    if need_target > X_target.shape[0]:
        raise ValueError(
            f"Need target {need_target} samples but only have {X_target.shape[0]}."
        )

    # =========================================================
    # split source / target
    # =========================================================
    source_splits = split_dataset(
        X_source,
        y_source,
        rng,
        n_train=int(cfg.n_source_train),
        n_val=int(cfg.n_source_val),
        n_test=int(cfg.n_source_test),
    )

    target_splits = split_dataset(
        X_target,
        y_target,
        rng,
        n_train=int(cfg.n_target_train),
        n_val=int(cfg.n_target_val),
        n_test=int(cfg.n_target_test),
    )

    out = {
        "X_source": X_source,
        "y_source": y_source,
        "X_target": X_target,
        "y_target": y_target,
        "source_splits": source_splits,
        "target_splits": target_splits,
    }

    if debugmode:
        print("feature_cols =", feature_cols)
        print("X shape =", X.shape)
        print("y shape =", y.shape)

        print("\nall first_careunit values:")
        print(data["first_careunit"].value_counts())

        print("\nsource / target split by first_careunit:")
        print("X_source:", X_source.shape, "y_source:", y_source.shape)
        print("X_target:", X_target.shape, "y_target:", y_target.shape)

        print("\nsource first_careunit counts:")
        print(data.loc[source_mask, "first_careunit"].value_counts().head(10))

        print("\ntarget first_careunit counts:")
        print(data.loc[target_mask, "first_careunit"].value_counts())

        print("\ny summary:")
        print("source y mean/std =", y_source.mean(), y_source.std())
        print("target y mean/std =", y_target.mean(), y_target.std())

        print("\n[splits] source train/val/test = "
              f"{out['source_splits']['train']['X'].shape[0]}/"
              f"{out['source_splits']['val']['X'].shape[0]}/"
              f"{out['source_splits']['test']['X'].shape[0]}")

        print("[splits] target train/val/test = "
              f"{out['target_splits']['train']['X'].shape[0]}/"
              f"{out['target_splits']['val']['X'].shape[0]}/"
              f"{out['target_splits']['test']['X'].shape[0]}")

    return out


if __name__ == "__main__":
    from config import ExperimentConfig

    cfg = ExperimentConfig()
    data = generate_dataset(cfg, seed=0, debugmode=True)

    print("\nDone.")
    print("X_source:", data["X_source"].shape)
    print("X_target:", data["X_target"].shape)