from __future__ import annotations

import os
from typing import Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd


# ============================================================
# basic helpers
# ============================================================

def _standardize_id(x: Any) -> str:
    return str(x).strip()


def _read_adjusted_table(path: str) -> pd.DataFrame:
    """
    Read processed microbiome feature table.

    File layout:
        rows   = taxa/features
        cols   = samples

    Returned layout:
        rows   = samples
        cols   = features
    """
    df = pd.read_csv(path, sep="\t", index_col=0)
    df.index = df.index.map(str)
    df.columns = df.columns.map(_standardize_id)
    df = df.T.copy()
    df.index = df.index.map(_standardize_id)
    df.columns = df.columns.map(str)
    return df


def _read_meta(path: str) -> pd.DataFrame:
    meta = pd.read_csv(path, sep="\t")
    meta.columns = [str(c).strip() for c in meta.columns]
    return meta


def _find_sample_col(meta: pd.DataFrame, sample_ids) -> str:
    sample_ids = set(map(_standardize_id, sample_ids))

    preferred = [
        "sample_id", "SampleID", "sampleid", "#SampleID",
        "sample", "Sample", "id", "ID"
    ]

    for col in preferred:
        if col in meta.columns:
            overlap = meta[col].astype(str).map(_standardize_id).isin(sample_ids).sum()
            if overlap > 0:
                return col

    best_col = None
    best_overlap = -1
    for col in meta.columns:
        overlap = meta[col].astype(str).map(_standardize_id).isin(sample_ids).sum()
        if overlap > best_overlap:
            best_overlap = overlap
            best_col = col

    if best_col is None or best_overlap <= 0:
        raise ValueError(
            "Could not infer sample-id column from metadata. "
            f"Metadata columns: {list(meta.columns)}"
        )
    return best_col


def _find_label_col(meta: pd.DataFrame) -> str:
    preferred = [
        "diagnosis", "Diagnosis",
        "disease", "Disease",
        "status", "Status",
        "label", "Label",
        "condition", "Condition",
        "subtype", "Subtype"
    ]

    for col in preferred:
        if col in meta.columns:
            return col

    # fallback: detect a column containing CD/UC values
    for col in meta.columns:
        vals = set(meta[col].dropna().astype(str).str.strip().str.lower().unique())
        has_cd = any(v in vals for v in ["cd", "crohn", "crohn's disease", "crohns disease"])
        has_uc = any(v in vals for v in ["uc", "ulcerative colitis"])
        if has_cd and has_uc:
            return col

    raise ValueError(
        "Could not infer label column from metadata. "
        f"Metadata columns: {list(meta.columns)}"
    )


def _encode_binary_label(y_raw: pd.Series) -> np.ndarray:
    mapper = {
        "uc": 0.0,
        "ulcerative colitis": 0.0,
        "cd": 1.0,
        "crohn": 1.0,
        "crohn's disease": 1.0,
        "crohns disease": 1.0,
    }

    y_norm = y_raw.astype(str).str.strip().str.lower()
    y = y_norm.map(mapper)

    bad = y.isna()
    if bad.any():
        bad_vals = sorted(y_raw[bad].astype(str).unique().tolist())
        raise ValueError(
            f"Unmapped labels found: {bad_vals}. "
            "Please extend _encode_binary_label."
        )

    return y.to_numpy(dtype=np.float32)


def _align_X_and_meta(
    X_df: pd.DataFrame,
    meta: pd.DataFrame,
) -> Tuple[pd.DataFrame, np.ndarray]:
    sample_col = _find_sample_col(meta, X_df.index)
    label_col = _find_label_col(meta)

    meta2 = meta.copy()
    meta2[sample_col] = meta2[sample_col].astype(str).map(_standardize_id)

    common_ids = [sid for sid in X_df.index if sid in set(meta2[sample_col])]
    if len(common_ids) == 0:
        raise ValueError("No overlapping sample IDs between feature table and metadata.")

    X_df = X_df.loc[common_ids].copy()
    meta2 = meta2.set_index(sample_col).loc[common_ids].reset_index()

    y = _encode_binary_label(meta2[label_col])
    return X_df, y


def _split_by_counts(
    X: np.ndarray,
    y: np.ndarray,
    n_train: int,
    n_val: int,
    n_test: int,
    rng: np.random.Generator,
) -> Dict[str, Dict[str, np.ndarray]]:
    need = int(n_train) + int(n_val) + int(n_test)
    if need > X.shape[0]:
        raise ValueError(
            f"Requested split size {need} exceeds available n={X.shape[0]}"
        )

    perm = rng.permutation(X.shape[0])

    idx_tr = perm[:n_train]
    idx_va = perm[n_train:n_train + n_val]
    idx_te = perm[n_train + n_val:n_train + n_val + n_test]

    return {
        "train": {"X": X[idx_tr], "y": y[idx_tr]},
        "val": {"X": X[idx_va], "y": y[idx_va]},
        "test": {"X": X[idx_te], "y": y[idx_te]},
    }


# ============================================================
# public loaders
# ============================================================

def load_hmp2(base_dir: str = "Datasets") -> Tuple[np.ndarray, np.ndarray, pd.Index]:
    hmp2_dir = os.path.join(base_dir, "HMP2")
    if not os.path.isdir(hmp2_dir):
        hmp2_dir = os.path.join(base_dir, "hmp2")

    X_df = _read_adjusted_table(os.path.join(hmp2_dir, "data_adjusted.tsv.xz"))
    meta = _read_meta(os.path.join(hmp2_dir, "meta.tsv"))
    X_df, y = _align_X_and_meta(X_df, meta)

    X = X_df.to_numpy(dtype=np.float32)
    feature_names = X_df.columns
    return X, y, feature_names


def load_ibd200(base_dir: str = "Datasets") -> Tuple[np.ndarray, np.ndarray, pd.Index]:
    ibd_dir = os.path.join(base_dir, "IBD200")
    if not os.path.isdir(ibd_dir):
        ibd_dir = os.path.join(base_dir, "ibd200")

    X_df = _read_adjusted_table(os.path.join(ibd_dir, "data_adjusted.tsv.xz"))
    meta = _read_meta(os.path.join(ibd_dir, "meta.tsv"))
    X_df, y = _align_X_and_meta(X_df, meta)

    X = X_df.to_numpy(dtype=np.float32)
    feature_names = X_df.columns
    return X, y, feature_names


# ============================================================
# generate real dataset in same style as data_generation
# ============================================================

def generate_dataset(
    cfg,
    seed: int = 0,
    debugmode: bool = False,
    base_dir: str = "Datasets",
) -> Dict[str, Any]:
    """
    Return structure matching the simulation data_generation interface.

    Output keys:
        X_source, y_source, X_target, y_target,
        source_splits, target_splits
    """
    del debugmode  # unused, kept only for interface compatibility

    rng = np.random.default_rng(seed)

    X_source_full, y_source_full, feat_source = load_hmp2(base_dir=base_dir)
    X_target_full, y_target_full, feat_target = load_ibd200(base_dir=base_dir)

    # align by intersection only
    common_feats = sorted(set(feat_source).intersection(set(feat_target)))
    if len(common_feats) == 0:
        raise ValueError("No common features found between HMP2 and IBD200.")

    source_idx = pd.Index(feat_source).get_indexer(common_feats)
    target_idx = pd.Index(feat_target).get_indexer(common_feats)

    X_source_full = X_source_full[:, source_idx]
    X_target_full = X_target_full[:, target_idx]

    # optional pool subsampling to match cfg.n_source / cfg.n_target
    n_source_keep = min(int(getattr(cfg, "n_source", X_source_full.shape[0])), X_source_full.shape[0])
    n_target_keep = min(int(getattr(cfg, "n_target", X_target_full.shape[0])), X_target_full.shape[0])

    src_perm = rng.permutation(X_source_full.shape[0])[:n_source_keep]
    tgt_perm = rng.permutation(X_target_full.shape[0])[:n_target_keep]

    X_source = X_source_full[src_perm]
    y_source = y_source_full[src_perm]

    X_target = X_target_full[tgt_perm]
    y_target = y_target_full[tgt_perm]

    # splits
    source_splits = _split_by_counts(
        X=X_source,
        y=y_source,
        n_train=int(cfg.n_source_train),
        n_val=int(cfg.n_source_val),
        n_test=int(cfg.n_source_test),
        rng=rng,
    )

    target_splits = _split_by_counts(
        X=X_target,
        y=y_target,
        n_train=int(cfg.n_target_train),
        n_val=int(cfg.n_target_val),
        n_test=int(cfg.n_target_test),
        rng=rng,
    )

    return {
        "X_source": X_source,
        "y_source": y_source,
        "X_target": X_target,
        "y_target": y_target,
        "source_splits": source_splits,
        "target_splits": target_splits,
    }