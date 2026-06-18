from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--note_path",
        type=str,
        default="Datasets/mimic-iv-note/2.2/note/discharge.csv.gz",
    )
    parser.add_argument(
        "--admissions_path",
        type=str,
        default="Datasets/mimiciv/3.1/hosp/admissions.csv.gz",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="Datasets/mimiciv_note_mortality_discharge",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_notes", type=int, default=None)
    parser.add_argument("--val_size", type=float, default=0.15)
    parser.add_argument("--test_size", type=float, default=0.15)

    return parser.parse_args()


def print_stats(name: str, df: pd.DataFrame):
    print(f"\n===== {name} =====")
    print("shape:", df.shape)
    print("unique patients:", df["subject_id"].nunique())
    print("unique admissions:", df["hadm_id"].nunique())

    if "label" in df.columns:
        print("label counts:")
        print(df["label"].value_counts().sort_index())
        print("label ratio:")
        print(df["label"].value_counts(normalize=True).sort_index())

    if "text" in df.columns:
        print("text length mean:", df["text"].str.len().mean())
        print("text length median:", df["text"].str.len().median())


def load_notes(note_path: Path, max_notes: int | None):
    usecols = [
        "note_id",
        "subject_id",
        "hadm_id",
        "note_type",
        "note_seq",
        "charttime",
        "storetime",
        "text",
    ]

    notes = pd.read_csv(note_path, usecols=usecols, nrows=max_notes)

    # custom cleaning 1: remove notes without admission id
    notes = notes.dropna(subset=["hadm_id"])

    # custom cleaning 2: remove empty text
    notes = notes.dropna(subset=["text"])

    notes["subject_id"] = notes["subject_id"].astype(int)
    notes["hadm_id"] = notes["hadm_id"].astype(int)
    notes["text"] = notes["text"].astype(str)

    # # custom cleaning 3: keep discharge notes only
    # notes = notes[
    #     notes["note_type"].astype(str).str.lower().str.contains("discharge")
    # ]

    # custom cleaning 4: if one admission has multiple discharge notes,
    # keep the latest note_seq
    notes["note_seq"] = pd.to_numeric(notes["note_seq"], errors="coerce").fillna(0)
    notes = notes.sort_values(["subject_id", "hadm_id", "note_seq"])
    notes = notes.groupby(["subject_id", "hadm_id"], as_index=False).tail(1)

    return notes


def load_labels(admissions_path: Path):
    admissions = pd.read_csv(admissions_path)

    required = ["subject_id", "hadm_id", "hospital_expire_flag"]
    missing = [c for c in required if c not in admissions.columns]
    if missing:
        raise ValueError(f"Missing columns in admissions file: {missing}")

    admissions["subject_id"] = admissions["subject_id"].astype(int)
    admissions["hadm_id"] = admissions["hadm_id"].astype(int)
    admissions["label"] = admissions["hospital_expire_flag"].astype(int)

    keep_cols = [
        "subject_id",
        "hadm_id",
        "admittime",
        "dischtime",
        "deathtime",
        "hospital_expire_flag",
        "label",
    ]
    keep_cols = [c for c in keep_cols if c in admissions.columns]

    return admissions[keep_cols]


def split_data(df: pd.DataFrame, seed: int, val_size: float, test_size: float):
    train_val, test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["label"],
    )

    relative_val_size = val_size / (1.0 - test_size)

    train, val = train_test_split(
        train_val,
        test_size=relative_val_size,
        random_state=seed,
        stratify=train_val["label"],
    )

    return train, val, test


def main():
    args = parse_args()

    note_path = Path(args.note_path)
    admissions_path = Path(args.admissions_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("NOTE PATH:", note_path.resolve())
    print("ADMISSIONS PATH:", admissions_path.resolve())
    print("OUT DIR:", out_dir.resolve())

    print("\nLoading notes...")
    notes = load_notes(note_path, args.max_notes)
    print_stats("Notes", notes)

    print("\nLoading mortality labels...")
    labels = load_labels(admissions_path)
    print_stats("Admissions labels", labels)

    print("\nMerging notes with labels...")
    df = notes.merge(labels, on=["subject_id", "hadm_id"], how="inner")
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)

    final_cols = [
        "note_id",
        "subject_id",
        "hadm_id",
        "label",
        "text",
        "note_type",
        "note_seq",
        "charttime",
        "storetime",
        "admittime",
        "dischtime",
        "deathtime",
        "hospital_expire_flag",
    ]
    final_cols = [c for c in final_cols if c in df.columns]
    df = df[final_cols]

    print_stats("Final merged dataset", df)

    print("\nSplitting train / val / test...")
    train, val, test = split_data(
        df=df,
        seed=args.seed,
        val_size=args.val_size,
        test_size=args.test_size,
    )

    print_stats("Train", train)
    print_stats("Val", val)
    print_stats("Test", test)

    df.to_csv(out_dir / "all.csv", index=False)
    train.to_csv(out_dir / "train.csv", index=False)
    val.to_csv(out_dir / "val.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)

    print("\nSaved:")
    print(out_dir / "all.csv")
    print(out_dir / "train.csv")
    print(out_dir / "val.csv")
    print(out_dir / "test.csv")


if __name__ == "__main__":
    main()
