from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "Datasets"

MIMIC_ROOT = DATA_ROOT / "mimiciv"
NOTE_ROOT = DATA_ROOT / "mimic-iv-note" / "2.2" / "note"
OUT_ROOT = DATA_ROOT / "mimiciv_icu_domains_with_notes"


CAREUNIT_TO_SHORT = {
    "Medical Intensive Care Unit (MICU)": "MICU",
    "Cardiac Vascular Intensive Care Unit (CVICU)": "CVICU",
    "Surgical Intensive Care Unit (SICU)": "SICU",
    "Coronary Care Unit (CCU)": "CCU",
    "Trauma SICU (TSICU)": "TSICU",
}

VALID_CAREUNITS = list(CAREUNIT_TO_SHORT.keys())


NOTE_FILES = [
    "discharge.csv.gz",
    "radiology.csv.gz",
]


def find_mimic_base(root: Path) -> Path:
    if (root / "hosp").exists() and (root / "icu").exists():
        return root

    for p in root.rglob("*"):
        if p.is_dir() and (p / "hosp").exists() and (p / "icu").exists():
            return p

    raise FileNotFoundError(f"Could not find MIMIC-IV base under {root}")


def load_notes(note_root: Path) -> pd.DataFrame:
    all_notes = []

    for fname in NOTE_FILES:
        path = note_root / fname

        if not path.exists():
            print(f"[WARN] note file not found, skip: {path}")
            continue

        print(f"Loading note file: {path}")

        df = pd.read_csv(
            path,
            compression="gzip",
            usecols=lambda c: c in [
                "note_id",
                "subject_id",
                "hadm_id",
                "charttime",
                "storetime",
                "text",
            ],
        )

        df["note_source"] = fname

        if "hadm_id" in df.columns:
            df = df[df["hadm_id"].notna()].copy()
            df["hadm_id"] = df["hadm_id"].astype(int)

        if "subject_id" in df.columns:
            df = df[df["subject_id"].notna()].copy()
            df["subject_id"] = df["subject_id"].astype(int)

        all_notes.append(df)

    if len(all_notes) == 0:
        raise FileNotFoundError(f"No note files loaded from {note_root}")

    notes = pd.concat(all_notes, axis=0, ignore_index=True)

    print("\n===== Notes summary =====")
    print(f"total note rows:      {len(notes)}")
    print(f"unique subject_id:    {notes['subject_id'].nunique()}")
    print(f"unique hadm_id:       {notes['hadm_id'].nunique()}")
    print("note source counts:")
    print(notes["note_source"].value_counts().to_string())

    return notes


def main() -> None:
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("MIMIC_ROOT:", MIMIC_ROOT)
    print("NOTE_ROOT:", NOTE_ROOT)
    print("OUT_ROOT:", OUT_ROOT)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    base_dir = find_mimic_base(MIMIC_ROOT)
    hosp_dir = base_dir / "hosp"
    icu_dir = base_dir / "icu"

    print("\nUsing MIMIC base:", base_dir)

    print("\nLoading MIMIC-IV structured tables ...")

    icustays = pd.read_csv(
        icu_dir / "icustays.csv.gz",
        compression="gzip",
        usecols=[
            "subject_id",
            "hadm_id",
            "stay_id",
            "first_careunit",
            "last_careunit",
            "intime",
            "outtime",
            "los",
        ],
        parse_dates=["intime", "outtime"],
    )

    admissions = pd.read_csv(
        hosp_dir / "admissions.csv.gz",
        compression="gzip",
    )

    patients = pd.read_csv(
        hosp_dir / "patients.csv.gz",
        compression="gzip",
    )

    diagnoses = pd.read_csv(
        hosp_dir / "diagnoses_icd.csv.gz",
        compression="gzip",
    )

    print("\n===== Raw table shapes =====")
    print("icustays:", icustays.shape)
    print("admissions:", admissions.shape)
    print("patients:", patients.shape)
    print("diagnoses_icd:", diagnoses.shape)

    # ======================================================
    # 自定义清洗：删除关键 ID 缺失的 ICU stay
    # ======================================================
    icustays = icustays[
        icustays["subject_id"].notna()
        & icustays["hadm_id"].notna()
        & icustays["stay_id"].notna()
        & icustays["first_careunit"].notna()
    ].copy()

    icustays["subject_id"] = icustays["subject_id"].astype(int)
    icustays["hadm_id"] = icustays["hadm_id"].astype(int)
    icustays["stay_id"] = icustays["stay_id"].astype(int)

    admissions = admissions[
        admissions["subject_id"].notna()
        & admissions["hadm_id"].notna()
    ].copy()
    admissions["subject_id"] = admissions["subject_id"].astype(int)
    admissions["hadm_id"] = admissions["hadm_id"].astype(int)

    patients = patients[patients["subject_id"].notna()].copy()
    patients["subject_id"] = patients["subject_id"].astype(int)

    diagnoses = diagnoses[diagnoses["hadm_id"].notna()].copy()
    diagnoses["hadm_id"] = diagnoses["hadm_id"].astype(int)

    # ======================================================
    # 只保留五个 ICU domain
    # ======================================================
    icustays = icustays[icustays["first_careunit"].isin(VALID_CAREUNITS)].copy()

    print("\n===== ICU domain counts after filtering =====")
    print(icustays["first_careunit"].value_counts().to_string())

    # ======================================================
    # Load notes
    # ======================================================
    notes = load_notes(NOTE_ROOT)

    note_hadm_set = set(notes["hadm_id"].dropna().astype(int).unique())
    note_subject_set = set(notes["subject_id"].dropna().astype(int).unique())

    note_count_by_hadm = (
        notes.groupby("hadm_id")
        .size()
        .rename("n_notes")
        .reset_index()
    )

    note_source_count_by_hadm = (
        notes.groupby(["hadm_id", "note_source"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    # ======================================================
    # Process each domain
    # ======================================================
    all_summaries: List[Dict[str, object]] = []

    for full_name, short_name in CAREUNIT_TO_SHORT.items():
        print(f"\n===== Processing {short_name} =====")

        out_dir = OUT_ROOT / short_name
        out_dir.mkdir(parents=True, exist_ok=True)

        domain_icu = icustays[icustays["first_careunit"] == full_name].copy()

        domain_hadm_ids = set(domain_icu["hadm_id"].unique())
        domain_subject_ids = set(domain_icu["subject_id"].unique())

        domain_adm = admissions[admissions["hadm_id"].isin(domain_hadm_ids)].copy()
        domain_pat = patients[patients["subject_id"].isin(domain_subject_ids)].copy()
        domain_dx = diagnoses[diagnoses["hadm_id"].isin(domain_hadm_ids)].copy()

        # note matching
        domain_icu["has_note_by_hadm"] = domain_icu["hadm_id"].isin(note_hadm_set)
        domain_icu["has_note_by_subject"] = domain_icu["subject_id"].isin(note_subject_set)

        domain_icu_with_notes = domain_icu[domain_icu["has_note_by_hadm"]].copy()

        domain_icu = domain_icu.merge(
            note_count_by_hadm,
            on="hadm_id",
            how="left",
        )
        domain_icu["n_notes"] = domain_icu["n_notes"].fillna(0).astype(int)

        domain_icu = domain_icu.merge(
            note_source_count_by_hadm,
            on="hadm_id",
            how="left",
        )

        for fname in NOTE_FILES:
            if fname in domain_icu.columns:
                domain_icu[fname] = domain_icu[fname].fillna(0).astype(int)

        # matched note rows for this domain
        domain_notes = notes[notes["hadm_id"].isin(domain_hadm_ids)].copy()

        n_total = len(domain_icu)
        n_note_hadm_match = int(domain_icu["has_note_by_hadm"].sum())
        n_note_subject_match = int(domain_icu["has_note_by_subject"].sum())

        positive_rate = None
        if "hospital_expire_flag" in domain_adm.columns and len(domain_adm) > 0:
            positive_rate = float(domain_adm["hospital_expire_flag"].mean())

        summary = {
            "domain": short_name,
            "careunit": full_name,

            "n_icustays": n_total,
            "n_unique_stay_id": int(domain_icu["stay_id"].nunique()),
            "n_unique_hadm_id": int(domain_icu["hadm_id"].nunique()),
            "n_unique_subject_id": int(domain_icu["subject_id"].nunique()),

            "n_admissions": len(domain_adm),
            "n_patients": len(domain_pat),
            "n_diagnosis_rows": len(domain_dx),
            "n_hadm_with_diagnosis": int(domain_dx["hadm_id"].nunique()),

            "n_note_rows": len(domain_notes),
            "n_hadm_with_notes": int(domain_notes["hadm_id"].nunique()),

            "n_samples_matched_by_hadm": n_note_hadm_match,
            "n_samples_matched_by_subject": n_note_subject_match,
            "hadm_note_match_rate": n_note_hadm_match / n_total if n_total > 0 else float("nan"),
            "subject_note_match_rate": n_note_subject_match / n_total if n_total > 0 else float("nan"),

            "n_samples_after_note_match": len(domain_icu_with_notes),
            "positive_rate_hospital_expire_flag": positive_rate,

            "los_mean": float(domain_icu["los"].mean()) if "los" in domain_icu.columns else float("nan"),
            "los_median": float(domain_icu["los"].median()) if "los" in domain_icu.columns else float("nan"),
        }

        all_summaries.append(summary)

        print(f"n_icustays:                  {summary['n_icustays']}")
        print(f"n_unique_hadm_id:            {summary['n_unique_hadm_id']}")
        print(f"n_unique_subject_id:         {summary['n_unique_subject_id']}")
        print(f"n_admissions:                {summary['n_admissions']}")
        print(f"n_patients:                  {summary['n_patients']}")
        print(f"n_diagnosis_rows:            {summary['n_diagnosis_rows']}")
        print(f"n_note_rows:                 {summary['n_note_rows']}")
        print(f"n_hadm_with_notes:           {summary['n_hadm_with_notes']}")
        print(f"n_samples_after_note_match:  {summary['n_samples_after_note_match']}")
        print(f"hadm_note_match_rate:        {summary['hadm_note_match_rate']:.4f}")

        # save domain files
        domain_icu.to_csv(out_dir / "icustays_with_note_match.csv.gz", index=False, compression="gzip")
        domain_icu_with_notes.to_csv(out_dir / "icustays_matched_notes.csv.gz", index=False, compression="gzip")
        domain_adm.to_csv(out_dir / "admissions.csv.gz", index=False, compression="gzip")
        domain_pat.to_csv(out_dir / "patients.csv.gz", index=False, compression="gzip")
        domain_dx.to_csv(out_dir / "diagnoses_icd.csv.gz", index=False, compression="gzip")
        domain_notes.to_csv(out_dir / "notes.csv.gz", index=False, compression="gzip")

        pd.DataFrame([summary]).to_csv(out_dir / "domain_summary.csv", index=False)

    summary_df = pd.DataFrame(all_summaries)
    summary_df = summary_df.sort_values("n_icustays", ascending=False)

    summary_path = OUT_ROOT / "domain_note_match_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\n===== FINAL SUMMARY =====")
    print(
        summary_df[
            [
                "domain",
                "n_icustays",
                "n_unique_hadm_id",
                "n_unique_subject_id",
                "n_admissions",
                "n_patients",
                "n_diagnosis_rows",
                "n_note_rows",
                "n_hadm_with_notes",
                "n_samples_after_note_match",
                "hadm_note_match_rate",
                "los_mean",
                "los_median",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved to: {OUT_ROOT}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()