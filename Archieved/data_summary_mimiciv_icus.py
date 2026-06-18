from __future__ import annotations

from pathlib import Path
from typing import Dict, List
from collections import defaultdict

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "Datasets"
MIMIC_ROOT = DATA_ROOT / "mimiciv"
OUT_ROOT = DATA_ROOT / "mimiciv_domains"


def find_mimic_base(root: Path) -> Path:
    if (root / "hosp").exists() and (root / "icu").exists():
        return root

    for p in root.rglob("*"):
        if p.is_dir() and (p / "hosp").exists() and (p / "icu").exists():
            return p

    raise FileNotFoundError(f"Could not find MIMIC base under {root}")


def safe_folder_name(careunit: str) -> str:
    mapping = {
        "Medical Intensive Care Unit (MICU)": "MICU",
        "Surgical Intensive Care Unit (SICU)": "SICU",
        "Cardiac Vascular Intensive Care Unit (CVICU)": "CVICU",
        "Coronary Care Unit (CCU)": "CCU",
        "Trauma SICU (TSICU)": "TSICU",
        "Neuro Intermediate": "NeuroIntermediate",
        "Neuro Stepdown": "NeuroStepdown",
        "Neuro Surgical Intensive Care Unit (Neuro SICU)": "NeuroSICU",
        "Medical/Surgical Intensive Care Unit (MICU/SICU)": "MICU_SICU",
    }
    if careunit in mapping:
        return mapping[careunit]

    s = careunit.replace("/", "_").replace(" ", "_")
    s = s.replace("(", "").replace(")", "")
    return s


def print_global_sanity(
    icustays: pd.DataFrame,
    admissions: pd.DataFrame,
    patients: pd.DataFrame,
    diagnoses: pd.DataFrame,
) -> None:
    print("\n===== Global sanity check =====")
    print(f"icustays shape:      {icustays.shape}")
    print(f"admissions shape:    {admissions.shape}")
    print(f"patients shape:      {patients.shape}")
    print(f"diagnoses_icd shape: {diagnoses.shape}")

    print("\nMissingness:")
    for col in ["subject_id", "hadm_id", "stay_id", "first_careunit"]:
        if col in icustays.columns:
            print(f"  icustays[{col}] missing: {int(icustays[col].isna().sum())}")

    print(f"  admissions[subject_id] missing: {int(admissions['subject_id'].isna().sum())}")
    print(f"  admissions[hadm_id] missing:    {int(admissions['hadm_id'].isna().sum())}")
    print(f"  patients[subject_id] missing:   {int(patients['subject_id'].isna().sum())}")
    print(f"  diagnoses[hadm_id] missing:     {int(diagnoses['hadm_id'].isna().sum())}")

    stay_dup = int(icustays["stay_id"].duplicated().sum())
    adm_dup = int(admissions["hadm_id"].duplicated().sum())
    pat_dup = int(patients["subject_id"].duplicated().sum())

    print("\nUniqueness:")
    print(f"  duplicated stay_id in icustays:    {stay_dup}")
    print(f"  duplicated hadm_id in admissions:  {adm_dup}")
    print(f"  duplicated subject_id in patients: {pat_dup}")

    print("\nICU counts:")
    print(icustays["first_careunit"].value_counts(dropna=False).to_string())


def estimate_retain_valid_samples(
    icu_sub: pd.DataFrame,
    adm_sub: pd.DataFrame,
    dx_sub: pd.DataFrame,
) -> Dict[str, float]:
    """
    估算这个 domain 里，最终有多少 current ICU stay 能构造出有效的
    stay-level RETAIN sample。

    规则（与后续生成脚本保持一致）：
    - sample = 当前 ICU stay
    - X = 该 subject 截至当前 hadm 的历史 admission prefix
    - 只有 prefix 中有 diagnosis 的 admission 才算有效 visit
    - 至少需要 2 次有效 visit
    - 当前 hadm 必须有 hospital_expire_flag
    """
    out: Dict[str, float] = {}

    adm_small = adm_sub[["subject_id", "hadm_id", "admittime", "hospital_expire_flag"]].copy()
    adm_small["admittime"] = pd.to_datetime(adm_small["admittime"])
    adm_small = adm_small.sort_values(["subject_id", "admittime"])

    subject_adm_map = defaultdict(list)
    hadm_label_map = {}

    for row in adm_small.itertuples(index=False):
        subject_id = int(row.subject_id)
        hadm_id = int(row.hadm_id)
        subject_adm_map[subject_id].append(hadm_id)
        hadm_label_map[hadm_id] = row.hospital_expire_flag

    hadm_with_dx = set(dx_sub["hadm_id"].dropna().unique())

    valid_sample_count = 0
    labels = []
    prefix_lens = []

    for row in icu_sub[["stay_id", "subject_id", "hadm_id"]].itertuples(index=False):
        subject_id = int(row.subject_id)
        current_hadm_id = int(row.hadm_id)

        if current_hadm_id not in hadm_label_map:
            continue
        if pd.isna(hadm_label_map[current_hadm_id]):
            continue

        patient_adms = subject_adm_map.get(subject_id, [])
        if current_hadm_id not in patient_adms:
            continue

        current_idx = patient_adms.index(current_hadm_id)
        prefix_hadm_ids = patient_adms[: current_idx + 1]

        valid_prefix = [h for h in prefix_hadm_ids if h in hadm_with_dx]

        if len(valid_prefix) < 2:
            continue

        valid_sample_count += 1
        labels.append(int(hadm_label_map[current_hadm_id]))
        prefix_lens.append(len(valid_prefix))

    out["n_valid_retain_samples"] = valid_sample_count
    out["positive_rate"] = float(sum(labels) / len(labels)) if len(labels) > 0 else float("nan")
    out["avg_prefix_len"] = float(pd.Series(prefix_lens).mean()) if len(prefix_lens) > 0 else float("nan")
    out["median_prefix_len"] = float(pd.Series(prefix_lens).median()) if len(prefix_lens) > 0 else float("nan")

    return out


def domain_sanity(
    careunit: str,
    folder_name: str,
    icu_sub: pd.DataFrame,
    adm_sub: pd.DataFrame,
    pat_sub: pd.DataFrame,
    dx_sub: pd.DataFrame,
) -> Dict[str, object]:
    summary: Dict[str, object] = {}

    summary["careunit"] = careunit
    summary["folder_name"] = folder_name
    summary["n_icustays"] = len(icu_sub)
    summary["n_admissions"] = len(adm_sub)
    summary["n_patients"] = len(pat_sub)
    summary["n_diagnoses_rows"] = len(dx_sub)
    summary["n_hadm_with_diagnosis"] = int(dx_sub["hadm_id"].nunique())

    summary["n_unique_stay_id"] = int(icu_sub["stay_id"].nunique())
    summary["n_unique_hadm_id_in_icustays"] = int(icu_sub["hadm_id"].nunique())
    summary["n_unique_subject_id_in_icustays"] = int(icu_sub["subject_id"].nunique())

    summary["missing_stay_id"] = int(icu_sub["stay_id"].isna().sum())
    summary["missing_hadm_id"] = int(icu_sub["hadm_id"].isna().sum())
    summary["missing_subject_id"] = int(icu_sub["subject_id"].isna().sum())

    summary["duplicate_stay_id"] = int(icu_sub["stay_id"].duplicated().sum())

    adm_ids = set(adm_sub["hadm_id"].dropna().unique())
    pat_ids = set(pat_sub["subject_id"].dropna().unique())
    dx_hadm_ids = set(dx_sub["hadm_id"].dropna().unique())

    icu_hadm_nonmissing = icu_sub["hadm_id"].dropna()
    icu_subject_nonmissing = icu_sub["subject_id"].dropna()

    if len(icu_hadm_nonmissing) > 0:
        hadm_match_rate = float(icu_hadm_nonmissing.isin(adm_ids).mean())
        dx_match_rate = float(icu_hadm_nonmissing.isin(dx_hadm_ids).mean())
    else:
        hadm_match_rate = float("nan")
        dx_match_rate = float("nan")

    if len(icu_subject_nonmissing) > 0:
        subject_match_rate = float(icu_subject_nonmissing.isin(pat_ids).mean())
    else:
        subject_match_rate = float("nan")

    summary["hadm_match_rate"] = hadm_match_rate
    summary["subject_match_rate"] = subject_match_rate
    summary["dx_match_rate"] = dx_match_rate

    if "los" in icu_sub.columns:
        summary["los_mean"] = float(icu_sub["los"].mean())
        summary["los_median"] = float(icu_sub["los"].median())
        summary["los_min"] = float(icu_sub["los"].min())
        summary["los_max"] = float(icu_sub["los"].max())

    retain_stats = estimate_retain_valid_samples(icu_sub, adm_sub, dx_sub)
    summary.update(retain_stats)

    return summary


def write_summary_file(out_dir: Path, summary: Dict[str, object]) -> None:
    lines: List[str] = []
    lines.append(f"careunit: {summary['careunit']}")
    lines.append(f"folder_name: {summary['folder_name']}")
    lines.append(f"n_icustays: {summary['n_icustays']}")
    lines.append(f"n_admissions: {summary['n_admissions']}")
    lines.append(f"n_patients: {summary['n_patients']}")
    lines.append(f"n_diagnoses_rows: {summary['n_diagnoses_rows']}")
    lines.append(f"n_hadm_with_diagnosis: {summary['n_hadm_with_diagnosis']}")
    lines.append(f"n_unique_stay_id: {summary['n_unique_stay_id']}")
    lines.append(f"n_unique_hadm_id_in_icustays: {summary['n_unique_hadm_id_in_icustays']}")
    lines.append(f"n_unique_subject_id_in_icustays: {summary['n_unique_subject_id_in_icustays']}")
    lines.append(f"missing_stay_id: {summary['missing_stay_id']}")
    lines.append(f"missing_hadm_id: {summary['missing_hadm_id']}")
    lines.append(f"missing_subject_id: {summary['missing_subject_id']}")
    lines.append(f"duplicate_stay_id: {summary['duplicate_stay_id']}")
    lines.append(f"hadm_match_rate: {summary['hadm_match_rate']:.6f}")
    lines.append(f"subject_match_rate: {summary['subject_match_rate']:.6f}")
    lines.append(f"dx_match_rate: {summary['dx_match_rate']:.6f}")
    lines.append(f"n_valid_retain_samples: {summary['n_valid_retain_samples']}")
    lines.append(f"positive_rate: {summary['positive_rate']:.6f}")
    lines.append(f"avg_prefix_len: {summary['avg_prefix_len']:.6f}")
    lines.append(f"median_prefix_len: {summary['median_prefix_len']:.6f}")

    if "los_mean" in summary:
        lines.append(f"los_mean: {summary['los_mean']:.6f}")
        lines.append(f"los_median: {summary['los_median']:.6f}")
        lines.append(f"los_min: {summary['los_min']:.6f}")
        lines.append(f"los_max: {summary['los_max']:.6f}")

    (out_dir / "domain_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def verify_export(out_dir: Path, expected_rows: Dict[str, int]) -> None:
    icu_file = out_dir / "icustays.csv.gz"
    adm_file = out_dir / "admissions.csv.gz"
    pat_file = out_dir / "patients.csv.gz"
    dx_file = out_dir / "diagnoses_icd.csv.gz"

    for p in [icu_file, adm_file, pat_file, dx_file]:
        if not p.exists():
            raise FileNotFoundError(f"Expected exported file not found: {p}")

    icu_reload = pd.read_csv(icu_file, usecols=["stay_id"])
    adm_reload = pd.read_csv(adm_file, usecols=["hadm_id"])
    pat_reload = pd.read_csv(pat_file, usecols=["subject_id"])
    dx_reload = pd.read_csv(dx_file, usecols=["hadm_id"])

    if len(icu_reload) != expected_rows["icustays"]:
        raise ValueError(
            f"icustays row mismatch in {out_dir}: {len(icu_reload)} != {expected_rows['icustays']}"
        )
    if len(adm_reload) != expected_rows["admissions"]:
        raise ValueError(
            f"admissions row mismatch in {out_dir}: {len(adm_reload)} != {expected_rows['admissions']}"
        )
    if len(pat_reload) != expected_rows["patients"]:
        raise ValueError(
            f"patients row mismatch in {out_dir}: {len(pat_reload)} != {expected_rows['patients']}"
        )
    if len(dx_reload) != expected_rows["diagnoses_icd"]:
        raise ValueError(
            f"diagnoses_icd row mismatch in {out_dir}: {len(dx_reload)} != {expected_rows['diagnoses_icd']}"
        )


def main() -> None:
    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"MIMIC_ROOT:   {MIMIC_ROOT}")
    print(f"OUT_ROOT:     {OUT_ROOT}")

    base_dir = find_mimic_base(MIMIC_ROOT)
    hosp_dir = base_dir / "hosp"
    icu_dir = base_dir / "icu"

    print(f"Using MIMIC base: {base_dir}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    icustays = pd.read_csv(
        icu_dir / "icustays.csv.gz",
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
    )

    admissions = pd.read_csv(hosp_dir / "admissions.csv.gz", compression="gzip")
    patients = pd.read_csv(hosp_dir / "patients.csv.gz", compression="gzip")
    diagnoses = pd.read_csv(hosp_dir / "diagnoses_icd.csv.gz", compression="gzip")

    print_global_sanity(icustays, admissions, patients, diagnoses)

    careunits = icustays["first_careunit"].dropna().unique().tolist()
    careunits = sorted(careunits)

    print("\n===== Reorganizing by ICU =====")
    all_summaries: List[Dict[str, object]] = []

    for careunit in careunits:
        folder_name = safe_folder_name(careunit)
        out_dir = OUT_ROOT / folder_name
        out_dir.mkdir(parents=True, exist_ok=True)

        icu_sub = icustays[icustays["first_careunit"] == careunit].copy()
        hadm_ids = set(icu_sub["hadm_id"].dropna().unique())
        subject_ids = set(icu_sub["subject_id"].dropna().unique())

        adm_sub = admissions[admissions["hadm_id"].isin(hadm_ids)].copy()
        pat_sub = patients[patients["subject_id"].isin(subject_ids)].copy()
        dx_sub = diagnoses[diagnoses["hadm_id"].isin(hadm_ids)].copy()

        summary = domain_sanity(
            careunit=careunit,
            folder_name=folder_name,
            icu_sub=icu_sub,
            adm_sub=adm_sub,
            pat_sub=pat_sub,
            dx_sub=dx_sub,
        )
        all_summaries.append(summary)

        print(f"\n[{folder_name}]")
        print(f"  careunit:                {careunit}")
        print(f"  n_icustays:              {summary['n_icustays']}")
        print(f"  n_admissions:            {summary['n_admissions']}")
        print(f"  n_patients:              {summary['n_patients']}")
        print(f"  n_diagnoses_rows:        {summary['n_diagnoses_rows']}")
        print(f"  duplicate_stay_id:       {summary['duplicate_stay_id']}")
        print(f"  hadm_match_rate:         {summary['hadm_match_rate']:.6f}")
        print(f"  subject_match_rate:      {summary['subject_match_rate']:.6f}")
        print(f"  dx_match_rate:           {summary['dx_match_rate']:.6f}")
        print(f"  n_valid_retain_samples:  {summary['n_valid_retain_samples']}")
        print(f"  positive_rate:           {summary['positive_rate']:.6f}")
        print(f"  avg_prefix_len:          {summary['avg_prefix_len']:.3f}")

        if summary["duplicate_stay_id"] != 0:
            print("  [WARN] duplicate stay_id found in this domain")
        if summary["hadm_match_rate"] < 1.0:
            print("  [WARN] some icustays.hadm_id are missing in exported admissions")
        if summary["subject_match_rate"] < 1.0:
            print("  [WARN] some icustays.subject_id are missing in exported patients")
        if summary["dx_match_rate"] < 1.0:
            print("  [WARN] some icustays.hadm_id do not have diagnosis rows")

        icu_sub.to_csv(out_dir / "icustays.csv.gz", index=False, compression="gzip")
        adm_sub.to_csv(out_dir / "admissions.csv.gz", index=False, compression="gzip")
        pat_sub.to_csv(out_dir / "patients.csv.gz", index=False, compression="gzip")
        dx_sub.to_csv(out_dir / "diagnoses_icd.csv.gz", index=False, compression="gzip")
        write_summary_file(out_dir, summary)

        verify_export(
            out_dir,
            expected_rows={
                "icustays": len(icu_sub),
                "admissions": len(adm_sub),
                "patients": len(pat_sub),
                "diagnoses_icd": len(dx_sub),
            },
        )

    summary_df = pd.DataFrame(all_summaries).sort_values("n_icustays", ascending=False)
    summary_csv = OUT_ROOT / "domain_summary_all.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n===== Final summary =====")
    print(
        summary_df[
            [
                "folder_name",
                "n_icustays",
                "n_admissions",
                "n_patients",
                "n_diagnoses_rows",
                "n_valid_retain_samples",
                "positive_rate",
                "avg_prefix_len",
                "duplicate_stay_id",
                "hadm_match_rate",
                "subject_match_rate",
                "dx_match_rate",
            ]
        ].to_string(index=False)
    )

    print(f"\nDone. Output saved to: {OUT_ROOT}")
    print(f"Global summary saved to: {summary_csv}")


if __name__ == "__main__":
    main()