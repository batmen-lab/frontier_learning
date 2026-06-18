from __future__ import annotations

from pathlib import Path
from collections import defaultdict, Counter
import pickle
import pandas as pd


# ========= 路径 =========
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "Datasets"
MIMIC_ROOT = DATA_ROOT / "mimiciv"
OUT_ROOT = DATA_ROOT / "mimiciv_retain_visitlevel_direct"

# ========= 目标 ICU =========
CAREUNIT_TO_SHORT = {
    "Medical Intensive Care Unit (MICU)": "MICU",
    "Cardiac Vascular Intensive Care Unit (CVICU)": "CVICU",
    "Surgical Intensive Care Unit (SICU)": "SICU",
    "Coronary Care Unit (CCU)": "CCU",
    "Trauma SICU (TSICU)": "TSICU",
}

VALID_CAREUNITS = list(CAREUNIT_TO_SHORT.keys())

# RETAIN 本身不要求 >=2；这里先放宽到 1
MIN_PREFIX_LEN = 2


def find_mimic_base(root: Path) -> Path:
    if (root / "hosp").exists() and (root / "icu").exists():
        return root
    for p in root.rglob("*"):
        if p.is_dir() and (p / "hosp").exists() and (p / "icu").exists():
            return p
    raise FileNotFoundError(f"Could not find MIMIC-IV base under {root}")


def convert_to_icd(dx_code: str, icd_version: int) -> str:
    dx_code = str(dx_code).strip()
    if dx_code == "" or dx_code.lower() == "nan":
        return ""

    if icd_version == 9:
        if dx_code.startswith("E"):
            if len(dx_code) > 4:
                return "D_" + dx_code[:4] + "." + dx_code[4:]
            return "D_" + dx_code
        else:
            if len(dx_code) > 3:
                return "D_" + dx_code[:3] + "." + dx_code[3:]
            return "D_" + dx_code
    else:
        return "D10_" + dx_code


def convert_to_3digit_like(dx_code: str, icd_version: int) -> str:
    dx_code = str(dx_code).strip()
    if dx_code == "" or dx_code.lower() == "nan":
        return ""

    if icd_version == 9:
        if dx_code.startswith("E"):
            return "D_" + dx_code[:4]
        return "D_" + dx_code[:3]
    else:
        return "D10_" + dx_code[:3]


def save_pickle(obj, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def main() -> None:
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("MIMIC_ROOT:", MIMIC_ROOT)
    print("OUT_ROOT:", OUT_ROOT)
    print("MIN_PREFIX_LEN:", MIN_PREFIX_LEN)

    base_dir = find_mimic_base(MIMIC_ROOT)
    hosp_dir = base_dir / "hosp"
    icu_dir = base_dir / "icu"

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("\nLoading raw MIMIC-IV tables ...")
    admissions = pd.read_csv(hosp_dir / "admissions.csv.gz")
    diagnoses = pd.read_csv(hosp_dir / "diagnoses_icd.csv.gz")
    icustays = pd.read_csv(
        icu_dir / "icustays.csv.gz",
        usecols=["subject_id", "hadm_id", "stay_id", "first_careunit", "intime"]
    )

    # ========= 基础清洗 =========
    admissions = admissions[admissions["subject_id"].notna() & admissions["hadm_id"].notna()].copy()
    diagnoses = diagnoses[diagnoses["hadm_id"].notna()].copy()
    icustays = icustays[
        icustays["subject_id"].notna() &
        icustays["hadm_id"].notna() &
        icustays["stay_id"].notna() &
        icustays["first_careunit"].notna()
    ].copy()

    admissions["subject_id"] = admissions["subject_id"].astype(int)
    admissions["hadm_id"] = admissions["hadm_id"].astype(int)
    diagnoses["hadm_id"] = diagnoses["hadm_id"].astype(int)
    icustays["subject_id"] = icustays["subject_id"].astype(int)
    icustays["hadm_id"] = icustays["hadm_id"].astype(int)
    icustays["stay_id"] = icustays["stay_id"].astype(int)

    admissions["admittime"] = pd.to_datetime(admissions["admittime"], errors="coerce")
    icustays["intime"] = pd.to_datetime(icustays["intime"], errors="coerce")

    print(f"admissions: {admissions.shape}")
    print(f"diagnoses_icd: {diagnoses.shape}")
    print(f"icustays: {icustays.shape}")

    # ========= 只保留目标 ICU 域 =========
    icustays = icustays[icustays["first_careunit"].isin(VALID_CAREUNITS)].copy()
    print("\nICU counts after filtering:")
    print(icustays["first_careunit"].value_counts().to_string())

    # ========= hadm -> dx list =========
    print("\nBuilding hadm_id -> diagnosis list ...")
    hadm_dx_map = defaultdict(list)
    hadm_dx_map_3digit = defaultdict(list)

    for row in diagnoses[["hadm_id", "icd_code", "icd_version"]].itertuples(index=False):
        hadm_id = int(row.hadm_id)
        code = convert_to_icd(row.icd_code, int(row.icd_version))
        code3 = convert_to_3digit_like(row.icd_code, int(row.icd_version))
        if code:
            hadm_dx_map[hadm_id].append(code)
        if code3:
            hadm_dx_map_3digit[hadm_id].append(code3)

    print(f"#hadm with dx: {len(hadm_dx_map)}")

    # ========= subject -> sorted admissions =========
    print("Building subject_id -> sorted admissions ...")
    adm_small = admissions[["subject_id", "hadm_id", "admittime", "hospital_expire_flag"]].copy()
    adm_small = adm_small.sort_values(["subject_id", "admittime", "hadm_id"])

    subject_adm_map = defaultdict(list)
    hadm_date_map = {}
    hadm_label_map = {}

    for row in adm_small.itertuples(index=False):
        subject_id = int(row.subject_id)
        hadm_id = int(row.hadm_id)

        subject_adm_map[subject_id].append(hadm_id)
        hadm_date_map[hadm_id] = row.admittime

        if pd.isna(row.hospital_expire_flag):
            hadm_label_map[hadm_id] = None
        else:
            hadm_label_map[hadm_id] = int(float(row.hospital_expire_flag))

    print(f"#subjects with admissions: {len(subject_adm_map)}")

    # ========= 分 domain 构造样本 =========
    global_summary = []

    for full_name, short_name in CAREUNIT_TO_SHORT.items():
        print(f"\n===== Processing {short_name} =====")
        out_dir = OUT_ROOT / short_name
        out_dir.mkdir(parents=True, exist_ok=True)

        icu_sub = icustays[icustays["first_careunit"] == full_name].copy()
        print(f"#raw icustays in domain: {len(icu_sub)}")

        samples_pids = []
        samples_dates = []
        samples_seqs_str = []
        samples_seqs_3digit_str = []
        samples_labels = []
        samples_stay_ids = []
        samples_hadm_ids = []

        total_stays = 0
        skip_no_label = 0
        skip_no_patient_adms = 0
        skip_hadm_not_in_patient_adms = 0
        skip_prefix_too_short_before_dx = 0
        skip_prefix_too_short_after_dx = 0
        kept_samples = 0

        debug_examples = []

        for row in icu_sub[["stay_id", "subject_id", "hadm_id"]].itertuples(index=False):
            total_stays += 1

            stay_id = int(row.stay_id)
            subject_id = int(row.subject_id)
            current_hadm_id = int(row.hadm_id)

            y = hadm_label_map.get(current_hadm_id, None)
            if y is None:
                skip_no_label += 1
                continue

            patient_adms = subject_adm_map.get(subject_id, [])
            if len(patient_adms) == 0:
                skip_no_patient_adms += 1
                continue

            if current_hadm_id not in patient_adms:
                skip_hadm_not_in_patient_adms += 1
                continue

            current_idx = patient_adms.index(current_hadm_id)
            prefix_hadm_ids = patient_adms[: current_idx + 1]

            if len(prefix_hadm_ids) < MIN_PREFIX_LEN:
                skip_prefix_too_short_before_dx += 1
                continue

            seq_dates = []
            seq_visits = []
            seq_visits_3digit = []

            for hadm_id in prefix_hadm_ids:
                hadm_id = int(hadm_id)
                if hadm_id not in hadm_dx_map:
                    continue

                seq_dates.append(hadm_date_map[hadm_id])
                seq_visits.append(hadm_dx_map[hadm_id])

                visit3 = hadm_dx_map_3digit.get(hadm_id, [])
                seq_visits_3digit.append(list(set(visit3)))

            if len(seq_visits) < MIN_PREFIX_LEN:
                skip_prefix_too_short_after_dx += 1
                continue

            kept_samples += 1

            if len(debug_examples) < 5:
                debug_examples.append(
                    {
                        "stay_id": stay_id,
                        "subject_id": subject_id,
                        "current_hadm_id": current_hadm_id,
                        "raw_prefix_len": len(prefix_hadm_ids),
                        "valid_prefix_len": len(seq_visits),
                        "label": y,
                    }
                )

            samples_pids.append(subject_id)
            samples_dates.append(seq_dates)
            samples_seqs_str.append(seq_visits)
            samples_seqs_3digit_str.append(seq_visits_3digit)
            samples_labels.append(y)
            samples_stay_ids.append(stay_id)
            samples_hadm_ids.append(current_hadm_id)

        print("Debug counts:")
        print(f"  total_stays: {total_stays}")
        print(f"  skip_no_label: {skip_no_label}")
        print(f"  skip_no_patient_adms: {skip_no_patient_adms}")
        print(f"  skip_hadm_not_in_patient_adms: {skip_hadm_not_in_patient_adms}")
        print(f"  skip_prefix_too_short_before_dx: {skip_prefix_too_short_before_dx}")
        print(f"  skip_prefix_too_short_after_dx: {skip_prefix_too_short_after_dx}")
        print(f"  kept_samples: {kept_samples}")

        if debug_examples:
            print("First kept examples:")
            for ex in debug_examples:
                print(" ", ex)

        # ========= string codes -> int codes =========
        types = {}
        new_seqs = []
        for patient_seq in samples_seqs_str:
            new_patient = []
            for visit in patient_seq:
                new_visit = []
                for code in visit:
                    if code not in types:
                        types[code] = len(types)
                    new_visit.append(types[code])
                new_patient.append(new_visit)
            new_seqs.append(new_patient)

        types_3digit = {}
        new_seqs_3digit = []
        for patient_seq in samples_seqs_3digit_str:
            new_patient = []
            for visit in patient_seq:
                new_visit = []
                for code in visit:
                    if code not in types_3digit:
                        types_3digit[code] = len(types_3digit)
                    new_visit.append(types_3digit[code])
                new_patient.append(new_visit)
            new_seqs_3digit.append(new_patient)

        # ========= save =========
        prefix = out_dir / "retain_visitlevel"
        save_pickle(samples_pids, Path(str(prefix) + ".pids"))
        save_pickle(samples_dates, Path(str(prefix) + ".dates"))
        save_pickle(new_seqs, Path(str(prefix) + ".seqs"))
        save_pickle(types, Path(str(prefix) + ".types"))
        save_pickle(samples_labels, Path(str(prefix) + ".labels"))
        save_pickle(samples_stay_ids, Path(str(prefix) + ".stay_ids"))
        save_pickle(samples_hadm_ids, Path(str(prefix) + ".hadm_ids"))
        save_pickle(new_seqs_3digit, Path(str(prefix) + ".3digitICD.seqs"))
        save_pickle(types_3digit, Path(str(prefix) + ".3digitICD.types"))

        pos_rate = float(sum(samples_labels) / len(samples_labels)) if len(samples_labels) > 0 else float("nan")
        avg_prefix_len = (
            float(pd.Series([len(x) for x in new_seqs]).mean()) if len(new_seqs) > 0 else float("nan")
        )

        print("Sanity:")
        print(f"  #samples: {len(samples_labels)}")
        print(f"  #unique patients: {len(set(samples_pids))}")
        print(f"  #unique stays: {len(set(samples_stay_ids))}")
        print(f"  #unique hadm_ids: {len(set(samples_hadm_ids))}")
        print(f"  #types(full): {len(types)}")
        print(f"  #types(3digit-like): {len(types_3digit)}")
        print(f"  positive rate: {pos_rate:.4f}" if len(samples_labels) > 0 else "  positive rate: nan")
        print(f"  avg prefix len: {avg_prefix_len:.3f}" if len(new_seqs) > 0 else "  avg prefix len: nan")

        global_summary.append(
            {
                "domain": short_name,
                "n_raw_icustays": len(icu_sub),
                "n_samples": len(samples_labels),
                "n_unique_patients": len(set(samples_pids)),
                "positive_rate": pos_rate,
                "avg_prefix_len": avg_prefix_len,
            }
        )

    summary_df = pd.DataFrame(global_summary)
    summary_df.to_csv(OUT_ROOT / "summary.csv", index=False)

    print("\n===== Final summary =====")
    print(summary_df.to_string(index=False))
    print(f"\nSaved to: {OUT_ROOT}")


if __name__ == "__main__":
    main()