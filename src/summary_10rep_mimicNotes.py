from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


RESULT_ROOT = Path("results_rep_mimicNotes")

rows = []

# =========================================================
# Load results
# =========================================================
for seed_dir in sorted(
    RESULT_ROOT.glob("seed_*"),
    key=lambda p: int(p.name.split("_")[1]),
):
    seed = int(seed_dir.name.split("_")[1])

    result_path = (
        seed_dir
        / "ensemble"
        / "neuronensemble_results.json"
    )

    if not result_path.exists():
        print(f"[WARN] missing: {result_path}")
        continue

    with open(result_path, "r") as f:
        res = json.load(f)

    # =====================================================
    # Individual models
    # =====================================================
    individual = res.get("individual_models", {})

    for model_name, model_res in individual.items():
        test = model_res["test"]

        rows.append({
            "seed": seed,
            "method": model_name,
            "split": "test",
            "auroc": test["auroc"],
            "auprc": test["auprc"],
            "acc": test["acc"],
            "f1": test["f1"],
        })

    # =====================================================
    # Ensemble
    # =====================================================
    test = res["ensemble"]["test"]

    rows.append({
        "seed": seed,
        "method": "NeuronEnsemble",
        "split": "test",
        "auroc": test["auroc"],
        "auprc": test["auprc"],
        "acc": test["acc"],
        "f1": test["f1"],
    })


# =========================================================
# Build dataframe
# =========================================================
df = pd.DataFrame(rows)

print("\n===== Per-seed method results =====")

print(
    df.sort_values(["method", "seed"])
    .to_string(index=False)
)

# =========================================================
# Summary statistics
# =========================================================
summary = (
    df.groupby("method")[["auroc", "auprc", "acc", "f1"]]
    .agg(["mean", "std"])
)

summary.columns = [
    "_".join(col).rstrip("_")
    for col in summary.columns
]

summary = summary.reset_index()

print("\n===== Mean / std by method =====")
print(summary)


# =========================================================
# Save csv files
# =========================================================
df.to_csv(
    RESULT_ROOT / "per_seed_all_methods.csv",
    index=False,
)

summary.to_csv(
    RESULT_ROOT / "summary_all_methods.csv",
    index=False,
)

print("\nSaved:")
print(RESULT_ROOT / "per_seed_all_methods.csv")
print(RESULT_ROOT / "summary_all_methods.csv")


# =========================================================
# Plot function
# =========================================================
# =========================================================
# Plot function
# =========================================================
# =========================================================
# Plot function
# =========================================================
def plot_auprc_bar(summary_df, out_dir):

    # =====================================================
    # Global style
    # =====================================================
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    # =====================================================
    # Method order
    # =====================================================
    method_order = [
        "MICU_to_CVICU_finetune",
        "SICU_zeroshot",
        "CCU_zeroshot",
        "CVICU_direct",
        "NeuronEnsemble",
    ]

    # =====================================================
    # Method labels
    # =====================================================
    method_labels = {
        "MICU_to_CVICU_finetune": "Finetune\nMICU",
        "SICU_zeroshot": "SICU\nZeroshot",
        "CCU_zeroshot": "CCU\nZeroshot",
        "CVICU_direct": "Direct\nCVICU",
        "NeuronEnsemble": "Neuron\nEnsemble",
    }

    # =====================================================
    # Colors
    # =====================================================
    method_colors = {
        "MICU_to_CVICU_finetune": "#6F97B7",
        "SICU_zeroshot": "#8FB6C9",
        "CCU_zeroshot": "#4F7EA5",
        "CVICU_direct": "#355E84",
        "NeuronEnsemble": "#CDAA2C",
    }

    # =====================================================
    # Reorder dataframe
    # =====================================================
    sub = (
        summary_df[
            summary_df["method"].isin(method_order)
        ]
        .set_index("method")
        .loc[method_order]
        .reset_index()
    )

    means = sub["auprc_mean"].values

    x = np.arange(len(sub))

    # =====================================================
    # Figure size
    # =====================================================
    plt.figure(figsize=(10, 8))

    # =====================================================
    # Bar plot
    # =====================================================
    bars = plt.bar(
        x,
        means,
        width=0.65,
        color=[method_colors[m] for m in sub["method"]],
    )

    # =====================================================
    # Numbers on bars
    # =====================================================
    for bar, val in zip(bars, means):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.002,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=24,
            fontweight="bold",
        )

    # =====================================================
    # X axis
    # =====================================================
    plt.xticks(
        x,
        [method_labels[m] for m in sub["method"]],
        fontsize=24,
        rotation=0,
    )

    # =====================================================
    # Y axis
    # =====================================================
    plt.yticks(fontsize=24)

    plt.ylabel(
        "AUPRC",
        fontsize=24,
    )

    # =====================================================
    # Y range
    # =====================================================
    plt.ylim(0.5, 0.72)

    # =====================================================
    # Grid
    # =====================================================
    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    # =====================================================
    # Tight layout
    # =====================================================
    plt.tight_layout()

    # =====================================================
    # Save paths
    # =====================================================
    png_path = out_dir / "auprc_barplot.png"
    pdf_path = out_dir / "auprc_barplot.pdf"

    # =====================================================
    # Save figures
    # =====================================================
    plt.savefig(
        png_path,
        dpi=300,
    )

    plt.savefig(
        pdf_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"saved: {png_path}")
    print(f"saved: {pdf_path}")

# =========================================================
# Plot
# =========================================================
plot_auprc_bar(summary, RESULT_ROOT)