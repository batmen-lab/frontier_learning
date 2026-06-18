from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# Paths
# =========================================================
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--result_root",
        type=str,
        default=str(PROJECT_ROOT / "visda_painting_10seed_results"),
        help="Root folder containing seed_*/summary_results.csv",
    )

    parser.add_argument(
        "--plot_name",
        type=str,
        default="visda_painting_acc_barplot",
    )

    return parser.parse_args()


def load_results(result_root: Path) -> pd.DataFrame:
    rows = []

    # =====================================================
    # Load results
    # =====================================================
    for seed_dir in sorted(
        result_root.glob("seed_*"),
        key=lambda p: int(p.name.split("_")[1]),
    ):
        seed = int(seed_dir.name.split("_")[1])

        result_path = seed_dir / "summary_results.csv"

        if not result_path.exists():
            print(f"[WARN] missing: {result_path}")
            continue

        df_seed = pd.read_csv(result_path)

        if "method" not in df_seed.columns or "test_acc" not in df_seed.columns:
            print(f"[WARN] invalid columns: {result_path}")
            continue

        for _, r in df_seed.iterrows():
            rows.append({
                "seed": seed,
                "method": str(r["method"]),
                "split": "test",
                "acc": float(r["test_acc"]),
            })

    if len(rows) == 0:
        raise RuntimeError(f"No valid results found under {result_root}")

    df = pd.DataFrame(rows)

    return df


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("method")[["acc"]]
        .agg(["mean", "std"])
    )

    summary.columns = [
        "_".join(col).rstrip("_")
        for col in summary.columns
    ]

    summary = summary.reset_index()

    return summary


def plot_acc_bar(summary_df: pd.DataFrame, out_dir: Path, plot_name: str):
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
        "painting_direct",
        "real_to_painting_finetune",
        "clipart_to_painting_finetune",
        "sketch_zeroshot",
        "ensemble_painting_direct_plus_ft",
    ]

    # =====================================================
    # Method labels
    # =====================================================
    method_labels = {
        "painting_direct": "Direct\nPainting",
        "real_to_painting_finetune": "Finetune\nReal",
        "clipart_to_painting_finetune": "Finetune\nClipart",
        "sketch_zeroshot": "Zeroshot\nSketch",
        "ensemble_painting_direct_plus_ft": "Neuron\nEnsemble",
    }

    # =====================================================
    # Colors
    # =====================================================
    method_colors = {
        "painting_direct": "#355E84",
        "real_to_painting_finetune": "#6F97B7",
        "clipart_to_painting_finetune": "#8FB6C9",
        "sketch_zeroshot": "#4F7EA5",
        "ensemble_painting_direct_plus_ft": "#CDAA2C",
    }

    # =====================================================
    # Reorder dataframe
    # =====================================================
    available_methods = set(summary_df["method"].tolist())
    valid_order = [m for m in method_order if m in available_methods]

    missing_methods = [m for m in method_order if m not in available_methods]
    if missing_methods:
        print(f"[WARN] missing methods in summary: {missing_methods}")

    sub = (
        summary_df[
            summary_df["method"].isin(valid_order)
        ]
        .set_index("method")
        .loc[valid_order]
        .reset_index()
    )

    means = sub["acc_mean"].values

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
            bar.get_height() + 0.5,
            f"{val:.2f}",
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
        "Accuracy (%)",
        fontsize=24,
    )

    # =====================================================
    # Y range
    # =====================================================
    ymin = max(0, np.floor((means.min() - 5) / 5) * 5)
    ymax = min(100, np.ceil((means.max() + 5) / 5) * 5)
    plt.ylim(ymin, ymax)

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
    png_path = out_dir / f"{plot_name}.png"
    pdf_path = out_dir / f"{plot_name}.pdf"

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


def main():
    args = parse_args()

    result_root = Path(args.result_root).resolve()

    # =========================================================
    # Load all seed results
    # =========================================================
    df = load_results(result_root)

    print("\n===== Per-seed method results =====")
    print(
        df.sort_values(["method", "seed"])
        .to_string(index=False)
    )

    # =========================================================
    # Summary statistics
    # =========================================================
    summary = build_summary(df)

    print("\n===== Mean / std by method =====")
    print(summary)

    # =========================================================
    # Save csv files
    # =========================================================
    per_seed_path = result_root / "per_seed_all_methods.csv"
    summary_path = result_root / "summary_all_methods.csv"

    df.to_csv(
        per_seed_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print("\nSaved:")
    print(per_seed_path)
    print(summary_path)

    # =========================================================
    # Plot
    # =========================================================
    plot_acc_bar(
        summary_df=summary,
        out_dir=result_root,
        plot_name=args.plot_name,
    )


if __name__ == "__main__":
    main()