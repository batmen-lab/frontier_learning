from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


METHODS = [
    "source_zeroshot",
    "target_direct",
    "target_finetune",
    "neuron_ensemble",
]

METHOD_LABELS = {
    "source_zeroshot": "Zeroshot",
    "target_direct": "Direct",
    "target_finetune": "Finetune",
    "neuron_ensemble": "Neuron Ensemble",
}

METHOD_COLORS = {
    "source_zeroshot": "#4C72B0",
    "target_direct": "#55A868",
    "target_finetune": "#C44E52",
    "neuron_ensemble": "#8172B2",
}

METRICS = [
    "mse",
    "rmse",
    "mae",
    "r2",
]


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--results_root",
        type=str,
        default="results_rep",
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(range(10)),
    )

    parser.add_argument(
        "--shared_ns",
        type=int,
        nargs="+",
        default=[0, 10, 20, 30],
    )

    parser.add_argument(
        "--split",
        type=str,
        default="target_test",
        choices=["target_train", "target_val", "target_test"],
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default="results_rep_summary",
    )

    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def collect_rows(args) -> List[Dict[str, Any]]:
    results_root = Path(args.results_root)

    rows = []

    for seed in args.seeds:
        rep_dir = results_root / f"rep_{seed}"

        for shared_n in args.shared_ns:
            path = rep_dir / f"mlp_neuronensemble_results_shared{shared_n}.json"

            if not path.exists():
                print(f"[warning] missing file: {path}")
                continue

            obj = load_json(path)

            for method in METHODS:
                if method not in obj[args.split]:
                    print(f"[warning] missing method={method} in {path}")
                    continue

                metric_dict = obj[args.split][method]

                row = {
                    "seed": int(seed),
                    "shared_n": int(shared_n),
                    "method": method,
                    "result_path": str(path),
                }

                for metric in METRICS:
                    row[metric] = float(metric_dict[metric])

                rows.append(row)

    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["shared_n", "method"]

    summary = (
        df.groupby(group_cols)[METRICS]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.columns = [
        "_".join(col).rstrip("_") if isinstance(col, tuple) else col
        for col in summary.columns
    ]

    return summary


def make_wide_summary(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for shared_n in sorted(summary["shared_n"].unique()):
        sub = summary[summary["shared_n"] == shared_n]

        row = {"shared_n": int(shared_n)}

        for _, r in sub.iterrows():
            method = r["method"]

            for metric in METRICS:
                mean_col = f"{metric}_mean"
                std_col = f"{metric}_std"

                row[f"{method}_{metric}_mean"] = r[mean_col]
                row[f"{method}_{metric}_std"] = r[std_col]
                row[f"{method}_{metric}_mean_std"] = (
                    f"{r[mean_col]:.6f} ± {r[std_col]:.6f}"
                )

        rows.append(row)

    return pd.DataFrame(rows)

def plot_mse_bar(summary: pd.DataFrame, out_dir: Path):
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    method_colors = {
        "source_zeroshot": "#7FA9C9",      # light steel blue
        "target_direct": "#5F8FB5",        # medium muted blue
        "target_finetune": "#3F6F97",      # dark steel blue
        "neuron_ensemble": "#D4B13D",      # mustard yellow
    }

    plt.figure(figsize=(10, 6))

    shared_ns = sorted(summary["shared_n"].unique())
    x = np.arange(len(shared_ns))

    n_methods = len(METHODS)
    width = 0.16
    gap = 0.010

    for i, method in enumerate(METHODS):
        sub = summary[summary["method"] == method].sort_values("shared_n")

        means = sub["mse_mean"].values
        stds = sub["mse_std"].values

        offset = (i - (n_methods - 1) / 2) * (width + gap)

        bars = plt.bar(
            x + offset,
            means,
            width=width,
            label=METHOD_LABELS[method],
            color=method_colors[method],
            
        )

        for bar, val in zip(bars, means):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=14,
                fontweight="bold",
            )

    plt.xticks(x, [str(v) for v in shared_ns], fontsize=24)
    plt.xlabel("Shared Dimensions", fontsize=24)
    plt.ylabel("MSE", fontsize=24)
    plt.ylim(0,0.95)
    plt.yticks(fontsize=24)
    plt.title("Transfer Learning Performance", fontsize=20)

    plt.legend(fontsize=20, frameon=False)
    plt.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()

    png_path = out_dir / "mse_barplot.png"
    pdf_path = out_dir / "mse_barplot.pdf"

    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"MSE barplot saved to: {png_path}")
    print(f"MSE barplot PDF saved to: {pdf_path}")

def main():
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = collect_rows(args)

    if len(rows) == 0:
        raise RuntimeError("No valid result rows found.")

    df = pd.DataFrame(rows)

    raw_path = out_dir / f"raw_{args.split}.csv"
    df.to_csv(raw_path, index=False)

    summary = summarize(df)

    summary_path = out_dir / f"summary_long_{args.split}.csv"
    summary.to_csv(summary_path, index=False)

    wide = make_wide_summary(summary)

    wide_path = out_dir / f"summary_wide_{args.split}.csv"
    wide.to_csv(wide_path, index=False)

    plot_mse_bar(summary, out_dir)

    print("=" * 80)
    print("Aggregation finished")
    print("=" * 80)

    print(f"Raw rows saved to:      {raw_path}")
    print(f"Long summary saved to:  {summary_path}")
    print(f"Wide summary saved to:  {wide_path}")

    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()