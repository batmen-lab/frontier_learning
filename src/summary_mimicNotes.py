from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =========================================================
# Paths and metrics
# =========================================================
RESULT_ROOT = Path("results_rep_mimicNotes")

METRICS = ["auroc", "auprc", "acc", "f1"]


# =========================================================
# Shared method configuration
# =========================================================
METHOD_LABELS = {
    "SICU_zeroshot": "Zeroshot\n(SICU)",
    "CCU_zeroshot": "Zeroshot\n(CCU)",
    "MICU_to_CVICU_finetune": "Finetune\n(MICU)",
    "CVICU_direct": "Train from Scratch\n(CVICU)",
    "FrontierLearning": "Frontier\nLearning",
}

# Blue methods follow the plotting order from light to dark.
# Frontier Learning remains gold.
METHOD_COLORS = {
    "SICU_zeroshot": "#A8C9D8",
    "CCU_zeroshot": "#7FA9C1",
    "MICU_to_CVICU_finetune": "#557F9F",
    "CVICU_direct": "#2F5878",
    "FrontierLearning": "#CDAA2C",
}

METHOD_ORDER = [
    "SICU_zeroshot",
    "CCU_zeroshot",
    "MICU_to_CVICU_finetune",
    "CVICU_direct",
    "FrontierLearning",
]

BAR_METHOD_ORDER = METHOD_ORDER
BOX_METHOD_ORDER = METHOD_ORDER


# =========================================================
# Plot style
# =========================================================
def configure_plot_style() -> None:
    """Set shared matplotlib parameters."""
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def style_axes(ax: plt.Axes) -> None:
    """Apply shared axis styling with a fully enclosed frame."""
    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=1.0,
        alpha=0.3,
    )
    ax.set_axisbelow(True)

    # Fully enclosed axes
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.0)


# =========================================================
# Result loading
# =========================================================
def extract_test_row(
    seed: int,
    method: str,
    test_result: dict,
) -> dict:
    """Convert one method's test result into a dataframe row."""
    return {
        "seed": seed,
        "method": method,
        "split": "test",
        **{
            metric: test_result[metric]
            for metric in METRICS
        },
    }


def load_results(result_root: Path) -> pd.DataFrame:
    """Load all individual-model and ensemble results."""
    rows = []

    seed_dirs = sorted(
        result_root.glob("seed_*"),
        key=lambda path: int(path.name.split("_")[1]),
    )

    for seed_dir in seed_dirs:
        seed = int(seed_dir.name.split("_")[1])

        result_path = (
            seed_dir
            / "ensemble"
            / "frontier_learning_results.json"
        )

        if not result_path.exists():
            print(f"[WARN] missing: {result_path}")
            continue

        with result_path.open("r") as file:
            result = json.load(file)

        # Individual models
        for method, method_result in result.get(
            "individual_models",
            {},
        ).items():
            rows.append(
                extract_test_row(
                    seed=seed,
                    method=method,
                    test_result=method_result["test"],
                )
            )

        # Frontier learning
        rows.append(
            extract_test_row(
                seed=seed,
                method="FrontierLearning",
                test_result=result["ensemble"]["test"],
            )
        )

    return pd.DataFrame(rows)


# =========================================================
# Summary and saving
# =========================================================
def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate mean and standard deviation for each method."""
    summary = (
        df.groupby("method")[METRICS]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    return summary.reset_index()


def print_results(
    df: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    """Print per-seed results and summary statistics."""
    print("\n===== Per-seed method results =====")
    print(
        df.sort_values(["method", "seed"])
        .to_string(index=False)
    )

    print("\n===== Mean / std by method =====")
    print(summary.to_string(index=False))


def save_results(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    result_root: Path,
) -> None:
    """Save detailed and summarized results."""
    result_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    per_seed_path = (
        result_root
        / "per_seed_all_methods.csv"
    )
    summary_path = (
        result_root
        / "summary_all_methods.csv"
    )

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
# Plot helper functions
# =========================================================
def select_methods(
    df: pd.DataFrame,
    method_order: list[str],
) -> pd.DataFrame:
    """Select and reorder methods according to method_order."""
    available_methods = set(
        df["method"].astype(str)
    )

    missing_methods = [
        method
        for method in method_order
        if method not in available_methods
    ]

    if missing_methods:
        raise ValueError(
            "The following methods are missing: "
            + ", ".join(missing_methods)
        )

    return (
        df[df["method"].isin(method_order)]
        .set_index("method")
        .loc[method_order]
        .reset_index()
    )


def save_figure(
    fig: plt.Figure,
    out_dir: Path,
    filename_stem: str,
) -> None:
    """Save a figure as PNG and PDF."""
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_path = out_dir / f"{filename_stem}.png"
    pdf_path = out_dir / f"{filename_stem}.pdf"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        pdf_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"saved: {png_path}")
    print(f"saved: {pdf_path}")


# =========================================================
# AUPRC bar plot
# =========================================================
def plot_auprc_bar(
    summary_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot mean AUPRC with standard-deviation error bars."""
    configure_plot_style()

    sub = select_methods(
        summary_df,
        BAR_METHOD_ORDER,
    )

    means = sub["auprc_mean"].to_numpy(
        dtype=float
    )
    stds = sub["auprc_std"].to_numpy(
        dtype=float
    )

    if np.isnan(means).any():
        raise ValueError(
            "NaN values were found in auprc_mean."
        )

    # A single repetition may produce NaN standard deviation.
    # Replace it with zero so plotting does not fail.
    stds = np.nan_to_num(
        stds,
        nan=0.0,
    )

    # Larger spacing between bars
    x = np.arange(len(sub)) * 1.35

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    bars = ax.bar(
        x,
        means,
        width=0.55,
        color=[
            METHOD_COLORS[method]
            for method in sub["method"]
        ],
        edgecolor="none",
        linewidth=0,
        yerr=stds,
        capsize=5,
        error_kw={
            "elinewidth": 1.5,
            "capthick": 1.5,
            "ecolor": "black",
        },
    )

    # Value labels: two decimal places
    for bar, mean, std in zip(
        bars,
        means,
        stds,
    ):
        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            mean + std + 0.004,
            f"{mean:.2f}",
            ha="center",
            va="bottom",
            fontsize=18,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            METHOD_LABELS[method]
            for method in sub["method"]
        ],
        fontsize=18,
        rotation=0,
    )

    ax.set_ylabel(
        "AUPRC",
        fontsize=20,
    )
    ax.set_ylim(0.50, 0.74)

    ax.tick_params(
        axis="x",
        length=0,
    )
    ax.tick_params(
        axis="y",
        labelsize=18,
    )

    style_axes(ax)
    fig.tight_layout()

    save_figure(
        fig=fig,
        out_dir=out_dir,
        filename_stem="auprc_barplot",
    )


# =========================================================
# AUPRC scatter-boxplot
# =========================================================
def plot_auprc_scatter_box(
    df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot per-seed AUPRC values with boxplots."""
    configure_plot_style()

    sub = df[
        df["method"].isin(BOX_METHOD_ORDER)
    ].copy()

    available_methods = set(
        sub["method"].astype(str)
    )

    missing_methods = [
        method
        for method in BOX_METHOD_ORDER
        if method not in available_methods
    ]

    if missing_methods:
        raise ValueError(
            "The following methods are missing: "
            + ", ".join(missing_methods)
        )

    sub["method"] = pd.Categorical(
        sub["method"],
        categories=BOX_METHOD_ORDER,
        ordered=True,
    )

    sub = sub.sort_values(
        ["method", "seed"]
    )

    data = [
        sub.loc[
            sub["method"] == method,
            "auprc",
        ]
        .dropna()
        .to_numpy()
        for method in BOX_METHOD_ORDER
    ]

    x = np.arange(
        len(BOX_METHOD_ORDER)
    )

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    boxplot = ax.boxplot(
        data,
        positions=x,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        manage_ticks=False,
    )

    # Box colors
    for patch, method in zip(
        boxplot["boxes"],
        BOX_METHOD_ORDER,
    ):
        patch.set_facecolor(
            METHOD_COLORS[method]
        )
        patch.set_alpha(0.5)
        patch.set_edgecolor("black")
        patch.set_linewidth(1.3)

    # Boxplot line styles
    for whisker in boxplot["whiskers"]:
        whisker.set_color("black")
        whisker.set_linewidth(1.3)

    for cap in boxplot["caps"]:
        cap.set_color("black")
        cap.set_linewidth(1.3)

    for median in boxplot["medians"]:
        median.set_color("black")
        median.set_linewidth(1.6)

    # Scatter points
    rng = np.random.default_rng(0)

    for index, method in enumerate(
        BOX_METHOD_ORDER
    ):
        values = (
            sub.loc[
                sub["method"] == method,
                "auprc",
            ]
            .dropna()
            .to_numpy()
        )

        jitter = rng.uniform(
            -0.12,
            0.12,
            size=len(values),
        )

        ax.scatter(
            np.full(len(values), x[index])
            + jitter,
            values,
            s=45,
            alpha=0.25,
            color=METHOD_COLORS[method],
            edgecolors="black",
            linewidths=0.6,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            METHOD_LABELS[method]
            for method in BOX_METHOD_ORDER
        ],
        fontsize=21,
        rotation=0,
    )

    ax.set_ylabel(
        "AUPRC",
        fontsize=24,
    )
    ax.set_ylim(0.50, 0.72)

    ax.tick_params(
        axis="x",
        length=0,
    )
    ax.tick_params(
        axis="y",
        labelsize=24,
    )

    style_axes(ax)
    fig.tight_layout()

    save_figure(
        fig=fig,
        out_dir=out_dir,
        filename_stem="auprc_scatter_boxplot",
    )


# =========================================================
# Main
# =========================================================
def main() -> None:
    df = load_results(RESULT_ROOT)

    if df.empty:
        raise RuntimeError(
            f"No valid results were found under "
            f"{RESULT_ROOT.resolve()}."
        )

    summary = summarize_results(df)

    print_results(
        df=df,
        summary=summary,
    )

    save_results(
        df=df,
        summary=summary,
        result_root=RESULT_ROOT,
    )

    plot_auprc_bar(
        summary_df=summary,
        out_dir=RESULT_ROOT,
    )

    plot_auprc_scatter_box(
        df=df,
        out_dir=RESULT_ROOT,
    )


if __name__ == "__main__":
    main()