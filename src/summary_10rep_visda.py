from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =========================================================
# Paths
# =========================================================
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent


# =========================================================
# Plot configuration
# =========================================================
METHOD_ORDER = [
    "sketch_zeroshot",
    "clipart_to_painting_finetune",
    "real_to_painting_finetune",
    "painting_direct",
    "ensemble_painting_direct_plus_ft",
]

METHOD_LABELS = {
    "sketch_zeroshot": "Zeroshot\n(Sketch)",
    "clipart_to_painting_finetune": "Finetune\n(Clipart)",
    "real_to_painting_finetune": "Finetune\n(Real)",
    "painting_direct": "Train from Scratch\n(Painting)",
    "ensemble_painting_direct_plus_ft": "Frontier\nLearning",
}

METHOD_COLORS = {
    "sketch_zeroshot": "#A8C9D8",
    "clipart_to_painting_finetune": "#7FA9C1",
    "real_to_painting_finetune": "#557F9F",
    "painting_direct": "#2F5878",
    "ensemble_painting_direct_plus_ft": "#CDAA2C",
}


# =========================================================
# Arguments
# =========================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize VisDA Painting results and generate "
            "accuracy plots."
        )
    )

    parser.add_argument(
        "--result_root",
        type=Path,
        default=PROJECT_ROOT / "visda_painting_10seed_results",
        help=(
            "Root directory containing "
            "seed_*/summary_results.csv."
        ),
    )

    parser.add_argument(
        "--plot_name",
        type=str,
        default="visda_painting_acc_barplot",
        help="Base filename for the bar plot.",
    )

    parser.add_argument(
        "--plot_scatter_box",
        action="store_true",
        help="Also generate the per-seed scatter-boxplot.",
    )

    return parser.parse_args()


# =========================================================
# Plot style
# =========================================================
def configure_plot_style() -> None:
    """Configure global matplotlib style."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 1.0,
        }
    )


def style_accuracy_axis(
    ax: plt.Axes,
    ylabel_fontsize: int,
    tick_fontsize: int,
) -> None:
    """Apply shared styling to an accuracy axis."""
    ax.set_ylabel(
        "Accuracy (%)",
        fontsize=ylabel_fontsize,
    )

    ax.tick_params(
        axis="both",
        labelsize=tick_fontsize,
        width=1.0,
    )

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=1.0,
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    # Show a complete rectangular frame.
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.0)


# =========================================================
# General utilities
# =========================================================
def get_seed(seed_dir: Path) -> int:
    """Extract seed number from a directory such as seed_3."""
    return int(seed_dir.name.split("_")[1])


def get_seed_dirs(result_root: Path) -> list[Path]:
    """Return valid seed directories sorted numerically."""
    seed_dirs = []

    for seed_dir in result_root.glob("seed_*"):
        if not seed_dir.is_dir():
            continue

        try:
            get_seed(seed_dir)
        except (IndexError, ValueError):
            print(
                f"[WARN] invalid seed directory name: "
                f"{seed_dir}"
            )
            continue

        seed_dirs.append(seed_dir)

    return sorted(
        seed_dirs,
        key=get_seed,
    )


def select_methods(
    df: pd.DataFrame,
    method_order: Sequence[str],
) -> list[str]:
    """Return requested methods available in the dataframe."""
    available_methods = set(
        df["method"].astype(str)
    )

    valid_methods = [
        method
        for method in method_order
        if method in available_methods
    ]

    missing_methods = [
        method
        for method in method_order
        if method not in available_methods
    ]

    if missing_methods:
        print(
            f"[WARN] missing methods: "
            f"{missing_methods}"
        )

    if not valid_methods:
        raise RuntimeError(
            "None of the requested methods were found."
        )

    return valid_methods


def calculate_axis_limits(
    lower_values: np.ndarray | pd.Series,
    upper_values: np.ndarray | pd.Series,
    lower_margin: float = 3.0,
    upper_margin: float = 5.0,
    step: float = 5.0,
) -> tuple[float, float]:
    """Calculate rounded y-axis limits."""
    lower_values = np.asarray(
        lower_values,
        dtype=float,
    )

    upper_values = np.asarray(
        upper_values,
        dtype=float,
    )

    ymin = np.floor(
        (
            np.nanmin(lower_values)
            - lower_margin
        )
        / step
    ) * step

    ymax = np.ceil(
        (
            np.nanmax(upper_values)
            + upper_margin
        )
        / step
    ) * step

    ymin = max(0.0, ymin)
    ymax = min(100.0, ymax)

    if ymax <= ymin:
        ymax = min(
            100.0,
            ymin + 10.0,
        )

    return ymin, ymax


def save_figure(
    fig: plt.Figure,
    out_dir: Path,
    filename: str,
) -> None:
    """Save a figure in PNG and PDF formats."""
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for extension in ("png", "pdf"):
        output_path = (
            out_dir
            / f"{filename}.{extension}"
        )

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"saved: {output_path}")


# =========================================================
# Data loading
# =========================================================
def load_seed_result(
    result_path: Path,
    seed: int,
) -> list[dict]:
    """Load one seed's summary_results.csv file."""
    required_columns = {
        "method",
        "test_acc",
    }

    try:
        df_seed = pd.read_csv(result_path)
    except Exception as exc:
        print(
            f"[WARN] failed to read "
            f"{result_path}: {exc}"
        )
        return []

    missing_columns = (
        required_columns
        - set(df_seed.columns)
    )

    if missing_columns:
        print(
            f"[WARN] invalid columns in "
            f"{result_path}; missing: "
            f"{sorted(missing_columns)}"
        )
        return []

    rows = []

    for row in df_seed.itertuples(index=False):
        try:
            method = str(row.method)
            accuracy = float(row.test_acc)
        except (TypeError, ValueError):
            print(
                f"[WARN] invalid result in "
                f"{result_path}: "
                f"method={row.method}, "
                f"test_acc={row.test_acc}"
            )
            continue

        rows.append(
            {
                "seed": seed,
                "method": method,
                "split": "test",
                "acc": accuracy,
            }
        )

    return rows


def load_results(
    result_root: Path,
) -> pd.DataFrame:
    """Load results from all seed directories."""
    rows = []

    seed_dirs = get_seed_dirs(
        result_root=result_root,
    )

    if not seed_dirs:
        raise RuntimeError(
            f"No valid seed directories found under "
            f"{result_root}"
        )

    for seed_dir in seed_dirs:
        seed = get_seed(seed_dir)

        result_path = (
            seed_dir
            / "summary_results.csv"
        )

        if not result_path.exists():
            print(
                f"[WARN] missing: "
                f"{result_path}"
            )
            continue

        seed_rows = load_seed_result(
            result_path=result_path,
            seed=seed,
        )

        rows.extend(seed_rows)

    if not rows:
        raise RuntimeError(
            f"No valid results found under "
            f"{result_root}"
        )

    return pd.DataFrame(rows)


# =========================================================
# Summary tables
# =========================================================
def build_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate mean and standard deviation by method."""
    summary_df = (
        df.groupby(
            "method",
            as_index=False,
        )
        .agg(
            n_seeds=("acc", "count"),
            acc_mean=("acc", "mean"),
            acc_std=("acc", "std"),
        )
    )

    # Standard deviation is NaN when only one seed exists.
    summary_df["acc_std"] = (
        summary_df["acc_std"]
        .fillna(0.0)
    )

    return summary_df


def print_results(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
) -> None:
    """Print per-seed and summary results."""
    print(
        "\n===== Per-seed method results ====="
    )

    print(
        df.sort_values(
            ["method", "seed"]
        ).to_string(index=False)
    )

    print(
        "\n===== Mean / std by method ====="
    )

    print(
        summary_df.sort_values(
            "method"
        ).to_string(index=False)
    )


def save_tables(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Save per-seed and summary tables."""
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    per_seed_path = (
        out_dir
        / "per_seed_all_methods.csv"
    )

    summary_path = (
        out_dir
        / "summary_all_methods.csv"
    )

    df.to_csv(
        per_seed_path,
        index=False,
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    print("\nSaved:")
    print(per_seed_path)
    print(summary_path)


# =========================================================
# Bar plot
# =========================================================
def plot_acc_bar(
    summary_df: pd.DataFrame,
    out_dir: Path,
    plot_name: str,
) -> None:
    """
    Plot mean test accuracy with mean ± standard deviation.

    Error bars represent the standard deviation across seeds.
    """
    valid_methods = select_methods(
        df=summary_df,
        method_order=METHOD_ORDER,
    )

    sub = (
        summary_df
        .set_index("method")
        .loc[valid_methods]
        .reset_index()
    )

    means = (
        sub["acc_mean"]
        .to_numpy(dtype=float)
    )

    stds = (
        sub["acc_std"]
        .fillna(0.0)
        .to_numpy(dtype=float)
    )

    x_positions = (
        np.arange(len(valid_methods))
        * 1.35
    )

    fig, ax = plt.subplots(
        figsize=(10.5, 7.2)
    )

    # Draw bars without black borders.
    bars = ax.bar(
        x=x_positions,
        height=means,
        width=0.58,
        color=[
            METHOD_COLORS[method]
            for method in valid_methods
        ],
        edgecolor="none",
        linewidth=0,
        zorder=2,
    )

    # Draw error bars separately so they remain clearly visible.
    ax.errorbar(
        x=x_positions,
        y=means,
        yerr=stds,
        fmt="none",
        ecolor="black",
        elinewidth=1.8,
        capsize=6,
        capthick=1.8,
        zorder=4,
    )

    label_offset = 0.8

    # Place mean values above the error bars.
    for bar, mean, std in zip(
        bars,
        means,
        stds,
    ):
        ax.text(
            x=(
                bar.get_x()
                + bar.get_width() / 2
            ),
            y=mean + std + label_offset,
            s=f"{mean:.2f}",
            ha="center",
            va="bottom",
            fontsize=17,
            fontweight="bold",
            zorder=5,
        )

    ax.set_xticks(x_positions)

    ax.set_xticklabels(
        [
            METHOD_LABELS[method]
            for method in valid_methods
        ],
        fontsize=17,
    )

    style_accuracy_axis(
        ax=ax,
        ylabel_fontsize=20,
        tick_fontsize=18,
    )

    lower_values = means - stds

    upper_values = (
        means
        + stds
        + label_offset
    )

    ymin, ymax = calculate_axis_limits(
        lower_values=lower_values,
        upper_values=upper_values,
        lower_margin=3.0,
        upper_margin=3.0,
        step=5.0,
    )

    ax.set_ylim(
        ymin,
        ymax,
    )

    # Add a small horizontal margin.
    ax.set_xlim(
        x_positions[0] - 0.75,
        x_positions[-1] + 0.75,
    )

    fig.tight_layout()

    save_figure(
        fig=fig,
        out_dir=out_dir,
        filename=plot_name,
    )

    plt.close(fig)


# =========================================================
# Scatter-boxplot
# =========================================================
def style_boxplot(
    boxplot: dict,
    methods: Sequence[str],
) -> None:
    """Apply method colors and line styling to a boxplot."""
    for box, method in zip(
        boxplot["boxes"],
        methods,
    ):
        box.set_facecolor(
            METHOD_COLORS[method]
        )

        box.set_alpha(0.5)
        box.set_edgecolor("black")
        box.set_linewidth(1.3)

    for whisker in boxplot["whiskers"]:
        whisker.set_color("black")
        whisker.set_linewidth(1.3)

    for cap in boxplot["caps"]:
        cap.set_color("black")
        cap.set_linewidth(1.3)

    for median in boxplot["medians"]:
        median.set_color("black")
        median.set_linewidth(1.7)


def add_scatter_points(
    ax: plt.Axes,
    df: pd.DataFrame,
    methods: Sequence[str],
    x_positions: np.ndarray,
    random_seed: int = 0,
) -> None:
    """Add jittered per-seed observations."""
    rng = np.random.default_rng(
        random_seed
    )

    for index, method in enumerate(methods):
        values = (
            df.loc[
                df["method"] == method,
                "acc",
            ]
            .dropna()
            .to_numpy(dtype=float)
        )

        jitter = rng.uniform(
            low=-0.12,
            high=0.12,
            size=len(values),
        )

        scatter_x = (
            np.full(
                len(values),
                x_positions[index],
            )
            + jitter
        )

        ax.scatter(
            scatter_x,
            values,
            s=55,
            color=METHOD_COLORS[method],
            alpha=0.35,
            edgecolors="black",
            linewidths=0.5,
            zorder=3,
        )


def plot_acc_scatter_box(
    df: pd.DataFrame,
    out_dir: Path,
    plot_name: str,
) -> None:
    """Plot per-seed accuracy using boxplots and scatter points."""
    valid_methods = select_methods(
        df=df,
        method_order=METHOD_ORDER,
    )

    sub = df[
        df["method"].isin(valid_methods)
    ].copy()

    sub["method"] = pd.Categorical(
        sub["method"],
        categories=valid_methods,
        ordered=True,
    )

    sub = sub.sort_values(
        ["method", "seed"]
    )

    plot_data = [
        (
            sub.loc[
                sub["method"] == method,
                "acc",
            ]
            .dropna()
            .to_numpy(dtype=float)
        )
        for method in valid_methods
    ]

    x_positions = np.arange(
        len(valid_methods)
    )

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    boxplot = ax.boxplot(
        plot_data,
        positions=x_positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        manage_ticks=False,
    )

    style_boxplot(
        boxplot=boxplot,
        methods=valid_methods,
    )

    add_scatter_points(
        ax=ax,
        df=sub,
        methods=valid_methods,
        x_positions=x_positions,
    )

    ax.set_xticks(x_positions)

    ax.set_xticklabels(
        [
            METHOD_LABELS[method]
            for method in valid_methods
        ],
        fontsize=19,
    )

    style_accuracy_axis(
        ax=ax,
        ylabel_fontsize=24,
        tick_fontsize=22,
    )

    ymin, ymax = calculate_axis_limits(
        lower_values=sub["acc"],
        upper_values=sub["acc"],
        lower_margin=5.0,
        upper_margin=5.0,
        step=5.0,
    )

    ax.set_ylim(
        ymin,
        ymax,
    )

    ax.set_xlim(
        x_positions[0] - 0.7,
        x_positions[-1] + 0.7,
    )

    fig.tight_layout()

    save_figure(
        fig=fig,
        out_dir=out_dir,
        filename=(
            f"{plot_name}_scatter_boxplot"
        ),
    )

    plt.close(fig)


# =========================================================
# Main
# =========================================================
def main() -> None:
    args = parse_args()

    result_root = (
        args.result_root
        .expanduser()
        .resolve()
    )

    if not result_root.exists():
        raise FileNotFoundError(
            f"Result directory does not exist: "
            f"{result_root}"
        )

    configure_plot_style()

    results_df = load_results(
        result_root=result_root,
    )

    summary_df = build_summary(
        df=results_df,
    )

    print_results(
        df=results_df,
        summary_df=summary_df,
    )

    save_tables(
        df=results_df,
        summary_df=summary_df,
        out_dir=result_root,
    )

    plot_acc_bar(
        summary_df=summary_df,
        out_dir=result_root,
        plot_name=args.plot_name,
    )

    if args.plot_scatter_box:
        plot_acc_scatter_box(
            df=results_df,
            out_dir=result_root,
            plot_name=args.plot_name,
        )


if __name__ == "__main__":
    main()