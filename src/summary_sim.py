from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =========================================================
# Configuration
# =========================================================
METHODS = [
    "source_zeroshot",
    "target_direct",
    "target_finetune",
    "frontier_learning",
]

METHOD_LABELS = {
    "source_zeroshot": "Zeroshot",
    "target_direct": "Direct",
    "target_finetune": "Finetune",
    "frontier_learning": "Frontier Learning",
}

METHOD_COLORS = {
    "source_zeroshot": "#7FA9C9",
    "target_direct": "#5F8FB5",
    "target_finetune": "#3F6F97",
    "frontier_learning": "#D4B13D",
}

METRICS = [
    "mse",
    "rmse",
    "mae",
    "r2",
]

PLOT_METRIC = "mse"

BAR_WIDTH = 0.16
BAR_GAP = 0.010
Y_LIMITS = (0.0, 0.95)


# =========================================================
# Arguments
# =========================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate and visualize simulation results."
    )

    parser.add_argument(
        "--results_root",
        type=Path,
        default=Path("results_rep100_sim"),
        help="Root directory containing rep_*/ result folders.",
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(range(100)),
        help="Random seeds to aggregate.",
    )

    parser.add_argument(
        "--shared_ns",
        type=int,
        nargs="+",
        default=[0, 10, 20, 30],
        help="Numbers of shared dimensions.",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="target_test",
        choices=[
            "target_train",
            "target_val",
            "target_test",
        ],
        help="Data split to summarize.",
    )

    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("results_rep_summary"),
        help="Output directory.",
    )

    return parser.parse_args()


# =========================================================
# General utilities
# =========================================================
def configure_plot_style() -> None:
    """Configure Matplotlib output style."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_dataframe(
    df: pd.DataFrame,
    path: Path,
) -> None:
    """Save a dataframe as CSV."""
    df.to_csv(path, index=False)


def save_figure(
    fig: plt.Figure,
    out_dir: Path,
    filename: str,
) -> None:
    """Save one figure in PNG and PDF formats."""
    for extension in ("png", "pdf"):
        output_path = out_dir / f"{filename}.{extension}"

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        print(f"saved: {output_path}")


def method_offsets(
    methods: Sequence[str],
    width: float = BAR_WIDTH,
    gap: float = BAR_GAP,
) -> dict[str, float]:
    """Calculate centered horizontal offsets for grouped plots."""
    n_methods = len(methods)

    return {
        method: (
            index - (n_methods - 1) / 2
        ) * (width + gap)
        for index, method in enumerate(methods)
    }


def style_axes(ax: plt.Axes) -> None:
    """Apply shared styling to MSE plots."""
    ax.set_xlabel(
        "Shared Dimensions",
        fontsize=24,
    )

    ax.set_ylabel(
        "MSE",
        fontsize=24,
    )

    ax.set_ylim(*Y_LIMITS)

    ax.tick_params(
        axis="both",
        labelsize=24,
    )

    ax.set_title(
        "Frontier Learning under Different Levels of Distribution Shift",
        fontsize=20,
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35,
    )

    ax.set_axisbelow(True)


# =========================================================
# Data collection
# =========================================================
def extract_method_row(
    metric_dict: dict[str, Any],
    seed: int,
    shared_n: int,
    method: str,
    path: Path,
) -> dict[str, Any] | None:
    """Extract one method's metrics from a result object."""
    missing_metrics = [
        metric
        for metric in METRICS
        if metric not in metric_dict
    ]

    if missing_metrics:
        print(
            f"[warning] missing metrics={missing_metrics}, "
            f"method={method}, file={path}"
        )
        return None

    try:
        return {
            "seed": int(seed),
            "shared_n": int(shared_n),
            "method": method,
            "result_path": str(path),
            **{
                metric: float(metric_dict[metric])
                for metric in METRICS
            },
        }

    except (TypeError, ValueError) as error:
        print(
            f"[warning] invalid metric value, "
            f"method={method}, file={path}: {error}"
        )
        return None


def collect_file_rows(
    path: Path,
    seed: int,
    shared_n: int,
    split: str,
) -> list[dict[str, Any]]:
    """Collect all configured methods from one JSON file."""
    try:
        result = load_json(path)
    except (OSError, json.JSONDecodeError) as error:
        print(f"[warning] failed to load {path}: {error}")
        return []

    if split not in result:
        print(f"[warning] missing split={split} in {path}")
        return []

    split_results = result[split]
    rows = []

    for method in METHODS:
        if method not in split_results:
            print(
                f"[warning] missing method={method} "
                f"in {path}"
            )
            continue

        row = extract_method_row(
            metric_dict=split_results[method],
            seed=seed,
            shared_n=shared_n,
            method=method,
            path=path,
        )

        if row is not None:
            rows.append(row)

    return rows


def collect_rows(
    results_root: Path,
    seeds: Sequence[int],
    shared_ns: Sequence[int],
    split: str,
) -> list[dict[str, Any]]:
    """Collect result rows across all seeds and shared dimensions."""
    rows = []

    for seed in seeds:
        rep_dir = results_root / f"rep_{seed}"

        for shared_n in shared_ns:
            result_path = (
                rep_dir
                / f"mlp_frontier_learning_results_shared{shared_n}.json"
            )

            if not result_path.exists():
                print(f"[warning] missing file: {result_path}")
                continue

            rows.extend(
                collect_file_rows(
                    path=result_path,
                    seed=seed,
                    shared_n=shared_n,
                    split=split,
                )
            )

    return rows


# =========================================================
# Summaries
# =========================================================
def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate mean and standard deviation by configuration."""
    aggregations = {
        f"{metric}_mean": (metric, "mean")
        for metric in METRICS
    }

    aggregations.update(
        {
            f"{metric}_std": (metric, "std")
            for metric in METRICS
        }
    )

    return (
        df.groupby(
            ["shared_n", "method"],
            as_index=False,
        )
        .agg(**aggregations)
        .sort_values(["shared_n", "method"])
        .reset_index(drop=True)
    )


def make_wide_summary(
    summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Convert the long summary into one row per shared_n."""
    rows = []

    for shared_n, group in summary_df.groupby(
        "shared_n",
        sort=True,
    ):
        row: dict[str, Any] = {
            "shared_n": int(shared_n),
        }

        for result in group.itertuples(index=False):
            method = result.method

            for metric in METRICS:
                mean = getattr(result, f"{metric}_mean")
                std = getattr(result, f"{metric}_std")

                prefix = f"{method}_{metric}"

                row[f"{prefix}_mean"] = mean
                row[f"{prefix}_std"] = std
                row[f"{prefix}_mean_std"] = (
                    f"{mean:.6f} ± {std:.6f}"
                )

        rows.append(row)

    return pd.DataFrame(rows)


# =========================================================
# Plot data utilities
# =========================================================
def get_shared_ns(df: pd.DataFrame) -> list[int]:
    """Return sorted shared-dimension values."""
    return sorted(
        df["shared_n"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )


def align_summary_values(
    summary_df: pd.DataFrame,
    method: str,
    shared_ns: Sequence[int],
    metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Align summary means and standard deviations by shared_n."""
    sub = (
        summary_df[
            summary_df["method"] == method
        ]
        .set_index("shared_n")
        .reindex(shared_ns)
    )

    means = sub[f"{metric}_mean"].to_numpy(dtype=float)
    stds = sub[f"{metric}_std"].to_numpy(dtype=float)

    return means, stds


def get_raw_values(
    df: pd.DataFrame,
    method: str,
    shared_n: int,
    metric: str,
) -> np.ndarray:
    """Return raw metric values for one method/configuration."""
    return (
        df.loc[
            (df["method"] == method)
            & (df["shared_n"] == shared_n),
            metric,
        ]
        .dropna()
        .to_numpy(dtype=float)
    )


# =========================================================
# Bar plot
# =========================================================

def plot_mse_bar(
    summary_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot grouped mean MSE bars with standard-deviation error bars."""
    from matplotlib.patches import Patch

    method_labels = {
        "source_zeroshot": "Zeroshot",
        "target_direct": "Train from Scratch",
        "target_finetune": "Finetuning",
        "frontier_learning": "Frontier Learning",
    }

    method_colors = {
        "source_zeroshot": "#7FA9C9",
        "target_direct": "#5F8FB5",
        "target_finetune": "#3F6F97",
        "frontier_learning": "#D4B13D",
    }

    shared_ns = get_shared_ns(summary_df)
    x_positions = np.arange(len(shared_ns))
    offsets = method_offsets(METHODS)

    fig, ax = plt.subplots(figsize=(10, 6))

    # 用于自动计算纵坐标上限
    maximum_error_height = 0.0

    for method in METHODS:
        means, stds = align_summary_values(
            summary_df=summary_df,
            method=method,
            shared_ns=shared_ns,
            metric=PLOT_METRIC,
        )

        # 当只有一个 seed 时，std 可能为 NaN
        plot_stds = np.nan_to_num(
            stds,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        valid_heights = means + plot_stds

        if np.any(np.isfinite(valid_heights)):
            maximum_error_height = max(
                maximum_error_height,
                float(np.nanmax(valid_heights)),
            )

        bars = ax.bar(
            x_positions + offsets[method],
            means,
            yerr=plot_stds,
            width=BAR_WIDTH,
            color=method_colors[method],
            edgecolor="none",
            linewidth=0,
            zorder=3,
            error_kw={
                "ecolor": "black",
                "elinewidth": 1.3,
                "capsize": 3,
                "capthick": 1.3,
                "zorder": 5,
            },
        )

        # 将均值标注放在 error bar 上方
        for bar, mean, std in zip(
            bars,
            means,
            plot_stds,
        ):
            if not np.isfinite(mean):
                continue

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                mean + std + 0.015,
                f"{mean:.2f}",
                ha="center",
                va="bottom",
                fontsize=13,
                fontweight="bold",
                zorder=6,
            )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        [str(value) for value in shared_ns],
        fontsize=24,
    )

    ax.set_xlabel(
        "Number of Shared Features",
        fontsize=24,
    )

    ax.set_ylabel(
        "Mean Squared Error",
        fontsize=24,
    )

    # 根据 error bar 高度自动预留顶部空间
    y_upper = max(
        1.05,
        maximum_error_height * 1.18,
        maximum_error_height + 0.08,
    )

    ax.set_ylim(
        0,
        y_upper,
    )

    ax.tick_params(
        axis="y",
        labelsize=24,
    )

    ax.set_title(
        "Performance of Frontier Learning under "
        "Different Levels of Distribution Shift",
        fontsize=20,
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35,
        zorder=0,
    )

    ax.set_axisbelow(True)

    # 使用无边框的紧凑正方形图例
    legend_handles = [
        Patch(
            facecolor=method_colors[method],
            edgecolor="none",
            linewidth=0,
            label=method_labels[method],
        )
        for method in METHODS
    ]

    ax.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=16,
        frameon=False,
        handlelength=0.8,
        handleheight=0.8,
        handletextpad=0.5,
        labelspacing=0.4,
        borderaxespad=0.3,
    )

    fig.tight_layout()

    save_figure(
        fig=fig,
        out_dir=out_dir,
        filename="mse_barplot",
    )

    plt.close(fig)

def add_bar_labels(
    ax: plt.Axes,
    bars,
    values: np.ndarray,
) -> None:
    """Add numerical labels above bars."""
    for bar, value in zip(bars, values):
        if np.isnan(value):
            continue

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold",
        )


# =========================================================
# Scatter-boxplot
# =========================================================
def plot_mse_scatter_box(
    df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot grouped MSE boxplots with jittered observations."""
    shared_ns = get_shared_ns(df)
    x_positions = np.arange(len(shared_ns))
    offsets = method_offsets(METHODS)

    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(figsize=(10, 6))

    for method in METHODS:
        positions = [
            x_positions[index] + offsets[method]
            for index in range(len(shared_ns))
        ]

        data = [
            get_raw_values(
                df=df,
                method=method,
                shared_n=shared_n,
                metric=PLOT_METRIC,
            )
            for shared_n in shared_ns
        ]

        add_scatter_points(
            ax=ax,
            data=data,
            positions=positions,
            method=method,
            rng=rng,
        )

        add_boxplots(
            ax=ax,
            data=data,
            positions=positions,
            method=method,
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        [str(value) for value in shared_ns]
    )

    style_axes(ax)

    ax.legend(
        handles=create_legend_handles(),
        fontsize=20,
        frameon=False,
    )

    fig.tight_layout()

    save_figure(
        fig=fig,
        out_dir=out_dir,
        filename="mse_scatter_boxplot",
    )

    plt.close(fig)


def add_scatter_points(
    ax: plt.Axes,
    data: Sequence[np.ndarray],
    positions: Sequence[float],
    method: str,
    rng: np.random.Generator,
) -> None:
    """Add jittered raw observations."""
    for values, position in zip(data, positions):
        jitter = rng.uniform(
            -BAR_WIDTH * 0.25,
            BAR_WIDTH * 0.25,
            size=len(values),
        )

        ax.scatter(
            np.full(len(values), position) + jitter,
            values,
            s=38,
            alpha=0.15,
            color=METHOD_COLORS[method],
            edgecolors="black",
            linewidths=0.5,
            zorder=3,
        )


def add_boxplots(
    ax: plt.Axes,
    data: Sequence[np.ndarray],
    positions: Sequence[float],
    method: str,
) -> None:
    """Add and style grouped boxplots."""
    boxplot = ax.boxplot(
        data,
        positions=positions,
        widths=BAR_WIDTH,
        patch_artist=True,
        showfliers=False,
        manage_ticks=False,
    )

    for patch in boxplot["boxes"]:
        patch.set_facecolor(METHOD_COLORS[method])
        patch.set_alpha(0.5)
        patch.set_edgecolor("black")
        patch.set_linewidth(1.2)

    for key in ("whiskers", "caps"):
        for artist in boxplot[key]:
            artist.set_color("black")
            artist.set_linewidth(1.2)

    for median in boxplot["medians"]:
        median.set_color("black")
        median.set_linewidth(1.4)


def create_legend_handles() -> list[plt.Line2D]:
    """Create legend handles for the scatter-boxplot."""
    return [
        plt.Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markerfacecolor=METHOD_COLORS[method],
            markeredgecolor="black",
            markersize=12,
            label=METHOD_LABELS[method],
        )
        for method in METHODS
    ]


# =========================================================
# Output
# =========================================================
def save_results(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    wide_df: pd.DataFrame,
    out_dir: Path,
    split: str,
) -> dict[str, Path]:
    """Save all CSV outputs."""
    output_paths = {
        "raw": out_dir / f"raw_{split}.csv",
        "summary_long": out_dir / f"summary_long_{split}.csv",
        "summary_wide": out_dir / f"summary_wide_{split}.csv",
    }

    save_dataframe(df, output_paths["raw"])
    save_dataframe(summary_df, output_paths["summary_long"])
    save_dataframe(wide_df, output_paths["summary_wide"])

    return output_paths


def print_completion(
    output_paths: dict[str, Path],
    summary_df: pd.DataFrame,
) -> None:
    """Print output locations and summary table."""
    print("=" * 80)
    print("Aggregation finished")
    print("=" * 80)

    print(f"Raw rows saved to:      {output_paths['raw']}")
    print(
        f"Long summary saved to:  "
        f"{output_paths['summary_long']}"
    )
    print(
        f"Wide summary saved to:  "
        f"{output_paths['summary_wide']}"
    )

    print("\nSummary:")
    print(summary_df.to_string(index=False))


# =========================================================
# Main
# =========================================================
def main() -> None:
    args = parse_args()

    results_root = args.results_root.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    configure_plot_style()

    rows = collect_rows(
        results_root=results_root,
        seeds=args.seeds,
        shared_ns=args.shared_ns,
        split=args.split,
    )

    if not rows:
        raise RuntimeError("No valid result rows found.")

    results_df = pd.DataFrame(rows)

    summary_df = summarize_results(results_df)
    wide_df = make_wide_summary(summary_df)

    output_paths = save_results(
        df=results_df,
        summary_df=summary_df,
        wide_df=wide_df,
        out_dir=out_dir,
        split=args.split,
    )

    plot_mse_bar(
        summary_df=summary_df,
        out_dir=out_dir,
    )

    plot_mse_scatter_box(
        df=results_df,
        out_dir=out_dir,
    )

    print_completion(
        output_paths=output_paths,
        summary_df=summary_df,
    )


if __name__ == "__main__":
    main()