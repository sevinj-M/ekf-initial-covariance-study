"""
plot_grid_search.py
----------------------
Visualizations for grid_search_e_vs_c.py's summary CSV:
    1. Heatmap: RMSE vs (guess combo, c)
    2. Heatmap: converged count vs (guess combo, c)
    3. Heatmap: diverged count vs (guess combo, c)
    4. Line plot: RMSE vs c, one line per guess combo (log-x)
    5. Line plot: same, with OLS baseline overlaid as a dashed horizontal
       line per guess combo (OLS doesn't depend on c, so it's constant)

REQUIRES for plot 5: an `ols_RMSE` column in the summary CSV (same units as
`RMSE` -- both sqrt(mean((estimate-true)^2)) on r's raw scale). The current
grid_search_e_vs_c.py only stores `ols_relerr_mean` (a relative-error
fraction), which is NOT directly comparable to RMSE (raw units) -- overlaying
them as-is would be comparing different quantities. If `ols_RMSE` isn't found,
plot 5 is skipped with a clear warning rather than silently plotting something
misleading.

Handles either column naming: looks for 'combo' (new per-state-error design)
or falls back to 'e' (old shared-error design) as the guess-label column.

Run:
    python plot_grid_search.py                                  # defaults to grid_e_vs_c_summary.csv
    python plot_grid_search.py --summary-csv my_summary.csv --out-dir plots/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _find_guess_col(df: pd.DataFrame) -> str:
    for candidate in ("combo", "guess", "e"):
        if candidate in df.columns:
            return candidate
    raise ValueError(
        "No guess-label column found (looked for 'combo', 'guess', 'e'). "
        f"Available columns: {list(df.columns)}"
    )


def _guess_order(df: pd.DataFrame, guess_col: str) -> list:
    """Preserve a sensible order (baseline first, then isolated factors,
    then combined) if the labels match the curated combo design; otherwise
    just sort.
    """
    preferred = ["baseline", "X_moderate", "X_severe", "S_moderate", "S_severe",
                 "r_moderate", "r_severe", "all_moderate", "all_severe"]
    present = list(df[guess_col].unique())
    ordered = [p for p in preferred if p in present]
    ordered += sorted(p for p in present if p not in ordered)
    return ordered


def plot_heatmap(df: pd.DataFrame, guess_col: str, value_col: str, title: str,
                  cmap: str, out_path: Path, fmt: str = "{:.3g}") -> None:
    order = _guess_order(df, guess_col)
    pivot = df.pivot(index=guess_col, columns="c", values=value_col).reindex(order)
    c_cols = sorted(pivot.columns)
    pivot = pivot[c_cols]

    fig, ax = plt.subplots(figsize=(1.3 * len(c_cols) + 2, 0.6 * len(order) + 2))
    im = ax.imshow(pivot.values, aspect="auto", cmap=cmap)

    ax.set_xticks(range(len(c_cols)))
    ax.set_xticklabels([f"{c:g}" for c in c_cols], rotation=45, ha="right")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([str(o) for o in order])
    ax.set_xlabel("P0 scale (c)")
    ax.set_ylabel("Guess error combo")
    ax.set_title(title)

    vmax = np.nanmax(pivot.values) if np.any(~np.isnan(pivot.values)) else 1.0
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if np.isnan(val):
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=7, color="gray")
                continue
            color = "white" if val > 0.6 * vmax else "black"
            ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=7, color=color)

    fig.colorbar(im, ax=ax, label=value_col)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_rmse_vs_c(df: pd.DataFrame, guess_col: str, out_path: Path) -> None:
    order = _guess_order(df, guess_col)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    cmap = plt.get_cmap("tab10")

    for idx, label in enumerate(order):
        sub = df[df[guess_col] == label].sort_values("c")
        ax.plot(sub["c"], sub["RMSE"], marker="o", label=label, color=cmap(idx % 10))

    ax.set_xscale("log")
    ax.set_xlabel("P0 scale (c)")
    ax.set_ylabel("RMSE(r)")
    ax.set_title("EKF RMSE vs P0 scale, by guess error combo")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_ols_vs_ekf(df: pd.DataFrame, guess_col: str, out_path: Path) -> None:
    if "ols_RMSE" not in df.columns:
        print(f"WARNING: 'ols_RMSE' column not found -- skipping {out_path}. "
              f"Add an ols_RMSE column (same units as RMSE: "
              f"sqrt(mean((ols_r-true_r)^2)) per guess combo) to "
              f"grid_search_e_vs_c.py's summary output to enable this plot. "
              f"Found columns: {list(df.columns)}")
        return

    order = _guess_order(df, guess_col)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    cmap = plt.get_cmap("tab10")

    for idx, label in enumerate(order):
        sub = df[df[guess_col] == label].sort_values("c")
        color = cmap(idx % 10)
        ax.plot(sub["c"], sub["RMSE"], marker="o", label=f"{label} (EKF)", color=color)
        ols_val = sub["ols_RMSE"].iloc[0]  # constant across c for a given guess combo
        ax.axhline(ols_val, color=color, linestyle="--", alpha=0.6, linewidth=1)

    ax.set_xscale("log")
    ax.set_xlabel("P0 scale (c)")
    ax.set_ylabel("RMSE(r)")
    ax.set_title("EKF (solid, varies with c) vs OLS baseline (dashed, constant per combo)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-csv", type=str, default="grid_e_vs_c_summary.csv")
    parser.add_argument("--out-dir", type=str, default=".")
    args = parser.parse_args()

    df = pd.read_csv(args.summary_csv)
    guess_col = _find_guess_col(df)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_heatmap(df, guess_col, "RMSE", "RMSE(r) heatmap", "viridis_r",
                 out_dir / "heatmap_rmse.png")
    plot_heatmap(df, guess_col, "n_converged", "Converged count (out of n) heatmap", "Greens",
                 out_dir / "heatmap_converged.png", fmt="{:.0f}")
    plot_heatmap(df, guess_col, "n_diverged", "Diverged count (out of n) heatmap", "Reds",
                 out_dir / "heatmap_diverged.png", fmt="{:.0f}")
    plot_rmse_vs_c(df, guess_col, out_dir / "lineplot_rmse_vs_c.png")
    plot_ols_vs_ekf(df, guess_col, out_dir / "lineplot_ols_vs_ekf.png")


if __name__ == "__main__":
    main()