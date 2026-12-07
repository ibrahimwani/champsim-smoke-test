#!/usr/bin/env python3
"""
scripts/bootstrap_ci.py
TraceTrust Bootstrap Confidence Intervals Module

Implements paired trace-level non-parametric bootstrap resampling (B >= 1,000)
to evaluate geometric mean speedup point estimates, 95% percentile confidence
intervals, and confidence interval decay across increasing trace subset sizes (k).
Supports configurable baseline (default: berti_pythia) and optional baseline exclusion.
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure scripts directory is on path for module imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calculate_speedup import compute_geomean, calculate_per_trace_speedup, DEFAULT_BASELINE
from validate_data import validate_results_dataframe

DEFAULT_SUBSETS = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40]
DEFAULT_BOOTSTRAP_COUNT = 1000
DEFAULT_SEED = 42
DEFAULT_ALPHA = 0.05


def bootstrap_ci_paired(
    speedup_df: pd.DataFrame,
    trace_ids: list[str],
    prefetchers: list[str] | None = None,
    num_resamples: int = DEFAULT_BOOTSTRAP_COUNT,
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA
) -> dict[str, dict]:
    """
    Performs paired trace-level bootstrap resampling on a fixed set of trace IDs.

    Paired resampling ensures that for every bootstrap draw, the exact same resampled
    trace instances are used across all evaluated prefetchers simultaneously.

    Args:
        speedup_df: DataFrame containing ['trace_id', 'config', 'speedup'].
        trace_ids: Fixed list or array of trace IDs defining the subset of size k.
        prefetchers: List of prefetcher config names. If None, derived from speedup_df.
        num_resamples: Number of bootstrap iterations B (>= 1,000).
        seed: Random seed for deterministic reproducibility.
        alpha: Significance level (default 0.05 for 95% CI).

    Returns:
        dict mapping prefetcher_name -> {
            'geomean_speedup': float,
            'ci_lower': float,
            'ci_upper': float,
            'ci_width': float,
            'bootstrap_estimates': np.ndarray
        }
    """
    if len(trace_ids) == 0:
        raise ValueError("Cannot perform bootstrap on an empty trace_ids list.")

    subset_df = speedup_df[speedup_df["trace_id"].isin(trace_ids)].copy()
    if subset_df.empty:
        raise ValueError("No matching records found in speedup_df for provided trace_ids.")

    if prefetchers is None:
        prefetchers = sorted(subset_df["config"].unique())

    k = len(trace_ids)
    trace_id_list = list(trace_ids)

    # Pivot table guarantees trace alignment across configs
    pivot = subset_df.pivot(index="trace_id", columns="config", values="speedup")
    
    # Verify every prefetcher has a valid positive speedup for every trace in trace_ids
    for p in prefetchers:
        if p not in pivot.columns:
            raise ValueError(f"Prefetcher '{p}' missing from dataset on selected traces.")
        p_vals = pivot.loc[trace_id_list, p].values
        if np.any(np.isnan(p_vals)) or np.any(p_vals <= 0):
            raise ValueError(f"Prefetcher '{p}' has non-positive or NaN speedup values in subset.")

    # Generator for paired resampling
    rng = np.random.default_rng(seed)
    # Shape: (B, k) - draws row indices from 0 to k-1 with replacement
    resample_idx_matrix = rng.choice(k, size=(num_resamples, k), replace=True)

    results = {}
    for p in prefetchers:
        p_speedups = pivot.loc[trace_id_list, p].values  # shape: (k,)
        
        # Point estimate on the original subset
        point_estimate = compute_geomean(p_speedups)

        # Check for constant baseline (speedup identically 1.0 on every trace)
        if np.all(np.isclose(p_speedups, 1.0, atol=1e-9)):
            ci_lower = 1.0
            ci_upper = 1.0
            ci_width = 0.0
            boot_geomeans = np.ones(num_resamples, dtype=np.float64)
        else:
            # Resampled speedup matrix: (B, k)
            resampled_speedups = p_speedups[resample_idx_matrix]
            # Log-mean-exp across axis=1 for each of the B resamples
            boot_geomeans = np.exp(np.mean(np.log(resampled_speedups), axis=1))

            # Percentile method
            ci_lower = float(np.percentile(boot_geomeans, 100 * (alpha / 2)))
            ci_upper = float(np.percentile(boot_geomeans, 100 * (1 - alpha / 2)))
            ci_width = float(ci_upper - ci_lower)

        results[p] = {
            "geomean_speedup": round(point_estimate, 6),
            "ci_lower": round(ci_lower, 6),
            "ci_upper": round(ci_upper, 6),
            "ci_width": round(ci_width, 6),
            "bootstrap_estimates": boot_geomeans
        }

    return results


def run_bootstrap_sweep(
    speedup_df: pd.DataFrame,
    subset_sizes: list[int] = DEFAULT_SUBSETS,
    selection_policy: str = "random",
    num_resamples: int = DEFAULT_BOOTSTRAP_COUNT,
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA,
    baseline_config: str = DEFAULT_BASELINE,
    exclude_baseline_from_ranking: bool = False
) -> pd.DataFrame:
    """
    Executes a bootstrap evaluation sweep over an increasing ladder of subset sizes k.

    Validates that each tested k <= total available distinct traces.
    """
    work_df = speedup_df.copy()
    if exclude_baseline_from_ranking:
        work_df = work_df[work_df["config"] != baseline_config].copy()

    all_traces = sorted(work_df["trace_id"].unique())
    total_traces = len(all_traces)
    prefetchers = sorted(work_df["config"].unique())

    # Check subset sizes constraint
    invalid_subsets = [k for k in subset_sizes if k > total_traces]
    if invalid_subsets:
        raise ValueError(
            f"Requested subset sizes {invalid_subsets} exceed total available distinct traces ({total_traces})."
        )

    rng = np.random.default_rng(seed)
    records = []

    for k in subset_sizes:
        if selection_policy == "random":
            k_traces = rng.choice(all_traces, size=k, replace=False)
        else:
            raise NotImplementedError(
                f"Selection policy '{selection_policy}' not yet integrated. "
                "Awaiting approved MPKI-stratification rules from Nara in Phase 8."
            )

        ci_dict = bootstrap_ci_paired(
            speedup_df=work_df,
            trace_ids=list(k_traces),
            prefetchers=prefetchers,
            num_resamples=num_resamples,
            seed=seed,
            alpha=alpha
        )

        for p in prefetchers:
            res = ci_dict[p]
            records.append({
                "selection_policy": selection_policy,
                "subset_size": int(k),
                "prefetcher": p,
                "bootstrap_count": int(num_resamples),
                "seed": int(seed),
                "geomean_speedup": res["geomean_speedup"],
                "ci_lower": res["ci_lower"],
                "ci_upper": res["ci_upper"],
                "ci_width": res["ci_width"]
            })

    results_df = pd.DataFrame(records)
    return results_df


def plot_ci_width_vs_subset_size(
    bootstrap_results_df: pd.DataFrame,
    output_dir: str = "figures"
) -> tuple[str, str]:
    """
    Generates publication-quality line plots of 95% Confidence Interval Width
    as a function of trace subset size (k) for each prefetcher.
    """
    os.makedirs(output_dir, exist_ok=True)
    png_path = os.path.join(output_dir, "ci_width_vs_subset_size.png")
    pdf_path = os.path.join(output_dir, "ci_width_vs_subset_size.pdf")

    plt.figure(figsize=(8, 5), dpi=300)
    prefetchers = sorted(bootstrap_results_df["prefetcher"].unique())
    markers = ["o", "s", "^", "D", "v", "x"]

    for i, p in enumerate(prefetchers):
        p_df = bootstrap_results_df[bootstrap_results_df["prefetcher"] == p].sort_values(by="subset_size")
        plt.plot(
            p_df["subset_size"],
            p_df["ci_width"],
            marker=markers[i % len(markers)],
            linewidth=2,
            label=f"{p}"
        )

    plt.title("Bootstrap 95% Confidence Interval Width vs. Trace Subset Size (k)", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Subset Size (k traces)", fontsize=11, labelpad=8)
    plt.ylabel("95% Bootstrap CI Width (Speedup Ratio)", fontsize=11, labelpad=8)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True, facecolor="white", edgecolor="none")
    plt.tight_layout()

    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path)
    plt.close()

    print(f"[TraceTrust] Saved CI width figures:\n  -> {png_path}\n  -> {pdf_path}")
    return png_path, pdf_path


def main():
    parser = argparse.ArgumentParser(description="Compute bootstrap confidence intervals for prefetcher speedups.")
    parser.add_argument("--input", "-i", required=True, help="Path to per-trace speedup CSV or raw results CSV")
    parser.add_argument("--baseline", "-b", default=DEFAULT_BASELINE, help=f"Baseline configuration name (default: {DEFAULT_BASELINE})")
    parser.add_argument("--exclude-baseline-from-ranking", action="store_true", help="Exclude baseline from bootstrap ranking")
    parser.add_argument("--output-dir", "-o", default="tables", help="Directory to save bootstrap_results.csv")
    parser.add_argument("--figures-dir", "-f", default="figures", help="Directory to save CI plots")
    parser.add_argument("--resamples", "-B", type=int, default=DEFAULT_BOOTSTRAP_COUNT, help="Number of bootstrap resamples (default: 1000)")
    parser.add_argument("--seed", "-s", type=int, default=DEFAULT_SEED, help="Random seed (default: 42)")
    parser.add_argument("--subsets", type=str, default="4,8,12,16,20,24,28,32,36,40", help="Comma-separated subset sizes")
    args = parser.parse_args()

    df = pd.read_csv(args.input, comment="#")
    if "speedup" not in df.columns:
        print(f"[TraceTrust] Input is raw results; calculating speedups first (Baseline: '{args.baseline}')...")
        is_valid, errors = validate_results_dataframe(df, baseline_config=args.baseline)
        if not is_valid:
            print(f"[TraceTrust] Error: Input validation failed: {errors}", file=sys.stderr)
            sys.exit(1)
        speedup_df = calculate_per_trace_speedup(df, baseline_config=args.baseline, retain_baseline=True)
    else:
        speedup_df = df

    subset_sizes = [int(x.strip()) for x in args.subsets.split(",")]

    print(f"[TraceTrust] Running Bootstrap Analysis (B={args.resamples}, Seed={args.seed}, Subsets={subset_sizes}, Baseline={args.baseline})...")
    try:
        results_df = run_bootstrap_sweep(
            speedup_df=speedup_df,
            subset_sizes=subset_sizes,
            selection_policy="random",
            num_resamples=args.resamples,
            seed=args.seed,
            baseline_config=args.baseline,
            exclude_baseline_from_ranking=args.exclude_baseline_from_ranking
        )
    except Exception as ex:
        print(f"[TraceTrust] Bootstrap execution failed: {ex}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    out_csv = os.path.join(args.output_dir, "bootstrap_results.csv")
    results_df.to_csv(out_csv, index=False)
    print(f"[TraceTrust] Saved bootstrap results table to '{out_csv}' ({len(results_df)} rows)")

    plot_ci_width_vs_subset_size(results_df, output_dir=args.figures_dir)


if __name__ == "__main__":
    main()
