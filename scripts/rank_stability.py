#!/usr/bin/env python3
"""
scripts/rank_stability.py
TraceTrust Ranking Stability & Kendall's Tau Module

Evaluates how many benchmark traces are required to produce a stable, reliable
ranking of prefetchers relative to the complete 40-trace pilot reference ranking.
Uses Kendall's rank correlation coefficient (tau) and exact ranking match percentages
across repeated subset sampling (R = 1,000 repetitions). Supports configurable baseline
(default: berti_pythia) and optional baseline exclusion.
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata
import matplotlib.pyplot as plt

# Ensure scripts directory is on path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calculate_speedup import compute_geomean, calculate_per_trace_speedup, DEFAULT_BASELINE
from validate_data import validate_results_dataframe

DEFAULT_SUBSETS = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40]
DEFAULT_REPETITIONS = 1000
DEFAULT_SEED = 42
CRITERION_THRESHOLD_PERCENT = 95.0
CRITERION_THRESHOLD_TAU = 0.90


def compute_reference_ranking(speedup_df: pd.DataFrame, prefetchers: list[str] | None = None) -> pd.DataFrame:
    """
    Computes the ground-truth reference ranking across all available traces in the dataset.

    Returns:
        DataFrame with columns: ['rank', 'prefetcher', 'reference_geomean_speedup', 'trace_count']
    """
    if speedup_df.empty:
        raise ValueError("Cannot establish reference ranking from an empty dataset.")

    if prefetchers is None:
        prefetchers = sorted(speedup_df["config"].unique())

    all_traces = speedup_df["trace_id"].unique()
    trace_count = len(all_traces)

    records = []
    for p in prefetchers:
        p_subset = speedup_df[speedup_df["config"] == p]
        if len(p_subset) < trace_count:
            missing = set(all_traces) - set(p_subset["trace_id"])
            raise ValueError(f"Prefetcher '{p}' is missing measurements on {len(missing)} traces.")
        
        gm = compute_geomean(p_subset["speedup"].values)
        records.append({
            "prefetcher": p,
            "reference_geomean_speedup": round(gm, 6),
            "trace_count": int(trace_count)
        })

    ref_df = pd.DataFrame(records)
    # Sort descending: highest speedup gets rank 1
    ref_df = ref_df.sort_values(by="reference_geomean_speedup", ascending=False).reset_index(drop=True)
    ref_df["rank"] = range(1, len(ref_df) + 1)
    
    cols = ["rank", "prefetcher", "reference_geomean_speedup", "trace_count"]
    return ref_df[cols]


def compute_kendall_tau(ranks_sample: list[float] | np.ndarray, ranks_reference: list[float] | np.ndarray) -> float:
    """
    Calculates Kendall's rank correlation coefficient (tau-b) between two ranking vectors.

    Tie Handling:
        Uses scipy.stats.kendalltau (variant='b') which explicitly adjusts for ties in both
        rankings. If one ranking has no variation, kendalltau returns NaN, which we handle
        as 0.0.
    """
    res = kendalltau(ranks_sample, ranks_reference, variant="b")
    tau = res.statistic
    if np.isnan(tau):
        return 0.0
    return float(tau)


def evaluate_subset_rankings(
    speedup_df: pd.DataFrame,
    subset_sizes: list[int] = DEFAULT_SUBSETS,
    repetitions: int = DEFAULT_REPETITIONS,
    seed: int = DEFAULT_SEED,
    selection_policy: str = "random",
    baseline_config: str = DEFAULT_BASELINE,
    exclude_baseline_from_ranking: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, int | None]:
    """
    Simulates repeated subset draws for each subset size k and evaluates ranking stability.

    Returns:
        (stability_df, reference_ranking_df, minimum_trace_count)
    """
    work_df = speedup_df.copy()
    if selection_policy not in {"random", "mpki"}:
        raise ValueError(f"Unknown selection policy: {selection_policy}")
    strata = None
    if selection_policy == "mpki":
        baseline_rows = speedup_df.loc[speedup_df["config"] == baseline_config]
        misses = baseline_rows.set_index("trace_id")["llc_mpki"]
        if not misses.index.is_unique or set(misses.index) != set(speedup_df["trace_id"]):
            raise ValueError("MPKI sampling requires exactly one baseline row per trace")
        if not np.isfinite(misses).all() or (misses < 0).any() or len(misses) % 4:
            raise ValueError("MPKI sampling requires finite nonnegative MPKI and four equal strata")
        if any(k % 4 for k in subset_sizes):
            raise ValueError("MPKI sampling requires subset sizes divisible by four")
        ordered_traces = misses.sort_index().sort_values(kind="stable").index.to_numpy()
        strata = np.split(ordered_traces, 4)
    if exclude_baseline_from_ranking:
        work_df = work_df[work_df["config"] != baseline_config].copy()

    all_traces = sorted(work_df["trace_id"].unique())
    total_traces = len(all_traces)
    prefetchers = sorted(work_df["config"].unique())

    # Check bounds
    invalid_subsets = [k for k in subset_sizes if k > total_traces]
    if invalid_subsets:
        raise ValueError(
            f"Requested subset sizes {invalid_subsets} exceed total available distinct traces ({total_traces})."
        )

    # 1. Establish reference ranking
    ref_df = compute_reference_ranking(work_df, prefetchers=prefetchers)
    pivot = work_df.pivot(index="trace_id", columns="config", values="speedup")[prefetchers]
    log_speedups = np.log(pivot)
    ref_rank_vector = rankdata(-log_speedups.to_numpy().mean(axis=0), method="average")

    rng = np.random.default_rng(seed)
    records = []

    for k in subset_sizes:
        actual_reps = 1 if k == total_traces else repetitions

        matches = 0
        taus = []

        for rep in range(actual_reps):
            if k == total_traces:
                sampled_traces = all_traces
            else:
                if strata is None:
                    sampled_traces = rng.choice(all_traces, size=k, replace=False)
                else:
                    sampled_traces = np.concatenate([
                        rng.choice(stratum, size=k // 4, replace=False) for stratum in strata
                    ])

            sample_scores = log_speedups.loc[sampled_traces].to_numpy().mean(axis=0)
            sample_ranks = rankdata(-sample_scores, method="average")
            if np.array_equal(sample_ranks, ref_rank_vector):
                matches += 1

            tau = compute_kendall_tau(sample_ranks, ref_rank_vector)
            taus.append(tau)

        match_pct = (matches / actual_reps) * 100.0
        mean_tau = float(np.mean(taus))
        std_tau = float(np.std(taus))
        min_tau = float(np.min(taus))
        max_tau = float(np.max(taus))

        records.append({
            "selection_policy": selection_policy,
            "subset_size": int(k),
            "repetition_count": int(actual_reps),
            "seed": int(seed),
            "match_percentage": match_pct,
            "mean_kendall_tau": mean_tau,
            "std_kendall_tau": round(std_tau, 4),
            "min_kendall_tau": round(min_tau, 4),
            "max_kendall_tau": round(max_tau, 4)
        })

    stability_df = pd.DataFrame(records)

    # Evaluate Minimum Trace Count Criterion
    k_star = None
    sorted_subsets = sorted(stability_df["subset_size"].unique())

    for k in sorted_subsets:
        sub_later = stability_df[stability_df["subset_size"] >= k]
        if (sub_later["match_percentage"].ge(CRITERION_THRESHOLD_PERCENT)
                & sub_later["mean_kendall_tau"].ge(CRITERION_THRESHOLD_TAU)).all():
            k_star = int(k)
            break

    stability_df["meets_95pct_criterion"] = stability_df["subset_size"].apply(
        lambda x: (k_star is not None and x >= k_star)
    )

    return stability_df, ref_df, k_star


def plot_ranking_stability_figures(stability_df: pd.DataFrame, k_star: int | None, output_dir: str = "figures") -> tuple[str, str]:
    """Generates publication-quality line plots for ranking match % and mean Kendall's tau."""
    os.makedirs(output_dir, exist_ok=True)
    match_png = os.path.join(output_dir, "ranking_match_vs_subset_size.png")
    match_pdf = os.path.join(output_dir, "ranking_match_vs_subset_size.pdf")
    tau_png = os.path.join(output_dir, "kendall_tau_vs_subset_size.png")
    tau_pdf = os.path.join(output_dir, "kendall_tau_vs_subset_size.pdf")

    # Figure 1: Match Percentage
    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(stability_df["subset_size"], stability_df["match_percentage"], marker="o", color="#003366", linewidth=2.2, label="Random Selection")
    plt.axhline(CRITERION_THRESHOLD_PERCENT, color="#CC0000", linestyle="--", linewidth=1.5, label="95% Stability Criterion")
    
    if k_star is not None:
        plt.axvline(k_star, color="#27AE60", linestyle=":", linewidth=2.0, label=f"Minimum Trace Count ($k^* = {k_star}$)")
        plt.scatter([k_star], [stability_df[stability_df['subset_size'] == k_star]['match_percentage'].values[0]], color="#27AE60", s=100, zorder=5)

    plt.title("Exact Prefetcher Ranking Match Percentage vs. Trace Subset Size (k)", fontsize=11.5, fontweight="bold", pad=12)
    plt.xlabel("Subset Size (k traces)", fontsize=11, labelpad=8)
    plt.ylabel("Exact Ranking Match Probability (%)", fontsize=11, labelpad=8)
    plt.ylim(-5, 105)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True, facecolor="white", loc="lower right")
    plt.tight_layout()
    plt.savefig(match_png, dpi=300)
    plt.savefig(match_pdf)
    plt.close()

    # Figure 2: Kendall's Tau
    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(stability_df["subset_size"], stability_df["mean_kendall_tau"], marker="s", color="#2C3E50", linewidth=2.2, label=r"Mean Kendall's $\tau$")
    plt.fill_between(
        stability_df["subset_size"],
        np.maximum(-1.0, stability_df["mean_kendall_tau"] - stability_df["std_kendall_tau"]),
        np.minimum(1.0, stability_df["mean_kendall_tau"] + stability_df["std_kendall_tau"]),
        color="#2C3E50",
        alpha=0.15,
        label=r"$\pm 1\ \sigma$ Uncertainty Band"
    )
    plt.axhline(1.0, color="#888888", linestyle=":", linewidth=1.2, label=r"Perfect Concordance ($\tau = 1.0$)")

    plt.title(r"Prefetcher Rank Concordance (Kendall's $\tau$) vs. Trace Subset Size (k)", fontsize=11.5, fontweight="bold", pad=12)
    plt.xlabel("Subset Size (k traces)", fontsize=11, labelpad=8)
    plt.ylabel(r"Kendall's Rank Correlation ($\tau$)", fontsize=11, labelpad=8)
    plt.ylim(-0.2, 1.05)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True, facecolor="white", loc="lower right")
    plt.tight_layout()
    plt.savefig(tau_png, dpi=300)
    plt.savefig(tau_pdf)
    plt.close()

    print(f"[TraceTrust] Generated stability plots:\n  -> {match_png}\n  -> {tau_png}")
    return match_png, tau_png


def main():
    parser = argparse.ArgumentParser(description="Evaluate prefetcher ranking stability and Kendall's tau across trace subsets.")
    parser.add_argument("--input", "-i", required=True, help="Path to per-trace speedup CSV or raw results CSV")
    parser.add_argument("--baseline", "-b", default=DEFAULT_BASELINE, help=f"Baseline configuration name (default: {DEFAULT_BASELINE})")
    parser.add_argument("--exclude-baseline-from-ranking", action="store_true", help="Exclude baseline from ranking evaluation")
    parser.add_argument("--output-dir", "-o", default="tables", help="Directory to save stability tables")
    parser.add_argument("--figures-dir", "-f", default="figures", help="Directory to save plots")
    parser.add_argument("--repetitions", "-R", type=int, default=DEFAULT_REPETITIONS, help=f"Subset repetitions (default: {DEFAULT_REPETITIONS})")
    parser.add_argument("--seed", "-s", type=int, default=DEFAULT_SEED, help=f"Random seed (default: {DEFAULT_SEED})")
    parser.add_argument("--subsets", type=str, default="4,8,12,16,20,24,28,32,36,40", help="Comma-separated subset sizes")
    parser.add_argument("--selection-policy", choices=["random", "mpki"], default="random")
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

    print(f"[TraceTrust] Evaluating Ranking Stability (R={args.repetitions}, Seed={args.seed}, Subsets={subset_sizes}, Baseline={args.baseline})...")
    try:
        stability_df, ref_df, k_star = evaluate_subset_rankings(
            speedup_df=speedup_df,
            subset_sizes=subset_sizes,
            repetitions=args.repetitions,
            seed=args.seed,
            selection_policy=args.selection_policy,
            baseline_config=args.baseline,
            exclude_baseline_from_ranking=args.exclude_baseline_from_ranking
        )
    except Exception as ex:
        print(f"[TraceTrust] Ranking evaluation failed: {ex}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    ref_path = os.path.join(args.output_dir, "reference_ranking.csv")
    stability_path = os.path.join(args.output_dir, "ranking_stability.csv")

    ref_df.to_csv(ref_path, index=False)
    stability_df.to_csv(stability_path, index=False)

    print(f"[TraceTrust] Reference Ranking saved to '{ref_path}':")
    for _, row in ref_df.iterrows():
        print(f"  Rank {row['rank']}: {row['prefetcher']} (Geomean Speedup: {row['reference_geomean_speedup']})")

    print(f"[TraceTrust] Stability Table saved to '{stability_path}' ({len(stability_df)} subset sizes)")
    
    if k_star is not None:
        print(f"[TraceTrust] RESULT: Minimum trace count is {k_star} with >=95% match and mean tau >=0.90.")
    else:
        print("[TraceTrust] RESULT: No minimum trace count was established under the predefined criterion.")

    plot_ranking_stability_figures(stability_df, k_star=k_star, output_dir=args.figures_dir)


if __name__ == "__main__":
    main()
