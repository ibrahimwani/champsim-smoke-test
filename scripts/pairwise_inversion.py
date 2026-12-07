#!/usr/bin/env python3
"""
scripts/pairwise_inversion.py
TraceTrust Pairwise Ranking Inversion Probability Module

Evaluates how frequently the relative ranking between any two prefetchers
reverses across repeated trace subset sampling (R = 1,000 repetitions)
over subset sizes k in {4, 8, 12, 16, 20, 24, 28, 32, 36, 40}.
Supports configurable baseline (default: berti_pythia) and optional baseline exclusion.
"""

import sys
import os
import argparse
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure scripts directory is on path for module imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calculate_speedup import compute_geomean, calculate_per_trace_speedup, DEFAULT_BASELINE
from validate_data import validate_results_dataframe

DEFAULT_SUBSETS = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40]
DEFAULT_REPETITIONS = 1000
DEFAULT_SEED = 42
TOLERANCE = 1e-9


def get_canonical_pairs(ref_geomeans: dict[str, float], tol: float = TOLERANCE) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """
    Identifies all unique pairs of prefetchers and assigns canonical ordering
    such that Prefetcher A has a strictly higher reference geomean than Prefetcher B.

    Returns:
        (resolved_pairs, tied_reference_pairs)
        where resolved_pairs = [(A, B), ...] with GM_A > GM_B
        and tied_reference_pairs = [(A, B), ...] with |GM_A - GM_B| <= tol
    """
    prefetchers = sorted(ref_geomeans.keys())
    resolved_pairs = []
    tied_pairs = []

    for p1, p2 in itertools.combinations(prefetchers, 2):
        gm1 = ref_geomeans[p1]
        gm2 = ref_geomeans[p2]

        if abs(gm1 - gm2) <= tol:
            tied_pairs.append((p1, p2))
        elif gm1 > gm2:
            resolved_pairs.append((p1, p2))
        else:
            resolved_pairs.append((p2, p1))

    return resolved_pairs, tied_pairs


def evaluate_pairwise_inversions(
    speedup_df: pd.DataFrame,
    subset_sizes: list[int] = DEFAULT_SUBSETS,
    repetitions: int = DEFAULT_REPETITIONS,
    seed: int = DEFAULT_SEED,
    selection_policy: str = "random",
    baseline_config: str = DEFAULT_BASELINE,
    exclude_baseline_from_ranking: bool = False,
    tol: float = TOLERANCE
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """
    Evaluates pairwise ranking inversion probabilities across subset sizes k.

    Returns:
        (inversion_results_df, tied_reference_pairs)
    """
    if speedup_df.empty:
        raise ValueError("Cannot evaluate pairwise inversions on an empty speedup dataset.")

    work_df = speedup_df.copy()
    if exclude_baseline_from_ranking:
        work_df = work_df[work_df["config"] != baseline_config].copy()

    # Validate finite positive speedups
    if not pd.api.types.is_numeric_dtype(work_df["speedup"]):
        raise ValueError("Column 'speedup' must be numeric.")
    if np.any(work_df["speedup"] <= 0) or np.any(~np.isfinite(work_df["speedup"])):
        raise ValueError("Speedup values must be finite and strictly positive (> 0).")

    all_traces = sorted(work_df["trace_id"].unique())
    total_traces = len(all_traces)
    prefetchers = sorted(work_df["config"].unique())

    if len(prefetchers) < 2:
        raise ValueError(f"At least 2 prefetcher configurations required for pairwise analysis, found {len(prefetchers)}.")

    for p in prefetchers:
        p_traces = set(work_df[work_df["config"] == p]["trace_id"].unique())
        missing = set(all_traces) - p_traces
        if missing:
            raise ValueError(f"Prefetcher '{p}' is missing measurements on {len(missing)} traces (e.g., {list(missing)[:3]}).")

    invalid_subsets = [k for k in subset_sizes if k > total_traces]
    if invalid_subsets:
        raise ValueError(f"Requested subset sizes {invalid_subsets} exceed available distinct traces ({total_traces}).")

    # 1. Compute reference geomean for each prefetcher
    ref_geomeans = {}
    for p in prefetchers:
        p_vals = work_df[work_df["config"] == p]["speedup"].values
        ref_geomeans[p] = compute_geomean(p_vals)

    # 2. Establish canonical pairs
    resolved_pairs, tied_pairs = get_canonical_pairs(ref_geomeans, tol=tol)

    pivot = work_df.pivot(index="trace_id", columns="config", values="speedup")[prefetchers]

    rng = np.random.default_rng(seed)
    records = []

    for k in subset_sizes:
        actual_reps = 1 if k == total_traces else repetitions

        pair_counts = {pair: {"inversions": 0, "ties": 0, "correct": 0} for pair in resolved_pairs}

        for rep in range(actual_reps):
            if k == total_traces:
                sampled_traces = all_traces
            else:
                if selection_policy == "random":
                    sampled_traces = rng.choice(all_traces, size=k, replace=False)
                else:
                    raise NotImplementedError(f"Policy '{selection_policy}' not yet integrated.")

            sub_speedups = pivot.loc[sampled_traces].values
            sub_gms = np.exp(np.mean(np.log(sub_speedups), axis=0))
            gm_dict = {p: sub_gms[idx] for idx, p in enumerate(prefetchers)}

            for pA, pB in resolved_pairs:
                gmA = gm_dict[pA]
                gmB = gm_dict[pB]
                diff = gmA - gmB

                if abs(diff) <= tol:
                    pair_counts[(pA, pB)]["ties"] += 1
                elif diff > 0:
                    pair_counts[(pA, pB)]["correct"] += 1
                else:
                    pair_counts[(pA, pB)]["inversions"] += 1

        for pA, pB in resolved_pairs:
            cnt = pair_counts[(pA, pB)]
            inversions = cnt["inversions"]
            ties = cnt["ties"]
            correct = cnt["correct"]

            assert inversions + ties + correct == actual_reps, (
                f"Accounting mismatch for pair ({pA}, {pB}) at k={k}: "
                f"{inversions} + {ties} + {correct} != {actual_reps}"
            )

            inv_prob = (inversions / actual_reps) * 100.0
            tie_pct = (ties / actual_reps) * 100.0

            records.append({
                "prefetcher_a": pA,
                "prefetcher_b": pB,
                "k": int(k),
                "total_subsets": int(actual_reps),
                "inversions": int(inversions),
                "ties": int(ties),
                "correct_orderings": int(correct),
                "inversion_probability": round(inv_prob, 2),
                "tie_percentage": round(tie_pct, 2),
                "random_seed": int(seed)
            })

    results_df = pd.DataFrame(records)
    return results_df, tied_pairs


def plot_pairwise_inversion_figures(
    inversion_df: pd.DataFrame,
    output_dir: str = "figures"
) -> tuple[str, str]:
    """Generates publication-quality plots of pairwise ranking inversion probability vs. k."""
    os.makedirs(output_dir, exist_ok=True)
    png_path = os.path.join(output_dir, "pairwise_inversion_probability.png")
    pdf_path = os.path.join(output_dir, "pairwise_inversion_probability.pdf")

    plt.figure(figsize=(8.5, 5.2), dpi=300)

    pairs = inversion_df[["prefetcher_a", "prefetcher_b"]].drop_duplicates().values
    markers = ["o", "s", "^", "D", "v", "p"]
    colors = ["#CC0000", "#003366", "#27AE60", "#E67E22", "#8E44AD", "#16A085"]

    for idx, (pA, pB) in enumerate(pairs):
        sub = inversion_df[(inversion_df["prefetcher_a"] == pA) & (inversion_df["prefetcher_b"] == pB)].sort_values(by="k")
        label = f"{pA} vs. {pB} (Ref: {pA} > {pB})"
        plt.plot(
            sub["k"],
            sub["inversion_probability"],
            marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            linewidth=2.2,
            markersize=6,
            label=label
        )

    plt.title("Pairwise Prefetcher Ranking Inversion Probability vs. Subset Size (k)", fontsize=11.5, fontweight="bold", pad=12)
    plt.xlabel("Subset Size (k traces)", fontsize=11, labelpad=8)
    plt.ylabel("Inversion Probability (%)", fontsize=11, labelpad=8)
    plt.ylim(-2, 102)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9.5, loc="upper right")
    plt.tight_layout()

    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path)
    plt.close()

    print(f"[TraceTrust] Generated pairwise inversion plots:\n  -> {png_path}\n  -> {pdf_path}")
    return png_path, pdf_path


def main():
    parser = argparse.ArgumentParser(description="Evaluate pairwise prefetcher ranking inversion probabilities.")
    parser.add_argument("--input", "-i", required=True, help="Path to per-trace speedup CSV or raw results CSV")
    parser.add_argument("--baseline", "-b", default=DEFAULT_BASELINE, help=f"Baseline configuration name (default: {DEFAULT_BASELINE})")
    parser.add_argument("--exclude-baseline-from-ranking", action="store_true", help="Exclude baseline from pairwise ranking")
    parser.add_argument("--output-dir", "-o", default="tables", help="Directory to save tables")
    parser.add_argument("--figures-dir", "-f", default="figures", help="Directory to save figures")
    parser.add_argument("--repetitions", "-R", type=int, default=DEFAULT_REPETITIONS, help=f"Subset repetitions (default: {DEFAULT_REPETITIONS})")
    parser.add_argument("--seed", "-s", type=int, default=DEFAULT_SEED, help=f"Random seed (default: {DEFAULT_SEED})")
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

    print(f"[TraceTrust] Running Pairwise Inversion Analysis (R={args.repetitions}, Seed={args.seed}, Subsets={subset_sizes}, Baseline={args.baseline})...")
    try:
        inversion_df, tied_pairs = evaluate_pairwise_inversions(
            speedup_df=speedup_df,
            subset_sizes=subset_sizes,
            repetitions=args.repetitions,
            seed=args.seed,
            baseline_config=args.baseline,
            exclude_baseline_from_ranking=args.exclude_baseline_from_ranking
        )
    except Exception as ex:
        print(f"[TraceTrust] Pairwise inversion execution failed: {ex}", file=sys.stderr)
        sys.exit(1)

    if tied_pairs:
        print(f"[TraceTrust] NOTICE: Found {len(tied_pairs)} tied reference pair(s) reported as unresolved: {tied_pairs}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_csv = os.path.join(args.output_dir, "pairwise_inversion_probability.csv")
    inversion_df.to_csv(out_csv, index=False)
    print(f"[TraceTrust] Saved pairwise inversion table to '{out_csv}' ({len(inversion_df)} rows)")

    plot_pairwise_inversion_figures(inversion_df, output_dir=args.figures_dir)


if __name__ == "__main__":
    main()
