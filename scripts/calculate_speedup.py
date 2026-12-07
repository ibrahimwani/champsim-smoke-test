#!/usr/bin/env python3
"""
scripts/calculate_speedup.py
TraceTrust Speedup & Geometric Mean Module

Calculates per-trace speedup relative to a configurable baseline (default: berti_pythia),
retaining the baseline with speedup 1.0 (with an is_baseline flag), and derives overall
and per-suite geometric mean speedups for each evaluated prefetcher configuration.
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd

# Ensure scripts directory is on path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate_data import validate_results_dataframe, DEFAULT_BASELINE


def compute_geomean(speedups: np.ndarray | pd.Series | list[float]) -> float:
    """
    Computes the geometric mean of an array of positive speedup values using log-exp.

    Formula:
        GM = exp( (1 / N) * sum( ln(S_i) ) )
    """
    arr = np.asarray(speedups, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute geometric mean of an empty array.")
    if np.any(arr <= 0) or np.any(~np.isfinite(arr)):
        raise ValueError("Speedup values must be finite and strictly positive (> 0).")
    
    return float(np.exp(np.mean(np.log(arr))))


def calculate_per_trace_speedup(
    df: pd.DataFrame,
    baseline_config: str = DEFAULT_BASELINE,
    retain_baseline: bool = True
) -> pd.DataFrame:
    """
    Pairs each prefetcher measurement with its corresponding baseline measurement
    using trace_id, and calculates per-trace speedup.

    Args:
        df: DataFrame containing ChampSim results.
        baseline_config: Name of baseline configuration (default: berti_pythia).
        retain_baseline: If True, retains the baseline itself in output with speedup 1.0.

    Returns:
        DataFrame with columns:
        ['trace_id', 'suite', 'config', 'ipc', 'baseline_ipc', 'speedup', 'is_baseline', 'llc_mpki', 'instructions']
    """
    # Filter baseline runs
    baseline_df = df[df["config"] == baseline_config].copy()
    if baseline_df.empty:
        raise ValueError(f"Baseline configuration '{baseline_config}' not found in data.")

    baseline_subset = baseline_df[["trace_id", "ipc"]].rename(columns={"ipc": "baseline_ipc"})

    # Filter non-baseline configs
    non_baseline_df = df[df["config"] != baseline_config].copy()

    # Inner merge on trace_id for non-baseline configs
    merged = pd.merge(non_baseline_df, baseline_subset, on="trace_id", how="inner")
    merged["speedup"] = merged["ipc"] / merged["baseline_ipc"]
    merged["is_baseline"] = False

    if retain_baseline:
        # Create baseline records with speedup = 1.0
        baseline_recs = baseline_df.copy()
        baseline_recs["baseline_ipc"] = baseline_recs["ipc"]
        baseline_recs["speedup"] = 1.0
        baseline_recs["is_baseline"] = True
        
        all_speedup_df = pd.concat([merged, baseline_recs], ignore_index=True)
    else:
        all_speedup_df = merged

    cols = ["trace_id", "suite", "config", "ipc", "baseline_ipc", "speedup", "is_baseline", "llc_mpki", "instructions"]
    available_cols = [c for c in cols if c in all_speedup_df.columns]
    return all_speedup_df[available_cols].sort_values(by=["config", "suite", "trace_id"]).reset_index(drop=True)


def calculate_geomean_summary(speedup_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates the overall geometric mean speedup, min, max, count, and is_baseline for each prefetcher.
    """
    records = []
    for config, group in speedup_df.groupby("config"):
        speedups = group["speedup"].values
        gm = compute_geomean(speedups)
        is_bl = bool(group["is_baseline"].iloc[0]) if "is_baseline" in group.columns else False
        records.append({
            "config": config,
            "geomean_speedup": round(gm, 6),
            "min_speedup": round(float(np.min(speedups)), 6),
            "max_speedup": round(float(np.max(speedups)), 6),
            "trace_count": int(len(speedups)),
            "is_baseline": is_bl
        })

    summary_df = pd.DataFrame(records).sort_values(by="geomean_speedup", ascending=False).reset_index(drop=True)
    return summary_df


def calculate_geomean_by_suite(speedup_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates geometric mean speedup grouped by prefetcher and benchmark suite.
    """
    records = []
    for (config, suite), group in speedup_df.groupby(["config", "suite"]):
        speedups = group["speedup"].values
        gm = compute_geomean(speedups)
        is_bl = bool(group["is_baseline"].iloc[0]) if "is_baseline" in group.columns else False
        records.append({
            "config": config,
            "suite": suite,
            "geomean_speedup": round(gm, 6),
            "trace_count": int(len(speedups)),
            "is_baseline": is_bl
        })

    suite_df = pd.DataFrame(records).sort_values(by=["config", "suite"]).reset_index(drop=True)
    return suite_df


def process_speedup_pipeline(
    input_csv: str,
    output_dir: str = "tables",
    baseline: str = DEFAULT_BASELINE,
    retain_baseline: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs data validation, per-trace speedup calculation, and outputs CSV tables."""
    raw_df = pd.read_csv(input_csv, comment="#")
    is_valid, errors = validate_results_dataframe(raw_df, baseline_config=baseline)
    if not is_valid:
        raise ValueError(f"Input data failed validation:\n" + "\n".join(f" - {e}" for e in errors))

    speedup_df = calculate_per_trace_speedup(raw_df, baseline_config=baseline, retain_baseline=retain_baseline)
    geomean_summary = calculate_geomean_summary(speedup_df)
    suite_summary = calculate_geomean_by_suite(speedup_df)

    os.makedirs(output_dir, exist_ok=True)
    per_trace_path = os.path.join(output_dir, "per_trace_speedup.csv")
    geomean_path = os.path.join(output_dir, "geomean_speedup.csv")
    suite_path = os.path.join(output_dir, "geomean_by_suite.csv")

    speedup_df.to_csv(per_trace_path, index=False)
    geomean_summary.to_csv(geomean_path, index=False)
    suite_summary.to_csv(suite_path, index=False)

    print(f"[TraceTrust] Generated '{per_trace_path}' ({len(speedup_df)} rows, baseline: '{baseline}')")
    print(f"[TraceTrust] Generated '{geomean_path}' ({len(geomean_summary)} configs)")
    print(f"[TraceTrust] Generated '{suite_path}' ({len(suite_summary)} rows)")

    return speedup_df, geomean_summary


def main():
    parser = argparse.ArgumentParser(description="Calculate per-trace and geometric mean speedups from ChampSim results.")
    parser.add_argument("--input", "-i", required=True, help="Path to raw results CSV")
    parser.add_argument("--output-dir", "-o", default="tables", help="Directory to save generated CSV tables (default: tables/)")
    parser.add_argument("--baseline", "-b", default=DEFAULT_BASELINE, help=f"Baseline configuration name (default: {DEFAULT_BASELINE})")
    parser.add_argument("--exclude-baseline", action="store_true", help="Exclude baseline itself from the output tables")
    args = parser.parse_args()

    try:
        process_speedup_pipeline(
            args.input,
            output_dir=args.output_dir,
            baseline=args.baseline,
            retain_baseline=(not args.exclude_baseline)
        )
    except Exception as ex:
        print(f"[TraceTrust] Error processing speedup calculations: {ex}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
