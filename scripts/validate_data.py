#!/usr/bin/env python3
"""
scripts/validate_data.py
TraceTrust Data Validation Module

Validates incoming ChampSim experimental result CSV files against the required schema,
checking for column integrity, positive finite IPCs, valid instruction counts, duplicate
keys, baseline presence, and matching runs for all configurations across traces.
"""

import sys
import argparse
import pandas as pd
import numpy as np

REQUIRED_COLUMNS = ["trace_id", "suite", "config", "ipc", "llc_mpki", "instructions"]
VALID_SUITES = {"spec17", "gap", "google", "ai-ml"}
DEFAULT_BASELINE = "berti_pythia"


def validate_results_dataframe(
    df: pd.DataFrame,
    baseline_config: str = DEFAULT_BASELINE,
    expected_traces: int | None = None
) -> tuple[bool, list[str]]:
    """
    Validates a pandas DataFrame containing experimental ChampSim results.

    Args:
        df: Input DataFrame.
        baseline_config: Name of the reference baseline configuration.
        expected_traces: Optional integer specifying expected number of distinct traces.

    Returns:
        (is_valid, error_messages)
    """
    errors = []

    # 1. Check required columns
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}. Expected {REQUIRED_COLUMNS}")
        return False, errors  # Cannot proceed with deep checks if columns missing

    # 2. Check for null or NaN values in required columns
    for col in REQUIRED_COLUMNS:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            errors.append(f"Column '{col}' contains {null_count} null/NaN values.")

    # 3. Validate IPC: numeric, finite, strictly positive
    if not pd.api.types.is_numeric_dtype(df["ipc"]):
        errors.append("Column 'ipc' must be numeric.")
    else:
        invalid_ipc = df[~np.isfinite(df["ipc"]) | (df["ipc"] <= 0)]
        if not invalid_ipc.empty:
            errors.append(f"Found {len(invalid_ipc)} non-positive or non-finite IPC values (e.g., <= 0, NaN, Inf).")

    # 4. Validate LLC MPKI: numeric, finite, non-negative
    if not pd.api.types.is_numeric_dtype(df["llc_mpki"]):
        errors.append("Column 'llc_mpki' must be numeric.")
    else:
        invalid_mpki = df[~np.isfinite(df["llc_mpki"]) | (df["llc_mpki"] < 0)]
        if not invalid_mpki.empty:
            errors.append(f"Found {len(invalid_mpki)} negative or non-finite LLC MPKI values.")

    # 5. Validate Instructions: numeric, >= 0
    if not pd.api.types.is_numeric_dtype(df["instructions"]):
        errors.append("Column 'instructions' must be numeric.")
    else:
        invalid_inst = df[df["instructions"] < 0]
        if not invalid_inst.empty:
            errors.append(f"Found {len(invalid_inst)} negative instruction counts.")

    # 6. Check for duplicate (trace_id, config) entries
    duplicates = df[df.duplicated(subset=["trace_id", "config"], keep=False)]
    if not duplicates.empty:
        dup_keys = duplicates[["trace_id", "config"]].drop_duplicates().values.tolist()
        errors.append(f"Found duplicate (trace_id, config) entries for: {dup_keys[:5]} (showing up to 5).")

    # 7. Check for baseline presence
    configs_present = set(df["config"].dropna().unique())
    all_traces = set(df["trace_id"].dropna().unique())

    if baseline_config not in configs_present:
        errors.append(f"Baseline configuration '{baseline_config}' is missing from the dataset. Found configs: {configs_present}")
    else:
        baseline_traces = set(df[df["config"] == baseline_config]["trace_id"].unique())
        missing_baseline = all_traces - baseline_traces
        if missing_baseline:
            errors.append(f"{len(missing_baseline)} traces lack a corresponding '{baseline_config}' baseline entry (e.g., {list(missing_baseline)[:5]}).")

        # 8. Check that every configuration is evaluated on all traces
        for cfg in configs_present:
            cfg_traces = set(df[df["config"] == cfg]["trace_id"].unique())
            missing_for_cfg = all_traces - cfg_traces
            if missing_for_cfg:
                errors.append(f"Configuration '{cfg}' is missing runs for {len(missing_for_cfg)} traces (e.g., {list(missing_for_cfg)[:3]}).")

    # 9. Check expected trace count if requested
    if expected_traces is not None:
        actual_traces = len(all_traces)
        if actual_traces != expected_traces:
            errors.append(f"Expected exactly {expected_traces} traces, but found {actual_traces}.")
        expected_total_runs = expected_traces * len(configs_present)
        if len(df) != expected_total_runs:
            errors.append(f"Expected {expected_total_runs} total runs ({expected_traces} traces x {len(configs_present)} configs), found {len(df)}.")

    is_valid = len(errors) == 0
    return is_valid, errors


def validate_file(
    filepath: str,
    baseline_config: str = DEFAULT_BASELINE,
    expected_traces: int | None = None
) -> tuple[bool, list[str]]:
    """Reads a CSV file and validates its contents."""
    try:
        df = pd.read_csv(filepath, comment="#")
    except Exception as ex:
        return False, [f"Failed to read CSV file '{filepath}': {ex}"]

    return validate_results_dataframe(df, baseline_config=baseline_config, expected_traces=expected_traces)


def main():
    parser = argparse.ArgumentParser(description="Validate ChampSim results CSV for TraceTrust statistical pipeline.")
    parser.add_argument("--input", "-i", required=True, help="Path to results CSV file")
    parser.add_argument("--baseline", "-b", default=DEFAULT_BASELINE, help=f"Baseline configuration name (default: {DEFAULT_BASELINE})")
    parser.add_argument("--expected-traces", "-n", type=int, default=None, help="Expected number of distinct traces (e.g. 40)")
    args = parser.parse_args()

    print(f"[TraceTrust] Validating '{args.input}' (Baseline: '{args.baseline}', Expected Traces: {args.expected_traces})...")
    is_valid, errors = validate_file(args.input, baseline_config=args.baseline, expected_traces=args.expected_traces)

    if is_valid:
        print("[TraceTrust] SUCCESS: Data validation PASSED. All columns and constraints are valid.")
        sys.exit(0)
    else:
        print(f"[TraceTrust] ERROR: Data validation FAILED with {len(errors)} issue(s):")
        for i, err in enumerate(errors, 1):
            print(f"  {i}. {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
