import argparse
import csv
import json
import math
import os
from collections import Counter
from pathlib import Path

import campaign


CONFIGS = ("berti_pythia", "berti_l1d", "next_line")


def verify(result, trace, config):
    with result.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
    if tuple(reader.fieldnames or ()) != campaign.FIELDS or len(rows) != 1:
        raise ValueError("expected one result row with the campaign schema")
    row = rows[0]
    if (row["trace_id"], row["suite"], row["config"]) != (trace["path"], trace["suite"], config):
        raise ValueError("result identity does not match the frozen manifest")
    metadata = json.loads((result.parent.parent / "trace.json").read_text(encoding="utf-8"))
    if metadata != trace:
        raise ValueError("artifact trace metadata does not match the frozen manifest")
    ipc, mpki, instructions = campaign.counters(
        (result.parent / "champsim.log").read_text(encoding="utf-8")
    )
    if int(row["instructions"]) != instructions:
        raise ValueError("CSV instruction count differs from the simulator log")
    if not math.isclose(float(row["ipc"]), ipc, rel_tol=1e-12):
        raise ValueError("CSV IPC differs from the simulator log")
    if not math.isclose(float(row["llc_mpki"]), mpki, rel_tol=1e-12):
        raise ValueError("CSV LLC MPKI differs from the simulator log")
    return row


def collect(manifest, evidence, repairs, output, require_complete):
    traces = json.loads(manifest.read_text(encoding="utf-8"))
    if (len(traces) != 40 or len({row["id"] for row in traces}) != 40
            or len({row["path"] for row in traces}) != 40
            or Counter(row["suite"] for row in traces) != Counter({suite: 10 for suite in campaign.SUITES.values()})):
        raise ValueError("expected exactly 40 unique traces and 10 traces per suite")

    rows = []
    missing = []
    for trace in traces:
        trace_id = trace["id"]
        for config in CONFIGS:
            old = evidence / f"trace-{trace_id}" / config / "result.csv"
            new = repairs / f"repair-{trace_id}-{config}" / config / "result.csv"
            for candidate in (old, new):
                if not candidate.is_file():
                    continue
                try:
                    rows.append(verify(candidate, trace, config))
                    break
                except (ValueError, OSError) as error:
                    print(f"Rejected {candidate}: {error}", flush=True)
            else:
                missing.append(dict(trace=trace, config=config))
                print(f"Missing {trace_id} / {config}", flush=True)

    print(f"Verified {len(rows)}/120 rows; {len(missing)} missing.", flush=True)
    if require_complete and missing:
        raise SystemExit("Dataset is incomplete")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=campaign.FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    if require_complete:
        print("P19_RESULTS_CSV_BEGIN", flush=True)
        print(output.read_text(encoding="utf-8"), end="", flush=True)
        print("P19_RESULTS_CSV_END", flush=True)
    elif "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as target:
            print(f"missing={len(missing)}", file=target)
            print("matrix=" + json.dumps({"include": missing}, separators=(",", ":")), file=target)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    gather = commands.add_parser("collect")
    for name in ("manifest", "evidence", "repairs", "output"):
        gather.add_argument(name, type=Path)
    gather.add_argument("--complete", action="store_true")
    retry = commands.add_parser("run")
    retry.add_argument("trace", type=json.loads)
    retry.add_argument("config", choices=CONFIGS)
    retry.add_argument("binary_dir")
    retry.add_argument("evidence_dir")
    args = parser.parse_args()
    if args.action == "collect":
        collect(args.manifest, args.evidence, args.repairs, args.output, args.complete)
    else:
        config = args.config
        campaign.CONFIGS = {config: campaign.CONFIGS[config]}
        campaign.run_trace(args.trace, args.binary_dir, args.evidence_dir)


if __name__ == "__main__":
    main()
