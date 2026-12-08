import csv
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import subprocess
import sys
from urllib.parse import quote


BASE_URL = "https://traces.rbera.com/dpc4"
SUITES = {"SPEC17/": "spec17", "Graph/GAP/": "gap", "gtrace_v2/": "google", "ai-ml/": "ai-ml"}
CONFIGS = {
    "berti_pythia": ("berti", "pythia"),
    "berti_l1d": ("berti", "no"),
    "next_line": ("next_line", "no"),
    "no_prefetch": ("no", "no"),
}
FIELDS = ("trace_id", "suite", "config", "ipc", "llc_mpki", "instructions")
INSTRUCTIONS = 250_000_000


def plan(manifest_path, output_path):
    with Path(manifest_path).open(encoding="utf-8") as source:
        manifest = list(csv.DictReader((row for row in source if not row.startswith("#")), delimiter="\t"))
    eligible = sorted(
        (row for row in manifest if row["path"].endswith((".gz", ".xz"))
         and int(row["size_bytes"]) > 0),
        key=lambda row: row["path"],
    )
    rng = random.Random(42)
    traces = []
    for prefix, suite in SUITES.items():
        candidates = [row for row in eligible if row["path"].startswith(prefix)]
        for index, row in enumerate(rng.sample(candidates, 10), start=1):
            traces.append({
                "id": f"{suite}-{index:02d}",
                "suite": suite,
                "path": row["path"],
                "size": int(row["size_bytes"]),
                "etag": row["etag"],
                "pilot": index == 1,
            })
    if len({row["path"] for row in traces}) != 40:
        raise ValueError("Expected 40 distinct traces in the frozen manifest")
    Path(output_path).write_text(json.dumps(traces, indent=2) + "\n", encoding="utf-8")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        for key, group in (("pilot", [row for row in traces if row["pilot"]]),
                           ("batch", [row for row in traces if not row["pilot"]])):
            print(f"{key}={json.dumps({'include': group}, separators=(',', ':'))}", file=output)


def configure(config, source, output):
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    if data["num_cores"] != 1 or (data["L1D"]["prefetcher"], data["L2C"]["prefetcher"]) != CONFIGS["berti_pythia"]:
        raise ValueError("Unexpected DPC-4 full-bandwidth baseline")
    data["L1D"]["prefetcher"], data["L2C"]["prefetcher"] = CONFIGS[config]
    data["executable_name"] = config
    Path(output).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def counters(log, minimum=INSTRUCTIONS):
    _, separator, summary = log.partition("Region of Interest Statistics")
    if not separator:
        raise ValueError("ChampSim did not print a region-of-interest summary")
    cpu = re.findall(r"^CPU\s+0\s+cumulative IPC:\s*\S+\s+instructions:\s*(\d+)\s+cycles:\s*(\d+)", summary, re.M)
    llc = re.findall(r"^(?:cpu0->)?(?:cpu0_)?LLC\s+TOTAL\s+ACCESS:\s*\d+\s+HIT:\s*\d+\s+MISS:\s*(\d+)", summary, re.M)
    if len(cpu) != 1 or len(llc) != 1:
        raise ValueError(f"Expected one CPU and one LLC summary, found {len(cpu)} and {len(llc)}")
    instructions, cycles = map(int, cpu[0])
    if instructions < minimum or cycles <= 0:
        raise ValueError(f"Invalid ROI counters: {instructions=}, {cycles=}, {minimum=}")
    return instructions / cycles, 1000 * int(llc[0]) / instructions, instructions


def run_trace(trace, binary_dir, evidence_dir, config=None):
    configs = CONFIGS if config is None else (config,)
    if config is not None and config not in CONFIGS:
        raise ValueError(f"Unknown configuration: {config}")
    evidence = Path(evidence_dir)
    evidence.mkdir()
    (evidence / "trace.json").write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
    available = shutil.disk_usage(".").free
    if available < trace["size"] + 512 * 1024**2:
        raise ValueError(f"Trace requires {trace['size']} bytes, with {available} bytes available")
    path = PurePosixPath(trace["path"])
    filename = Path(path.name)
    url = f"{BASE_URL}/{quote(str(path), safe='/')}"
    subprocess.run(["curl", "--fail", "--location", "--retry", "4", "--retry-all-errors",
                    "--max-time", "1800", "--output", str(filename), url], check=True)
    if filename.stat().st_size != trace["size"]:
        raise ValueError(f"Downloaded trace does not match the frozen size: {path}")
    errors = []
    for config in configs:
        output = evidence / config
        output.mkdir()
        log_path = output / "champsim.log"
        command = ["/usr/bin/time", "-v", "-o", str(output / "resources.txt"),
                   str(Path(binary_dir) / config), "--hide-heartbeat", "--warmup-instructions", "0",
                   "--simulation-instructions", str(INSTRUCTIONS), str(filename)]
        try:
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            ipc, mpki, instructions = counters(log_path.read_text(encoding="utf-8"))
            with (output / "result.csv").open("w", newline="", encoding="utf-8") as result:
                writer = csv.writer(result)
                writer.writerow(FIELDS)
                writer.writerow([str(path), trace["suite"], config, ipc, mpki, instructions])
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            print(f"::error::{trace['id']} {config}: {error}", flush=True)
            errors.append(config)
    (evidence / "disk.json").write_text(json.dumps({
        "available_before_bytes": available,
        "available_after_bytes": shutil.disk_usage(".").free,
        "trace_bytes": filename.stat().st_size,
    }) + "\n", encoding="utf-8")
    if errors:
        raise SystemExit(f"Failed configurations for {path}: {', '.join(errors)}")


def read_results(evidence_dir):
    records = {}
    for result in Path(evidence_dir).rglob("result.csv"):
        with result.open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            rows = list(reader)
            if tuple(reader.fieldnames or ()) != FIELDS or len(rows) != 1:
                raise ValueError(f"Unexpected CSV shape: {result}")
        row = rows[0]
        key = (row["trace_id"], row["suite"], row["config"])
        ipc, mpki = float(row["ipc"]), float(row["llc_mpki"])
        if (key in records or not math.isfinite(ipc) or ipc <= 0
                or not math.isfinite(mpki) or mpki < 0 or int(row["instructions"]) < INSTRUCTIONS):
            raise ValueError(f"Duplicate or invalid result: {key}")
        records[key] = row
    return records


def missing_matrix(manifest_path, evidence_dir):
    traces = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    expected = {(trace["path"], trace["suite"], config) for trace in traces for config in CONFIGS}
    if len(traces) != 40 or len(expected) != 160 or len({trace["id"] for trace in traces}) != 40:
        raise ValueError("Expected the frozen manifest of 40 distinct traces")
    records = read_results(evidence_dir)
    if records.keys() - expected:
        raise ValueError(f"Unexpected previous results: {sorted(records.keys() - expected)[:5]}")
    missing = [{"trace": trace, "config": config} for trace in traces for config in CONFIGS
               if (trace["path"], trace["suite"], config) not in records]
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"matrix={json.dumps({'include': missing}, separators=(',', ':'))}", file=output)
        print(f"count={len(missing)}", file=output)
    print(f"Found {len(records)} completed simulations and {len(missing)} missing simulations.")
    for job in missing:
        print(f"Missing {job['trace']['id']} / {job['config']}")


def combine(manifest_path, evidence_dir, output_path, stage):
    traces = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    expected = {(row["path"], row["suite"], config) for row in traces
                if stage == "all" or row["pilot"] for config in CONFIGS}
    records = read_results(evidence_dir)
    missing, unexpected = expected - records.keys(), records.keys() - expected
    if missing or unexpected:
        raise ValueError(f"{len(missing)} missing and {len(unexpected)} unexpected rows; first missing: {sorted(missing)[:5]}")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records[key] for key in sorted(records))
    print(f"Validated {len(records)} simulation results in {target}")


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "plan":
        plan(*args)
    elif action == "configure":
        configure(*args)
    elif action == "run":
        run_trace(json.loads(args[0]), *args[1:])
    elif action == "missing":
        missing_matrix(*args)
    elif action == "combine":
        combine(*args)
    else:
        raise SystemExit(f"Unknown action: {action}")
