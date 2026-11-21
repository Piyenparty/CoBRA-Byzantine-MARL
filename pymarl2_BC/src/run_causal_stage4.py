"""Run the fixed Stage 4 CPU study without overwriting earlier results."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from functools import partial
from pathlib import Path

import torch

from run_causal_stage3 import run_seed


def run_cpu_seed(options, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return run_seed(options, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[67, 79])
    parser.add_argument("--targets", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--k", nargs="+", type=int, default=[0, 5])
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--directional-returns", action="store_true")
    options = parser.parse_args()
    if (not set(options.targets) <= set(range(8)) or 1 not in options.targets
            or min(options.k) < 0 or options.warmup < 0 or options.eval_episodes < 1
            or len(set(options.seeds)) != len(options.seeds)):
        parser.error("Require unique seeds, valid targets including agent 1, and valid counts")
    options.k = sorted(set(options.k))
    options.targets = [1, *sorted(set(options.targets) - {1})]
    options.stage4, options.expect_zero = True, False
    options.device = "cpu"
    options.replay_episodes, options.batch_size, options.checkpoint = 8, 2, None
    paths = [options.output] + ([options.csv] if options.csv else [])
    if len({path.resolve() for path in paths}) != len(paths) or any(path.exists() for path in paths):
        parser.error("JSON and CSV must use distinct, new paths")
    execute = partial(run_cpu_seed, options)
    if options.workers == 1:
        runs = [execute(seed) for seed in options.seeds]
    else:
        with ProcessPoolExecutor(max_workers=options.workers) as executor:
            runs = list(executor.map(execute, options.seeds))

    counts = {name: sum(r["hdbscan_event"][name] for r in runs) for name in ("TP", "FP", "TN", "FN")}
    result = {"configuration": vars(options), "runs": runs, "detection": {
        **counts, "events": len(runs), "FNR": counts["FN"] / (counts["FN"] + counts["TP"]),
        "FPR": counts["FP"] / (counts["FP"] + counts["TN"]),
    }}
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, default=str, allow_nan=False)
    if options.csv:
        records = [row for run in runs for row in run["records"]]
        columns = list(dict.fromkeys(key for row in records for key in row))
        options.csv.parent.mkdir(parents=True, exist_ok=True)
        with options.csv.open("x", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, columns)
            writer.writeheader()
            for row in records:
                writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value
                                 for key, value in row.items()})


if __name__ == "__main__":
    main()
