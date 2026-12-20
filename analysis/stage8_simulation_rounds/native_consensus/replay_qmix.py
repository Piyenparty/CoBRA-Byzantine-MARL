"""Recompute the Stage 8 decision and mixer output for one trusted archived round."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import replay_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("round", type=int)
    args = parser.parse_args()
    schedule = json.loads(args.manifest.read_text())
    row = schedule[str(args.round)]
    with redirect_stdout(sys.stderr):
        result = replay_worker.run(args.stage.resolve(), args.bank.resolve(), row["seed"], [row["event"]],
                                   include_qmix=True)
    case, = result["cases"]
    print(json.dumps({
        "iteration": args.round,
        "episode": row["episode"],
        "evidence": case["result"],
        "shape": case["qmix"]["shape"],
        "qtot": case["qmix"]["qtot"],
    }, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
