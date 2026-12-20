"""Run a scoped loopback integration test around the native Go append path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent


def replay(worker, stage, bank, root, name):
    replay_dir = root / "replays"
    loc = replay_dir / f"{name}.json"
    worker_env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                  "OMP_NUM_THREADS": "1", "SDL_VIDEODRIVER": "dummy", "PYTHONDONTWRITEBYTECODE": "1"}
    with (replay_dir / f"{name}.log").open("w") as log:
        subprocess.run([sys.executable, str(worker), "--stage", str(stage), "--bank", str(bank),
                        "--seed", "93401", "--events", "4", "--output", str(loc)],
                       env=worker_env, stdout=log, stderr=subprocess.STDOUT, timeout=75, check=True)
    data = json.loads(loc.read_text())
    case = data["cases"][0]
    assert case["event"] == 4 and case["scenario"] == 3
    rec = case["result"]
    out = {**rec, "version": rec["decision_version"]}
    del out["decision_version"]
    for audit in out["audits"]:
        for old, new in (("delta_loss", "DeltaLoss"), ("keep_loss", "KeepLoss"), ("replace_loss", "ReplaceLoss")):
            audit[new] = audit.pop(old)
    print(json.dumps(out, allow_nan=False))


def run(args):
    root = args.output.resolve()
    root.mkdir(mode=0o700, parents=True)
    go_source = args.go_source.resolve()
    copied = root / "build"
    target = copied / "DistSys"
    target.mkdir(parents=True)
    # No keys, experimental checkpoints, or host-side scripts are copied here.
    source_hashes = {}
    for p in sorted((go_source / "DistSys").glob("*.go")):
        data = p.read_bytes()
        source_hashes[p.name] = hashlib.sha256(data).hexdigest()
        # Never allow the fixture to read or write the user's live shared mailbox.
        data = data.replace(b'"/dev/shm/shared_sync/', ('"' + str(root / "mailbox") + "/").encode())
        if p.name == "main.go":
            start = data.index(b"func addBlockToChain(")
            end = data.index(b"func sendBlock(", start)
            append = data[start:end]
            assert append.count(b"go sendBlock(block)") == 1
            data = data[:start] + append.replace(b"go sendBlock(block)", b"// Integration fixture ends at append.") + data[end:]
        (target / p.name).write_bytes(data)
    for name in ("go.mod", "go.sum", "compatible.mod", "compatible.sum"):
        (copied / name).write_bytes((go_source / name).read_bytes())
    (target / "pilot_network_test.go").write_bytes((HERE / "pilot_network_test.go").read_bytes())
    binary = root / "pilot.test"
    with (root / "build.log").open("w") as log:
        # The original sources have legacy Printf diagnostics. Build this test without vet.
        subprocess.run(["go", "test", "-vet=off", "-buildvcs=false", "-mod=readonly", "-modfile=compatible.mod",
                        "-c", "-o", str(binary), "./DistSys"], cwd=copied, check=True,
                       timeout=150, stdout=log, stderr=subprocess.STDOUT)
    print("Go test binary built from original sources plus scoped harness", flush=True)

    proofs = root / "proofs"
    proofs.mkdir(mode=0o700)
    (root / "replays").mkdir(mode=0o700)
    env = {**os.environ, "COBRA_PILOT_OUTPUT": str(root), "COBRA_PILOT_PROOFS": str(proofs),
           "COBRA_PILOT_PYTHON": sys.executable, "COBRA_PILOT_RUNNER": str(Path(__file__).resolve()),
           "COBRA_PILOT_WORKER": str(args.replay_worker.resolve()), "COBRA_PILOT_STAGE": str(args.stage.resolve()),
           "COBRA_PILOT_BANK": str(args.bank.resolve())}
    with (proofs / "miner.json").open("w") as proof:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--produce-proof", "miner"],
                       env=env, stdout=proof, timeout=80, check=True)
    print("Miner replay completed. Starting network tests and node-side verifier replay", flush=True)
    mailbox = root / "mailbox"
    mailbox.mkdir(mode=0o700)
    proposal = mailbox / "qtot_proposal.json.tmp"
    proposal.write_text(json.dumps({"episode": 4, "qtot_values": [0.25, 0.5], "shape": [1, 2]}))
    proposal.replace(mailbox / "qtot_proposal.json")
    start = perf_counter()
    with (root / "go-test.log").open("w") as log:
        subprocess.run([str(binary), "-test.run=^TestPilotEightNodeIntegration$", "-test.v",
                        "-test.timeout=270s"], cwd=root, env=env, timeout=275,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    names = ["miner", *(f"proof-{i}" for i in range(8))]
    records = {}
    for name in names:
        data = json.loads((root / "replays" / f"{name}.json").read_text())
        case = data["cases"][0]
        records[name] = {"pid": data["pid"], "seconds": case["seconds"],
                         "archived_max_episode_loss_error": case["archived_max_episode_loss_error"]}
    assert len({v["pid"] for v in records.values()}) == len(names)
    summary = json.loads((root / "RESULTS.json").read_text())
    summary["replay"] = {"events": {"seed": 93401, "event": 4, "scenario": "original ANA"},
                         "verification_trigger": "proposal admission RPC in each Go node",
                         "network_run_seconds": perf_counter() - start,
                         "independent_workers": records}
    summary["original_go_sources_sha256"] = source_hashes
    summary["environment"] = {
        "go": subprocess.check_output(["go", "version"], text=True).strip(),
        "gcc": subprocess.check_output([os.environ.get("CC", "gcc"), "-dumpfullversion"], text=True).strip(),
        "python": platform.python_version(),
        "torch": subprocess.check_output([sys.executable, "-c", "import torch; print(torch.__version__)"], text=True).strip(),
    }
    (root / "RESULTS.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("PASS: stock and guarded TCP vote paths, native Go append, six-vote commit and five-vote hold")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--produce-proof":
        replay(Path(os.environ["COBRA_PILOT_WORKER"]), Path(os.environ["COBRA_PILOT_STAGE"]),
               Path(os.environ["COBRA_PILOT_BANK"]), Path(os.environ["COBRA_PILOT_OUTPUT"]), sys.argv[2])
        sys.exit()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--go-source", required=True, type=Path)
    p.add_argument("--stage", required=True, type=Path)
    p.add_argument("--bank", required=True, type=Path)
    p.add_argument("--replay-worker", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    run(p.parse_args())
