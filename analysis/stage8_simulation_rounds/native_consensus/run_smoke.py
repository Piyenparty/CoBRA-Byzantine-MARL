"""Exercise real DistSys Stage 8 startup, local replay, quorum, and restart."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
import uuid

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from build_overlay import HERE, build


def wait_for(check, timeout, label):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.25)
    raise TimeoutError(label)


def sha256_numbers(numbers):
    digest = hashlib.sha256()
    for value in numbers:
        digest.update(struct.pack("<d", value))
    return digest.hexdigest()


def put_json(path, value):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(value, sort_keys=True) + "\n")
    staging.replace(path)


def ports():
    sockets = []
    try:
        for _ in range(8):
            listener = socket.socket()
            sockets.append(listener)
            listener.bind(("127.0.0.1", 0))
        return [f"127.0.0.1:{listener.getsockname()[1]}" for listener in sockets]
    finally:
        for listener in sockets:
            listener.close()


class Cluster:
    def __init__(self, root, exe, test, addresses, worker_env):
        self.root, self.exe, self.test, self.addresses, self.worker_env = root, exe, test, addresses, worker_env
        self.children, self.starts = {}, [0] * 8

    def logs(self, i):
        path = self.root / f"node-{i}-{self.starts[i]}.log"
        return path.read_text(errors="replace") if path.exists() else ""

    def start(self, i):
        self.starts[i] += 1
        with (self.root / f"node-{i}-{self.starts[i]}.log").open("w") as log:
            self.children[i] = subprocess.Popen([str(self.exe), "-stage8-config", str(self.root / f"node-{i}.json")],
                                                 stdout=log, stderr=subprocess.STDOUT, env=self.worker_env,
                                                 start_new_session=True)
        wait_for(lambda: "stage8 ready" in self.logs(i), 8, f"node {i} failed native startup")

    def stop(self, i):
        process = self.children.pop(i)
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=3)

    def close(self):
        for i in list(self.children):
            self.stop(i)

    def resume(self, indexes):
        for i in indexes:
            self.start(i)

    def status(self, i):
        env = {**self.worker_env, "COBRA_STAGE8_STATUS": self.addresses[i]}
        result = subprocess.run([str(self.test), "-test.run=^TestStage8StatusClient$"],
                                env=env, text=True, capture_output=True, timeout=8, check=True)
        token = next(line.removeprefix("STAGE8_STATUS ") for line in result.stdout.splitlines()
                     if line.startswith("STAGE8_STATUS "))
        return json.loads(token)

    def state(self, i):
        path = self.root / f"state-{i}.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def committed(self, i):
        return bool(self.state(i).get("committed"))


def summarized(status):
    return {"height": status["Height"], "block": status["Hash"], "episode": status["Episode"],
            "shape": status["Shape"], "qtot_count": len(status["QTot"] or []),
            "qtot_f64le_sha256": sha256_numbers(status["QTot"] or []), "votes": status["Votes"],
            "pending": status["Pending"]}


def run(args):
    root = args.output.resolve()
    root.mkdir(mode=0o700)
    building = root / "build"
    sources = build(args.source.resolve(), building)
    shutil.copyfile(HERE / "stage8_consensus_test.go", building / "DistSys/stage8_consensus_test.go")
    test = root / "stage8.test"
    subprocess.run(["go", "test", "-vet=off", "-mod=readonly", "-modfile=compatible.mod",
                    "-c", "-o", str(test), "./DistSys"], cwd=building, check=True, timeout=150)
    with (root / "unit.log").open("w") as log:
        subprocess.run([str(test), "-test.run=^TestStage8(Validation|LegacyGenesis)$", "-test.v"], stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=30)
    schedule = {"0": {"seed": 93401, "event": 4, "episode": 403}}
    manifest = root / "rounds.json"
    restricted_manifest = root / "node-5-rounds.json"
    put_json(manifest, schedule)
    inbox = root / "inbox"
    inbox.mkdir(mode=0o700)
    addresses = ports()
    members = []
    env = {**os.environ, "PYTHONPATH": str(args.replay_worker.resolve().parent),
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "SDL_VIDEODRIVER": "dummy", "PYTHONDONTWRITEBYTECODE": "1"}
    network = str(uuid.uuid4())
    for i, address in enumerate(addresses):
        private = Ed25519PrivateKey.generate()
        seed = private.private_bytes_raw()
        public = private.public_key().public_bytes_raw()
        key = root / f"local-{i}.key"
        with key.open("xb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(seed + public)
        members.append({"address": address, "key": base64.b64encode(public).decode()})
    for i in range(8):
        put_json(root / f"node-{i}.json", {"network": network, "id": i, "proposer": 0, "members": members,
                 "key_file": str(root / f"local-{i}.key"), "state": str(root / f"state-{i}.json"),
                 "inbox": str(inbox), "replay": [sys.executable, str(HERE / "replay_qmix.py"),
                   "--stage", str(args.stage.resolve()), "--bank", str(args.bank.resolve()),
                   "--manifest", str(restricted_manifest if i == 5 else manifest)]})
    cluster = Cluster(root, building / "DistSys-stage8", test, addresses, env)
    report = {"source_hashes": sources, "schedule": schedule, "unit_checks": "pass"}
    try:
        cluster.resume(range(5))
        print("Started five native DistSys nodes. Submitting the archived round.", flush=True)
        put_json(inbox / "0.json", {"episode": 403})
        wait_for(lambda: "stage8 waiting iteration=0 votes=5 required=6" in cluster.logs(0),
                 190, "five independent votes did not arrive")
        time.sleep(16)
        report["five_nodes"] = [summarized(cluster.status(i)) for i in range(5)]
        assert all(row["height"] == 0 and row["pending"] for row in report["five_nodes"])
        cluster.start(5)
        wait_for(lambda: "FileNotFoundError" in cluster.logs(5), 20, "missing local evidence was not observed")
        report["missing_local_evidence"] = summarized(cluster.status(5))
        assert report["missing_local_evidence"]["height"] == 0 and not report["missing_local_evidence"]["pending"]
        put_json(restricted_manifest, schedule)
        wait_for(lambda: all(cluster.committed(i) for i in range(6)), 150, "six-node quorum did not commit")
        report["six_nodes"] = [summarized(cluster.status(i)) for i in range(6)]
        assert all(row["height"] == 1 and row["votes"] == 6 for row in report["six_nodes"])
        print("Six nodes committed. Starting two late nodes and checking catch-up.", flush=True)
        cluster.resume([6, 7])
        wait_for(lambda: all(cluster.committed(i) for i in range(8)), 150, "late nodes did not catch up")
        states = [cluster.status(i) for i in range(8)]
        report["all_nodes"] = [summarized(row) for row in states]
        assert all(row == states[0] for row in states) and states[0]["Shape"] == [2, 200, 1]
        certificate = cluster.state(0)["committed"][0]
        payload = certificate["proposal"]["block"]["Stage8"]
        assert payload["qtot"] == states[0]["QTot"] and payload["shape"] == states[0]["Shape"]
        report["audits"] = payload["evidence"]["audits"]
        report["dispositions"] = payload["evidence"]["dispositions"]
        report["certificate_members"] = sorted(v["node"] for v in certificate["votes"])
        report["replay_pids"] = {i: int(re.search(r"stage8 replay iteration=0 node=\d+ pid=(\d+)", cluster.logs(i)).group(1))
                                 for i in range(8)}
        assert len(set(report["replay_pids"].values())) == 8
        cluster.close()
        manifest.unlink()
        restricted_manifest.unlink()
        cluster.resume(range(8))
        report["cold_restart"] = [summarized(cluster.status(i)) for i in range(8)]
        assert report["cold_restart"] == report["all_nodes"]
        assert all("stage8 replay iteration=" not in cluster.logs(i) for i in range(8))
        print("Eight nodes kept the same certified QMIX block after a full restart.", flush=True)
    finally:
        cluster.close()
        (root / "RESULTS.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        for key in root.glob("local-*.key"):
            key.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "stage", "bank", "replay-worker", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    run(parser.parse_args())
