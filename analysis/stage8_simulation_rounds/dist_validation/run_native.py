"""Start the archived DistSys main on loopback with read-only ledger witnesses."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
from time import monotonic, sleep
import zipfile


HERE = Path(__file__).resolve().parent
SHARED = Path("/dev/shm/shared_sync")
NODE_COUNT = 8


def digest(values, format_code):
    return hashlib.sha256(b"".join(struct.pack(format_code, v) for v in values)).hexdigest()


def instrument(path, before, after):
    data = path.read_bytes()
    assert data.count(before) == 1, path
    path.write_bytes(data.replace(before, after))


def prepare(args, root):
    project = root / "build"
    project.mkdir()
    for name in ("go.mod", "go.sum", "compatible.mod", "compatible.sum"):
        (project / name).write_bytes((args.compat / name).read_bytes())
    python_dir = project / "ML" / "Pytorch"
    dist_dir = project / "DistSys"
    python_dir.mkdir(parents=True)
    dist_dir.mkdir()
    with zipfile.ZipFile(args.archive) as archive:
        for item in archive.infolist():
            path = Path(item.filename)
            if item.is_dir() or len(path.parts) < 4:
                continue
            relative = Path(*path.parts[2:])
            if path.parts[1] == "biscotti" and (
                relative.parent == Path("DistSys") and relative.suffix in (".go", ".py")
                or relative.parent == Path("DistSys") and relative.name in ("commitKey.json", "pKeyG1.json")
                and not args.fresh_local_keys
                or relative.parent == Path("ML/Pytorch") and relative.suffix == ".py"
            ):
                dest = project / relative
                with dest.open("xb") as handle:
                    os.fchmod(handle.fileno(), 0o600)
                    handle.write(archive.read(item))
            if path.parts[1] == "pymarl2_BC" and path.name == "bc_bridge.py":
                (root / "bridge.py").write_bytes(archive.read(item))
    witness = (HERE / "native_witness.go").read_bytes()
    (dist_dir / "native_witness.go").write_bytes(witness)
    for function, name in [(b"func (bc *Blockchain) AddBlock(", b"local_append"),
                           (b"func (bc *Blockchain) AddBlockMsg(", b"network_append")]:
        path = dist_dir / "blockchain.go"
        data = path.read_bytes()
        index = data.index(b"bc.pruneOldBlocks()", data.index(function)) + len(b"bc.pruneOldBlocks()")
        path.write_bytes(data[:index] + b'\n\tobserveLedger("' + name + b'", bc)' + data[index:])
    honest = dist_dir / "honest.go"
    instrument(honest, b"honest.bc = NewBlockchain(honest.ncol)",
               b'honest.bc = NewBlockchain(honest.ncol)\n\tobserveLedger("startup_genesis", honest.bc)')
    instrument(honest, b"*honest.bc = chain", b'*honest.bc = chain\n\tobserveLedger("peer_sync", honest.bc)')
    instrument(honest, b"honest.replaceBlock(newBlock, newBlock.Data.Iteration)",
               b'honest.replaceBlock(newBlock, newBlock.Data.Iteration)\n\t\t\tobserveLedger("replace_block", honest.bc)')
    exe = root / "DistSys"
    with (root / "build.log").open("w") as handle:
        subprocess.run(["go", "build", "-buildvcs=false", "-mod=readonly", "-modfile=compatible.mod", "-o", str(exe), "./DistSys"],
                       cwd=project, stdout=handle, stderr=subprocess.STDOUT, check=True, timeout=120)
    if args.fresh_local_keys:
        test_name = "native_fixture_keys_test.go"
        (dist_dir / test_name).write_bytes((HERE / test_name).read_bytes())
        fixture = root / "key-fixture.test"
        env = {**os.environ, "COBRA_NATIVE_GENERATE_KEYS": "1"}
        with (root / "key-fixture.log").open("w") as handle:
            subprocess.run(["go", "test", "-vet=off", "-buildvcs=false", "-mod=readonly", "-modfile=compatible.mod",
                            "-c", "-o", str(fixture), "./DistSys"], cwd=project,
                           stdout=handle, stderr=subprocess.STDOUT, check=True, timeout=90)
            subprocess.run([str(fixture), "-test.run=^TestGenerateIsolatedRuntimeAssets$", "-test.timeout=240s"],
                           cwd=dist_dir, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True, timeout=245)
    return dist_dir, exe


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


class Cluster:
    def __init__(self, root, dist_dir, exe):
        self.root, self.dist_dir, self.exe = root, dist_dir, exe
        self.nodes = {}
        self.launches = Counter()

    def start(self, i):
        self.launches[i] += 1
        prefix = self.root / f"node-{i}-start-{self.launches[i]}"
        with prefix.with_suffix(".log").open("w") as log:
            env = {**os.environ, "COBRA_NATIVE_WITNESS": str(prefix.with_suffix(".ledger.jsonl")),
                   "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
            self.nodes[i] = subprocess.Popen([str(self.exe), f"-i={i}", "-t=8", "-d=mnist", "-c=0",
                                              "-np=false", "-pa=127.0.0.1"], cwd=self.dist_dir, env=env,
                                             stdout=log, stderr=subprocess.STDOUT)

    def stop(self, i):
        p = self.nodes.pop(i)
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=3)

    def close(self):
        for i in list(self.nodes):
            self.stop(i)

    def logs(self, i):
        path = self.root / f"node-{i}-start-{self.launches[i]}.log"
        return path.read_text(errors="replace") if path.exists() else ""

    def ledgers(self, i, launch=None):
        path = self.root / f"node-{i}-start-{launch or self.launches[i]}.ledger.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.endswith("}")]

    def wait(self, predicate, timeout):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            if predicate():
                return True
            sleep(0.1)
        return False

    def boot(self):
        self.start(0)
        self.wait(lambda: "Peer started" in self.logs(0), 8)
        for i in range(1, NODE_COUNT):
            self.start(i)
            sleep(0.15)
        self.wait(lambda: all("Moving on to next iteration 0" in self.logs(i) for i in self.nodes), 14)
        return [{"node": i, "listening": "Peer started" in self.logs(i),
                 "prepared_round_0": "Moving on to next iteration 0" in self.logs(i),
                 "exit": self.nodes[i].poll()} for i in self.nodes]

    def submit_qtot(self, bridge, episode, qmix):
        bridge.submit_qtot(episode, qmix["qtot_values"], qmix["shape"])
        sent = read_json(SHARED / "qtot_proposal.json")
        assert sent == {**qmix, "episode": episode}
        confirmed = self.wait(lambda: read_json(SHARED / "qtot_consensus.json") == {"episode": episode}, 8)
        self.wait(lambda: all(f"Episode {episode} 共識完成" in self.logs(i) for i in self.nodes), 2)
        return {"episode": episode, "live_nodes": list(self.nodes), "confirmation": confirmed,
                "confirmed_nodes": [i for i in self.nodes if f"Episode {episode} 共識完成" in self.logs(i)],
                "confirmation_fields": sorted((read_json(SHARED / "qtot_consensus.json") or {}).keys())}


def publish_submissions(qmix, episode):
    # Same mailbox schema and same atomic publishing as BlockchainBridge.sync_with_blockchain.
    for i, values in enumerate(qmix["submissions"]):
        request = SHARED / f"request_node_{i}.json"
        temp = request.with_suffix(".tmp")
        temp.write_text(json.dumps({"episode": episode, "agent_id": i, "q_values": values}, allow_nan=False))
        temp.replace(request)


def run(args):
    root = args.output.resolve()
    root.mkdir(mode=0o700)
    try:
        run_isolated(args, root)
    finally:
        for name in ("commitKey.json", "pKeyG1.json"):
            (root / "build" / "DistSys" / name).unlink(missing_ok=True)


def run_isolated(args, root):
    # Decline to claim or clear an existing production mailbox or listener.
    if os.path.lexists(SHARED):
        raise FileExistsError(f"mailbox is already in use: {SHARED}")
    for port in range(8000, 8008):
        with socket.socket() as port_probe:
            port_probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            port_probe.bind(("127.0.0.1", port))
    qmix = json.loads(args.input.read_text())
    assert digest(qmix["proposal"]["qtot_values"], "<f") == qmix["qtot_float32_sha256"]
    archive_sha = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    dist, exe = prepare(args, root)
    mailbox = root / "mailbox"
    mailbox.mkdir(mode=0o700)
    SHARED.symlink_to(mailbox, target_is_directory=True)
    cluster = Cluster(root, dist, exe)
    report = {"archive_sha256": archive_sha,
              "original_flags": ["-t=8", "-d=mnist", "-c=0", "-np=false"],
              "keys": "fresh isolated assets" if args.fresh_local_keys else "archived assets",
              "added_flag": "-pa=127.0.0.1",
              "qmixer": {k: qmix[k] for k in ("training_seed", "event", "checkpoint", "submission", "replay", "qtot_float32_sha256")}}
    report["qmixer"]["shape"] = qmix["proposal"]["shape"]
    report["qmixer"]["qtot_f64le_sha256"] = digest(qmix["proposal"]["qtot_values"], "<d")
    try:
        print("Launching native DistSys main on eight loopback ports", flush=True)
        report["startup"] = cluster.boot()
        if not all(x["listening"] and x["prepared_round_0"] for x in report["startup"]):
            return
        spec = importlib.util.spec_from_file_location("archived_bc_bridge", root / "bridge.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        bridge = module.BlockchainBridge()
        report["qtot_healthy"] = cluster.submit_qtot(bridge, 401, qmix["proposal"])
        cluster.stop(6)
        cluster.stop(7)
        report["qtot_two_stopped"] = cluster.submit_qtot(bridge, 402, qmix["proposal"])
        for i in (6, 7):
            cluster.start(i)
            cluster.wait(lambda: "Moving on to next iteration" in cluster.logs(i), 8)
        report["qtot_rejoined"] = cluster.submit_qtot(bridge, 403, qmix["proposal"])
        print("Native Q_tot rounds ended. Publishing real replay Q-values, then observing native ledger", flush=True)
        publish_submissions(qmix, 403)
        cluster.wait(lambda: sum(any(rec["height"] >= 1 for rec in cluster.ledgers(i)) for i in cluster.nodes) == NODE_COUNT, 105)
        report["before_restart"] = {str(i): cluster.ledgers(i) for i in cluster.nodes}
        report["raw_requests_claimed"] = len(list(SHARED.glob("request_node_*.lock")))
        report["bridge_confirmed"] = read_json(SHARED / "qtot_consensus.json")
        if any(any(row["height"] > 0 for row in rows) for rows in report["before_restart"].values()):
            cluster.stop(7)
            cluster.start(7)
            cluster.wait(lambda: any(row["operation"] == "peer_sync" for row in cluster.ledgers(7)), 12)
            report["warm_restart"] = cluster.ledgers(7)
        cluster.close()
        for path in mailbox.iterdir():
            if path.is_file():
                path.unlink()
        report["cold_startup"] = cluster.boot()
        report["cold_restart"] = {str(i): cluster.ledgers(i) for i in cluster.nodes}
        report["native_peers_exited"] = {str(i): cluster.nodes[i].poll() for i in cluster.nodes}
    finally:
        cluster.close()
        if SHARED.is_symlink() and SHARED.resolve() == mailbox:
            SHARED.unlink()
        (root / "RESULTS.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "compat", "input", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--fresh-local-keys", action="store_true")
    run(parser.parse_args())
