"""Local proposal/vote/append model. No Go RPC, signatures or PBFT phases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

MEMBERS = tuple(range(8))
QUORUM = len(MEMBERS) * 2 // 3 + 1
SCORE_TOLERANCE = 1e-9
NUMERIC_FIELDS = ("keep_loss", "replace_loss", "delta_loss", "score")


def proposal_id(proposal):
    # Stable identity for the offline model, not a wire encoding or signature.
    data = json.dumps(proposal, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def decision(proposal, witness):
    if witness is None:
        return "missing_evidence"
    if "audits" not in proposal or "dispositions" not in proposal:
        return "missing_evidence"
    audits, expected = proposal["audits"], witness["audits"]
    if len(audits) != 2 or len({item["agent"] for item in audits}) != 2:
        return "invalid_audit_budget"
    identity = {k: v for k, v in proposal.items() if k not in {"audits", "dispositions"}}
    if identity != {k: v for k, v in witness.items() if k not in {"audits", "dispositions"}}:
        return "input_binding_mismatch"
    for claim, actual in zip(audits, expected):
        if claim.keys() != actual.keys():
            return "missing_evidence"
        if any(claim[k] != actual[k] for k in actual if k not in NUMERIC_FIELDS):
            return "audit_decision_mismatch"
        if any(not math.isclose(claim[k], actual[k], rel_tol=0, abs_tol=SCORE_TOLERANCE)
               for k in NUMERIC_FIELDS):
            return "audit_score_mismatch"
        if (claim["score"] > proposal["cutoff"]) != claim["alert"]:
            return "audit_decision_mismatch"
    if proposal["dispositions"] != witness["dispositions"]:
        return "disposition_mismatch"
    return "approve"


class Ledger:
    def __init__(self, proposal):
        self.proposal = deepcopy(proposal)
        self.proposal_id = proposal_id(proposal)
        self.approvals = set()
        self.entries = []
        self.quorum_at = None

    def vote(self, member, identity, approve):
        if member not in MEMBERS or identity != self.proposal_id or not approve:
            return
        self.approvals.add(member)
        if len(self.approvals) >= QUORUM and not self.entries:
            self.entries.append({"proposal_id": identity, "round": self.proposal["round"],
                                 "dispositions": self.proposal["dispositions"]})
            self.quorum_at = perf_counter()


def launch(args, out, name):
    output = (out / f"{name}.json").resolve()
    start = perf_counter()
    worker = Path(__file__).with_name("replay_worker.py").resolve()
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "SDL_VIDEODRIVER": "dummy", "PYTHONDONTWRITEBYTECODE": "1"}
    with (out / f"{name}.log").open("x") as log:
        subprocess.run([sys.executable, str(worker), "--stage", str(args.stage), "--bank", str(args.bank),
                        "--seed", "93401", "--events", "3", "4", "7", "41", "--output", str(output)],
                       stdout=log, stderr=subprocess.STDOUT, env=env, check=True, timeout=180)
    result = json.loads(output.read_text())
    result["completed_at"] = perf_counter()
    result["process_elapsed_s"] = result["completed_at"] - start
    return result


def validate_fixtures(proposer, verifiers):
    assert len({party["pid"] for party in (proposer, *verifiers)}) == QUORUM + 1
    rows = []
    for idx, case in enumerate(proposer["cases"]):
        good = case["result"]
        witnesses = [rep["cases"][idx]["result"] for rep in verifiers]
        original = {**good, "dispositions": case["baseline"]}
        assert all(decision(good, witness) == "approve" for witness in witnesses)
        hist = {}
        start = perf_counter()
        for variant, proposal, use_witnesses in (
            ("original_filter", original, None), ("miner_only", good, None),
            ("committee_replay", good, witnesses),
        ):
            ledger = Ledger(proposal)
            for i in range(QUORUM):
                approve = use_witnesses is None or decision(proposal, use_witnesses[i]) == "approve"
                ledger.vote(i, ledger.proposal_id, approve)
                assert len(ledger.entries) == int(i == QUORUM - 1)
            m = case["malicious"]
            preserved = m is not None and ledger.entries[0]["dispositions"][str(m)] == case["baseline"][str(m)]
            hist[variant] = {"appended": bool(ledger.entries),
                             "changed_agents": [int(k) for k, v in proposal["dispositions"].items()
                                                if v != original["dispositions"][k]],
                             "preserved_original_malicious_input": bool(preserved and str(m) in original["dispositions"]
                                                                       and m in case["originally_accepted"])}
        # Identical valid proposal, five approvals and an unavailable sixth witness.
        ledger = Ledger(good)
        for i, witness in enumerate(witnesses[:-1]):
            ledger.vote(i, ledger.proposal_id, decision(good, witness) == "approve")
        assert len(ledger.approvals) == QUORUM - 1 and not ledger.entries
        assert decision(good, None) == "missing_evidence"
        ledger.vote(0, ledger.proposal_id, True)
        ledger.vote(QUORUM - 1, proposal_id({**good, "round": "other"}), True)
        assert len(ledger.approvals) == QUORUM - 1 and not ledger.entries
        ledger.vote(QUORUM - 1, ledger.proposal_id, decision(good, witnesses[-1]) == "approve")
        assert len(ledger.entries) == 1
        ledger.vote(QUORUM - 1, ledger.proposal_id, True)
        assert len(ledger.entries) == 1

        wrong_round = {**good, "round": "different-round-fixture"}
        missing = {k: v for k, v in good.items() if k != "audits"}
        wrong_score = deepcopy(good)
        wrong_score["audits"][0]["delta_loss"] += 0.01
        over_budget = {**good, "audits": [*good["audits"], good["audits"][0]]}
        duplicate = {**good, "audits": [good["audits"][0]] * 2}
        negatives = [(wrong_round, "input_binding_mismatch"), (missing, "missing_evidence"),
                     (wrong_score, "audit_score_mismatch"), (over_budget, "invalid_audit_budget"),
                     (duplicate, "invalid_audit_budget")]
        if original["dispositions"] != good["dispositions"]:
            negatives.append((original, "disposition_mismatch"))
        for candidate, reason in negatives:
            negative_ledger = Ledger(candidate)
            for i, witness in enumerate(witnesses):
                got = decision(candidate, witness)
                assert got == reason, (got, reason)
                negative_ledger.vote(i, negative_ledger.proposal_id, got == "approve")
            assert not negative_ledger.entries and not negative_ledger.approvals

        rows.append({"round": good["round"], "scenario": case["scenario"], "malicious": case["malicious"],
                     "targets": [a["agent"] for a in good["audits"]],
                     "audited_alerts": [a["agent"] for a in good["audits"] if a["alert"]],
                     "variants": hist, "negative_checks": [reason for _, reason in negatives],
                     "without_sixth_witness_appended": False, "after_sixth_witness_appended": True,
                     "decision_and_append_model_seconds": perf_counter() - start,
                     "miner_replay_seconds": case["seconds"],
                     "committee_replay_seconds": [rep["cases"][idx]["seconds"] for rep in verifiers],
                     "max_committee_delta_loss_difference": max(abs(a["delta_loss"] - b["delta_loss"])
                         for witness in witnesses for a, b in zip(good["audits"], witness["audits"])),
                     "archived_max_episode_loss_error": max(rep["cases"][idx]["archived_max_episode_loss_error"]
                                                           for rep in (proposer, *verifiers))})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    a.stage, a.bank = a.stage.resolve(), a.bank.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    proposer = launch(a, out, "miner")
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        verifiers = list(pool.map(lambda i: launch(a, out, f"verifier-{i}"), range(QUORUM)))
    wait_s = max(rep["completed_at"] for rep in verifiers) - start
    cases = validate_fixtures(proposer, verifiers)
    result = {"scope": "six independent QMIX worker processes and local voting/append model",
              "members": len(MEMBERS), "threshold": QUORUM, "workers_at_once": a.workers,
              "miner_process_elapsed_s": proposer["process_elapsed_s"], "local_committee_batch_wall_s": wait_s,
              "committee_process_elapsed_s": [rep["process_elapsed_s"] for rep in verifiers],
              "cases": cases}
    (out / "RESULTS.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("PASS: eight-member model, six independent witnesses, data binding, budget and append checks")


if __name__ == "__main__":
    main()
