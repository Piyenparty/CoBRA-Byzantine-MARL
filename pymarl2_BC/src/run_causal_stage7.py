"""Freeze and run the Stage 7 CPU Top-1 ranking pilot."""

import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

from causal_stage4 import fingerprint
from causal_stage5 import evidence_hash
from causal_stage6 import audit_unique, candidate_counts, evaluate_ranking, generation_metrics
from causal_stage7 import aggregate_generation, paired_summary, top1_plan
from run_causal_probe import ROOT, assert_equal, batch_hash, branch
from run_causal_stage5 import SubmissionCapture, SubmissionReady, first_update, scan, snapshot_payload, write_csv, write_json
from run_causal_stage6 import REPO, git_value, protocol as stage6_protocol, ranking_rows

VALIDATION = dict(zip((127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199),
                      tuple(range(8)) * 2))
SMOKE = {107: 1, 67: 0, 79: 7}
BASE = "a38209d421921aa8d3a9fb3b117aab770fc50672"
BUDGET = {"audit_budget": {"max_triggered_targets_per_seed": 1, "max_nontriggered_controls_per_seed": 1}}


def protocol():
    previous = stage6_protocol()
    sources = previous["source_sha256"]
    for name in ("causal_stage7", "run_causal_stage7", "test_causal_stage7", "plot_causal_stage7"):
        path = ROOT / f"{name}.py"
        sources[path.relative_to(REPO).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    history = dict(previous["historical_sha256"])
    for path in sorted((ROOT.parent / "results" / "stage6").rglob("*")):
        if path.is_file():
            history[path.relative_to(REPO).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"schema": "stage7-protocol-v1", "experiment_id": "causal_stage7",
            "stage6_base_commit": BASE, "code_commit": git_value("rev-parse", "HEAD"),
            "source_sha256": sources, "historical_sha256": history,
            "seed_agent_mapping": {str(seed): agent for seed, agent in VALIDATION.items()},
            "smoke_mapping": {str(seed): agent for seed, agent in SMOKE.items()},
            "environment": previous["environment"], "runtime": previous["runtime"],
            "attack": {**{k: v for k, v in previous["attack"].items() if k != "malicious_agent"}, "count": 1},
            "reference": "Stage 5 finite accepted leave-one-out median",
            "candidate_generation": previous["candidate_generation"], "eligibility": previous["eligibility"],
            "strategies": {s: previous[s] for s in ("A", "B")},
            "audit_budget": 1, "random_baseline": "uniform Top-1; empty list implies zero expected hits",
            "primary_metric": "mean per-seed B minus A Top-1 malicious hit indicator",
            "secondary_metrics": "coverage, original confusion counts, three ranking denominators, agent-ID strata, cost",
            "tier1": "after ranking manifest; unique A/B Top-1 union; Stage 5 value-only K=0 with no-op; no rollouts",
            "statistical_unit": "one training seed and one submission",
            "failures": "empty sets stay in denominator; execution errors retain explicit seed status and invalidate complete primary estimate",
            "outputs": "causal_stage7_* files in a new run directory"}


def artifact(directory, name):
    return directory / f"causal_stage7_{name}"


def verify_attack_slice(event, context, expected_id):
    snapshot, state, t_env, episode, _, batches, *_ = context
    learner = branch(snapshot, state)
    capture = SubmissionCapture(expected_id, "keep")
    raw = []
    forward = learner.mac.forward

    def record(*args, **kwargs):
        q = forward(*args, **kwargs)
        raw.append(q.detach().clone())
        return q

    with patch.object(learner.mac, "forward", side_effect=record):
        try:
            learner.train(batches[0], t_env, episode, causal_probe=capture)
        except SubmissionReady:
            pass
        else:
            raise AssertionError("Capture did not reach the Mixer input path")
    assert_equal(capture.submitted, context[-1].submitted)
    assert_equal(capture.attack_stats["traitor_ids"], [expected_id])
    others = [i for i in range(8) if i != expected_id]
    online = torch.stack(raw[:capture.submitted.shape[1]], dim=1)
    assert_equal(capture.submitted[:, :, others], online[:, :, others])
    assert_equal(capture.attack_stats["radius_multiplier"], 1.5)
    assert event["submitted_q"]["shape"] == [2, 200, 8, 6]


def audit(event, context, plan):
    rows = {row["target_agent_id"]: row for row in event["agents"]}
    snapshot, state, t_env, episode, _, batches, hashes, snapshot_hash, _, _ = context
    before = evidence_hash(event)

    def execute(target):
        row = {**rows[target], "selection_role": "stage7_top1_union", "shadow_audit_selected": True,
               "candidate_selection_reason": "selected_by_frozen_top1"}
        start = perf_counter()
        base, _ = first_update(event, context, row)
        payload = {k: v for k, v in base.items() if "seconds" not in k}
        payload.update(schema_version="stage7-evidence-v1", experiment_id="causal_stage7", K=0,
                       strategies=[s for s, by_budget in plan["selected"].items() if target in by_budget[1]])
        return {**payload, "evidence_payload_hash": evidence_hash(payload),
                "timing": {"tier1_wall_seconds": perf_counter() - start,
                           "update_pair_seconds": base["tier1_update_pair_seconds"]}}

    results = audit_unique(plan, execute)
    assert evidence_hash(event) == before
    assert fingerprint(snapshot_payload(snapshot, state, t_env, episode)) == snapshot_hash
    assert_equal([batch_hash(batch) for batch in batches], hashes)
    return results


def evaluate(event, plan, stats, costs):
    truth = set(stats["traitor_ids"])
    original_rejected = set(event["original_hdbscan"]["rejected"])
    population = set(range(len(event["agents"])))
    auditable = sum(row["reference_status"] == "available" for row in event["agents"])
    generation = generation_metrics(candidate_counts(plan, truth, population))
    ranking = {row["strategy"]: row for row in evaluate_ranking(plan, truth, population, auditable)}
    return {"seed": event["seed"], "malicious_id": next(iter(truth)), "submission_id": event["submission_id"],
            "attack_stats": stats, "generation": generation, "ranking": ranking,
            "hits": {s: row["any_hit"] for s, row in ranking.items()},
            "original_detection": {"TP": len(truth & original_rejected), "FP": len(original_rejected - truth),
                                   "TN": len(population - truth - original_rejected),
                                   "FN": len(truth - original_rejected)},
            "cost": costs}


def historical_check(event, context, plan, evidence, baseline):
    baseline = json.loads(baseline.read_bytes())
    archive = json.loads((ROOT.parent / "results/stage6/causal_stage6_submission_events.json").read_bytes())
    saved = next(row for row in archive["events"] if row["seed"] == 107)
    for old in (saved, baseline["event"]):
        for key in ("submission_id", "original_decision_hash", "original_hdbscan", "original_replacement"):
            assert_equal(json.loads(json.dumps(event[key])), old[key])
    assert_equal(plan["rankings"], {s: baseline["plan"]["rankings"][s] for s in ("A", "B")})
    assert_equal(context[-1].attack_stats, baseline["stats"])
    for key in ("first_update", "correctness", "replay_batch_hash", "optimizer_snapshot_hash"):
        assert_equal(evidence[1][key], baseline["audits"]["1"][key])
    # The experiment setting is part of the fingerprint, but is not model state.
    old_snapshot = baseline["audits"]["1"]["model_snapshot_hash"]
    snapshot, state, t_env, episode, *_ = context
    payload = snapshot_payload(snapshot, state, t_env, episode)
    payload["settings"] = {k: v for k, v in payload["settings"].items() if k != "causal_probe_traitor_id"}
    assert fingerprint(payload) == old_snapshot


def run(directory, mapping, protocol_hash, baseline=None, protocol_bytes=None):
    directory.mkdir(parents=True, exist_ok=False)
    if protocol_bytes is not None:
        with artifact(directory, "protocol.json").open("xb") as handle:
            handle.write(protocol_bytes)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pending, failures = [], []
    for seed, agent in mapping.items():
        start = perf_counter()
        options = SimpleNamespace(warmup=40, replay_episodes=8, batch_size=2, checkpoint=None,
                                  k=[0], eval_episodes=1, causal_probe_traitor_id=agent)
        try:
            event, context = scan(options, seed, BUDGET, protocol_hash)
            if baseline is not None:
                verify_attack_slice(event, context, agent)
            rank_start = perf_counter()
            plan = top1_plan(event)
            seconds = perf_counter() - rank_start
            assert plan["stage5_original_top1"] == event["selection"]["selected_triggered"]
            for row in event["agents"]:
                distance = row["mean_q_vector_l2"]
                if distance is not None and not isfinite(distance):
                    row["mean_q_vector_l2"] = None
            pending.append((event, context, plan, seconds, perf_counter() - start))
        except Exception as exc:
            if baseline is not None:
                raise
            failures.append({"seed": seed, "phase": "tier0", "error": f"{type(exc).__name__}: {exc}"})
    write_json(artifact(directory, "submission_events.json"), {"protocol_hash": protocol_hash, "events": [
        {**event, "audit_plan": plan, "ranking_seconds": seconds} for event, _, plan, seconds, _ in pending]})
    write_csv(artifact(directory, "candidate_ranking.csv"),
              [row for event, _, plan, _, _ in pending for row in ranking_rows(event, plan)])
    ranking_hash = hashlib.sha256(artifact(directory, "submission_events.json").read_bytes()).hexdigest()
    records, comparisons, evidence = [], [], []
    for event, context, plan, rank_seconds, scan_seconds in pending:
        stats = context[-1].attack_stats
        if stats["traitor_ids"] != [mapping[event["seed"]]]:
            if baseline is not None:
                raise AssertionError("Smoke attack identity differs from the protocol")
            failures.append({"seed": event["seed"], "phase": "tier0_identity",
                             "error": "Captured attack identity differs from the protocol"})
            continue
        start = perf_counter()
        try:
            results = audit(event, context, plan)
            if baseline is not None and event["seed"] == 107:
                historical_check(event, context, plan, results, baseline)
        except Exception as exc:
            if baseline is not None:
                raise
            failures.append({"seed": event["seed"], "phase": "tier1", "error": f"{type(exc).__name__}: {exc}"})
            results = None
        elapsed = perf_counter() - start
        costs = {"hdbscan_seconds": event["timing"]["hdbscan_seconds"], "ranking_seconds": rank_seconds,
                 "reference_and_trigger_seconds": event["timing"]["extra_tier0_seconds"],
                 "scan_compute_seconds": scan_seconds,
                 "tier1_measured_seconds": elapsed if results is not None else None,
                 "unique_targets_completed": len(results) if results is not None else None}
        record = evaluate(event, plan, stats, costs)
        records.append(record)
        comparisons.extend({**row, "seed": event["seed"], "malicious_id": record["malicious_id"],
                            "submission_id": event["submission_id"], "protocol_hash": protocol_hash,
                            "tier1_allocated_seconds": (sum(results[i]["timing"]["tier1_wall_seconds"]
                                                            for i in row["selected_ids"])
                                                        if results is not None else None)}
                           for row in record["ranking"].values())
        if results is not None:
            evidence.extend(results.values())
        print(f"Stage 7 seed {event['seed']} evaluation recorded", flush=True)
    write_json(artifact(directory, "tier1_evidence.json"), {"protocol_hash": protocol_hash, "audits": evidence})
    write_csv(artifact(directory, "strategy_comparison.csv"), comparisons)
    primary = paired_summary(records) if len(records) == len(mapping) else None
    write_json(artifact(directory, "summary.json"), {
        "protocol_hash": protocol_hash, "ranking_manifest_sha256": ranking_hash, "seeds": records,
        "planned_seeds": list(mapping), "failures": failures, "primary": primary,
        "completed_seed_comparison": paired_summary(records), "generation": aggregate_generation(records),
        "original_detection": {k: sum(r["original_detection"][k] for r in records) for k in ("TP", "FP", "TN", "FN")},
        "original_hdbscan_misses": paired_summary([r for r in records if r["original_detection"]["FN"]]),
        "eligible_malicious": paired_summary([r for r in records if r["generation"]["eligible_malicious_count"]]),
        "by_agent": {str(i): {"generation": aggregate_generation(group), "paired": paired_summary(group)}
                     for i in range(8) for group in [[r for r in records if r["malicious_id"] == i]]},
        "smoke_historical_regression_passed": True if baseline is not None else None,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "freeze", "pilot"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    current = protocol()
    if args.phase == "freeze":
        args.output_dir.mkdir(parents=True, exist_ok=False)
        path = artifact(args.output_dir, "protocol.json")
        write_json(path, current)
        print(hashlib.sha256(path.read_bytes()).hexdigest())
    elif args.phase == "smoke":
        if args.baseline is None:
            parser.error("Smoke requires --baseline")
        run(args.output_dir, SMOKE, evidence_hash(current), args.baseline)
    else:
        if args.protocol is None:
            parser.error("Pilot requires --protocol")
        data = args.protocol.read_bytes()
        if json.loads(data) != current:
            raise ValueError("Frozen Stage 7 protocol, runtime, Git commit or source hashes differ")
        run(args.output_dir, VALIDATION, hashlib.sha256(data).hexdigest(), protocol_bytes=data)


if __name__ == "__main__":
    main()
