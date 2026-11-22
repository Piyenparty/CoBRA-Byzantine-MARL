"""Run the Stage 6 CPU ranking pilot from a frozen source manifest."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import sklearn
import torch

from causal_stage4 import fingerprint
from causal_stage5 import evidence_hash
from causal_stage6 import RANDOM_SALT, audit_unique, candidate_counts, evaluate_ranking, generation_metrics, observable_plan, summarize_comparisons
from run_causal_probe import ROOT, assert_equal, batch_hash
from run_causal_stage5 import first_update, make_protocol as stage5_protocol, scan, snapshot_payload, write_csv, write_json

BASE = "f0d4a0dfcfb6c1957e331426e3a3fc7697084d9f"
REPO = ROOT.parents[1]
HISTORY = ROOT.parent / "results"
VALIDATION = (107, 109, 113)
ARTIFACTS = {
    "events": "submission_events.json", "ranking": "candidate_ranking.csv",
    "evidence": "tier1_evidence.json", "comparison": "strategy_comparison.csv",
    "summary": "summary.json",
}


def git_value(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def provenance():
    protocol5 = stage5_protocol()
    sources = dict(protocol5["source_sha256"])
    for name in ("causal_stage6.py", "run_causal_stage6.py", "test_causal_stage6.py", "plot_causal_stage6.py"):
        path = ROOT / name
        sources[path.relative_to(REPO).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    archive_names = (
        "causal_probe.json", "causal_probe_warmup40.json", "causal_probe_stage2.json",
        "causal_probe_stage2.csv", "causal_probe_stage3.json", "causal_probe_stage3.csv",
        "causal_probe_stage4.json", "causal_probe_stage4.csv", "causal_stage5_protocol_v3.json",
        "causal_stage5_events.json", "causal_stage5_candidates.csv", "causal_stage5_tier1.json",
        "causal_stage5_deep_audit.json", "causal_stage5_deep_audit.csv",
    )
    history = list(HISTORY / name for name in archive_names)
    history.extend(sorted(HISTORY.glob("causal_stage[45]_figures/*.png")))
    history.extend(REPO / "analysis" / name for name in (
        "CoBRA_Causal_Probe_Stage2_Report.md", "CoBRA_Causal_Probe_Stage3_Report.md",
        "CoBRA_Causal_Probe_Stage4_Report.md", "CoBRA_Causal_Probe_Stage5_Report.md",
        "CoBRA_Stage5_Consensus_Evidence_Audit.md", "CoBRA_Consensus_Causal_Integration_Audit.md",
    ))
    return sources, {p.relative_to(REPO).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in history}


def protocol():
    sources, history = provenance()
    return {
        "schema": "stage6-protocol-v1", "base_commit": BASE, "head": git_value("rev-parse", "HEAD"),
        "branch": git_value("branch", "--show-current"),
        "source_sha256": sources, "historical_sha256": history, "validation_seeds": list(VALIDATION),
        "smoke_seeds": [67], "historical_replay_seeds": [97, 101, 103],
        "environment": {"environment": "stag_hunt", "algorithm": "QMIX", "agents": 8, "actions": 6,
                        "episode_limit": 200, "warmup": 40, "replay_episodes": 8, "batch_size": 2,
                        "device": "cpu", "threads": 1},
        "attack": {"mode": "advanced", "malicious_agent": 1, "direction": "sgn", "noise": False,
                   "poison_radius": 1.5},
        "runtime": {"python": sys.version.split()[0], "torch": str(torch.__version__),
                    "numpy": np.__version__, "sklearn": sklearn.__version__},
        "budgets": [1, 2], "tier1": "Value-only K=0, no rollout; deduplicated union of Top-2",
        "candidate_generation": "unmodified stage5 select_audit_candidates",
        "eligibility": "available leave-one-out reference and finite observed Q distance",
        "A": "Stage 5 priority then agent ID, restrict to common eligible set",
        "B": "decreasing mean Q-vector L2 then ascending agent ID only for exact ties",
        "C": {"algorithm": "MT19937 via CPython random.Random.shuffle on ascending eligible IDs",
              "seed": f"SHA-256 of UTF-8 {RANDOM_SALT}:training_seed:submission_id as big-endian int"},
        "statistics": "per seed, pooled counts and across-seed sample SD; null zero denominators; expected random uniform without replacement; no significance claims",
        "cost": "actual unique Tier 1; strategy-alone cost sums cached measured target times; no Tier 2 or PBFT",
    }


def plan_event(event):
    diagnostics = event["original_hdbscan"]
    triples = [(row["target_agent_id"], row["reference_status"], row["mean_q_vector_l2"])
               for row in event["agents"]]
    return observable_plan(event["seed"], event["submission_id"], diagnostics, diagnostics["accepted"], triples)


def ranking_rows(event, plan):
    clusters = {i: c for c in event["original_hdbscan"]["clusters"] for i in c["agent_ids"]}
    for row in event["agents"]:
        target = row["target_agent_id"]
        result = {**row, "cluster_id": clusters.get(target, {}).get("label", -1),
                  "submission_hash": event["submission_id"], "protocol_hash": event["protocol_hash"],
                  "eligible_candidate": target in plan["eligible_ids"],
                  "eligibility_exclusion": plan["excluded"].get(target)}
        for strategy, ranking in plan["rankings"].items():
            result[f"rank_{strategy}"] = ranking.index(target) + 1 if target in ranking else None
            for k, selected in plan["selected"][strategy].items():
                result[f"{strategy}_top{k}"] = target in selected
        yield result


def run_tier1(event, context, plan):
    rows = {row["target_agent_id"]: row for row in event["agents"]}
    snapshot, state, t_env, episode, _, batches, hashes, snapshot_hash, _, _ = context
    before = evidence_hash(event)

    def execute(target):
        row = {**rows[target], "selection_role": "stage6_top2_union", "shadow_audit_selected": True,
               "candidate_selection_reason": "selected_by_one_or_more_fixed_rankings"}
        began = perf_counter()
        base, _ = first_update(event, context, row)
        elapsed = perf_counter() - began
        payload = {key: value for key, value in base.items() if "seconds" not in key}
        payload.update(schema_version="stage6-evidence-v1", experiment_id="causal_stage6",
                       K=0, strategies=[s for s, selections in plan["selected"].items() if target in selections[2]])
        result = {**payload, "evidence_payload_hash": evidence_hash(payload),
                  "timing": {"tier1_wall_seconds": elapsed,
                             "update_pair_seconds": base["tier1_update_pair_seconds"]}}
        print(f"Seed {event['seed']} Tier 1 agent {target} complete", flush=True)
        return result

    results = audit_unique(plan, execute)
    assert evidence_hash(event) == before
    assert fingerprint(snapshot_payload(snapshot, state, t_env, episode)) == snapshot_hash
    assert_equal([batch_hash(batch) for batch in batches], hashes)
    return results


def run(args, phase, frozen, protocol_hash):
    directory = args.output_dir
    paths = {name: directory / f"causal_stage6_{path}" for name, path in ARTIFACTS.items()}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Stage 6 outputs already exist")
    options = SimpleNamespace(warmup=40, replay_episodes=8, batch_size=2, checkpoint=None, k=[0], eval_episodes=1)
    seeds = frozen["validation_seeds"] if phase == "pilot" else frozen["smoke_seeds"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pending = []
    for seed in seeds:
        began = perf_counter()
        event, context = scan(options, seed, {"audit_budget": {
            "max_triggered_targets_per_seed": 1, "max_nontriggered_controls_per_seed": 1}}, protocol_hash)
        rank_start = perf_counter()
        plan = plan_event(event)
        assert plan == plan_event(event)
        assert plan["stage5_original_top1"] == event["selection"]["selected_triggered"]
        pending.append((event, context, plan, perf_counter() - rank_start, perf_counter() - began))
    write_json(paths["events"], {"phase": phase, "protocol_hash": protocol_hash, "events": [
        {**event, "audit_plan": plan, "ranking_seconds_including_reproducibility_check": rank_time}
        for event, _, plan, rank_time, _ in pending]})
    write_csv(paths["ranking"], [row for event, _, plan, _, _ in pending for row in ranking_rows(event, plan)])
    per_seed, comparisons, all_evidence = [], [], []
    for event, context, plan, rank_time, scan_time in pending:
        start = perf_counter()
        audits = run_tier1(event, context, plan)
        tier1_seconds = perf_counter() - start
        truth = set(context[-1].attack_stats["traitor_ids"])
        population = set(range(len(event["agents"])))
        auditable = sum(row["reference_status"] == "available" for row in event["agents"])
        generation = generation_metrics(candidate_counts(plan, truth, population))
        rows = evaluate_ranking(plan, truth, population, auditable)
        for row in rows:
            row.update(seed=event["seed"], protocol_hash=protocol_hash, submission_id=event["submission_id"],
                       standalone_tier1_seconds=sum(audits[i]["timing"]["tier1_wall_seconds"]
                                                    for i in row["selected_ids"]))
        comparisons.extend(rows)
        all_evidence.extend(audits.values())
        original_rejected = set(event["original_hdbscan"]["rejected"])
        per_seed.append({"seed": event["seed"], "posthoc_malicious_ids": sorted(truth), "generation": generation,
                         "stage5_original_top1": plan["stage5_original_top1"],
                         "stage5_original_executable_top1": plan["stage5_original_executable_top1"],
                         "stage5_original_hit": len(truth.intersection(plan["stage5_original_executable_top1"])),
                         "original_detection": {"TP": len(truth & original_rejected),
                                                "FP": len(original_rejected - truth),
                                                "TN": len(population - truth - original_rejected),
                                                "FN": len(truth - original_rejected)},
                         "unique_audited_targets": len(audits), "hdbscan_seconds": event["timing"]["hdbscan_seconds"],
                         "ranking_seconds": rank_time, "tier1_seconds": tier1_seconds,
                         "local_total_compute_seconds": scan_time + tier1_seconds})
    write_json(paths["evidence"], {"protocol_hash": protocol_hash, "audits": all_evidence})
    write_csv(paths["comparison"], comparisons)
    count_keys = candidate_counts({"candidate_ids": [], "eligible_ids": []}, set(), set())
    pooled = generation_metrics({key: sum(row["generation"][key] for row in per_seed) for key in count_keys})
    write_json(paths["summary"], {"phase": phase, "protocol_hash": protocol_hash, "seeds": per_seed,
                                 "pooled_generation": pooled, "comparisons": summarize_comparisons(comparisons),
                                 "per_seed_comparisons": comparisons})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "freeze", "pilot"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    if args.phase == "freeze":
        path = args.output_dir / "causal_stage6_protocol.json"
        write_json(path, protocol())
        print(hashlib.sha256(path.read_bytes()).hexdigest())
        return
    if args.phase == "pilot":
        if args.protocol is None:
            parser.error("Pilot requires --protocol")
        data = args.protocol.read_bytes()
        frozen = json.loads(data)
        if frozen != protocol():
            raise ValueError("Stage 6 frozen protocol or source hashes differ")
        protocol_hash = hashlib.sha256(data).hexdigest()
    else:
        frozen = protocol()
        protocol_hash = evidence_hash(frozen)
    run(args, args.phase, frozen, protocol_hash)


if __name__ == "__main__":
    main()
