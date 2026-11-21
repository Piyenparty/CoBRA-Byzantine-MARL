"""Freeze and run the offline Stage 5 shadow audit."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from causal_diagnostics import paired_returns
from causal_stage4 import fingerprint
from causal_stage5 import (PRIORITY, T1, T2, T3, canonical_json, evidence_hash,
                           evaluate_candidates, reference_median, select_audit_candidates, tensor_hash)
from run_causal_probe import (FILTER, ROOT, UpdateProbe, assert_equal, batch_hash, branch, classify,
                              collect_holdout, compare_actions, components, evaluate, prepare,
                              q_metrics, restore_rng, rng_state, update)
from run_causal_stage3 import check_noop


def source_hashes():
    files = [FILTER, *(ROOT / path for path in (
        "causal_stage5.py", "run_causal_stage5.py", "test_causal_stage5.py", "causal_stage4.py",
        "causal_diagnostics.py", "causal_intervention.py", "run_causal_probe.py",
        "run_causal_stage3.py", "learners/nq_learner.py", "learners/bc_bridge.py",
        "config/default.yaml", "config/algs/qmix.yaml", "config/envs/stag_hunt.yaml",
        "envs/stag_hunt/stag_hunt.py", "runners/episode_runner.py", "modules/mixers/nmix.py",
        "controllers/n_controller.py", "modules/agents/n_rnn_agent.py",
        "components/episode_buffer.py", "components/action_selectors.py", "utils/rl_utils.py",
    ))]
    return {p.relative_to(ROOT.parents[1]).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def make_protocol():
    return {
        "schema_version": "stage5-protocol-v3", "experiment_id": "causal_stage5",
        "protocol_revision": "Pre-validation: v2 removed Replay mask from Tier 0; v3 stops submission capture before Mixer/backward/optimizer and times holdout collection. Trigger, budgets and evaluation design unchanged.",
        "development_seeds": [67, 79], "validation_seeds": [97, 101, 103],
        "warmup": 40, "K_values": [0, 5], "eval_episodes": 16,
        "replay_episodes": 8, "batch_size": 2, "device": "cpu", "agents": 8, "actions": 6,
        "episode_limit": 200, "attack": {"mode": "advanced", "traitor_ids": [1],
                                      "direction": "sgn", "noise": False, "radius": 1.5},
        "trigger_definitions": {
            T1: "exactly one noise ID; equal to safe reference set; accepted",
            T2: "size > original cluster size threshold; original size_above_threshold; accepted members",
            T3: "size <= original size threshold; deviation > threshold; max inner distance >= compactness threshold; accepted members",
        },
        "trigger_priority": list(PRIORITY),
        "selection": "deduplicate within submission; sort triggered by priority then ascending ID; controls ascending ID from untriggered; no backfill for invalid reference",
        "audit_budget": {"max_triggered_targets_per_seed": 1, "max_nontriggered_controls_per_seed": 1},
        "randomization": "existing deterministic CPU prepare; one thread; replay fixed; eval seeds training_seed+10000+i; four holdouts from training_seed+20000",
        "reference": "raw finite accepted IDs minus target, elementwise median with middle-two mean; invalid yields no intervention",
        "contrast": "value-only, shared first TD target, target slice detached on both sides, no followup injection",
        "statistics": "one submission per seed, deduplicated candidate counts, null undefined rates, paired episode t intervals conditional on seed/target, no decision override",
        "cost": "every-agent extrapolation uses each seed observed mean cost per completed target times eligible count; excludes snapshot preparation common to the probe",
        "source_sha256": source_hashes(),
    }


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (dict, list))
                             else v for k, v in row.items()})


def size_on_disk(value):
    stream = io.BytesIO()
    torch.save(value, stream)
    return stream.tell()


def snapshot_payload(snapshot, state, t_env, episode):
    return {"models": [m.state_dict() for m in components(snapshot)],
            "optimizer": snapshot.optimiser.state_dict(),
            "counters": [snapshot.train_t, snapshot.log_stats_t, snapshot.last_target_update_episode, t_env, episode],
            "rng": state, "settings": vars(snapshot.args)}


class SubmissionReady(Exception):
    """Stop the disposable capture branch at the existing Online gather hook."""


class SubmissionCapture(UpdateProbe):
    def intervene(self, submitted):
        super().intervene(submitted)
        raise SubmissionReady


def scan(options, seed, protocol, protocol_hash):
    began = perf_counter()
    snapshot, batches, t_env, setup = prepare(options, seed)
    state = rng_state()
    episode = options.replay_episodes + options.warmup
    hashes = [batch_hash(batch) for batch in batches]
    payload = snapshot_payload(snapshot, state, t_env, episode)
    model_hash = fingerprint(payload)
    optimizer_hash = fingerprint(payload["optimizer"])
    snapshot_bytes = size_on_disk(payload)
    prepared = perf_counter() - began
    # Reuse the original attack without running Mixer, backward or optimizer.
    observation = SubmissionCapture(0, "keep")
    baseline = branch(snapshot, state)
    capture_start = perf_counter()
    try:
        baseline.train(batches[0], t_env, episode, causal_probe=observation)
    except SubmissionReady:
        submission_capture_seconds = perf_counter() - capture_start
    else:
        raise RuntimeError("Submission capture did not reach the gather hook")
    assert observation.calls == 1
    assert_equal(batch_hash(batches[0]), hashes[0])
    assert fingerprint(snapshot_payload(baseline, state, t_env, episode)) == model_hash
    submitted = observation.submitted
    accepted, labels, filter_time, diagnostics = classify(submitted)
    original_digest = evidence_hash({"accepted": accepted, "labels": labels, "diagnostics": diagnostics})
    start = perf_counter()
    budget = protocol["audit_budget"]
    selection = select_audit_candidates(diagnostics, accepted, budget["max_triggered_targets_per_seed"],
                                        budget["max_nontriggered_controls_per_seed"])
    assert selection == select_audit_candidates(diagnostics, accepted)
    assert original_digest == evidence_hash({"accepted": accepted, "labels": labels, "diagnostics": diagnostics})
    submission_description = tensor_hash(submitted)
    rejected = sorted(set(range(submitted.shape[2])) - set(accepted))
    # Go sideband is float64; Learner casts it back to the submission dtype.
    cleaned = torch.nan_to_num(submitted, nan=0.0, posinf=999.0, neginf=-999.0)
    original_median = torch.from_numpy(np.median(cleaned[:, :, accepted, :].double().numpy(), axis=2)).to(submitted)
    original_replacement = tensor_hash(original_median) if rejected else None
    cluster_map = {i: c for c in diagnostics["clusters"] for i in c["agent_ids"]}
    rows = []
    for target in range(submitted.shape[2]):
        refs, median = reference_median(submitted, accepted, target)
        role = ("triggered" if target in selection["selected_triggered"] else
                "control" if target in selection["selected_controls"] else None)
        cluster = cluster_map.get(target, {})
        decision = "Accepted" if target in accepted else "Rejected"
        rows.append({
            "training_seed": seed, "target_agent_id": target,
            "original_hdbscan_decision": decision,
            "original_hdbscan_reason": cluster.get("reason", "noise_safe_reference"),
            "shadow_triggered": bool(selection["reasons"][target]),
            "shadow_trigger_reasons": selection["reasons"][target],
            "shadow_audit_selected": role is not None, "selection_role": role,
            "candidate_selection_reason": ("priority_then_lowest_agent_id" if role == "triggered" else
                                           "lowest_untriggered_agent_id" if role == "control" else
                                           "outside_budget" if selection["reasons"][target] else "unselected_control"),
            "reference_type": "hdbscan_leave_one_out", "reference_agent_ids": refs,
            "reference_status": "available" if median is not None else "reference_unavailable",
            "reference_q": tensor_hash(median) if median is not None else None,
            "mean_q_vector_l2": (submitted[:, :, target] - median).norm(dim=-1).mean().item()
            if median is not None else None,
            "original_cluster_size": cluster.get("size"), "original_deviation": cluster.get("deviation_score"),
            "original_compactness": cluster.get("compactness_score"),
            "shadow_causal_metrics": None, "shadow_decision_applied": False,
            "shadow_recommendation": "audit_only" if role else None,
        })
    event = {
        "seed": seed, "protocol_hash": protocol_hash, "submission_id": submission_description["sha256"],
        "submitted_q": submission_description, "original_decision_hash": original_digest,
        "original_hdbscan": {**diagnostics, "accepted": accepted, "rejected": rejected},
        "original_replacement": original_replacement, "selection": selection, "agents": rows,
        "timing": {"hdbscan_seconds": filter_time, "extra_tier0_seconds": perf_counter() - start,
                   "preparation_seconds": prepared, "probe_submission_capture_seconds": submission_capture_seconds},
        "input_sizes": {"submitted_q_bytes": submitted.numel() * submitted.element_size(),
                        "snapshot_torch_archive_bytes": snapshot_bytes,
                        "replay_tensor_bytes": [sum(t.numel() * t.element_size()
                                                    for t in batch.data.transition_data.values())
                                                for batch in batches]},
    }
    event["tier0_evidence_bytes"] = len(canonical_json(event))
    context = (snapshot, state, t_env, episode, setup, batches, hashes,
               model_hash, optimizer_hash, observation)
    print(f"Stage 5 seed {seed}: selected {selection['selected_triggered']} / {selection['selected_controls']}", flush=True)
    return event, context


def first_update(event, context, row):
    snapshot, state, t_env, episode, _, batches, hashes, model_hash, optimizer_hash, observation = context
    target = row["target_agent_id"]
    refs, median = reference_median(observation.submitted, event["original_hdbscan"]["accepted"], target)
    if median is None:
        return None
    began = perf_counter()
    pair = []
    for mode in ("detach_target", "replace", "detach_target"):
        learner = branch(snapshot, state)
        probe = UpdateProbe(target, mode, refs)
        elapsed = update(learner, batches[0], hashes[0], t_env, episode, probe)
        assert_equal(probe.submitted, observation.submitted)
        pair.append((learner, probe, elapsed, rng_state()))
    a, keep, _, a_rng = pair[0]
    b, replace, _, b_rng = pair[1]
    check_noop(pair[0], pair[2])
    assert_equal(a_rng, b_rng)
    assert_equal(keep.targets, replace.targets)
    assert_equal(replace.replacement, median)
    others = [i for i in range(observation.submitted.shape[2]) if i != target]
    assert_equal(keep.mixer_input[..., others], replace.mixer_input[..., others])
    actions = batches[0]["actions"][:, :-1, target]
    assert_equal(keep.mixer_input[..., target], observation.submitted[:, :, target].gather(-1, actions).squeeze(-1))
    assert_equal(replace.mixer_input[..., target], median.gather(-1, actions).squeeze(-1))
    result = {
        **row, "schema_version": "stage5-evidence-v1", "experiment_id": "causal_stage5",
        "protocol_hash": event["protocol_hash"], "submission_id": event["submission_id"], "round_id": None,
        "submitted_q_hash": event["submission_id"], "reference_q_hash": tensor_hash(median)["sha256"],
        "model_snapshot_hash": model_hash, "optimizer_snapshot_hash": optimizer_hash,
        "replay_batch_hash": hashes[0], "intervention_mode": "value_only_keep_replace",
        "first_update": {**q_metrics(keep, replace, (a, b)),
                         "chosen_q_difference": (keep.mixer_input[..., target] - replace.mixer_input[..., target])
                         [keep.mask].abs().mean().item(),
                         "target_q_vector_l2": (observation.submitted[:, :, target] - median)
                         [keep.mask].norm(dim=-1).mean().item()},
        "tier1_seconds_including_noop": perf_counter() - began,
        "tier1_update_pair_seconds": pair[0][2] + pair[1][2],
        "correctness": {"snapshot": True, "replay": True, "rng": True, "td_target": True,
                        "no_op": True, "target_slice": True, "reference_integrity": True},
    }
    return result, (a, keep, b, replace, a_rng)


def rollout(event, context, result, pair, options):
    snapshot, state, t_env, episode, setup, batches, hashes, model_hash, _, _ = context
    target, seed = result["target_agent_id"], event["seed"]
    a, keep, b, replace, follow_state = pair
    assert fingerprint(snapshot_payload(snapshot, state, t_env, episode)) == model_hash
    holdout_start = perf_counter()
    holdout = collect_holdout(snapshot, setup, list(range(seed + 20000, seed + 20004)))
    holdout_hashes = [batch_hash(batch) for batch in holdout]
    holdout_seconds = perf_counter() - holdout_start
    seeds = list(range(seed + 10000, seed + 10000 + options.eval_episodes))
    outputs = []
    followup_seconds = 0
    for k in range(max(options.k) + 1):
        if k:
            keep, replace = UpdateProbe(target), UpdateProbe(target)
            restore_rng(follow_state)
            followup_seconds += update(a, batches[k], hashes[k], t_env, episode + k, keep)
            next_state = rng_state()
            restore_rng(follow_state)
            followup_seconds += update(b, batches[k], hashes[k], t_env, episode + k, replace)
            assert_equal(next_state, rng_state())
            follow_state = next_state
        if k not in options.k:
            continue
        started = perf_counter()
        observed = compare_actions(a, b, holdout, target)
        action_seconds = perf_counter() - started
        started = perf_counter()
        left, right = evaluate(a, setup, seeds, t_env), evaluate(b, setup, seeds, t_env)
        eval_seconds = perf_counter() - started
        paired = paired_returns(left, right, seeds)
        diffs = np.asarray(paired["paired_episode_return_differences"])
        metrics = {**q_metrics(keep, replace, (a, b)), **observed, **paired,
                   "R_keep": float(np.mean(left)), "R_replace": float(np.mean(right)),
                   "delta_return": paired["mean_delta_return"],
                   "mean_absolute_paired_difference": float(np.abs(diffs).mean()),
                   "nonzero_difference_rate": float(np.count_nonzero(diffs) / len(diffs)),
                   "positive_difference_count": int(np.count_nonzero(diffs > 0)),
                   "negative_difference_count": int(np.count_nonzero(diffs < 0))}
        payload = {key: value for key, value in result.items() if "seconds" not in key}
        payload.update(K=k, evaluation_seed_list=seeds, replay_batch_hashes=hashes[:k + 1],
                       holdout_batch_hashes=holdout_hashes, shadow_causal_metrics=metrics)
        digest = evidence_hash(payload)
        outputs.append({**payload, "evidence_payload_hash": digest, "evidence_bytes": len(canonical_json(payload)),
                        "timing": {"followup_seconds_cumulative": followup_seconds,
                                   "holdout_collection_seconds": holdout_seconds,
                                   "heldout_action_seconds": action_seconds, "evaluation_seconds": eval_seconds}})
        print(f"Stage 5 seed {seed} agent {target} K={k} complete", flush=True)
    assert_equal(holdout_hashes, [batch_hash(batch) for batch in holdout])
    assert fingerprint(snapshot_payload(snapshot, state, t_env, episode)) == model_hash
    return outputs


def measure_outcomes(events, contexts):
    for event, context in zip(events, contexts):
        population = set(range(len(event["agents"])))
        # This is the only use of simulation labels outside the original attack.
        truth = set(context[-1].attack_stats["traitor_ids"])
        triggered = event["selection"]["candidates"]
        rejected = set(event["original_hdbscan"]["rejected"])
        counts = evaluate_candidates(triggered, truth, population)
        event["research_evaluation"] = {**counts, "TP": len(rejected & truth), "FP": len(rejected - truth),
                                        "TN": len(population - truth - rejected), "FN": len(truth - rejected)}
        for row in event["agents"]:
            row["ground_truth"] = "Malicious" if row["target_agent_id"] in truth else "Benign"


def summarize(events):
    def ratio(x, n):
        return x / n if n else None

    keys = ("triggered_malicious", "triggered_benign", "malicious", "benign", "TP", "FP", "TN", "FN")
    totals = {key: sum(e["research_evaluation"][key] for e in events) for key in keys}
    total_agents = sum(len(e["agents"]) for e in events)
    eligible = sum(row["reference_status"] == "available" for e in events for row in e["agents"])
    candidates = sum(len(e["selection"]["candidates"]) for e in events)
    selected = sum(row["shadow_audit_selected"] for e in events for row in e["agents"])
    selected_eligible = sum(row["shadow_audit_selected"] and row["reference_status"] == "available"
                            for e in events for row in e["agents"])
    return {**totals, "submission_count": len(events),
            "triggered_submission_count": sum(bool(e["selection"]["candidates"]) for e in events),
            "triggered_cluster_count": sum(len(e["selection"]["triggered_clusters"]) for e in events),
            "population": total_agents, "all_eligible_targets": eligible, "unique_candidates": candidates,
            "selected": selected, "selected_eligible": selected_eligible,
            "candidate_recall": ratio(totals["triggered_malicious"], totals["malicious"]),
            "candidate_precision": ratio(totals["triggered_malicious"], candidates),
            "candidate_fpr": ratio(totals["triggered_benign"], totals["benign"]),
            "trigger_rate": ratio(candidates, total_agents),
            "audit_reduction": 1 - selected_eligible / eligible if eligible else None,
            "fnr": ratio(totals["FN"], totals["malicious"]), "fpr": ratio(totals["FP"], totals["benign"]),
            "malicious_recall": ratio(totals["TP"], totals["malicious"]),
            "benign_acceptance": ratio(totals["TN"], totals["benign"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "smoke", "validate"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    arguments = parser.parse_args()
    if arguments.phase == "freeze":
        write_json(arguments.protocol, make_protocol())
        print(hashlib.sha256(arguments.protocol.read_bytes()).hexdigest())
        return
    protocol_bytes = arguments.protocol.read_bytes()
    protocol = json.loads(protocol_bytes)
    protocol_hash = hashlib.sha256(protocol_bytes).hexdigest()
    if protocol != make_protocol():
        raise ValueError("Frozen protocol or source hashes differ")
    smoke = arguments.phase == "smoke"
    if arguments.output_dir is None:
        parser.error("--output-dir is required")
    prefix = "causal_stage5_smoke" if smoke else "causal_stage5"
    files = {key: arguments.output_dir / f"{prefix}_{key}.{ext}" for key, ext in
             (("events", "json"), ("candidates", "csv"), ("tier1", "json"),
              ("deep_audit", "json"), ("deep_audit_csv", "csv"))}
    files["deep_audit_csv"] = arguments.output_dir / f"{prefix}_deep_audit.csv"
    if any(path.exists() for path in files.values()):
        parser.error("Stage 5 output already exists")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds = protocol["development_seeds"] if smoke else protocol["validation_seeds"]
    options = SimpleNamespace(warmup=protocol["warmup"], replay_episodes=protocol["replay_episodes"],
                              batch_size=protocol["batch_size"], checkpoint=None,
                              k=[0] if smoke else protocol["K_values"],
                              eval_episodes=1 if smoke else protocol["eval_episodes"])
    scanned = [scan(options, seed, protocol, protocol_hash) for seed in seeds]
    events, contexts = zip(*scanned)
    jobs = []
    for event, context in scanned:
        for row in event["agents"]:
            if row["shadow_audit_selected"] and row["reference_status"] == "available":
                jobs.append((event, context, *first_update(event, context, row)))
    # Persist Tier 0 and Tier 1 before spending time on rollout.
    measure_outcomes(events, contexts)
    write_json(files["events"], {"protocol_hash": protocol_hash, "phase": arguments.phase,
                                "summary": summarize(events), "events": events})
    write_csv(files["candidates"], [row for event in events for row in event["agents"]])
    first_evidence = []
    for _, _, result, _ in jobs:
        payload = {key: value for key, value in result.items() if "seconds" not in key}
        payload.update(K=0, evaluation_seed_list=None, shadow_causal_metrics=result["first_update"])
        first_evidence.append({**payload, "evidence_payload_hash": evidence_hash(payload),
                               "evidence_bytes": len(canonical_json(payload)),
                               "timing": {key: value for key, value in result.items() if "seconds" in key}})
    write_json(files["tier1"], {"protocol_hash": protocol_hash, "audits": first_evidence})
    records = [row for event, context, result, pair in jobs
               for row in rollout(event, context, result, pair, options)]
    write_json(files["deep_audit"], {"protocol_hash": protocol_hash, "records": records})
    write_csv(files["deep_audit_csv"], records)


if __name__ == "__main__":
    main()
