"""Independent-seed causal contrasts using the existing offline CoBRA probe."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from causal_diagnostics import paired_returns
from causal_stage4 import fingerprint, reference_diagnostics
from run_causal_probe import (
    UpdateProbe, assert_equal, batch_hash, branch, classify, collect_holdout,
    compare_actions, components, evaluate, prepare, q_metrics, restore_rng, rng_state,
    update,
)


OPERATIONAL = "operational_keep_replace"
VALUE = "value_only_keep_replace"
GRADIENT = "gradient_only_control"
DIRECTION = "directional_attack_contrast"


def check_noop(left, right):
    for field in ("submitted", "mixer_input", "targets", "q_tot", "loss", "gradient"):
        assert_equal(getattr(left[1], field), getattr(right[1], field))
    for a, b in zip(components(left[0]), components(right[0])):
        assert_equal(a.state_dict(), b.state_dict())
    assert_equal(left[0].optimiser.state_dict(), right[0].optimiser.state_dict())


def run_seed(options, seed):
    stage4 = getattr(options, "stage4", False)
    snapshot, batches, t_env, setup = prepare(options, seed)
    state = rng_state()
    hashes = [batch_hash(batch) for batch in batches]
    episode = options.replay_episodes + options.warmup
    checkpoint = f"seed-{seed}-warmup-{options.warmup}"
    first = {}
    if stage4:
        snapshot_hash = fingerprint((
            [model.state_dict() for model in components(snapshot)],
            snapshot.optimiser.state_dict(),
            [snapshot.train_t, snapshot.log_stats_t, snapshot.last_target_update_episode, episode, t_env],
            vars(snapshot.args), state,
        ))

    def start(target, mode):
        key = (target, mode)
        if key not in first:
            start_time = perf_counter()
            learner = branch(snapshot, state)
            clone_time = perf_counter() - start_time
            references = sorted(set(range(snapshot.args.n_agents)) - {1, target})
            probe = UpdateProbe(target, mode, references)
            seconds = update(learner, batches[0], hashes[0], t_env, episode, probe)
            first[key] = (learner, probe, clone_time, seconds)
        return first[key]

    attack = start(1, "keep")[1]
    accepted, labels, filter_seconds, hdbscan = classify(attack.submitted)
    assert attack.attack_stats["traitor_ids"] == [1]
    active = attack.attack_stats["nonzero_lambda_count"] > 0
    if options.expect_zero:
        assert not active
    zero = attack.lambdas[..., 0].squeeze(-1) == 0
    assert_equal(attack.submitted[:, :, 1, :][zero], attack.center[zero])

    comparisons = []
    targets = options.targets if stage4 else (1, 5)
    gradient_targets = ([target for target in targets if target != 1] if stage4
                        else ([5] if seed == options.seeds[0] else []))
    for target in targets:
        check_noop(start(target, "keep"), start(target, "noop"))
        comparisons.append((OPERATIONAL, target, "keep", "replace"))
        if target == 1:
            check_noop(start(1, "keep"), start(1, "detach_target"))
        # Reuse the identical malicious Keep trajectory after checking this equivalence.
        comparisons.append((VALUE, target, "keep" if target == 1 else "detach_target", "replace"))
        if stage4:
            check_noop(start(1, "keep"), start(target, "keep"))
    comparisons.extend((GRADIENT, target, "keep", "detach_target") for target in gradient_targets)
    comparisons.append((DIRECTION, 1, "keep", "center"))

    first_metrics = {}
    references_by_target = {}
    for comparison, target, left, right in comparisons:
        a, keep, _, _ = start(target, left)
        b, replace, _, _ = start(target, right)
        for probe in (keep, replace):
            assert_equal(attack.submitted, probe.submitted)
            assert_equal(attack.center, probe.center)
            assert_equal(attack.lambdas, probe.lambdas)
        assert_equal(keep.targets, replace.targets)
        others = [i for i in range(snapshot.args.n_agents) if i != target]
        assert_equal(keep.mixer_input[..., others], replace.mixer_input[..., others])
        for mode, probe in ((left, keep), (right, replace)):
            vector = {"center": probe.center,
                      "replace": getattr(probe, "replacement", None)}.get(
                          mode, probe.submitted[:, :, target, :])
            actions = batches[0]["actions"][:, :-1, target]
            assert_equal(probe.mixer_input[..., target], vector.gather(-1, actions).squeeze(-1))
        if stage4:
            left_q = keep.submitted[:, :, target, :]
            right_q = (replace.center if comparison == DIRECTION else
                       replace.replacement if comparison in (OPERATIONAL, VALUE) else left_q)
            extra = {"q_value_l2_difference": (left_q - right_q)[keep.mask].norm(dim=-1).mean().item()}
            if comparison == OPERATIONAL:
                refs = reference_diagnostics(keep.submitted, keep.mask, target, [1], accepted)
                assert list(replace.reference_ids) == refs["oracle_reference_ids"]
                references_by_target[target] = refs
        if comparison == GRADIENT:
            for field in ("mixer_input", "q_tot", "loss"):
                assert_equal(getattr(keep, field), getattr(replace, field))
        if comparison == DIRECTION and not active:
            check_noop(start(target, left), start(target, right))
        first_metrics[(comparison, target)] = {
            "q_difference": (keep.mixer_input[..., target] - replace.mixer_input[..., target])
            [keep.mask].abs().mean().item(),
            "first_update": q_metrics(keep, replace, (a, b)),
        }
        if stage4:
            first_metrics[(comparison, target)].update(extra)
    print(f"Seed {seed}: correctness passed, lambda positive={active}", flush=True)

    eval_seeds = list(range(seed + 10000, seed + 10000 + options.eval_episodes))
    if stage4 and options.eval_episodes == 1:
        equivalent = [(1, "detach_target"), *((target, "keep") for target in targets if target != 1)]
        expected_returns = evaluate(first[1, "keep"][0], setup, eval_seeds, t_env)
        for key in equivalent:
            assert_equal(expected_returns, evaluate(first[key][0], setup, eval_seeds, t_env))
    holdout_seeds = list(range(seed + 20000, seed + 20004))
    holdout = collect_holdout(snapshot, setup, holdout_seeds)
    holdout_hashes = [batch_hash(batch) for batch in holdout]
    assert not set(holdout_hashes).intersection(hashes)
    paths = {}
    for comparison, target, left, right in comparisons:
        if stage4 and comparison == DIRECTION and not options.directional_returns:
            continue
        for mode in (left, right):
            key = (target, mode)
            if key in paths:
                continue
            if stage4 and mode == "keep" and target != 1:
                paths[key] = paths[1, "keep"]
                continue
            learner, probe, clone_time, first_time = first[key]
            paths[key] = {}
            restore_rng(state)
            followup = 0.0
            for k in range(max(options.k) + 1):
                if k:
                    probe = UpdateProbe(target)
                    followup += update(learner, batches[k], hashes[k], t_env, episode + k, probe)
                if k not in options.k:
                    continue
                began = perf_counter()
                returns = evaluate(learner, setup, eval_seeds, t_env)
                eval_seconds = perf_counter() - began
                model_copy = branch_for_evaluation(learner)
                paths[key][k] = (model_copy, probe, returns, {
                    "snapshot_clone_seconds": clone_time, "first_update_seconds": first_time,
                    "followup_update_seconds": followup, "evaluation_seconds": eval_seconds,
                }, rng_state())
            print(f"Seed {seed}: target {target}, branch {mode} complete", flush=True)

    records = []
    for comparison, target, left, right in comparisons:
        if stage4 and comparison == DIRECTION and not options.directional_returns:
            continue
        for k in options.k:
            a, keep, ar, at, a_rng = paths[target, left][k]
            b, replace, br, bt, b_rng = paths[target, right][k]
            assert_equal(a_rng, b_rng)
            paired = paired_returns(ar, br, eval_seeds)
            diffs = np.asarray(paired["paired_episode_return_differences"])
            if comparison == DIRECTION and not active:
                assert_equal(ar, br)
                assert q_metrics(keep, replace, (a, b))["parameter_l2_difference"] == 0
            decision = "Accepted" if target in accepted else "Rejected"
            delta_name = {OPERATIONAL: "replacement_delta", VALUE: "replacement_delta",
                          GRADIENT: "gradient_delta", DIRECTION: "directional_delta"}[comparison]
            records.append({
                "seed": seed, "checkpoint_id": checkpoint, "warmup": options.warmup,
                "target_agent_id": target, "ground_truth": "Malicious" if target == 1 else "Benign",
                "comparison_mode": comparison, "K": k,
                "left_branch": left, "right_branch": right, "delta_definition": delta_name,
                "probe_hdbscan_decision": decision, "hdbscan_decision": decision,
                "oracle_reference_ids": list(start(target, "replace")[1].reference_ids)
                if comparison in (OPERATIONAL, VALUE) else [],
                "directional_attack_active": active, "lambda_mean": attack.attack_stats["lambda_mean"],
                "lambda_positive_rate": attack.attack_stats["lambda_positive_rate"],
                **first_metrics[(comparison, target)], **q_metrics(keep, replace, (a, b)),
                **compare_actions(a, b, holdout, target), **paired,
                "paired_episode_differences": diffs.tolist(),
                "nonzero_paired_return_rate": float(np.count_nonzero(diffs) / len(diffs)),
                "mean_absolute_paired_difference": float(np.abs(diffs).mean()),
                "R_keep": float(np.mean(ar)), "R_replace": float(np.mean(br)),
                "delta_return": paired["mean_delta_return"], delta_name: paired["mean_delta_return"],
                "keep_cost": at, "replace_cost": bt,
            })
            if stage4:
                records[-1].update(
                    experiment_id="causal_probe_stage4", training_seed=seed,
                    checkpoint_identifier=checkpoint, snapshot_hash=snapshot_hash,
                    hdbscan_event_id=f"{checkpoint}-submission",
                    replay_batch_hashes=hashes[:k + 1],
                    reference_type="oracle" if comparison in (OPERATIONAL, VALUE) else
                    "attack_center" if comparison == DIRECTION else "identical_submission",
                    hdbscan_reference_ids=references_by_target[target]["hdbscan_reference_ids"],
                    R_left=float(np.mean(ar)), R_right=float(np.mean(br)),
                    positive_difference_count=int(np.count_nonzero(diffs > 0)),
                    negative_difference_count=int(np.count_nonzero(diffs < 0)),
                    correctness_checks={"snapshot_replay_rng": True, "first_td_target": True,
                                        "shared_attack": True, "target_slice": True},
                    timing={"left": at, "right": bt, "hdbscan_seconds": filter_seconds},
                )
    assert_equal(holdout_hashes, [batch_hash(batch) for batch in holdout])
    result = {
        "seed": seed, "checkpoint_id": checkpoint, "first_update_episode": episode,
        "attack": attack.attack_stats, "replay_batch_sha256": hashes,
        "holdout_seeds": holdout_seeds, "holdout_batch_sha256": holdout_hashes,
        "submission_sha256": hashlib.sha256(attack.submitted.numpy().tobytes()).hexdigest(),
        "hdbscan_event": {**hdbscan, "accepted": accepted, "labels": labels, "seconds": filter_seconds,
                          "false_negative_ids": [1] if 1 in accepted else [],
                          "false_positive_ids": sorted(set(range(snapshot.args.n_agents)) - {1} - set(accepted))},
        "correctness": {"snapshot": True, "replay": True, "noop": True, "td_target": True,
                        "target_integrity": True, "mixer_hook": True, "rng": True,
                        "gradient_control_forward": seed == options.seeds[0],
                        "zero_directional_control": not active},
        "records": records,
    }
    if stage4:
        result.update(
            snapshot_hash=snapshot_hash,
            reference_diagnostics=references_by_target,
            directional_first_update=first_metrics[(DIRECTION, 1)],
            evaluation_trajectory_reuse={
                "operational_keep_all_targets": "exact_first_model_targets_gradient_optimizer",
                "malicious_value_keep": "exact_first_model_targets_gradient_optimizer",
            },
        )
        rejected = sorted(set(range(snapshot.args.n_agents)) - set(accepted))
        result["hdbscan_event"].update(
            event_id=f"{checkpoint}-submission", rejected=rejected,
            ground_truth={i: "Malicious" if i == 1 else "Benign" for i in range(snapshot.args.n_agents)},
            TP=int(1 in rejected), FP=len(set(rejected) - {1}),
            TN=len(set(accepted) - {1}), FN=int(1 in accepted),
            FNR=float(1 in accepted), FPR=len(set(rejected) - {1}) / (snapshot.args.n_agents - 1),
        )
        result["correctness"]["gradient_control_forward"] = True
    return result


def branch_for_evaluation(learner):
    from copy import copy, deepcopy
    from types import SimpleNamespace

    mac = copy(learner.mac)
    mac.hidden_states = None
    mac = deepcopy(mac)
    return SimpleNamespace(mac=mac, args=learner.args,
                           params=[p.detach().clone() for p in learner.params])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 53])
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--k", type=int, nargs="+", default=[0, 5])
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--expect-zero", action="store_true")
    options = parser.parse_args()
    if min(options.k) < 0 or options.eval_episodes < 1 or options.warmup < 0:
        parser.error("K and warmup must be nonnegative, eval-episodes must be positive")
    options.k = sorted(set(options.k))
    options.replay_episodes, options.batch_size, options.checkpoint = 8, 2, None
    if options.output.exists() or (options.csv and options.csv.exists()):
        parser.error("Output already exists")
    if options.csv and options.output.resolve() == options.csv.resolve():
        parser.error("JSON and CSV require separate paths")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runs = [run_seed(options, seed) for seed in options.seeds]
    result = {"configuration": vars(options), "runs": runs}
    start = perf_counter()
    payload = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    result["local_evidence_payload"] = {
        "sha256": digest, "serialization_and_hash_seconds": perf_counter() - start,
        "profile": "sorted_compact_json_before_adding_local_evidence_payload",
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(result, indent=2, default=str, allow_nan=False), encoding="utf-8")
    if options.csv:
        records = [row for run in runs for row in run["records"]]
        columns = list(dict.fromkeys(key for row in records for key in row))
        options.csv.parent.mkdir(parents=True, exist_ok=True)
        with options.csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, columns)
            writer.writeheader()
            for row in records:
                writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                                 for key, value in row.items()})


if __name__ == "__main__":
    main()
