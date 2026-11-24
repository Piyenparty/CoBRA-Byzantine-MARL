"""Run paired CPU Stag Hunt experiments using a fixed ReplayBuffer schedule."""

import argparse
import copy
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import random
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import sklearn
import torch
import yaml

from causal_diagnostics import decision_metrics, paired_returns, q_value_diagnostics, write_csv, write_plots
from causal_intervention import UpdateProbe, restore_rng, rng_state
from components.episode_buffer import ReplayBuffer
from components.transforms import OneHot
from controllers import REGISTRY as CONTROLLERS
from learners.nq_learner import NQLearner
from runners.episode_runner import EpisodeRunner


ROOT = Path(__file__).resolve().parent
FILTER = ROOT.parents[1] / "biscotti" / "DistSys" / "our_defense_aggregator.py"
K_VALUES = (0, 1, 5, 20)


class ProbeLogger:
    console_logger = logging.getLogger(__name__)

    def __init__(self):
        self.stats = {}

    def log_stat(self, key, value, _step):
        self.stats[key] = float(value)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare(options, seed):
    seed_all(seed)
    config = {}
    for relative in ("default.yaml", "algs/qmix.yaml", "envs/stag_hunt.yaml"):
        config.update(yaml.safe_load((ROOT / "config" / relative).read_text()))
    config.update(use_cuda=False, device="cpu", runner="episode",
                  batch_size_run=1, test_nepisode=options.eval_episodes)
    args = SimpleNamespace(**config)
    probe_agent_id = getattr(options, "causal_probe_traitor_id", None)
    if probe_agent_id is not None:
        args.causal_probe_traitor_id = probe_agent_id
    logger = ProbeLogger()
    runner = EpisodeRunner(args, logger)
    info = runner.get_env_info()
    args.n_agents, args.n_actions, args.state_shape = (
        info["n_agents"], info["n_actions"], info["state_shape"])
    groups = {"agents": args.n_agents}
    scheme = {
        "state": {"vshape": args.state_shape},
        "obs": {"vshape": info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
        "avail_actions": {"vshape": (args.n_actions,), "group": "agents", "dtype": torch.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": torch.uint8},
    }
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}
    buffer = ReplayBuffer(scheme, groups, options.replay_episodes, runner.episode_limit + 1,
                          preprocess=preprocess)
    mac = CONTROLLERS[args.mac](buffer.scheme, groups, args)
    runner.setup(scheme, groups, preprocess, mac)
    learner = NQLearner(mac, buffer.scheme, logger, args, causal_offline=True)
    if options.checkpoint:
        learner.load_models(str(options.checkpoint))
    with torch.no_grad():
        for _ in range(options.replay_episodes):
            buffer.insert_episode_batch(runner.run())
    runner.close_env()

    batches = []
    for _ in range(options.warmup + 1 + max(options.k)):
        sample = buffer.sample(options.batch_size)
        batches.append(sample[:, :sample.max_t_filled()])
    for index, batch in enumerate(batches[:options.warmup]):
        learner.train(batch, runner.t_env, options.replay_episodes + index)
    # Recurrent training always resets hidden state before reading this batch.
    learner.mac.hidden_states = None
    learner.target_mac.hidden_states = None
    return learner, batches[options.warmup:], runner.t_env, (scheme, groups, preprocess)


def components(learner):
    return (learner.mac.agent, learner.mixer, learner.target_mac.agent, learner.target_mixer)


def assert_equal(left, right, *, atol=0, rtol=0):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, atol=atol, rtol=rtol)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_equal(left[key], right[key], atol=atol, rtol=rtol)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_equal(a, b, atol=atol, rtol=rtol)
    else:
        assert left == right


def branch(snapshot, state):
    learner = copy.deepcopy(snapshot)
    assert all(a is not b for a, b in zip(learner.params, snapshot.params))
    assert [id(p) for p in learner.params] == [
        id(p) for group in learner.optimiser.param_groups for p in group["params"]]
    for source, restored in zip(components(snapshot), components(learner)):
        assert_equal(source.state_dict(), restored.state_dict())
    assert_equal(snapshot.optimiser.state_dict(), learner.optimiser.state_dict())
    for field in ("train_t", "log_stats_t", "last_target_update_episode"):
        assert getattr(snapshot, field) == getattr(learner, field)
    restore_rng(state)
    assert_equal(state, rng_state())
    return learner


def batch_hash(batch):
    digest = hashlib.sha256()
    for fields in (batch.data.transition_data, batch.data.episode_data):
        for key, tensor in sorted(fields.items()):
            digest.update(repr((key, tuple(tensor.shape), str(tensor.dtype))).encode())
            digest.update(tensor.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def update(learner, batch, expected_hash, t_env, episode, probe):
    assert batch_hash(batch) == expected_hash
    observed = []
    handle = learner.mixer.register_forward_pre_hook(
        lambda _module, inputs: observed.append(inputs[0].detach().cpu().clone()))
    start = perf_counter()
    try:
        learner.train(batch, t_env, episode, causal_probe=probe)
    finally:
        handle.remove()
    elapsed = perf_counter() - start
    assert len(observed) == 1
    assert_equal(observed[0], probe.mixer_input)
    assert batch_hash(batch) == expected_hash
    assert probe.calls == int(probe.first_update)
    return elapsed


def parameters(learner):
    return torch.cat([p.detach().reshape(-1).cpu() for p in learner.params])


def evaluate(learner, setup, eval_seeds, t_env):
    state = rng_state()
    logger = ProbeLogger()
    mac = copy.copy(learner.mac)
    mac.agent = copy.deepcopy(learner.mac.agent)
    mac.action_selector = copy.deepcopy(learner.mac.action_selector)
    args = copy.copy(learner.args)
    args.test_nepisode = 1
    runner = EpisodeRunner(args, logger)
    runner.setup(*setup, mac)
    runner.t_env = t_env
    # The first evaluation should accumulate until test_nepisode.
    runner.log_train_stats_t = t_env
    try:
        returns = []
        with torch.no_grad():
            for seed in eval_seeds:
                seed_all(seed)
                runner.run(test_mode=True)
                returns.append(logger.stats["test_return_mean"])
        return returns
    finally:
        runner.close_env()
        restore_rng(state)


def collect_holdout(snapshot, setup, seeds):
    state = rng_state()
    mac = copy.deepcopy(snapshot.mac)
    mac.action_selector.args.test_noise = 1.0
    runner = EpisodeRunner(mac.args, ProbeLogger())
    runner.setup(*setup, mac)
    runner.log_train_stats_t = runner.t_env
    try:
        with torch.no_grad():
            batches = []
            for seed in seeds:
                seed_all(seed)
                batches.append(runner.run(test_mode=True))
            return batches
    finally:
        runner.close_env()
        restore_rng(state)


@torch.no_grad()
def compare_actions(keep, replace, batches, target):
    outputs = []
    for learner in (keep, replace):
        mac = copy.copy(learner.mac)
        mac.agent = copy.deepcopy(learner.mac.agent)
        sequences = []
        for batch in batches:
            mac.init_hidden(batch.batch_size)
            sequences.append(torch.stack([
                mac.forward(batch, t=t, test_mode=True) for t in range(batch.max_seq_length - 1)
            ], dim=1))
        outputs.append(torch.cat(sequences))
    available = torch.cat([batch["avail_actions"][:, :-1] for batch in batches])
    valid = torch.cat([(batch["filled"][:, :-1].bool() & batch["filled"][:, 1:].bool())
                       for batch in batches])
    return decision_metrics(*outputs, available, valid, target)


def classify(submitted):
    spec = importlib.util.spec_from_file_location("cobra_q_filter", FILTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Same layout and float64 JSON round-trip semantics as bc_bridge.py.
    sanitized = torch.nan_to_num(submitted, nan=0.0, posinf=999.0, neginf=-999.0)
    flat = sanitized.permute(2, 0, 1, 3).flatten(1).numpy().astype(np.float64)
    start = perf_counter()
    diagnostics = {}
    accepted, _, labels, _, _, _, _ = module.run_hdbscan_filter(
        flat, mode_tag=" [Causal]", diagnostics=diagnostics)
    return accepted, labels.tolist(), perf_counter() - start, diagnostics


def q_metrics(keep, replace, models):
    assert_equal(keep.mask, replace.mask)
    keep_q = keep.q_tot.squeeze(-1)[keep.mask]
    replace_q = replace.q_tot.squeeze(-1)[replace.mask]
    return {
        "q_tot_keep_mean": keep_q.mean().item(),
        "q_tot_replace_mean": replace_q.mean().item(),
        "q_tot_difference": (keep_q - replace_q).mean().item(),
        "q_tot_max_abs_difference": (keep_q - replace_q).abs().max().item(),
        "td_loss_keep": keep.loss, "td_loss_replace": replace.loss,
        "td_loss_difference": keep.loss - replace.loss,
        "gradient_l2_difference": (keep.gradient - replace.gradient).norm().item(),
        "parameter_l2_difference": (parameters(models[0]) - parameters(models[1])).norm().item(),
    }


def experiment(options, seed):
    snapshot, batches, t_env, setup = prepare(options, seed)
    state = rng_state()
    hashes = [batch_hash(batch) for batch in batches]
    episode = options.replay_episodes + options.warmup

    def first(target, mode, references=()):
        learner = branch(snapshot, state)
        probe = UpdateProbe(target, mode, references)
        seconds = update(learner, batches[0], hashes[0], t_env, episode, probe)
        return learner, probe, seconds

    attacked_branch = first(1, "keep")
    submitted = attacked_branch[1].submitted
    attack_stats = attacked_branch[1].attack_stats
    accepted, labels, filter_seconds, hdbscan_debug = classify(submitted)
    malicious = set(attack_stats["traitor_ids"])
    agents = set(range(snapshot.args.n_agents))
    false_negative = sorted(malicious.intersection(accepted))
    false_positive = sorted(agents.difference(malicious, accepted))
    targets = sorted(malicious.union(false_positive)) if options.targets is None else options.targets
    if not set(targets) <= agents:
        raise ValueError("Target IDs must be valid agent indices")
    eval_seeds = [seed + 10000 + i for i in range(options.eval_episodes)]
    holdout_seeds = [seed + 20000 + i for i in range(4)]
    holdout = collect_holdout(snapshot, setup, holdout_seeds)
    holdout_hashes = [batch_hash(batch) for batch in holdout]
    assert not set(holdout_hashes).intersection(hashes)
    records = []
    noop_by_target = {}
    q_diagnostics = {}
    for target in targets:
        references = sorted(agents.difference(malicious, {target}))
        a, keep, keep_time = attacked_branch if target == 1 else first(target, "keep")
        noop_model, noop, _ = first(target, "noop")
        for key in ("submitted", "mixer_input", "q_tot", "targets", "gradient", "loss"):
            assert_equal(getattr(keep, key), getattr(noop, key), atol=1e-7, rtol=1e-6)
        for left, right in zip(components(a), components(noop_model)):
            assert_equal(left.state_dict(), right.state_dict(), atol=1e-7, rtol=1e-6)
        assert_equal(a.optimiser.state_dict(), noop_model.optimiser.state_dict(), atol=1e-7, rtol=1e-6)
        noop_by_target[target] = q_metrics(keep, noop, (a, noop_model))
        b, replace, replace_time = first(target, "replace", references)
        assert_equal(submitted, keep.submitted)
        assert_equal(keep.submitted, replace.submitted)
        assert_equal(keep.raw, replace.raw)
        assert_equal(keep.center, replace.center)
        assert_equal(keep.lambdas, replace.lambdas)
        assert_equal(keep.targets, replace.targets)
        others = sorted(agents - {target})
        assert_equal(keep.mixer_input[:, :, others], replace.mixer_input[:, :, others])
        actions = batches[0]["actions"][:, :-1, target, :].cpu()
        diagnostic = q_value_diagnostics(keep, replace, actions, target in malicious)
        q_diagnostics[target] = diagnostic
        intervention_seconds = replace.intervention_seconds
        original = torch.gather(keep.submitted[:, :, target, :], 2, actions).squeeze(2)
        expected = torch.gather(replace.replacement, 2, actions).squeeze(2)
        assert_equal(original, keep.mixer_input[:, :, target])
        assert_equal(expected, replace.mixer_input[:, :, target])
        valid_difference = (original - expected)[keep.mask]
        debug = {
            "q_vector_shape": list(keep.submitted.shape),
            "mixer_input_shape": list(keep.mixer_input.shape),
            "valid_transitions": int(keep.mask.sum()),
            "target_original_vector_example": keep.submitted[:, :, target, :][keep.mask][0].tolist(),
            "target_replacement_vector_example": replace.replacement[keep.mask][0].tolist(),
            "target_chosen_keep_mean": original[keep.mask].mean().item(),
            "target_chosen_replace_mean": expected[keep.mask].mean().item(),
            "target_chosen_max_abs_difference": valid_difference.abs().max().item(),
            "nonzero_intervention": bool(torch.count_nonzero(valid_difference)),
            "single_update": q_metrics(keep, replace, (a, b)),
        }
        if not debug["nonzero_intervention"]:
            raise RuntimeError(f"Target {target} has no nonzero chosen-Q intervention")
        branch_state = rng_state()
        for k in range(max(options.k) + 1):
            if k:
                keep, replace = UpdateProbe(target), UpdateProbe(target)
                restore_rng(branch_state)
                keep_time += update(a, batches[k], hashes[k], t_env, episode + k, keep)
                next_state = rng_state()
                restore_rng(branch_state)
                replace_time += update(b, batches[k], hashes[k], t_env, episode + k, replace)
                assert_equal(next_state, rng_state())
                branch_state = next_state
            if k not in options.k:
                continue
            start = perf_counter()
            keep_returns = evaluate(a, setup, eval_seeds, t_env)
            keep_eval_seconds = perf_counter() - start
            start = perf_counter()
            replace_returns = evaluate(b, setup, eval_seeds, t_env)
            replace_eval_seconds = perf_counter() - start
            r_keep, r_replace = float(np.mean(keep_returns)), float(np.mean(replace_returns))
            decision = "Accepted" if target in accepted else "Rejected"
            assert_equal(holdout_hashes, [batch_hash(batch) for batch in holdout])
            action_metrics = compare_actions(a, b, holdout, target)
            assert_equal(holdout_hashes, [batch_hash(batch) for batch in holdout])
            records.append({
                "seed": seed, "warmup": options.warmup, "target_agent_id": target, "K": k,
                "intervention_type": "first_update_keep_vs_detached_oracle_median",
                "oracle_reference_ids": references,
                "ground_truth": "Malicious" if target in malicious else "Benign",
                "hdbscan_decision": decision, "probe_hdbscan_decision": decision,
                "lambda_positive_rate": attack_stats["lambda_positive_rate"],
                **{key: value for key, value in diagnostic.items() if isinstance(value, float)},
                **q_metrics(keep, replace, (a, b)),
                **action_metrics,
                **paired_returns(keep_returns, replace_returns, eval_seeds),
                "R_keep": r_keep, "R_replace": r_replace, "delta_return": r_keep - r_replace,
                "evaluation_episode_count": len(eval_seeds),
                "keep_train_seconds_cumulative": keep_time,
                "replace_train_seconds_cumulative": replace_time,
                "keep_evaluation_seconds": keep_eval_seconds,
                "replace_evaluation_seconds": replace_eval_seconds,
                "intervention_seconds": intervention_seconds,
                "training_seconds": keep_time + replace_time,
                "evaluation_seconds": keep_eval_seconds + replace_eval_seconds,
                "first_update_debug": debug,
            })
    return {
        "seed": seed,
        "checkpoint_id": str(options.checkpoint) if options.checkpoint else f"seed-{seed}-warmup-{options.warmup}",
        "training_step": options.warmup, "t_env": t_env, "first_update_episode": episode,
        "last_target_update_episode_before_intervention": snapshot.last_target_update_episode,
        "attack": {"mode": "advanced", "direction": "sgn", "noise": False, **attack_stats},
        "evaluation_seeds": eval_seeds, "replay_batch_sha256": hashes,
        "action_holdout": {"seeds": holdout_seeds, "batch_sha256": holdout_hashes,
                           "behavior": "uniform_available_actions", "training": False},
        "environment": snapshot.args.env_args,
        "evaluation_settings": {"runner": "episode", "epsilon": getattr(snapshot.args, "test_noise", 0.0)},
        "no_op_metrics": noop_by_target[targets[0]],
        "no_op_metrics_by_target": noop_by_target,
        "q_value_diagnostics_by_target": q_diagnostics,
        "correctness": {"no_op": True, "checkpoint_clone": True,
                        "replay_identity": True, "mixer_input_hook": True,
                        "rng_restoration": True, "optimizer_state_identity": True,
                        "target_network_identity": True, "first_td_target_identity": True},
        "probe_hdbscan": {"scope": "offline_diagnostic", **hdbscan_debug},
        "hdbscan": {"accepted": accepted, "labels": labels, "seconds": filter_seconds,
                    "false_negatives": false_negative, "false_positives": false_positive,
                    "false_negative_rate": len(false_negative) / len(malicious),
                    "false_positive_rate": len(false_positive) / len(agents - malicious),
                    "malicious_recall": 1 - len(false_negative) / len(malicious),
                    "benign_acceptance_rate": 1 - len(false_positive) / len(agents - malicious)},
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11])
    parser.add_argument("--targets", type=int, nargs="+")
    parser.add_argument("--checkpoint", type=Path, help="Optional legacy agent/mixer/opt directory")
    parser.add_argument("--replay-episodes", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--k", type=int, nargs="+", default=K_VALUES)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--plots", type=Path)
    options = parser.parse_args()
    if not 1 <= options.batch_size <= options.replay_episodes or options.warmup < 0 or options.eval_episodes < 1:
        parser.error("Require 1 <= batch-size <= replay-episodes, warmup >= 0 and eval-episodes >= 1")
    if min(options.k) < 0:
        parser.error("K values must be nonnegative")
    options.k = sorted(set(options.k))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = {
        "configuration": {**vars(options), "K": options.k, "device": "cpu"},
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
        "hdbscan_source_sha256": hashlib.sha256(FILTER.read_bytes()).hexdigest(),
        "runs": [experiment(options, seed) for seed in options.seeds],
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(result, indent=2, default=str, allow_nan=False), encoding="utf-8")
    if options.csv:
        write_csv(options.csv, result["runs"])
    if options.plots:
        write_plots(options.plots, result["runs"])
    print(options.output.resolve())


if __name__ == "__main__":
    main()
