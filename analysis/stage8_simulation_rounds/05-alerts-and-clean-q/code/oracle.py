"""Replay the trusted Stage 8 snapshot with an attack-free target-Q reference."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import audit as a
from collector import collect
import run_causal_probe as rp

SEED = 92101
ROOT = Path(__file__).resolve().parents[1]
PRIOR = Path(os.environ["STAGE8_STRATIFIED"])
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


class CleanQProbe(rp.UpdateProbe):
    def __init__(self, target, saved_clean_q, attacked):
        super().__init__(target, "center")
        self.clean_q = saved_clean_q.detach().cpu().clone()
        self.attacked = attacked

    def intervene(self, submitted):
        if self.attacked:
            rp.assert_equal(self.raw, self.clean_q)
            assert not torch.equal(self.raw, submitted[:, :, self.target].cpu())
        else:
            rp.assert_equal(submitted[:, :, self.target].cpu(), self.clean_q)
        self.center = self.clean_q
        return super().intervene(submitted)


def validation_banks(model, setup, stored):
    output = {}
    for offset, plan in stored["validation_plans"].items():
        seeds = [entry["seed"] for entry in plan["fixed"]]
        val = collect(rp, model, setup, seeds, 1.)
        for entry, trajectory in zip(plan["fixed"], val):
            initial = trajectory["state"][0, 0].cpu().contiguous().numpy().reshape(-1)
            assert hashlib.sha256(initial.tobytes()).hexdigest() == entry["initial_state"]
        data = a.fixed(model, val)
        assert a.hashes(data) == stored["hashes"][f"{offset}:fixed"]
        output[offset] = data
    return output


def redo(snapshot, state, t, episode, batch, stored, arm, clean, banks):
    g = arm["g"]
    target = stored["agent"] if g == 3 else arm["rows"][0]["agent"]
    original = next(row for row in arm["rows"] if row["agent"] == target)
    assert original["rank"] <= 2
    expected_hash = rp.batch_hash(batch)
    rp.restore_rng(state)
    budget = {"audit_budget": {"max_triggered_targets_per_seed": 1, "max_nontriggered_controls_per_seed": 1}}
    with a.condition(g), patch.object(a.s5, "prepare", return_value=(snapshot, [batch], t, setup)):
        event, context = a.s5.scan(SimpleNamespace(replay_episodes=episode, warmup=0), SEED, budget, "CLEAN-Q-DIAGNOSTIC")
        assert event["submission_id"] == arm["submission"]
        assert (context[7], context[8]) == (stored["model"], stored["optimizer"])
        submitted = context[9].submitted
        changed = (submitted - clean).abs().amax((0, 1, 3)).nonzero().flatten().tolist()
        assert changed == ([target] if g == 3 else [])
        if g == 3:
            assert context[9].attack_stats["radius_multiplier"] == 1.5
        row = next(entry for entry in event["agents"] if entry["target_agent_id"] == target)
        result, (keep_model, keep, median_model, median, keep_rng) = a.s5.first_update(event, context, row)
        assert all(result["correctness"].values())
        raw_model = rp.branch(snapshot, state)
        probe = CleanQProbe(target, clean[:, :, target], g == 3)
        rp.update(raw_model, batch, expected_hash, t, episode, probe)
        rp.assert_equal(rp.rng_state(), keep_rng)
        rp.assert_equal(probe.submitted, submitted)
        rp.assert_equal(keep.targets, probe.targets)
        rp.assert_equal(keep.mask, probe.mask)
        others = [idx for idx in range(submitted.shape[2]) if idx != target]
        rp.assert_equal(keep.mixer_input[..., others], probe.mixer_input[..., others])
        actions = batch["actions"][:, :-1, target]
        rp.assert_equal(probe.mixer_input[..., target], clean[:, :, target].gather(-1, actions).squeeze(-1))
        if g == 0:
            rp.assert_equal(rp.parameters(keep_model), rp.parameters(raw_model))
        output = dict(g=g, target=target, submission=arm["submission"], replay=expected_hash,
                      selected_rank=original["rank"], bank={})
        for offset, data in banks.items():
            key = f"{offset}:fixed"
            original_keep, original_median = original["loss"][key]
            keep_loss, keep_eps = a.score(keep_model, data)
            median_loss, median_eps = a.score(median_model, data)
            raw_loss, raw_eps = a.score(raw_model, data)
            np.testing.assert_allclose(keep_eps, original_keep, atol=1e-7, rtol=0)
            np.testing.assert_allclose(median_eps, original_median, atol=1e-7, rtol=0)
            assert a.hashes(data) == stored["hashes"][key]
            if g == 0:
                assert keep_loss == raw_loss
            output["bank"][offset] = dict(keep_loss=keep_loss, median_loss=median_loss, raw_loss=raw_loss,
                                           median_delta=keep_loss-median_loss, raw_delta=keep_loss-raw_loss,
                                           keep_episodes=keep_eps, median_episodes=median_eps,
                                           raw_episodes=raw_eps)
        return output


if __name__ == "__main__":
    files = sorted((PRIOR / "expanded").glob(f"{SEED}-*.json"))
    assert len(files) == 20
    first = json.loads(files[0].read_text())
    ckpt = PRIOR / "snapshots" / f"{SEED}-50000.pt"
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == first["checkpoint_sha256"]
    snapshot, setup, t, episode, state = torch.load(ckpt, map_location="cpu", weights_only=False)
    banks = validation_banks(snapshot, setup, first)
    for file in files:
        stored = json.loads(file.read_text())
        assert stored["hashes"] == first["hashes"] and stored["model"] == first["model"]
        path = ROOT / "raw" / file.name
        if path.exists():
            continue
        rp.restore_rng(state)
        buf = rp.ReplayBuffer(*setup[:2], 2, 201, preprocess=setup[2])
        for trajectory in collect(rp, snapshot, setup, stored["probe_seeds"], 1.):
            buf.insert_episode_batch(trajectory)
        batch = buf[:2]
        assert rp.batch_hash(batch) == stored["probe"]
        with torch.no_grad():
            clean = a.mac_q(a.copy.deepcopy(snapshot.mac), batch)[:, :-1]
        assert [arm["g"] for arm in stored["events"]] == [0, 3]
        result = [redo(snapshot, state, t, episode, batch, stored, arm, clean, banks) for arm in stored["events"]]
        a.write(path, {"seed": SEED, "event": stored["event"], "results": result})
        print("PASS", file.name, flush=True)
