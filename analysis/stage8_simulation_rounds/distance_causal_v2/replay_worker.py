"""Independent CPU replay of selected frozen Stage 8 events."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch


from policy import reason, relative_distance


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(stage, bank, seed, requested, *, include_qmix=False):
    started = perf_counter()
    lock_file = stage / "LOCK.json"
    lock = json.loads(lock_file.read_text())
    for name, digest in lock["sha256"].items():
        if sha(stage / name) != digest:
            raise ValueError("frozen input differs: " + name)
    root = bank / "runtime"
    sys.path[:0] = [str(stage / "reference"), str(stage / "code"),
                    str(root / "pymarl2_BC/src"),
                    str(root / "analysis/stage8_validation_loss/20261217-1226"), str(bank / "code")]
    os.chdir(root)
    import numpy as np
    import pandas as pd
    from simulate import IDS, a, budget, build_plans, collect, plan_bank, plan_event, predict, rp, torch, training

    archive = {n: json.loads((stage / "raw" / f"{seed}-50000-{n:02d}.json").read_text()) for n in requested}
    path = stage / "snapshots" / f"{seed}-50000.pt"
    checkpoint = sha(path)
    if any(checkpoint != record["checkpoint_sha256"] for record in archive.values()):
        raise ValueError("checkpoint differs")
    # Trusted researcher snapshots, verified against the frozen archive before unpickling.
    model, setup, t_env, episode, rng = torch.load(path, map_location="cpu", weights_only=False)
    assert model.args.causal_probe_traitor_id == IDS[seed]
    assert a.learner.POISON_RADIUS_C == 1.5
    rp.restore_rng(rng)
    validation_bank = 1410000
    bank_key = f"{validation_bank}:fixed"
    boundary = json.loads((stage / "reference/layout_lock.json").read_text())["boundary"]
    plan = plan_bank(rp, model, seed * 37 + validation_bank, boundary)
    holdout = collect(rp, model, setup, [entry["seed"] for entry in plan["fixed"]], 1.)
    assert len(holdout) == 8
    data = a.fixed(model, holdout)
    validation = a.hashes(data)
    assert all(record["hashes"][bank_key] == validation for record in archive.values())
    weights = [item[-1] for item in validation]
    here = Path(__file__).resolve().parent
    config = json.loads((here / "RULE.json").read_text())
    assert config["evidence_bank"] == validation_bank
    assert config["dev_sha256"] == sha(stage / "reference/dev.csv")
    version = hashlib.sha256("".join(sha(p) for p in (
        lock_file, here / "RULE.json", here / "policy.py", Path(__file__)
    )).encode()).hexdigest()
    cutoff = config["fusion_cut"]
    cases = []
    for n, record in archive.items():
        began = perf_counter()
        (saved,) = record["events"]
        # Scenario is used for reproducing the test input only.
        scenario = saved["g"]
        probe_seeds = [2000000 + 1001 * seed + 2 * n + j for j in (0, 1)]
        assert probe_seeds == record["probe_seeds"]
        pool = rp.ReplayBuffer(*setup[:2], 2, 201, preprocess=setup[2])
        for trajectory in collect(rp, model, setup, probe_seeds, 1.):
            assert rp.batch_hash(trajectory) not in {entry[0] for entry in validation}
            pool.insert_episode_batch(trajectory)
        batch = pool[:2]
        probe = rp.batch_hash(batch)
        assert probe == record["probe"]
        rp.restore_rng(rng)
        with a.condition(scenario), patch.object(a.s5, "prepare", return_value=(model, [batch], t_env, setup)):
            event, context = a.s5.scan(SimpleNamespace(replay_episodes=episode, warmup=0),
                                       seed, budget, "CONSENSUS-PILOT")
            assert event["submission_id"] == saved["submission"]
            assert (context[7], context[8]) == (record["model"], record["optimizer"])
            submitted = context[-1].submitted
            event["audit_plan"] = plan_event(event)
            ranking = build_plans(event)["plans"]["S1"]["ranking"]
            original_accepted = event["original_hdbscan"]["accepted"]
            diagnostics = {r["target_agent_id"]: r for r in event["agents"]}
            rows = pd.DataFrame([{"rank": rank, "distance": diagnostics[i]["mean_q_vector_l2"],
                                  "spread": submitted[:, :, i].std(-1).mean().item(),
                                  "size": diagnostics[i]["original_cluster_size"] or 0,
                                  "rejected": int(i not in original_accepted), "random": np.nan}
                                 for rank, i in enumerate(ranking, 1)])
            _, candidates = predict(training, rows, "random", "anchor_gain", plan_only=True)
            positions = np.flatnonzero(candidates).tolist()
            assert len(positions) == 2 and positions == saved["selected"]["anchor_gain"]
            audits = []
            replacements = {}
            archived_max_error = 0.
            for pos in positions:
                i = ranking[pos]
                info, (keep, _, replace, _, _) = a.s5.first_update(event, context, diagnostics[i])
                assert all(info["correctness"].values())
                keep_loss = a.score(keep, data)[1]
                replace_loss = a.score(replace, data)[1]
                if include_qmix:
                    refs, replacement = a.s5.reference_median(submitted, original_accepted, i)
                    assert refs and a.tensor_hash(replacement)["sha256"] == info["reference_q_hash"]
                    replacements[i] = replacement
                archived = saved["rows"][pos]["loss"][bank_key]
                archived_max_error = max(archived_max_error, *(abs(x - y) for computed, old in
                                         zip((keep_loss, replace_loss), archived) for x, y in zip(computed, old)))
                np.testing.assert_allclose([keep_loss, replace_loss], archived, rtol=2e-5, atol=1e-6)
                delta = float(np.average(np.subtract(keep_loss, replace_loss), weights=weights))
                rows.loc[pos, "random"] = delta
                audits.append({"agent": i, "delta_loss": delta, "keep_loss": float(np.average(keep_loss, weights=weights)),
                               "replace_loss": float(np.average(replace_loss, weights=weights)),
                               "reference": info["reference_q_hash"]})
            scores, repeated = predict(training, rows, "random", "anchor_gain")
            assert np.array_equal(candidates, repeated)
            assert a.hashes(data) == validation
            distances = relative_distance(rows.distance)
            for audit, pos in zip(audits, positions):
                audit["score"] = float(scores[pos])
                audit["rank"] = int(rows.loc[pos, "rank"])
                audit["relative_distance"] = float(distances[pos])
                audit["reason"] = reason(audit["rank"], distances[pos], scores[pos],
                                        audit["delta_loss"], config)
                audit["alert"] = audit["reason"] != "keep"

            cleaned = torch.nan_to_num(submitted, nan=0., posinf=999., neginf=-999.)
            original_median = np.median(cleaned[:, :, original_accepted, :].double().numpy(), axis=2)
            original_replacement = a.tensor_hash(torch.from_numpy(original_median).to(submitted))["sha256"]
            baseline = {str(i): a.tensor_hash(submitted[:, :, i])["sha256"]
                        if i in original_accepted else original_replacement
                        for i in sorted(ranking)}
            final = dict(baseline)
            effective = None
            if include_qmix:
                effective = submitted.detach().clone()
                replacement = torch.from_numpy(original_median).to(submitted)
                for i in set(ranking) - set(original_accepted):
                    effective[:, :, i, :] = replacement
            for audit in audits:
                if audit["agent"] in original_accepted and audit["alert"]:
                    final[str(audit["agent"])] = audit["reference"]
                    if include_qmix:
                        effective[:, :, audit["agent"], :] = replacements[audit["agent"]]
            qmix = {}
            if include_qmix:
                for i in ranking:
                    assert a.tensor_hash(effective[:, :, i, :])["sha256"] == final[str(i)]
                with torch.no_grad():
                    chosen = torch.gather(effective, 3, batch["actions"][:, :-1]).squeeze(3)
                    qtot = model.mixer(chosen, batch["state"][:, :-1]).detach().cpu()
                assert torch.isfinite(qtot).all()
                qmix["qmix"] = {"shape": list(qtot.shape), "qtot": qtot.flatten().tolist()}

        # Labels remain outside the proposal and vote inputs.
        cases.append({**qmix, "event": n, "scenario": scenario, "malicious": record["agent"] if scenario else None,
                      "baseline": baseline, "originally_accepted": original_accepted, "result": {"round": f"{seed}/{n}", "submission": event["submission_id"],
                                                       "checkpoint": checkpoint, "replay": probe,
                                                       "validation": validation, "bank": validation_bank,
                                                       "decision_version": version, "rule": config["rule"],
                                                       "distance_cut": config["distance_cut"], "cutoff": cutoff,
                                                       "audits": audits, "dispositions": final},
                      "archived_max_episode_loss_error": archived_max_error, "seconds": perf_counter() - began})
    assert a.learner.POISON_RADIUS_C == 1.5
    return {"pid": os.getpid(), "cases": cases, "seconds": perf_counter() - started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--events", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    result = run(args.stage.resolve(), args.bank.resolve(), args.seed, args.events)
    with output.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
