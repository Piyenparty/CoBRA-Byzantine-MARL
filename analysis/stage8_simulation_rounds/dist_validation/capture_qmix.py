"""Export a real QMIX forward pass for the isolated DistSys mailbox."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    stage, bank, output = (x.resolve() for x in (args.stage, args.bank, args.output))
    root = bank / "runtime"
    sys.path[:0] = [str(stage / "reference"), str(stage / "code"),
                    str(root / "pymarl2_BC/src"),
                    str(root / "analysis/stage8_validation_loss/20261217-1226"), str(bank / "code")]
    os.chdir(root)
    from simulate import a, budget, collect, rp, torch
    seed, event_id = 93401, 4
    archive = json.loads((stage / "raw" / f"{seed}-50000-{event_id:02d}.json").read_text())
    snapshot = stage / "snapshots" / f"{seed}-50000.pt"
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert digest == archive["checkpoint_sha256"]
    model, setup, t_env, episode, rng = torch.load(snapshot, map_location="cpu", weights_only=False)
    rp.restore_rng(rng)
    pool = rp.ReplayBuffer(*setup[:2], 2, 201, preprocess=setup[2])
    for tranche in collect(rp, model, setup, archive["probe_seeds"], 1.0):
        pool.insert_episode_batch(tranche)
    batch = pool[:2]
    assert rp.batch_hash(batch) == archive["probe"]
    rp.restore_rng(rng)
    saved, = archive["events"]
    with a.condition(saved["g"]), patch.object(a.s5, "prepare", return_value=(model, [batch], t_env, setup)):
        event, context = a.s5.scan(SimpleNamespace(replay_episodes=episode, warmup=0),
                                   seed, budget, "DISTSYS-NATIVE-SMOKE")
    assert event["submission_id"] == saved["submission"]
    submitted = context[-1].submitted
    accepted = event["original_hdbscan"]["accepted"]
    cleaned = torch.nan_to_num(submitted, nan=0.0, posinf=999.0, neginf=-999.0)
    effective = cleaned.clone()
    import numpy as np
    median = torch.from_numpy(np.median(cleaned[:, :, accepted, :].double().numpy(), axis=2)).to(submitted)
    for i in sorted(set(range(submitted.shape[2])) - set(accepted)):
        effective[:, :, i, :] = median
    with torch.no_grad():
        chosen = torch.gather(effective, 3, batch["actions"][:, :-1]).squeeze(3)
        q_tot = model.mixer(chosen, batch["state"][:, :-1])
    assert torch.isfinite(q_tot).all()
    output.write_text(json.dumps({
        "training_seed": seed, "event": event_id, "checkpoint": digest,
        "submission": event["submission_id"], "replay": archive["probe"],
        "proposal": {"qtot_values": q_tot.flatten().tolist(), "shape": list(q_tot.shape)},
        "submissions": [cleaned[:, :, i, :].flatten().tolist() for i in range(submitted.shape[2])],
        "qtot_float32_sha256": hashlib.sha256(q_tot.contiguous().numpy().astype("<f4").tobytes()).hexdigest()
    }, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
