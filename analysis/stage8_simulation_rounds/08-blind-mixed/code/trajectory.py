"""Select eight trajectories by initial layout without stepping rejected starts."""
import hashlib
import json
from pathlib import Path

import numpy as np

STREAM_COUNTS = 256
BANKS = {
    "calibration": (710000, 810000, 910000),
    "assessment": (1010000, 1110000),
    "expanded": (1210000, 1310000),
}


def initial_info(env):
    assert env.batch_size == 1 and not env.toroidal
    predator = env.agents[:, 0]
    prey = env.prey[:, 0]
    nearest = np.abs(prey[:, None] - predator[None, :]).sum(axis=2).min(axis=1)
    state = np.asarray(env.get_state(), dtype=np.float32).reshape(-1)
    return float(nearest.mean()), hashlib.sha256(state.tobytes()).hexdigest()


def preview(rp, model, seeds):
    initial_rng = rp.rng_state()
    runner = None
    try:
        runner = rp.EpisodeRunner(model.args, rp.ProbeLogger())
        for seed in seeds:
            rp.seed_all(seed)
            runner.env.reset()
            assert runner.env.steps == 0
            distance, digest = initial_info(runner.env)
            yield dict(seed=seed, distance=distance, initial_state=digest)
    finally:
        try:
            if runner is not None:
                runner.close_env()
        finally:
            rp.restore_rng(initial_rng)


def fit_layout(rp, model, lock_path):
    rows = list(preview(rp, model, range(4000000, 4000000 + STREAM_COUNTS)))
    values = [row["distance"] for row in rows]
    out = dict(boundary=float(np.median(values)), previews=rows)
    assert 0 < sum(v <= out["boundary"] for v in values) < len(values)
    if lock_path.exists():
        assert json.loads(lock_path.read_text()) == out
    else:
        with lock_path.open("x") as result:
            result.write(json.dumps(out, indent=2) + "\n")
    return out


def plan_bank(rp, model, seed_start, boundary):
    near, far, candidates = [], [], []
    with_context = preview(rp, model, range(seed_start, seed_start + 128))
    try:
        for entry in with_context:
            entry["stratum"] = "near" if entry["distance"] <= boundary else "far"
            candidates.append(entry)
            (near if entry["stratum"] == "near" else far).append(entry)
            if min(len(near), len(far)) >= 4:
                break
    finally:
        with_context.close()
    assert min(len(near), len(far)) >= 4
    fixed_seeds = {item["seed"] for item in near[:4] + far[:4]}
    fixed = [item for item in candidates if item["seed"] in fixed_seeds]
    return dict(previews=candidates, ordinary=candidates[:8], fixed=fixed)
