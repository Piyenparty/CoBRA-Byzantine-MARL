"""Evaluate an additive-only causal alert rule on archived Stage 8 scores."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRIOR = Path(os.environ["STAGE8_STRATIFIED"]).resolve()
sys.path.insert(0, str(PRIOR / "code"))
import analyze as previous
from analyze import KEYS


def observations(role):
    # The previous analyzer writes CSV summaries. Send those writes to scratch.
    with tempfile.TemporaryDirectory(prefix="stage8-gate-") as work:
        workspace = Path(work)
        for name in (role, "layout_lock.json"):
            (workspace / name).symlink_to(PRIOR / name)
        previous.ROOT = workspace
        try:
            raw = previous.read_role(role)
        finally:
            previous.ROOT = PRIOR
    model_scores = previous.score(raw)
    ids = ["bank", *KEYS, "label"]
    pivot = model_scores.pivot(index=ids, columns="method", values="score").reset_index()
    selected = raw[ids + ["fixed", "rank"]].rename(columns={"fixed": "delta"})
    data = pivot.merge(selected, on=ids, validate="one_to_one")
    data["positive_audit"] = (data["rank"] <= 2) & (data.delta > 0)
    assert len(data) == len(raw) and (data["rank"] <= 2).equals(data.delta.notna())
    return data


def cutoff(scores, allowed, floor=0.0):
    assert allowed >= 0
    if len(scores) <= allowed:
        return floor
    return max(float(np.sort(scores)[-1 - allowed]), floor)


def calibrate():
    data = observations("calibration")
    normals = data[data.label == 0]
    size = normals.groupby("bank").size()
    assert len(size) == 3 and (size == 900).all()
    old = json.loads((PRIOR / "frozen_thresholds.json").read_text())["thresholds"]
    baseline = {
        "preserve": old["relative_distance"],
        "reserve": max(cutoff(d.relative_distance.values, 36) for _, d in normals.groupby("bank")),
    }
    records, policies = [], {}
    for name, distance_cutoff in baseline.items():
        for bank, benign in normals.groupby("bank"):
            prior = benign.relative_distance > distance_cutoff
            eligible = benign[(~prior) & benign.positive_audit]
            leftover = len(benign) // 20 - int(prior.sum())
            limit = cutoff(eligible.fixed.to_numpy(), leftover)
            records.append(dict(policy=name, bank=bank, distance_cutoff=distance_cutoff,
                                base_fp=int(prior.sum()), additional_fp_budget=leftover,
                                eligible_normal=int(len(eligible)), cutoff=limit))
        policies[name] = {"distance": distance_cutoff, "causal": max(r["cutoff"] for r in records if r["policy"] == name)}
    provenance = {
        str(p.relative_to(PRIOR)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((PRIOR / "calibration").glob("*.json"))
    }
    lock = {"thresholds": policies, "old_thresholds": old, "calibration_sha256": provenance}
    out = ROOT / "gate_lock.json"
    if out.exists():
        assert json.loads(out.read_text()) == lock
    else:
        with out.open("x") as f:
            f.write(json.dumps(lock, indent=2) + "\n")
    table = pd.DataFrame(records)
    for name, settings in policies.items():
        base, combined, added = alerts(normals, settings)
        for bank, data in normals.assign(base=base, combined=combined, extra=added).groupby("bank"):
            mask = (table.policy == name) & (table.bank == bank)
            assert data.combined.sum() <= len(data) // 20
            table.loc[mask, "frozen_fp"] = data.combined.sum()
            table.loc[mask, "actual_added"] = data.extra.sum()
    table.to_csv(ROOT / "gate_calibration.csv", index=False)
    print("FROZEN", policies)


def alerts(data, limits):
    base = data.relative_distance > limits["distance"]
    extra = (~base) & data.positive_audit & (data.fixed > limits["causal"])
    combined = base | extra
    assert combined[base].all() and data.positive_audit[extra].all()
    return base, combined, extra


def assess():
    lock = json.loads((ROOT / "gate_lock.json").read_text())
    for file, expected in lock["calibration_sha256"].items():
        assert hashlib.sha256((PRIOR / file).read_bytes()).hexdigest() == expected
    summary, decisions = [], []
    for role in ("assessment", "expanded"):
        data = observations(role)
        old = lock["old_thresholds"]
        data["distance_5"] = data.relative_distance > old["relative_distance"]
        data["original_fusion"] = data.fixed > old["fixed"]
        for policy, t in lock["thresholds"].items():
            base, combined, extra = alerts(data, t)
            data[policy + "_base"] = base
            data[policy] = combined
            data[policy + "_added"] = extra
        assert data.distance_5.equals(data.preserve_base)
        assert (data.preserve >= data.distance_5).all()
        data["role"] = role
        decisions.append(data)
        for bank, part in data.groupby("bank"):
            for seed in [0, *sorted(part.seed.unique())]:
                rows = part if seed == 0 else part[part.seed == seed]
                for method in ("distance_5", "original_fusion", "preserve", "reserve_base", "reserve"):
                    positive = rows[rows.label == 1]
                    negative = rows[rows.label == 0]
                    summary.append(dict(role=role, bank=bank, seed=seed, method=method,
                                        tp=int(positive[method].sum()), attacks=len(positive),
                                        fp=int(negative[method].sum()), benign=len(negative),
                                        recall=positive[method].mean(), fpr=negative[method].mean(),
                                        recovered_vs_distance_5=int((positive[method] & ~positive.distance_5).sum()),
                                        lost_vs_distance_5=int((~positive[method] & positive.distance_5).sum())))
    all_summary = pd.DataFrame(summary)
    all_summary.to_csv(ROOT / "gate_metrics.csv", index=False)
    pd.concat(decisions, ignore_index=True).to_csv(ROOT / "gate_decisions.csv", index=False)
    print(all_summary.query("seed == 0").to_string(index=False))
    print("PASS additive-only gate, exact baseline preservation and locked calibration")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("calibration", "assessment"))
    {"calibration": calibrate, "assessment": assess}[ap.parse_args().phase]()
