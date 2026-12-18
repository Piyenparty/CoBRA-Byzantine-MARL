"""Compare candidate policies with shared classifiers and frozen calibration."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRIOR = Path(os.environ["STAGE8_STRATIFIED"])
sys.path.insert(0, str(PRIOR / "reference"))
from evaluate import predict, threshold

TRAIN = pd.read_csv(PRIOR / "reference/dev.csv").sort_values(["seed", "step", "g", "rank"])
SEEDS = {"calibration": [127, 131, 137], "assessment": [139, 149, 151], "expanded": [92101, 92103, 92107, 92111]}
KEY = ["seed", "event", "g", "agent", "label"]
METHODS = ["relative_distance", "distance", "gain", "anchor_gain"]
SOURCE = Path(os.environ["STAGE8_SELECTOR"])


def read(role):
    rows = []
    event_keys = set()
    for f in sorted((SOURCE / "raw" / role).glob("*.json")):
        d = json.loads(f.read_text())
        s, event = d["seed"], d["event"]
        assert s in SEEDS[role] and (s, event) not in event_keys and 1 <= event <= 20
        event_keys.add((s, event))
        assert [e["g"] for e in d["events"]] == [0, 3, 1]
        for arm in d["events"]:
            g = arm["g"]
            assert arm["stats"].get("radius_multiplier") == {0: None, 3: 1.5, 1: .5}[g]
            options = arm["selected"]
            assert options["distance"] == [0, 1] and len(set(options["gain"])) == 2
            _, selected = predict(TRAIN, pd.DataFrame(arm["rows"]), "random", "anchor_gain", plan_only=True)
            options["anchor_gain"] = np.flatnonzero(selected).tolist()
            assert options["anchor_gain"][0] == 0 and len(options["anchor_gain"]) == 2
            assert set(options["anchor_gain"]) <= set(options["distance"] + options["gain"])
            for k, weights in d["hashes"].items():
                w = [i[-1] for i in weights]
                assert len(w) == 8 and min(w) > 0
                for row in arm["rows"]:
                    i = row["rank"] - 1
                    delta = np.nan
                    if i in set(options["distance"] + options["gain"]):
                        keep, replacement = row["loss"][k]
                        delta = np.average(np.subtract(keep, replacement), weights=w)
                        assert np.isfinite(delta)
                    else:
                        assert "loss" not in row
                    rows.append({**{key: row[key] for key in ("agent", "rank", "distance", "spread", "size", "rejected")},
                                 "seed": s, "event": event, "g": g, "bank": int(k.split(":")[0]),
                                 "label": int(bool(g) and row["agent"] == d["agent"]),
                                 "distance_selected": int(i in options["distance"]), "gain_selected": int(i in options["gain"]),
                                 "anchor_gain_selected": int(i in options["anchor_gain"]),
                                 "random": delta})
    assert len(event_keys) == 20 * len(SEEDS[role])
    out = pd.DataFrame(rows).sort_values(["bank", "seed", "event", "g", "rank"])
    assert not out.duplicated(["bank", *KEY]).any()
    return out


def scores(role):
    out = []
    for bank, data in read(role).groupby("bank"):
        for method in METHODS:
            if method == "relative_distance":
                x = data.distance.to_numpy().reshape(-1, 8)
                p = (x / (x.mean(1, keepdims=True) + 1e-10)).ravel()
                audited = np.zeros(len(p), int)
            else:
                p, audited = predict(TRAIN, data, "random", method)
                assert np.array_equal(audited, data[method + "_selected"])
                hidden = data.copy()
                hidden["random"] = hidden.random.where(audited == 1, 9000)
                checked, chosen = predict(TRAIN, hidden, "random", method)
                assert np.array_equal(p, checked) and np.array_equal(audited, chosen)
            assert np.isfinite(p).all()
            out.append(data[KEY].assign(bank=bank, method=method, score=p, audited=audited))
    return pd.concat(out, ignore_index=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibrate():
    normal = scores("calibration").query("g in (0,3) and label==0")
    table = []
    limits = {}
    for cap in (5.0, 7.5):
        per_bank = {}
        for (bank, method), g in normal.groupby(["bank", "method"]):
            assert len(g) == 900
            quota = int(cap * len(g) / 100)
            cut = float(np.sort(g.score)[-1 - quota])
            table.append(dict(cap=cap, bank=bank, method=method, threshold=cut))
            per_bank[method] = max(cut, per_bank.get(method, -np.inf))
        n = normal.assign(alert=normal.score > normal.method.map(per_bank))
        assert (n.groupby(["bank", "method"]).alert.sum() <= quota).all()
        limits[str(cap)] = per_bank
    lock = dict(thresholds=limits, protocol=digest(ROOT/"PROTOCOL.md"), training=digest(PRIOR/"reference/dev.csv"),
                calibration={f.name: digest(f) for f in sorted((SOURCE/"raw/calibration").glob("*.json"))})
    path = ROOT/"frozen.json"
    if path.exists():
        assert json.loads(path.read_text()) == lock
    else:
        with path.open("x") as f:
            f.write(json.dumps(lock, indent=2)+"\n")
    pd.DataFrame(table).to_csv(ROOT/"calibration_thresholds.csv", index=False)
    print("FROZEN", limits)


def evaluate(role):
    lock = json.loads((ROOT / "frozen.json").read_text())
    assert lock["protocol"] == digest(ROOT / "PROTOCOL.md") and lock["training"] == digest(PRIOR / "reference/dev.csv")
    assert all(digest(SOURCE / "raw/calibration" / k) == v for k, v in lock["calibration"].items())
    base = scores(role)
    rows, decisions, paired = [], [], []
    for name, cutoff in lock["thresholds"].items():
        data = base.assign(alert=base.score > base.method.map(cutoff))
        decisions.append(data.assign(threshold_mode=name))
        for bank, group in data.groupby("bank"):
            for seed in [0, *SEEDS[role]]:
                sample = group if seed == 0 else group[group.seed == seed]
                for scope, arms in [("main",[0,3]), ("weak",[1]), ("clean",[0])]:
                    condition = sample[sample.g.isin(arms)]
                    for method, selected in condition.groupby("method"):
                        p, n = selected[selected.label == 1], selected[selected.label == 0]
                        tp, fp = int(p.alert.sum()), int(n.alert.sum())
                        rows.append(dict(role=role, bank=bank, seed=seed, scope=scope, threshold_mode=name,
                                         method=method, tp=tp, positives=len(p), fp=fp, negatives=len(n),
                                         recall=p.alert.mean(), fpr=n.alert.mean(), covered=int(p.audited.sum()),
                                         caught_if_audited=int((p.alert & (p.audited==1)).sum()),
                                         benign_audits=int(n.audited.sum())))
                    p = condition.pivot(index=KEY, columns="method", values="alert").reset_index()
                    for label, delta in p.groupby("label"):
                        paired.append(dict(bank=bank, seed=seed, scope=scope, threshold_mode=name,
                                           label=label, hybrid_only=int((delta.anchor_gain & ~delta.distance).sum()),
                                           distance_only=int((delta.distance & ~delta.anchor_gain).sum())))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / f"{role}_metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(ROOT / f"{role}_paired.csv", index=False)
    pd.concat(decisions, ignore_index=True).to_csv(ROOT / f"{role}_decisions.csv", index=False)
    print(out.query("seed==0 and scope!='clean' ").to_string(index=False))


if __name__ == "__main__":
    phase = sys.argv[1]
    if phase == "calibration":
        calibrate()
    else:
        evaluate(phase)
