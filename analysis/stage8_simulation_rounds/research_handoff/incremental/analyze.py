"""Offline comparison of identical event data with and without the audit signal."""
from hashlib import sha256
from pathlib import Path
import json
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else OUT.parent
REFERENCE = ROOT / "stage8_stratified/reference"
sys.path.insert(0, str(REFERENCE))
from evaluate import models, predict, prob

ROLES = {"calibration": [127, 131, 137], "assessment": [139, 149, 151],
         "expanded": [92101, 92103, 92107, 92111]}
METHODS = ("stats", "gain", "relative_distance")
CAPS = (50, 75)
SCOPES = {"mixed": (0, 1, 3), "clean": (0,), "weak": (1,), "original": (3,)}
KEY = ["seed", "event", "g", "agent", "label"]
TRIALS = 256

train = pd.read_csv(REFERENCE / "dev.csv").sort_values(["seed", "step", "g", "rank"])
old_lock = json.loads((ROOT / "stage8_hybrid/frozen.json").read_text())
assert sha256((REFERENCE / "dev.csv").read_bytes()).hexdigest() == old_lock["training"]
assert set(train.seed) == set(ROLES["calibration"])


def features(frame):
    arrays = [frame[col].to_numpy().reshape(-1, 8) for col in ("distance", "spread")]
    normalized = [(x / (x.mean(1, keepdims=True) + 1e-10)).ravel() for x in arrays]
    return np.column_stack([frame["rank"], *normalized, frame["size"], frame["rejected"]])


stat_model, fusion_model = models(features(train), np.arcsinh(train.random.to_numpy() / .001), train.label)


def read(role):
    rows = []
    with ZipFile(ROOT / "Stage8_AuditSelection.zip") as archive:
        paths = sorted(n for n in archive.namelist() if n.startswith(f"raw/{role}/") and n.endswith(".json"))
        assert len(paths) == len(ROLES[role]) * 20
        for name in paths:
            contents = archive.read(name)
            if role == "calibration":
                assert sha256(contents).hexdigest() == old_lock["calibration"][Path(name).name]
            raw = json.loads(contents)
            for arm in raw["events"]:
                selected = arm["selected"]["gain"]
                assert len(set(selected)) == 2
                for bank, hashes in raw["hashes"].items():
                    weights = [entry[-1] for entry in hashes]
                    assert len(weights) == 8 and min(weights) > 0
                    assert bank.endswith(":fixed")
                    for index, row in enumerate(arm["rows"]):
                        delta = np.nan
                        if index in selected:
                            keep, replace = row["loss"][bank]
                            assert len(keep) == len(replace) == 8
                            delta = np.average(np.subtract(keep, replace), weights=weights)
                        rows.append(dict(seed=raw["seed"], event=raw["event"], g=arm["g"], agent=row["agent"],
                                         label=int(bool(arm["g"]) and row["agent"] == raw["agent"]),
                                         bank=int(bank.split(":")[0]), audited=index in selected, random=delta,
                                         **{col: row[col] for col in ["rank", "distance", "spread", "size", "rejected"]}))
    frame = pd.DataFrame(rows).sort_values(["bank", "seed", "event", "g", "rank"])
    assert set(frame.seed) == set(ROLES[role])
    events = frame.groupby(["bank", "seed", "event", "g"])
    assert events.size().eq(8).all() and events.audited.sum().eq(2).all()
    assert not frame.duplicated(["bank", *KEY]).any()
    assert np.array_equal(frame.audited, np.isfinite(frame.random))
    return frame


def score(frame):
    x = features(frame)
    idx = np.flatnonzero(frame.audited).reshape(-1, 2)
    z = np.arcsinh(frame.random.to_numpy()[idx] / .001)
    stat = prob(stat_model, x)
    fusion = stat.copy()
    fusion[idx.ravel()] = prob(fusion_model, np.column_stack([x[idx.ravel()], z.ravel()]))
    swapped = stat.copy()
    swapped[idx.ravel()] = prob(fusion_model, np.column_stack([x[idx.ravel()], z[:, ::-1].ravel()]))
    reference, chosen = predict(train, frame, "random", "gain")
    assert np.array_equal(chosen, frame.audited)
    assert np.allclose(reference, fusion, rtol=0, atol=1e-12)
    assert (fusion[~frame.audited] == swapped[~frame.audited]).all()
    assert np.allclose(stat, predict(train, frame, "random", "none")[0], rtol=0, atol=1e-12)
    return frame.assign(stats=stat, gain=fusion, relative_distance=x[:, 1]), idx, swapped


def budget_cut(scores, normal_mask, cap):
    neg = np.sort(scores[normal_mask])
    quota = cap * len(neg) // 1000
    return neg[-quota - 1]


def calibration_rules():
    all_scores = pd.concat([score(frame)[0] for _, frame in read("calibration").groupby("bank")])
    results = {}
    for cap in CAPS:
        for method in METHODS:
            cuts = [budget_cut(bank[method].to_numpy(), (bank.label.eq(0) & bank.g.isin(arms)).to_numpy(), cap)
                    for _, bank in all_scores.groupby("bank") for arms in (SCOPES["mixed"], SCOPES["clean"])]
            results[f"{cap}-{method}"] = float(max(cuts))
    assert abs(results["50-gain"] - 0.16477576574655992) < 1e-12
    return results


def verify_archive(frame, role, bank):
    with ZipFile(ROOT / "Stage8_HybridSelection.zip") as archive:
        original = pd.read_csv(archive.open(f"{role}_decisions.csv"))
    for method in ("gain", "relative_distance"):
        rows = original.loc[original.bank.eq(bank) & original.method.eq(method) & original.threshold_mode.eq(5.0)]
        joined = frame.merge(rows, on=KEY, validate="one_to_one", suffixes=("", "_original"))
        assert len(frame) == len(joined) == len(rows)
        assert np.allclose(joined[method], joined.score, rtol=0, atol=1e-12)
        if method == "gain":
            assert np.array_equal(joined.audited, joined.audited_original)


def metrics(scores, normal, scenarios, cap, cutoff):
    alert = scores > cutoff
    return alert, {scope: (int((alert & normal & subset).sum()), int((alert & ~normal & subset).sum()))
                   for scope, subset in scenarios.items()}


def summarize_group(subset, role, bank, seed, limits):
    normal = subset.label.eq(0).to_numpy()
    scenarios = {scope: subset.g.isin(arms).to_numpy() for scope, arms in SCOPES.items()}
    rows, paired = [], []
    for cap in CAPS:
        for mode in ("matched", "development_locked"):
            decisions = {}
            for method in METHODS:
                values = subset[method].to_numpy()
                cut = (budget_cut(values, normal, cap) if mode == "matched" else limits[f"{cap}-{method}"])
                alert, counts = metrics(values, normal, scenarios, cap, cut)
                decisions[method] = alert
                if mode == "matched":
                    assert counts["mixed"][0] <= normal.sum() * cap // 1000
                for scope, mask in scenarios.items():
                    fp, tp = counts[scope]
                    rows.append(dict(role=role, bank=bank, seed=seed, cap_per_mille=cap, mode=mode, method=method,
                                     scope=scope, normals=int((normal & mask).sum()),
                                     positives=int((~normal & mask).sum()), fp=fp, tp=tp, threshold=cut))
            for scope, mask in scenarios.items():
                for grp, population in (
                        ("malicious", mask & ~normal), ("normal", mask & normal)):
                    for site, routes in (("audited", subset.audited.to_numpy()),
                                         ("unaudited", ~subset.audited.to_numpy())):
                        use = population & routes
                        paired.append(dict(role=role, bank=bank, seed=seed, cap_per_mille=cap, mode=mode,
                                           scope=scope, label=grp, audit_path=site, population=int(use.sum()),
                                           gain_only=int((use & decisions["gain"] & ~decisions["stats"]).sum()),
                                           stats_only=int((use & decisions["stats"] & ~decisions["gain"]).sum())))
    return rows, paired


def placebo(frame, idx, swapped, swaps, role, bank):
    actual = frame.gain.to_numpy()
    normal = frame.label.eq(0).to_numpy()
    scenarios = {scope: frame.g.isin(arms).to_numpy() for scope, arms in SCOPES.items() if scope != "clean"}
    rows = []
    for cap in CAPS:
        _, observed = metrics(actual, normal, scenarios, cap, budget_cut(actual, normal, cap))
        samples = {scope: [] for scope in scenarios}
        for switches in swaps:
            values = actual.copy()
            selected = idx[switches].ravel()
            values[selected] = swapped[selected]
            _, counts = metrics(values, normal, scenarios, cap, budget_cut(values, normal, cap))
            for scope, (_, tp) in counts.items():
                samples[scope].append(tp)
        for scope, values in samples.items():
            obs = observed[scope][1]
            rows.append(dict(role=role, bank=bank, cap_per_mille=cap, scope=scope, actual_tp=obs,
                             swapped_q05=np.quantile(values, .05), swapped_median=np.median(values),
                             swapped_q95=np.quantile(values, .95), trials=TRIALS,
                             swaps_at_least_actual=int(np.count_nonzero(np.asarray(values) >= obs))))
    return rows


limits = calibration_rules()
lock = {"source_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in [
    "Stage8_AuditSelection.zip", "Stage8_HybridSelection.zip",
    "stage8_stratified/reference/dev.csv", "stage8_stratified/reference/evaluate.py"]},
    "protocol_sha256": sha256((OUT / "protocol.md").read_bytes()).hexdigest(),
    "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    "development_cutoffs": limits, "roles": ROLES, "placebo_rng_seed": 785637, "placebo_trials": TRIALS}
lock_path = OUT / "Stage8_Incremental_Signal_Lock.json"
if lock_path.exists():
    assert json.loads(lock_path.read_text()) == lock
else:
    with lock_path.open("x") as file:
        file.write(json.dumps(lock, indent=2) + "\n")

rng = np.random.default_rng(lock["placebo_rng_seed"])
all_rows, all_paired, all_placebo = [], [], []
for role in ("assessment", "expanded"):
    arms = read(role)
    swaps = rng.random((TRIALS, len(ROLES[role]) * 20 * 3)) < .5
    banks = []
    for bank, frame in arms.groupby("bank"):
        frame, idx, shuffled = score(frame)
        verify_archive(frame, role, bank)
        keys = frame[KEY].reset_index(drop=True)
        if banks:
            assert keys.equals(banks[0]) and np.array_equal(idx, banks[1])
        else:
            banks.extend([keys, idx])
        assert idx.shape == (swaps.shape[1], 2)
        for seed, subset in [(0, frame), *frame.groupby("seed")]:
            rows, paired = summarize_group(subset, role, bank, seed, limits)
            all_rows.extend(rows)
            all_paired.extend(paired)
        all_placebo.extend(placebo(frame, idx, shuffled, swaps, role, bank))
for name, rows in [("metrics", all_rows), ("paired", all_paired), ("placebo", all_placebo)]:
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
assert len(all_rows) == 864 and len(all_placebo) == 24
print("PASS: original scores, event identity, audit membership, matched budget, route-preserving placebo")

