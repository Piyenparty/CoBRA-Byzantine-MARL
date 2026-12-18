"""Apply frozen methods to mixed-order events and summarize by independent seed."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))
from evaluate import predict

SEEDS = (93401, 93403, 93407, 93409, 93411, 93413)
BANKS = (1410000, 1510000)
METHODS = ("relative_distance", "distance", "gain", "anchor_gain", "stats")
KEYS = ["seed", "event", "g", "agent", "label"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read():
    rows, seed_records, manifest = [], [], []
    all_probes = set()
    train = pd.read_csv(ROOT / "reference/dev.csv")
    assert set(train.seed).isdisjoint(SEEDS)
    boundary = json.loads((ROOT / "reference/layout_lock.json").read_text())["boundary"]
    for index, seed in enumerate(SEEDS):
        files = sorted((ROOT / "raw").glob(f"{seed}-50000-*.json"))
        assert len(files) == 60
        expected = [0]*20 + [1]*20 + [3]*20
        random.Random(seed+440000).shuffle(expected)
        observed = []
        signatures = set()
        saved_validation = None
        for n, file in enumerate(files, 1):
            d = json.loads(file.read_text())
            assert (d["seed"], d["checkpoint"], d["event"], d["agent"]) == (seed, 50000, n, index)
            assert d["probe"] not in all_probes
            all_probes.add(d["probe"])
            assert d["probe_seeds"] == [2000000+1001*seed+2*n+j for j in (0,1)]
            signatures.add((d["model"], d["optimizer"], d["checkpoint_sha256"], d["t_env"]))
            assert len(d["events"]) == 1
            event = d["events"][0]
            g = event["g"]
            observed.append(g)
            assert event["stats"].get("radius_multiplier") == {0:None, 1:.5, 3:1.5}[g]
            if g:
                assert event["stats"]["traitor_ids"] == [index]
            manifest.append(dict(seed=seed,event=n,g=g,probe=d["probe"],submission=event["submission"]))
            assert [r["rank"] for r in event["rows"]] == list(range(1,9))
            assert sorted(r["agent"] for r in event["rows"]) == list(range(8))
            assert set(event["selected"]) == set(METHODS[1:4]) and all(len(set(v))==2 for v in event["selected"].values())
            assert set().union(*event["selected"].values()) == {i for i,r in enumerate(event["rows"]) if "loss" in r}
            signature = (d["hashes"], d["validation_plans"])
            if saved_validation is None:
                saved_validation = signature
            assert signature == saved_validation
            for bank in BANKS:
                chosen = d["validation_plans"][str(bank)]["fixed"]
                assert len(chosen) == 8 and len({t["seed"] for t in chosen}) == 8
                assert sum(t["distance"]<=boundary for t in chosen)==4
                key=f"{bank}:fixed"
                weights=[h[-1] for h in d["hashes"][key]]
                assert len(weights)==8 and min(weights)>0
                for ix, r in enumerate(event["rows"]):
                    values = np.nan
                    if "loss" in r:
                        lhs,rhs=r["loss"][key]
                        assert len(lhs)==len(rhs)==8
                        values=np.average(np.subtract(lhs,rhs),weights=weights)
                        assert np.isfinite(values)
                    rows.append(dict(seed=seed, event=n, g=g, bank=bank, agent=r["agent"],
                                     label=int(g!=0 and r["agent"]==index),
                                     **{name:r[name] for name in ["rank","distance","spread","size","rejected"]},
                                     random=values, **{method+"_selected":int(ix in choices) for method,choices in event["selected"].items()}))
        assert observed==expected and Counter(observed)=={0:20,1:20,3:20}
        assert len(signatures)==1
        model, optimizer, ckpt, step = signatures.pop()
        assert 50000<=step<50200
        path=ROOT/"snapshots"/f"{seed}-50000.pt"
        if path.exists():
            assert digest(path)==ckpt
        seed_records.append(dict(seed=seed, agent=index, checkpoint_sha256=ckpt, model=model, optimizer=optimizer, step=step))
    assert len(all_probes)==360 and len(rows)==5760
    pd.DataFrame(seed_records).to_csv(ROOT/"checkpoint_manifest.csv", index=False)
    pd.DataFrame(manifest).to_csv(ROOT/"events.csv", index=False)
    frame=pd.DataFrame(rows).sort_values(["bank","seed","event","g","rank"])
    assert not frame.duplicated(["bank",*KEYS]).any()
    return frame


def method_scores(frame):
    train=pd.read_csv(ROOT/"reference/dev.csv").sort_values(["seed","step","g","rank"])
    external=["rank","distance","spread","size","rejected","random"]
    results=[]
    for bank, data in frame.groupby("bank"):
        assert len(data)==2880
        for method in METHODS:
            observable=data[external].copy()
            if method=="relative_distance":
                distance=observable.distance.to_numpy().reshape(-1,8)
                p=(distance/(distance.mean(1, keepdims=True)+1e-10)).ravel()
                audit=np.zeros(len(p),int)
            elif method=="stats":
                p,audit=predict(train,observable,"random","none")
                assert not audit.any()
            else:
                expected=data[method+"_selected"].to_numpy()
                observable.loc[expected==0,"random"]=np.nan
                p,audit=predict(train,observable,"random",method)
                assert np.array_equal(audit,expected)
                assert np.array_equal(audit.reshape(-1,8).sum(1),np.repeat(2,360))
            assert np.isfinite(p).all()
            results.append(data[KEYS].assign(bank=bank, method=method, score=p, audited=audit))
    return pd.concat(results, ignore_index=True)


def summarize(scored, limits):
    metrics, pair_diff, decisions = [], [], []
    for cap, cutoffs in limits.items():
        current=scored.assign(alert=scored.score > scored.method.map(cutoffs))
        decisions.append(current.assign(cap=cap))
        for bank, d in current.groupby("bank"):
            for seed in (0,*SEEDS):
                per_seed=d if seed==0 else d[d.seed==seed]
                for scope, levels in [("mixed",[0,1,3]),("clean",[0]),("weak",[1]),("original",[3])]:
                    group=per_seed[per_seed.g.isin(levels)]
                    for method,m in group.groupby("method"):
                        pos,neg=m[m.label==1],m[m.label==0]
                        metrics.append(dict(cap=cap,bank=bank,seed=seed,scope=scope,method=method,
                                            tp=int(pos.alert.sum()),positives=len(pos),fp=int(neg.alert.sum()),normals=len(neg),
                                            recall=pos.alert.mean(),fpr=neg.alert.mean(),covered=int(pos.audited.sum()),
                                            audited=int(m.audited.sum())))
                    paired=group.pivot(index=KEYS,columns="method",values="alert").reset_index()
                    for label, subset in paired.groupby("label"):
                        for base in ("relative_distance","stats","distance","anchor_gain"):
                            pair_diff.append(dict(cap=cap,bank=bank,seed=seed,scope=scope,label=label,baseline=base,
                                                  gain_only=int((subset.gain & ~subset[base]).sum()),
                                                  baseline_only=int((subset[base] & ~subset.gain).sum())))
    summary=pd.DataFrame(metrics)
    rows=summary.query("scope=='mixed' and seed==0")
    assert rows.positives.eq(240).all() and rows.normals.eq(2640).all()
    assert rows[rows.method.isin(METHODS[1:4])].audited.eq(720).all()
    summary.to_csv(ROOT/"metrics.csv",index=False)
    pd.DataFrame(pair_diff).to_csv(ROOT/"paired.csv",index=False)
    pd.concat(decisions,ignore_index=True).to_csv(ROOT/"decisions.csv",index=False)
    print(summary.query("seed==0 and scope=='mixed'").to_string(index=False))
    print("PASS frozen input hashes, 360 hidden-order events, disjoint probes, 2 audits per method")


if __name__=="__main__":
    lock=json.loads((ROOT/"LOCK.json").read_text())
    assert all(digest(ROOT / path)==sha for path,sha in lock["sha256"].items())
    summarize(method_scores(read()),lock["thresholds"])
