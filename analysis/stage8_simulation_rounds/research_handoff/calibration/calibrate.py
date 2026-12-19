"""Stage 8 calibration pilot using archived development and historical assessment only."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else OUT.parent
SOURCE = ROOT / "stage8_selector"
HYBRID = ROOT / "stage8_hybrid"
METHOD_ROOT = ROOT / "stage8_stratified"
os.environ["STAGE8_STRATIFIED"] = str(METHOD_ROOT)
os.environ["STAGE8_SELECTOR"] = str(SOURCE)
spec = importlib.util.spec_from_file_location("stage8_archived_hybrid", HYBRID / "code/analyze.py")
archived = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archived)

METHODS = ("gain", "relative_distance")
CAPS = (50, 75)
ROLES = ("calibration", "assessment", "expanded")
CONTEXTS = {"mixed": [0, 1, 3], "clean": [0], "weak": [1], "original": [3]}
RULES = ("frozen", "shared_clean_and_mixed", "audit_path_clean_and_mixed")
KEY = ["seed", "event", "g", "agent", "label"]
COLUMNS = ["score", "audited"]
BLIND_SEEDS = {93401, 93403, 93407, 93409, 93411, 93413}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def order_statistic(scores, cap_per_mille):
    ordered = np.sort(scores)
    quota = cap_per_mille * len(ordered) // 1000
    assert len(ordered) and np.isfinite(ordered).all() and quota < len(ordered)
    cut = float(ordered[-1 - quota])
    assert (ordered > cut).sum() <= quota
    return cut, quota


def verify_inputs():
    old_lock = json.loads((HYBRID / "frozen.json").read_text())
    assert digest(HYBRID / "PROTOCOL.md") == old_lock["protocol"]
    assert digest(METHOD_ROOT / "reference/dev.csv") == old_lock["training"]
    assert all(digest(SOURCE / "raw/calibration" / name) == value
               for name, value in old_lock["calibration"].items())
    assert set(archived.TRAIN.seed) == set(archived.SEEDS["calibration"])
    history = [seed for role in ROLES for seed in archived.SEEDS[role]]
    assert len(history) == len(set(history)) and BLIND_SEEDS.isdisjoint(history)
    with ZipFile(ROOT / "Stage8_AuditSelection.zip") as data:
        for role in ROLES:
            files = sorted((SOURCE / "raw" / role).glob("*.json"))
            assert len(files) == 20 * len(archived.SEEDS[role])
            assert all((path.read_bytes() == data.read(f"raw/{role}/{path.name}")) for path in files)
    with ZipFile(ROOT / "Stage8_HybridSelection.zip") as data:
        for name in ("assessment_decisions.csv", "expanded_decisions.csv", "frozen.json", "code/analyze.py"):
            assert (HYBRID / name).read_bytes() == data.read(name)
    source_paths = [METHOD_ROOT / "reference/dev.csv", METHOD_ROOT / "reference/evaluate.py",
                    HYBRID / "frozen.json", HYBRID / "code/analyze.py", HYBRID / "PROTOCOL.md"]
    source_paths.extend(sorted((SOURCE / "raw/calibration").glob("*.json")))
    return old_lock, {str(path.relative_to(ROOT)): digest(path) for path in source_paths}


def verify_scores(scored, role):
    n_seeds = len(archived.SEEDS[role])
    assert len(scored) == scored.bank.nunique() * len(archived.METHODS) * n_seeds * 20 * 3 * 8
    assert not scored.duplicated(["bank", "method", *KEY]).any()
    assert set(scored.seed) == set(archived.SEEDS[role])
    assert np.isfinite(scored.score).all()
    assert scored.groupby(["bank", "method", "seed", "g"]).label.sum().unstack("g").eq(
        pd.Series({0: 0, 1: 20, 3: 20})).all().all()
    assert scored.query("method=='gain'").groupby(["bank", "seed", "event", "g"]).audited.sum().eq(2).all()
    assert scored.query("method=='relative_distance'").audited.eq(0).all()


def calibrate(calibration, old_lock):
    rows, inputs = [], []
    for cap in CAPS:
        for method in METHODS:
            normal = calibration.loc[calibration.method.eq(method) & calibration.label.eq(0)]
            pooled = normal.loc[normal.g.isin([0, 3])]
            old_cut = max(order_statistic(bank.score, cap)[0] for _, bank in pooled.groupby("bank"))
            assert abs(old_cut - old_lock["thresholds"][str(cap / 10)][method]) < 1e-12
            rows.append(dict(cap_per_mille=cap, method=method, rule="frozen", audit_path="all",
                             threshold=old_lock["thresholds"][str(cap / 10)][method]))
            for rule in RULES[1:]:
                if rule == "audit_path_clean_and_mixed" and method == "relative_distance":
                    continue
                paths = [("all", normal)] if rule == "shared_clean_and_mixed" else normal.groupby("audited")
                for path, group in paths:
                    cuts = []
                    for bank_id, bank in group.groupby("bank"):
                        for scope in ("mixed", "clean"):
                            group_scores = bank.loc[bank.g.isin(CONTEXTS[scope]), "score"]
                            cut, quota = order_statistic(group_scores, cap)
                            inputs.append(dict(cap_per_mille=cap, method=method, rule=rule, audit_path=str(path),
                                               bank=bank_id, scope=scope, normals=len(group_scores), max_fp=quota,
                                               subgroup_threshold=cut))
                            cuts.append(cut)
                    assert len(cuts) == 2 * normal.bank.nunique()
                    rows.append(dict(cap_per_mille=cap, method=method, rule=rule,
                                     audit_path=str(path), threshold=max(cuts)))
    return pd.DataFrame(rows), pd.DataFrame(inputs)


def apply_rules(scored, thresholds):
    outputs = []
    for (cap, method, rule), limits in thresholds.groupby(["cap_per_mille", "method", "rule"], sort=False):
        block = scored.loc[scored.method.eq(method)].copy()
        by_path = limits.set_index("audit_path").threshold
        cutoff = by_path["all"] if "all" in by_path else block.audited.astype(str).map(by_path)
        block = block.assign(cap_per_mille=cap, rule=rule, alert=block.score.gt(cutoff))
        assert block.alert.notna().all()
        outputs.append(block)
    return pd.concat(outputs, ignore_index=True)


def metrics(outcomes, role):
    rows = []
    for (cap, method, rule, bank), block in outcomes.groupby(["cap_per_mille", "method", "rule", "bank"]):
        for seed in [0, *sorted(block.seed.unique())]:
            subset = block if seed == 0 else block.loc[block.seed.eq(seed)]
            for scope, arms in CONTEXTS.items():
                group = subset.loc[subset.g.isin(arms)]
                benign, positive = group.loc[group.label.eq(0)], group.loc[group.label.eq(1)]
                fp, tp = int(benign.alert.sum()), int(positive.alert.sum())
                rows.append(dict(role=role, cap_per_mille=cap, method=method, rule=rule, bank=bank, seed=seed,
                                 scope=scope, normal_submissions=len(benign), false_positives=fp, fpr=fp/len(benign),
                                 normal_audits=int(benign.audited.sum()),
                                 audited_false_positives=int(benign.loc[benign.audited.eq(1), "alert"].sum()),
                                 positives=len(positive), true_positives=tp,
                                 recall=tp/len(positive) if len(positive) else np.nan,
                                 malicious_audits=int(positive.audited.sum())))
    return pd.DataFrame(rows)


def verify_calibration(outcomes, stats):
    new = stats.query("seed == 0 and rule != 'frozen' and scope in ('clean','mixed')")
    assert new.fpr.le(new.cap_per_mille / 1000).all()
    normal = outcomes.query("label==0 and rule=='audit_path_clean_and_mixed'")
    for scope in ("clean", "mixed"):
        for (cap, _, _), group in normal.loc[normal.g.isin(CONTEXTS[scope])].groupby(
                ["cap_per_mille", "bank", "audited"]):
            assert group.alert.sum() <= int(cap) * len(group) // 1000


def verify_historical_baseline(outcomes, role):
    historical = pd.read_csv(HYBRID / f"{role}_decisions.csv")
    relevant = historical.loc[historical.method.isin(METHODS)].assign(
        cap_per_mille=lambda data: (data.threshold_mode * 10).astype(int))
    key = ["bank", "method", "cap_per_mille", *KEY]
    compare = outcomes.query("rule=='frozen'").merge(relevant, on=key, validate="one_to_one",
                                                    suffixes=("_new", "_archive"))
    assert len(compare) == len(relevant)
    assert np.allclose(compare.score_new, compare.score_archive, rtol=0, atol=1e-12)
    assert np.array_equal(compare.audited_new, compare.audited_archive)
    assert np.array_equal(compare.alert_new, compare.alert_archive)


old_lock, provenance = verify_inputs()
cal = archived.scores("calibration")
verify_scores(cal, "calibration")
thresholds, inputs = calibrate(cal, old_lock)
calibration_lock = {
    "inputs_sha256": provenance,
    "protocol_sha256": digest(OUT / "protocol.md"),
    "analysis_sha256": digest(Path(__file__)),
    "thresholds": thresholds.to_dict(orient="records"),
    "sets": archived.SEEDS,
    "reserved_test_seeds": sorted(BLIND_SEEDS),
}
lock_path = OUT / "Stage8_Calibration_Pilot_Lock.json"
if lock_path.exists():
    assert json.loads(lock_path.read_text()) == calibration_lock
else:
    with lock_path.open("x") as file:
        file.write(json.dumps(calibration_lock, indent=2) + "\n")
inputs.to_csv(OUT / "threshold_subgroups.csv", index=False)
cal_outcomes = apply_rules(cal, thresholds)
cal_metrics = metrics(cal_outcomes, "calibration")
verify_calibration(cal_outcomes, cal_metrics)
summaries = [cal_metrics]
for role in ("assessment", "expanded"):
    scored = archived.scores(role)
    verify_scores(scored, role)
    outcomes = apply_rules(scored, thresholds)
    verify_historical_baseline(outcomes, role)
    summaries.append(metrics(outcomes, role))
summary = pd.concat(summaries)
assert len(summary) == 1200
summary.to_csv(OUT / "Stage8_Calibration_Pilot.csv", index=False, encoding="utf-8-sig")
print("PASS: archived data, frozen thresholds, 2 audits per event, historical scores and alerts, both development FPR constraints")

