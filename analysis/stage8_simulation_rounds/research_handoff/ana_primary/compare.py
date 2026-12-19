"""Recompute the descriptive ANA-primary ranking comparison from saved blind scores."""
import argparse
import csv
from pathlib import Path

METHODS = ("gain", "stats", "relative_distance")
BANKS = (1410000, 1510000)


def parse_alert(value):
    return value.lower() in ("true", "1")


def summarize(path):
    groups = {(bank, method): {} for bank in BANKS for method in METHODS}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if float(row["cap"]) != 5 or int(row["g"]) not in (0, 3) or row["method"] not in METHODS:
                continue
            bank, g = int(row["bank"]), int(row["g"])
            key = tuple(int(row[col]) for col in ("seed", "event", "agent"))
            data = groups[bank, row["method"]]
            assert key not in data
            data[key] = (int(row["label"]), g, float(row["score"]), parse_alert(row["alert"]))
    results = []
    for bank in BANKS:
        gain = groups[bank, "gain"]
        budget = sum(flag for label, _, _, flag in gain.values() if label == 0)
        for method in METHODS:
            data = groups[bank, method]
            assert data.keys() == gain.keys()
            assert all(v[:2] == gain[key][:2] for key, v in data.items())
            assert {k[0] for k in data} == {93401, 93403, 93407, 93409, 93411, 93413}
            normal = [(g, score, flag) for label, g, score, flag in data.values() if label == 0]
            positive = [(score, flag) for label, _, score, flag in data.values() if label == 1]
            assert len(normal) == 1800 and len(positive) == 120
            cut = sorted(score for _, score, _ in normal)[-budget - 1]
            for policy in ("original_locked", "post_hoc_matched"):
                def alert(score, flag):
                    return flag if policy == "original_locked" else score > cut
                clean = [(score, flag) for g, score, flag in normal if g == 0]
                original = [(score, flag) for g, score, flag in normal if g == 3]
                fp_clean = sum(alert(*entry) for entry in clean)
                fp_original = sum(alert(*entry) for entry in original)
                fp = fp_clean + fp_original
                if policy == "post_hoc_matched":
                    assert fp <= budget
                tp = sum(alert(*entry) for entry in positive)
                results.append(dict(bank=bank, method=method, policy=policy, tp=tp, positives=len(positive),
                                    fp=fp, normals=len(normal), clean_fp=fp_clean, clean_normals=len(clean),
                                    original_fp=fp_original, original_normals=len(original),
                                    recall=f"{tp / len(positive):.8f}", fpr=f"{fp / len(normal):.8f}",
                                    matched_fp_budget=budget if policy == "post_hoc_matched" else ""))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decisions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = summarize(args.decisions)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

