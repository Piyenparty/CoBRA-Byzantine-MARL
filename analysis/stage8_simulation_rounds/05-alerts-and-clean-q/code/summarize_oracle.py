"""Summarize the paired replacement references without changing detection thresholds."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rows = []
files = sorted((ROOT / "raw").glob("*.json"))
assert len(files) == 20
for path in files:
    record = json.loads(path.read_text())
    assert record["seed"] == 92101 and [entry["g"] for entry in record["results"]] == [0, 3]
    for arm in record["results"]:
        for bank, result in arm["bank"].items():
            rows.append(dict(seed=record["seed"], event=record["event"], g=arm["g"], target=arm["target"],
                             rank=arm["selected_rank"], bank=int(bank),
                             **{k: v for k, v in result.items() if not k.endswith("_episodes")}))
frame = pd.DataFrame(rows)
assert len(frame) == 80 and not frame.duplicated(["event", "g", "bank"]).any()
assert (frame.query("g == 0").raw_delta == 0).all()
frame.to_csv(ROOT / "oracle_events.csv", index=False)
summary = []
for bank, same in frame.query("g == 3").groupby("bank"):
    m, q = same.median_delta, same.raw_delta
    summary.append(dict(bank=bank, attacks=len(same), median_positive=int((m > 0).sum()),
                        raw_positive=int((q > 0).sum()), negative_to_positive=int(((m < 0) & (q > 0)).sum()),
                        positive_to_nonpositive=int(((m > 0) & (q <= 0)).sum()),
                        raw_larger=int((q > m).sum()), median_delta=float(m.median()),
                        raw_delta=float(q.median()), median_pair_change=float(np.median(q - m))))
summary = pd.DataFrame(summary)
summary.to_csv(ROOT / "oracle_summary.csv", index=False)
print(summary.to_string(index=False))
print("PASS 20 G0 controls × two banks: raw-Q replacement exactly matches Keep")
