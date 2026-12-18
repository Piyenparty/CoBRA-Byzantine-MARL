"""Freeze all cutoffs using archived development-only calibration."""
import hashlib
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
hybrid = __import__("analyze")  # Stage 8 hybrid analyzer on PYTHONPATH
shared = json.loads((root/"reference/hybrid_thresholds.json").read_text())
# Keep complete 8-agent groups for constructing the event-relative features.
normal = []
for _, group in hybrid.read("calibration").groupby("bank"):
    pred, mask = hybrid.predict(hybrid.TRAIN, group, "random", "none")
    values = np.sort(pred[group.g.isin([0,3]) & (group.label == 0)])
    assert len(values) == 900 and not mask.any()
    normal.append(values)
thresholds = shared["thresholds"]
for alpha, rules in thresholds.items():
    k = int(900 * float(alpha) / 100)
    rules["stats"] = max(float(v[-1-k]) for v in normal)
inputs = [root/"PROTOCOL.md", *sorted((root/"reference").glob("*")), root/"code/train.py",
          root/"code/simulate.py", root/"code/trajectory.py"]
lock = dict(thresholds=thresholds, prior_commit="d51f789fe24da949c58402f0fb6b2f89fca33dfa",
            sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
path=root/"LOCK.json"
if path.exists():
    assert json.loads(path.read_text())==lock
else:
    with path.open("x") as out:
        out.write(json.dumps(lock, indent=2)+"\n")
print(json.dumps(thresholds))
