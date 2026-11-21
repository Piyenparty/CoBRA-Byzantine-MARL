"""Verify that source files have not changed since setup began."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
baseline = json.loads((root / "support/source-baseline-sha256.json").read_text())
changed = [
    name for name, expected in baseline.items()
    if not (root / name).is_file()
    or hashlib.sha256((root / name).read_bytes()).hexdigest() != expected
]
print(json.dumps({"files_checked": len(baseline), "changed": changed}, indent=2))
raise SystemExit(bool(changed))
