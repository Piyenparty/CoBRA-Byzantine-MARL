"""Set an unreachable fusion threshold to isolate the distance-only decision path."""
import json
import shutil
import sys
from pathlib import Path
root=Path(__file__).resolve().parent
out=Path(sys.argv[1])
out.mkdir()
for name in ['policy.py','replay_worker.py']:
    shutil.copyfile(root/name,out/name)
rule=json.loads((root/'RULE.json').read_text())
rule.update(rule='distance-only/same-audits/v1',fusion_cut=1.0)
(out/'RULE.json').write_text(json.dumps(rule,sort_keys=True,indent=2)+'\n')
