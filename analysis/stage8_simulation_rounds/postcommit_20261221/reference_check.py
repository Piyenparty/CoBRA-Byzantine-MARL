"""Independent post-run reference using the unmodified archived worker."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
parser=argparse.ArgumentParser()
for name in ('stage','bank','worker','schedule','output'):
    parser.add_argument('--'+name,type=Path,required=True)
args=parser.parse_args()
stage,bank,worker,schedule,out=(p.resolve() for p in vars(args).values())
sys.path.insert(0,str(worker.parent))
from replay_worker import run
schedules=json.loads(schedule.read_text())
out.mkdir()
for chain in schedules:
    for seed in dict.fromkeys(r['seed'] for r in chain):
        events=[r['event'] for r in chain if r['seed']==seed]
        with redirect_stdout(sys.stderr):
            result=run(stage,bank,seed,events,include_qmix=True)
        for case in result['cases']:
            values=case.pop('qmix')
            case['qtot_sha256']=hashlib.sha256(b''.join(struct.pack('<d',x) for x in values['qtot'])).hexdigest()
            case['shape']=values['shape']
            (out/f"{seed}-{case['event']}.json").write_text(json.dumps(case,sort_keys=True,allow_nan=False))
        print(f'{seed} reference complete', flush=True)
