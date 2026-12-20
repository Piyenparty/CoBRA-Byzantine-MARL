"""Run three isolated eight-member ledgers on six archived seeds. Run from scratch root."""
import argparse
import base64
import concurrent.futures
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

parser = argparse.ArgumentParser()
for name in ('native', 'source', 'stage', 'bank', 'worker', 'out'):
    parser.add_argument('--' + name, required=True, type=Path)
parser.add_argument('--first-seed-only', action='store_true', help='Matched control for lowest training seed')
args = parser.parse_args()
first_seed_only = vars(args).pop('first_seed_only')
native, source, stage, bank, worker, out = (p.resolve() for p in vars(args).values())
sys.path.insert(0, str(native))
from run_smoke import Cluster, build, ports, put_json, summarized, wait_for

out.mkdir(mode=0o700)
building = out / 'build'
sources = build(source, building)
test = out / 'status.test'
shutil.copyfile(native / 'stage8_consensus_test.go', building / 'DistSys/stage8_consensus_test.go')
subprocess.run(['go', 'test', '-vet=off', '-mod=readonly', '-modfile=compatible.mod', '-c', '-o',
                str(test), './DistSys'], cwd=building, check=True)
with (out/'unit.log').open('w') as f:
    subprocess.run([test, '-test.run=^TestStage8(Validation|LegacyGenesis)$', '-test.v'], stdout=f, check=True)
put_json(out/'source_hashes.json', sources)
groups = [[93401]] if first_seed_only else [[93401, 93409], [93403, 93411], [93407, 93413]]
events = list(csv.DictReader((stage/'events.csv').open()))
def schedule(seeds):
    rows = []
    for seed in seeds:
        seen = set()
        for row in sorted((x for x in events if int(x['seed']) == seed), key=lambda x:int(x['event'])):
            scenario = int(row['g'])
            if scenario not in seen:
                seen.add(scenario)
                rows.append(dict(seed=seed, event=int(row['event']), episode=10000+len(rows)))
        assert seen == {0, 1, 3}
    return rows

schedules = [schedule(seeds) for seeds in groups]
put_json(out/'schedule.json', schedules)

def run_chain(chain, rows):
    root = out/f'chain-{chain}'
    root.mkdir(mode=0o700)
    inbox = root/'inbox'
    inbox.mkdir()
    manifest = root/'rounds.json'
    put_json(manifest, dict(enumerate(rows)))
    env = {**os.environ, 'PYTHONPATH':str(worker.parent), 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1',
           'OPENBLAS_NUM_THREADS':'1', 'SDL_VIDEODRIVER':'dummy', 'PYTHONDONTWRITEBYTECODE':'1'}
    addresses = ports()
    members = []
    network = str(uuid.uuid4())
    for i, address in enumerate(addresses):
        key = Ed25519PrivateKey.generate()
        public = key.public_key().public_bytes_raw()
        members.append({'address':address,'key':base64.b64encode(public).decode()})
        with (root/f'node-{i}.key').open('xb') as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(key.private_bytes_raw()+public)
    for i in range(8):
        put_json(root/f'node-{i}.json', dict(network=network,id=i,proposer=0,members=members,
                 key_file=str(root/f'node-{i}.key'), state=str(root/f'state-{i}.json'), inbox=str(inbox),
                 replay=[sys.executable,str(native/'replay_qmix.py'),'--stage',str(stage),'--bank',str(bank),
                         '--manifest',str(manifest)]))
    cluster = Cluster(root, building/'DistSys-stage8', test, addresses, env)
    try:
        cluster.resume(range(8))
        previous = cluster.status(0)['Hash']
        for it, row in enumerate(rows):
            start = time.monotonic()
            put_json(inbox/f'{it}.json', {'episode':row['episode']})
            wait_for(lambda: all(len(cluster.state(i).get('committed') or [])==it+1 for i in range(8)),
                     420, f'chain {chain} iteration {it} incomplete')
            status = [cluster.status(i) for i in range(8)]
            certificates = [cluster.state(i)['committed'][it] for i in range(8)]
            assert all(s == status[0] for s in status)
            assert all(c == certificates[0] for c in certificates)
            head = summarized(status[0])
            cert = certificates[0]
            signers = sorted(v['node'] for v in cert['votes'])
            block = cert['proposal']['block']
            payload = block['Stage8']
            evidence = payload['evidence']
            assert head['height']==it+1 and head['episode']==row['episode'] and not head['pending']
            assert signers==list(range(8)) and head['votes']==len(signers)
            assert base64.b64decode(block['Hash']).hex()==head['block']
            assert base64.b64decode(block['PrevBlockHash']).hex()==previous
            assert payload['qtot']==status[0]['QTot'] and head['shape']==[2,200,1] and head['qtot_count']==400
            assert evidence['round']==f"{row['seed']}/{row['event']}" and len(evidence['validation'])==8
            assert len({a['agent'] for a in evidence['audits']})==2 and len(evidence['dispositions'])==8
            pids = [int(re.search(rf'stage8 replay iteration={it} node={i} pid=(\d+)',cluster.logs(i)).group(1)) for i in range(8)]
            assert len(set(pids))==8
            result = dict(chain=chain,iteration=it,**row,previous=previous,head=head,signers=signers,
                          replay_pids=pids,evidence=evidence,agreeing_ledgers=8,seconds=round(time.monotonic()-start,2))
            put_json(root/f'checked-{it}.json',result)
            print(f"chain {chain} height {it+1} seed {row['seed']} event {row['event']} verified",flush=True)
            previous=head['block']
        cluster.close()
        manifest.rename(root/'rounds.disabled')
        cluster.resume(range(8))
        recovered = [cluster.state(i)['committed'] for i in range(8)]
        assert all(x==recovered[0] for x in recovered)
        for i in range(8):
            assert summarized(cluster.status(i))==head and 'stage8 replay iteration=' not in cluster.logs(i)
        assert [base64.b64decode(c['proposal']['block']['Hash']).hex() for c in recovered[0]]==[
            json.loads((root/f'checked-{it}.json').read_text())['head']['block'] for it in range(len(rows))]
        put_json(root/'restart.json', dict(height=len(rows),nodes=8,manifest_absent=True,head=head))
    finally:
        cluster.close()
        for key in root.glob('node-*.key'):
            key.unlink()
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
    futures=[executor.submit(run_chain,c,rows) for c,rows in enumerate(schedules)]
    for f in concurrent.futures.as_completed(futures):
        f.result()
