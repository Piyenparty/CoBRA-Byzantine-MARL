"""Check committed decisions against archived scores and separately replayed QMIX."""
import argparse
import base64
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

def read(path):
    return json.loads(path.read_text())

def write_csv(path, rows):
    with path.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    for name in ('live','guard','reference','previous','harness','archive','out'):
        p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args()
    a.out.mkdir()
    sys.path.insert(0,str(a.harness))
    from receipts import verify_export
    df=pd.read_csv(a.archive)
    archive=df.set_index(['seed','event','agent'])
    old=pd.read_csv(a.previous/'agents.csv').set_index(['seed','event','agent'])
    old_ledgers=json.loads(gzip.decompress((a.previous/'ledgers.json.gz').read_bytes()))
    verify_export(old_ledgers)
    original_blocks={}
    for l in old_ledgers:
        if l['rule']=='stage8':
            for c in l['certificates']:
                payload=c['proposal']['block']['Stage8']
                original_blocks[payload['evidence']['round']]=payload
    agents,rounds,pairs,ledgers=[],[],[],[]
    main_heads={}
    for rule,root in [('distance_causal',a.live),('distance_only',a.guard)]:
        for chain in sorted(root.glob('chain-*')):
            restart=read(chain/'restart.json')
            state=read(chain/'state-0.json')
            assert restart['nodes']==8 and restart['manifest_absent']
            certs=state['committed']
            assert all(read(chain/f'state-{i}.json')['committed']==certs for i in range(8))
            members=read(chain/'node-0.json')['members']
            ledgers.append(dict(rule=rule,chain=chain.name,network=state['network'],genesis=state['genesis'],
                                public_keys=[m['key'] for m in members],certificates=certs,
                                restart_height=restart['height'],restart_head=restart['head']['block']))
            for it,cert in enumerate(certs):
                obs=read(chain/f'checked-{it}.json')
                seed,event=obs['seed'],obs['event']
                key=(seed,event)
                payload=cert['proposal']['block']['Stage8']
                e=payload['evidence']
                prev=original_blocks[e['round']]
                audits={r['agent']:r for r in e['audits']}
                assert len(audits)==2 and obs['agreeing_ledgers']==8 and obs['signers']==list(range(8))
                assert obs['head']['qtot_count']==400 and len(set(obs['replay_pids']))==8
                for field in ('checkpoint','submission','replay','bank','validation'):
                    assert prev['evidence'][field]==e[field]
                ref=read(a.reference/f'{seed}-{event}.json')
                if rule=='distance_causal':
                    assert ref['result']==e and ref['qtot_sha256']==obs['head']['qtot_f64le_sha256']
                    main_heads[key]=payload
                else:
                    assert e['rule']=='distance-only/same-audits/v1'
                    main=main_heads[key]
                    assert e['decision_version']!=main['evidence']['decision_version']
                    for au,ma in zip(e['audits'],main['evidence']['audits'],strict=True):
                        for col in ('agent','rank','reference','delta_loss','relative_distance','score'):
                            assert au[col]==ma[col]
                for agent in range(8):
                    r=archive.loc[(*key,agent)]
                    target=str(agent)
                    expected=ref['baseline'][target]
                    assert bool(r.selected)==(agent in audits)
                    assert bool(r.rejected)==(agent not in ref['originally_accepted'])
                    tag='unaudited'
                    if agent in audits:
                        row=audits[agent]
                        tag=row['reason']
                        exp=r.reason if rule=='distance_causal' or r.reason=='distance' else 'keep'
                        assert tag==exp and row['alert']==(tag!='keep')
                        np.testing.assert_allclose([row['delta_loss'],row['relative_distance'],row['score']],
                                                   [r.random,r.relative,r.fusion_score],atol=1e-6,rtol=2e-5)
                        if agent in ref['originally_accepted'] and row['alert']:
                            expected=row['reference']
                    assert e['dispositions'][target]==expected
                    if rule=='distance_causal':
                        hist=old.loc[(*key,agent)]
                        assert bool(hist.final_replaced)==bool(r.v1)
                        assert hist.final_disposition==prev['evidence']['dispositions'][target]
                        agents.append(dict(seed=seed,event=event,g=int(r.g),agent=agent,label=int(r.malicious),
                                           old_replaced=int(r.v1),new_replaced=int(r.v2),audited=int(r.selected),
                                           rule_reason=tag,original_replaced=int(r.rejected),
                                           actual_hash_changed=int(expected!=hist.final_disposition),
                                           onchain_tensor_digest=expected))
                if rule=='distance_only':
                    alt=main_heads[key]
                    pairs.append(dict(seed=seed,event=event,
                         changed_agents=','.join(str(i) for i in range(8) if e['dispositions'][str(i)]!=alt['evidence']['dispositions'][str(i)]),
                         different_qtot=int(np.count_nonzero(np.array(payload['qtot'])!=alt['qtot'])),
                         max_absolute_qtot_difference=float(np.max(np.abs(np.array(payload['qtot'])-alt['qtot'])))))
                rounds.append(dict(method=rule,chain=chain.name,height=it+1,seed=seed,event=event,
                                   votes=len(cert['votes']),ledgers=obs['agreeing_ledgers'],
                                   block=obs['head']['block'],previous=obs['previous'],
                                   qtot_digest=obs['head']['qtot_f64le_sha256'],
                                   qtot_different_from_old=int(np.count_nonzero(np.array(payload['qtot'])!=prev['qtot'])),
                                   decision_version=e['decision_version']))
    assert len(agents)==144 and len(rounds)==21 and len(pairs)==3
    (a.out/'ledgers.json.gz').write_bytes(gzip.compress(json.dumps(ledgers,separators=(',',':')).encode(),mtime=0))
    verify_export(json.loads(gzip.decompress((a.out/'ledgers.json.gz').read_bytes())))
    write_csv(a.out/'agents.csv',agents)
    write_csv(a.out/'rounds.csv',rounds)
    write_csv(a.out/'guard_pairs.csv',pairs)
    rows=[]
    sub=df.set_index(['seed','event','agent']).loc[old.index].reset_index()
    for population,data in [('paired18',sub),('archive360',df)]:
        for seed,ss in [('all',data),*list(data.groupby('seed'))]:
            for g,sg in [('all',ss),*list(ss.groupby('g'))]:
                pos=sg.malicious.astype(bool)
                for m in ('v1','v2','distance_guard','matched_stats','relative_alarm'):
                    rows.append(dict(population=population,seed=seed,g=g,method=m,malicious=sum(pos),normal=sum(~pos),
                                     tp=int(sg.loc[pos,m].sum()),fp=int(sg.loc[~pos,m].sum())))
    write_csv(a.out/'metrics.csv',rows)
if __name__=='__main__':
    main()
