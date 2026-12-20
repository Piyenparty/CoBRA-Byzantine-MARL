"""Compare only after commit against archive labels, frozen decisions and independent replay."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

parser=argparse.ArgumentParser()
for name in ('live','stage','reference','out'):
    parser.add_argument('--'+name,type=Path,required=True)
args=parser.parse_args()
live,stage,ref,out=(p.resolve() for p in vars(args).values())
out.mkdir()
def read(p):
    return json.loads(p.read_text())
def csv_out(name, rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
decisions = {(int(r['seed']),int(r['event']),int(r['agent']),r['method']):r
             for r in csv.DictReader((stage/'decisions.csv').open())
             if r['bank']=='1410000' and float(r['cap'])==5}
rounds, agents, nodes = [], [], []
summary=defaultdict(Counter)
schedule=read(live/'schedule.json')
for ch, entries in enumerate(schedule):
    root=live/f'chain-{ch}'
    restart=read(root/'restart.json')
    assert restart['nodes']==8 and restart['height']==len(entries) and restart['manifest_absent']
    for it, entry in enumerate(entries):
        signed=read(root/f'checked-{it}.json')
        seed,event=entry['seed'],entry['event']
        replay=read(ref/f'{seed}-{event}.json')
        evidence=signed['evidence']
        archived=read(stage/'raw'/f'{seed}-50000-{event:02d}.json')
        raw,=archived['events']
        assert evidence['checkpoint']==archived['checkpoint_sha256'] and evidence['submission']==raw['submission']
        assert evidence['replay']==archived['probe'] and evidence['validation']==archived['hashes']['1410000:fixed']
        assert evidence['decision_version']==hashlib.sha256((stage/'LOCK.json').read_bytes()).hexdigest()
        assert len(evidence['dispositions'])==8 and evidence==replay['result']
        assert signed['head']['qtot_f64le_sha256']==replay['qtot_sha256'] and signed['head']['shape']==replay['shape']
        scenario=raw['g']
        assert replay['scenario']==scenario
        seen={}
        for a in evidence['audits']:
            seen[a['agent']]=a
        assert set(seen)=={raw['rows'][p]['agent'] for p in raw['selected']['gain']}
        delta_changed=[]
        for agent in range(8):
            k=(seed,event,agent)
            old=decisions[(*k,'gain')]
            assert (old['audited']=='1')==(agent in seen)
            accepted=agent in replay['originally_accepted']
            label=bool(int(old['label']))
            assert label==(agent==replay['malicious'])
            audit=seen.get(agent)
            gain_alarm=old['alert']=='True'
            if audit:
                assert gain_alarm==audit['alert']
            changed=(evidence['dispositions'][str(agent)]!=replay['baseline'][str(agent)])
            stage8_extra=bool(accepted and audit and audit['alert'])
            assert (not changed or stage8_extra)
            stat_alert=decisions[(*k,'stats')]['alert']=='True'
            distance_alert=decisions[(*k,'relative_distance')]['alert']=='True'
            stat_action=bool(not accepted or agent in seen and stat_alert)
            action=not accepted or stage8_extra
            assert not stage8_extra or evidence['dispositions'][str(agent)]==audit['reference']
            if action!=stat_action:
                delta_changed.append(agent)
            arow=dict(chain=ch,height=it+1,seed=seed,event=event,g=scenario,agent=agent,malicious=int(label),
                      audited=int(bool(audit)),original_replaced=int(not accepted),stat_top2_replaced=int(stat_action),
                      final_replaced=int(action),digest_changed_from_original=int(changed),gain_alert=int(gain_alarm),
                      relative_distance_alert=int(distance_alert),
                      delta_loss=audit['delta_loss'] if audit else '', final_disposition=evidence['dispositions'][str(agent)])
            agents.append(arow)
            for group in (str(scenario),'all'):
                c=summary[group]
                c['submissions']+=1
                c['malicious' if label else 'benign']+=1
                c['audited']+=bool(audit)
                for key,val in [('original',not accepted),('stats_top2',stat_action),('onchain',action),
                                ('distance_alarm',distance_alert),('gain_alarm',gain_alarm)]:
                    c[key+('_tp' if label else '_fp')]+=bool(val)
                c['onchain_added_'+('tp' if label else 'fp')]+=action and not stat_action
                c['onchain_removed_'+('tp' if label else 'fp')]+=stat_action and not action
        for group in (str(scenario),'all'):
            summary[group]['blocks']+=1
            summary[group]['blocks_flipped_vs_stats']+=bool(delta_changed)
        rounds.append(dict(chain=ch,height=it+1,seed=seed,event=event,g=scenario,episode=entry['episode'],
                           audited=','.join(map(str,seen)),changed_vs_stats=','.join(map(str,delta_changed)),
                           qtot_sha256=replay['qtot_sha256'],qtot_values=signed['head']['qtot_count'],
                           block_hash=signed['head']['block'],previous_hash=signed['previous'],votes=len(signed['signers']),
                           ledgers=signed['agreeing_ledgers'],to_readback_seconds=signed['seconds']))
        for node,pid in enumerate(signed['replay_pids']):
            nodes.append(dict(chain=ch,height=it+1,node=node,replay_pid=pid,signed=int(node in signed['signers']),
                              block_hash=signed['head']['block']))
assert len(rounds)==18 and len(agents)==144 and len(nodes)==144
csv_out('rounds.csv',rounds)
csv_out('agents.csv',agents)
csv_out('nodes.csv',nodes)
(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
