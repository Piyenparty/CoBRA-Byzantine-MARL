import json,csv,hashlib,time
from pathlib import Path
from run_stage8b_integrated import _stage7_expected_source_hashes,_runtime_versions,_source_hashes
from causal_stage7 import top1_plan
from causal_stage8b import plan_events,evaluate_events,event_key,aggregate
out=Path(__file__).parent
def save(name,obj):
 with (out/name).open('x') as f:json.dump(obj,f,indent=2)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(name,rows):
 with (out/name).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
  w.writeheader();w.writerows(rows)
expected=_stage7_expected_source_hashes()
mismatch={p:dict(actual=digest(p),expected=h) for p,h in expected.items() if digest(p)!=h}
print('sources',len(expected),'mismatch',mismatch)
try:_source_hashes()
except ValueError as exc: print('guard',exc)
save('sources.json',dict(runtime=_runtime_versions(),source_count=len(expected),mismatches=mismatch,hashes={p:digest(p) for p in sorted(set(expected)|set(str(p) for p in Path('pymarl2_BC/src').glob('*stage8*.py')))}))
root=Path('pymarl2_BC/results')
refs=[];used=set()
for p in sorted(root.rglob('*.json')):
 if p.name not in {f'causal_probe{x}.json' for x in ('','_warmup40','_stage2','_stage3','_stage4')}|{'causal_stage5_events.json','causal_stage6_submission_events.json','causal_stage7_submission_events.json'}:continue
 x=json.loads(p.read_bytes())
 seeds=[r['seed'] for r in x['events']] if 'events' in x else x['configuration']['seeds']
 refs.append(dict(path=str(p),sha256=digest(p),seeds=seeds));used.update(seeds)
assert len(refs)==8
save('seed_review.json',dict(verified_all_stage1_to_stage7=False,used_training_seeds=sorted(used),reviewed_sources=refs,missing_sources=['Windows/WSL unpushed results and full historical development runs'],new_pilot=[]))
print('known',len(used),sorted(used))
data=json.loads((root/'stage7/causal_stage7_submission_events.json').read_bytes())
proto=root/'stage7/causal_stage7_protocol.json'
assert digest(proto)==data['protocol_hash']
events=data['events']
assert len(events)==len({e['seed'] for e in events})==16
for e in events:
 assert e['protocol_hash']==data['protocol_hash']
 assert json.loads(json.dumps(top1_plan(e)))==e['audit_plan'],e['seed']
start=time.perf_counter()
plans=plan_events(events)
print('joint planning seconds',time.perf_counter()-start)
for p in plans:
 s=p['plans']
 assert s['S2_e1']['selected'][1]==s['S1']['selected'][1]
 assert s['S2_e2']['selected']==s['S1']['selected']
mapping=json.loads(proto.read_bytes())['seed_agent_mapping']
rows=evaluate_events(plans,{event_key(e):[mapping[str(e['seed'])]] for e in events})
assert len(rows)==160
table('historical_rows.csv',rows)
summary=aggregate(rows)
for s in summary['strategy_by_budget']:
 subset=[r for r in rows if (r['strategy'],r['audit_budget'])==(s['strategy'],s['audit_budget'])]
 s['mean_pool']=sum(r['candidate_count'] for r in subset)/16
 s['benign_selected']=sum(r['benign_audited'] for r in subset)
table('historical.csv',summary['strategy_by_budget'])
table('paired.csv',summary['seed_paired_differences'])
print('PASS: 16 complete Stage 7 audit plans, 160 Stage 8 strategy/budget rows')
