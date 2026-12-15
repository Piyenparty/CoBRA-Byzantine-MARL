import json,csv,hashlib
from pathlib import Path
from causal_stage8b import plan_events,evaluate_events,aggregate,event_key
d=Path(__file__).parent
p=Path('pymarl2_BC/results/stage7/causal_stage7_')
data=Path(str(p)+'submission_events.json').read_bytes()
events=json.loads(data)['events']
plans=plan_events(events)
protocol=Path(str(p)+'protocol.json').read_bytes()
assert hashlib.sha256(protocol).hexdigest()==json.loads(data)['protocol_hash']
mapping=json.loads(protocol)['seed_agent_mapping']
assert len(events)==len(set(e['seed'] for e in events))==16
truth={event_key(e):[mapping[str(e['seed'])]] for e in events}
rows=evaluate_events(plans,truth)
assert len(rows)==160
with (d/'historical.csv').open('x') as f:
 w=csv.writer(f)
 w.writerow(['strategy','k','events','covered','hit','benign_candidates','benign_selected','benign_population'])
 for s in plans[0]['plans']:
  for k in [1,2]:
   r=[x for x in rows if x['strategy']==s and x['audit_budget']==k]
   w.writerow([s,k,len(r),*[sum(x[a] for x in r) for a in ['candidate_malicious','malicious_audited','candidate_benign','benign_audited','benign_population']]])
print(sorted(int(i) for i in mapping),hashlib.sha256(data).hexdigest(),sum(p['planning_seconds'] for p in plans))
