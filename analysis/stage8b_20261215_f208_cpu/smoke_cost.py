import json, time, csv
from pathlib import Path
from run_stage8b_integrated import _capture
from run_causal_stage5 import first_update
d=Path(__file__).parent
event,ctx,plan=_capture(67,0,'stage8b-smoke-not-scored')
sm=json.loads((d/'smoke/stage8b_smoke_result.json').read_text())
assert event['submission_id']==sm['submission_id']
assert event['original_decision_hash']==sm['original_decision_hash']
assert ctx[-1].attack_stats['traitor_ids']==[0]
with (d/'cost.csv').open('x') as f:
 w=csv.writer(f)
 w.writerow(['strategy','k','targets','tier1_wall_s_including_noop'])
 for k in (1,2):
  for s,p in plan['plans'].items():
   ids=p['selected'][k]
   assert ids==sm['selected'][s][str(k)]
   t=time.perf_counter()
   for i in ids:
    row=next(r for r in event['agents'] if r['target_agent_id']==i)
    assert first_update(event,ctx,row) is not None
   w.writerow([s,k,str(ids),round(time.perf_counter()-t,5)])
   f.flush()
