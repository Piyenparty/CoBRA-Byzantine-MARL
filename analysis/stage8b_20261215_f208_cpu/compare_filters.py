"""Run on disposable copy only. Pass archived filter as first argument."""
import sys, runpy, json, hashlib
from pathlib import Path
import torch, numpy as np
from run_stage8b_integrated import _capture, STAGE7_FILTER_PATH
from run_causal_stage5 import first_update
from run_causal_stage7 import top1_plan
out=Path(__file__).parent
old=Path(sys.argv[1])
assert hashlib.sha256(old.read_bytes()).hexdigest()=='5d1142039e9920a40855270600e0db42e10921b1b1d2ae08ac8da14c07b99d46'
a,b=[runpy.run_path(str(p))['run_hdbscan_filter'] for p in (old,STAGE7_FILTER_PATH)]
rows=[]
for seed,agent in [(67,0),(107,1),(79,7)]:
 e,ctx,plan=_capture(seed,agent,'stage8b-smoke-not-scored')
 assert ctx[-1].attack_stats['traitor_ids']==[agent]
 q=torch.nan_to_num(ctx[-1].submitted,nan=0.,posinf=999.,neginf=-999.).permute(2,0,1,3).flatten(1).numpy().astype(np.float64)
 observed={}
 def trace(frame,ev,arg):
    if ev=='return' and frame.f_code is a.__code__:
        observed['safe']=frame.f_locals['safe_indices']
        observed['size']=frame.f_locals['max_malicious_cluster_size']
 prev=sys.getprofile()
 try:
    sys.setprofile(trace)
    left=a(q.copy())
 finally:
    sys.setprofile(prev)
 diag={}
 right=b(q.copy(),diagnostics=diag)
 assert len(left)==len(right)==7
 for l,r in zip(left,right):np.testing.assert_array_equal(l,r)
 assert observed['safe']==diag['safe_reference_ids'] and observed['size']==diag['cluster_size_threshold']
 d=e['original_hdbscan']
 assert d==dict(diag,accepted=left[0],rejected=sorted(set(range(8))-set(left[0])))
 assert left[5]==diag['compactness_threshold'] and left[6]==diag['deviation_threshold']
 row=dict(seed=seed,agent=agent,submission=e['submission_id'],archived_vs_observed='equal',labels=d['labels'],accepted=d['accepted'],rejected=d['rejected'],safe=observed['safe'],size=observed['size'],compactness=left[5],deviation=left[6])
 if seed==67:
    smoke=json.loads((out/'smoke/stage8b_smoke_result.json').read_text())
    assert smoke['submission_id']==e['submission_id'] and smoke['original_decision_hash']==e['original_decision_hash']
 if seed==107:
    saved=next(x for x in json.load(open('pymarl2_BC/results/stage6/causal_stage6_submission_events.json'))['events'] if x['seed']==seed)
    row['stage6_comparison']={k:e[k]==saved[k] for k in ('submission_id','original_decision_hash','original_hdbscan','original_replacement')}
    row['stage6_comparison'].update({k:d.get(k)==v for k,v in saved['original_hdbscan'].items()})
    row['stage6_comparison']['ranking_AB']=all(top1_plan(e)['rankings'][k]==saved['audit_plan']['rankings'][k] for k in ['A','B'])
    row['historical_submission']=saved['submission_id']
 target=plan['plans']['S1']['selected'][1][0]
 ev,_=first_update(e,ctx,next(x for x in e['agents'] if x['target_agent_id']==target))
 row.update(target=target,correctness=ev['correctness'],seconds=ev['tier1_seconds_including_noop'])
 rows.append(row)
 print(json.dumps(row),flush=True)
(out/'filter_checks.json').open('x').write(json.dumps(rows,indent=2))
