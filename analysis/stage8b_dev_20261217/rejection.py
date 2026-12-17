import json,runpy,sys
from pathlib import Path
import numpy as np
import torch
from run_stage8b_integrated import _capture,STAGE7_FILTER_PATH
from run_causal_stage5 import tensor_hash
from causal_stage5 import select_audit_candidates
from causal_stage8 import build_plans
root=Path(__file__).parent
old=runpy.run_path(STAGE7_FILTER_PATH+'.archive')['run_hdbscan_filter']
new=runpy.run_path(STAGE7_FILTER_PATH)['run_hdbscan_filter']
h=json.loads((root/'dev/173.json').read_bytes())
e,c,p=_capture(173,1,'DEVELOPMENT-ONLY-STAGE7-REUSE')
assert e['submission_id']==h['event']['submission_id']
q=c[-1].submitted
flat=q.permute(2,0,1,3).flatten(1).numpy().astype(np.float64)
obs={}
def trace(f,ev,arg):
    if f.f_code is old.__code__ and ev=='return':
        obs['safe']=f.f_locals['safe_indices']
sys.setprofile(trace)
try: a=old(flat.copy())
finally: sys.setprofile(None)
d={}
b=new(flat.copy(),diagnostics=d)
for u,v in zip(a,b): np.testing.assert_array_equal(u,v)
assert obs['safe']==d['safe_reference_ids']
for x in [a,b]:
    med=torch.from_numpy(np.median(q[:,:,x[0]].double().numpy(),axis=2)).to(q)
    assert tensor_hash(med)==e['original_replacement']
    assert select_audit_candidates(d,x[0])==e['selection']
assert json.loads(json.dumps(build_plans(e)['plans']))==h['plans']
obs.update(seed=173,submission=e['submission_id'],rejected=e['original_hdbscan']['rejected'],
           replacement=e['original_replacement'],seven_outputs_equal=True,shared_diagnostics_candidate_check=True)
(root/'rejection.json').open('x').write(json.dumps(obs,indent=2))
