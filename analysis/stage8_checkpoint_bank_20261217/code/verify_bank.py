"""Run only on trusted checkpoint archives. Check file SHA256 before unpickling."""
from pathlib import Path
import csv,hashlib,sys,json,torch
import run_causal_stage5 as stage
import run_causal_probe as rp
from collector import collect
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
root=Path(sys.argv[1])
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
rows=[]
for p in sorted((root/'private').glob('*.pt')):
    s,n=map(int,p.stem.split('-'))
    m,setup,t,ep,state=load(p)
    assert n<=t<n+200 and m.last_target_update_episode==ep//200*200
    assert bool(m.optimiser.state)==bool(n)
    assert [id(w) for w in m.params]==[id(w) for g in m.optimiser.param_groups for w in g['params']]
    model=stage.fingerprint(stage.snapshot_payload(m,state,t,ep))
    bufpath=p.with_suffix('.buffer')
    if n:
        x=json.loads((root/'events'/p.with_suffix('.json').name).read_text())
        assert model==x['model'] and t==x['t_env']
    if n and s in [139,149,151]:
        buf=load(bufpath)
        assert buf.episodes_in_buffer==64 and buf.buffer_index==ep%64
        def update_digest():
            clone=rp.branch(m,state)
            batch=buf.sample(2)
            clone.train(batch[:,:batch.max_t_filled()],t,ep+1)
            return stage.fingerprint(stage.snapshot_payload(clone,rp.rng_state(),t,ep+1))
        one=update_digest()
        assert one==update_digest()
    else:one=''
    rows.append(dict(seed=s,step=n,actual=t,episodes=ep,updates=max(ep-1,0),target_sync=m.last_target_update_episode,
        checkpoint=p.name,checkpoint_sha256=sha(p),model=model,replay_sha256=sha(bufpath) if bufpath.exists() else '',
        repeated_update=one))
    print('verified',p.name,flush=True)
assert len(rows)==18 and sum(bool(r['repeated_update']) for r in rows)==6
with (root/'manifest.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
