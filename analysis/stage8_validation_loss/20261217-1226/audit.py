"""Historical-only validation loss study. Run single-threaded from repo root."""
import copy, inspect, textwrap, json, hashlib, sys
from pathlib import Path
from time import perf_counter as clock
from unittest.mock import patch
from contextlib import contextmanager
import torch
import learners.nq_learner as learner
import run_causal_stage5 as s5
from run_stage8b_integrated import _capture
from run_causal_probe import collect_holdout, batch_hash
from run_causal_stage5 import tensor_hash
from causal_stage5 import reference_median

PROTO = Path('pymarl2_BC/results/stage7/causal_stage7_protocol.json')
RADIUS = [None, .5, 1., 1.5]

@contextmanager
def condition(g):
    """Scoped offline override of hardcoded settings, never edit learner on disk."""
    if g not in range(4):
        raise ValueError(g)
    cls = learner.NQLearner
    train = cls.train
    if g == 0:
        source = textwrap.dedent(inspect.getsource(train))
        marker = 'attack_mode = "advanced"'
        if source.count(marker) != 1:
            raise RuntimeError("unexpected learner")
        ns = {}
        exec(compile(source.replace(marker, 'attack_mode = "none"'),
                     '<offline-no-attack>', 'exec'), vars(learner), ns)
        train = ns['train']
    with patch.object(cls, 'train', train), patch.object(learner, 'POISON_RADIUS_C', RADIUS[g] or 1.5):
        yield

def valid(filled, terminated):
    mask = filled.float().clone()
    mask[:,1:] *= 1 - terminated[:,:-1].float()
    return mask

def mac_q(mac, batch):
    mac.init_hidden(batch.batch_size)
    return torch.stack([mac.forward(batch,t=t) for t in range(batch.max_seq_length)],1)

@torch.no_grad()
def fixed(snapshot, batches):
    l = copy.deepcopy(snapshot)
    for net in s5.components(l):
        net.eval()
    a = l.args
    if getattr(a,'q_lambda',False) or getattr(a,'use_per',False):
        raise ValueError("only unweighted TD lambda supported")
    result = []
    for b in batches:
        term = b['terminated'][:,:-1].float()
        mask = valid(b['filled'][:,:-1], term)
        online = mac_q(l.mac,b).masked_fill(b['avail_actions']==0,-9999999)
        actions = online.argmax(3,keepdim=True)
        values = mac_q(l.target_mac,b).gather(3,actions).squeeze(3)
        y = learner.build_td_lambda_targets(b['reward'][:,:-1],term,mask,
            l.target_mixer(values,b['state']),a.n_agents,a.gamma,a.td_lambda)
        result.append((b,y,mask))
    return result

def sums(q,y,m):
    assert q.shape == y.shape == m.shape
    return ((q-y).double().square() * .5 * m).sum().item(), int(m.sum())

@torch.no_grad()
def score(model, data):
    mac = copy.copy(model.mac)
    mac.agent = copy.deepcopy(model.mac.agent)
    mixer = copy.deepcopy(model.mixer).eval()
    mac.agent.eval()
    parts = []
    for b,y,m in data:
        q = mac_q(mac,b)[:,:-1].gather(3,b['actions'][:,:-1]).squeeze(3)
        parts.append(sums(mixer(q,b['state'][:,:-1]),y,m))
    return sum(t for t,n in parts)/sum(n for t,n in parts), [t/n for t,n in parts]

def hashes(data):
    return [[batch_hash(b),tensor_hash(y)['sha256'],tensor_hash(m)['sha256'],int(m.sum())]
            for b,y,m in data]

def audit(seed,agent,g):
    with condition(g):
        return run(seed,agent,g)

def run(seed,agent,g):
    start = clock()
    e,c,plan = _capture(seed,agent if g else None,'HISTORICAL-ONLY-VL')
    snapshot,state,t_env,episode,setup,batches,digests,mh,oh,obs = c
    assert snapshot.causal_offline
    batch = batches[0]
    q = obs.submitted
    with torch.no_grad():
        clean = mac_q(copy.deepcopy(snapshot.mac),batch)[:,:-1]
    diff = (q-clean).abs().amax((0,1,3))
    changed = diff.nonzero().flatten().tolist()
    assert changed == ([agent] if g else []), (changed,diff)
    if g:
        assert obs.attack_stats['radius_multiplier'] == RADIUS[g]
    else:
        assert not hasattr(obs,'attack_stats')
    prepared = clock()-start
    t = clock()
    seeds = list(range(seed+20000,seed+20004))
    hold = collect_holdout(snapshot,setup,seeds)
    s5.assert_equal(state,s5.rng_state())
    data = fixed(snapshot,hold)
    fingerprint = hashes(data)
    assert not set(digests).intersection(h[0] for h in fingerprint)
    hold_s = clock()-t
    d = e['original_hdbscan']
    t = clock()
    chosen = q.gather(-1,batch['actions'][:,:-1]).squeeze(-1)
    x = chosen.detach().requires_grad_()
    sensitivity = torch.autograd.grad(snapshot.mixer(x,batch['state'][:,:-1]).sum(), x)[0]
    e['timing']['mixer_sensitivity_s'] = clock()-t
    e['timing']['planning_s'] = plan['planning_seconds']
    rows = []
    for r in e['agents']:
        i = r['target_agent_id']
        t = clock()
        ids,m = reference_median(q,d['accepted'],i)
        ref_s = clock()-t
        if m is None:
            rows.append(dict(agent=i,error="missing_reference",stat={},effects={},times={}))
            continue
        t = clock()
        a = q[:,:,i]
        delta = a-m
        dist = delta.norm(dim=-1)
        co,dev = r['original_compactness'],r['original_deviation']
        stat = dict(distance=dist.mean().item(), median=dist.quantile(.5).item(),
                    maximum=dist.max().item(), cosine=1-torch.cosine_similarity(a,m,dim=-1).mean().item(),
                    norm=a.norm(dim=-1).mean().item(), norm_gap=(a.norm(dim=-1)-m.norm(dim=-1)).abs().mean().item(),
                    mean=a.mean().item(), std=a.std().item(),size=r['original_cluster_size'],
                    compact=co, deviation=dev, noise=int(i in d['noise_agent_ids']),
                    safe=int(i in d['safe_reference_ids']),compact_margin=None if co is None else co-d['compactness_threshold'],
                    deviation_margin=None if dev is None else dev-d['deviation_threshold'],
                    dispersion=(q[:,:,ids]-m.unsqueeze(2)).norm(dim=-1).mean().item(),
                    chosen=delta.gather(-1,batch['actions'][:,:-1,i]).abs().mean().item(),
                    **{f'action{k}':v for k,v in enumerate(delta.abs().mean((0,1)).tolist())})
        times = dict(reference_s=ref_s,statistics_s=clock()-t)
        models = []
        def record(l,*args):
            sec = original(l,*args)
            models.append((l,sec))
            return sec
        original = s5.update
        with patch.object(s5,'update',record):
            ev,pair = s5.first_update(e,c,r)
        assert len(models)==3 and all(ev['correctness'].values())
        times.update(zip(['keep','replace','repeat'],[sec for _,sec in models]))
        t = clock()
        k,b = [score(model,data) for model,_ in models[:2]]
        times['validation'] = clock()-t
        assert score(models[2][0],data)==k
        assert hashes(data)==fingerprint
        assert s5.fingerprint(s5.snapshot_payload(snapshot,state,t_env,episode))==mh
        assert s5.fingerprint(snapshot.optimiser.state_dict())==oh
        assert batch_hash(batch)==digests[0]
        rows.append(dict(agent=i,stat=stat,effects=ev['first_update'],times=times,
            sensitivity=sensitivity[:,:,i].abs().mean().item(),rejected=int(i in d['rejected']),
            keep=k,replace=b,delta=k[0]-b[0],ref=ev['reference_q_hash']))
    return dict(seed=seed,g=g,changed=changed,max_abs=diff.tolist(),holdout=seeds,
        hashes=fingerprint,train=digests[0],model=mh,optimizer=oh,submission=e['submission_id'],
        rows=rows,rank={n:p['ranking'] for n,p in plan['plans'].items()},
        mixer_s=e["timing"]["mixer_sensitivity_s"],prepared_s=prepared,holdout_s=hold_s,plan_s=plan['planning_seconds'],total_s=clock()-start)

def write(path,obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("requires assertions")
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True,exist_ok=True)
    jobs = [(67,0,g) for g in range(4)]
    if '--history' in sys.argv:
        jobs += [(int(s),i,3) for s,i in json.loads(PROTO.read_bytes())['seed_agent_mapping'].items()]
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if "--shard" in sys.argv:
        shard = int(sys.argv[sys.argv.index("--shard")+1])
        assert 0 <= shard < 4
        jobs = jobs[shard::4]
    for seed,i,g in jobs:
        path = dest/f'{seed}-{g}.json'
        if path.exists():
            assert json.loads(path.read_bytes())['version']==version
            continue
        try:
            result=audit(seed,i,g)
            write(path,dict(result,version=version))
            print(seed,g,result['total_s'],flush=True)
        except Exception as exc:
            write(dest/f'failed-{seed}-{g}.json',dict(seed=seed,g=g,error=type(exc).__name__))
            raise
