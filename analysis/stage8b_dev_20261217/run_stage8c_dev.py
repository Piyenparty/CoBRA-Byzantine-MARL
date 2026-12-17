"""Historical development only. No freeze or pilot. Run from repository root."""
import json, hashlib, signal, time, traceback
from pathlib import Path
from time import perf_counter as clock
from unittest.mock import patch
import torch
import run_causal_stage5 as s5
from run_stage8b_integrated import _capture, _stage7_expected_source_hashes
from causal_stage5 import reference_median
from causal_stage8 import build_plans

out = Path(__file__).resolve().parent / 'dev'
proto = Path('pymarl2_BC/results/stage7/causal_stage7_protocol.json')
causal = ['q_tot_difference','q_tot_max_abs_difference','td_loss_difference',
          'gradient_l2_difference','parameter_l2_difference']
stop = False

def atomic(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False))
    tmp.replace(path)

def capture(seed, agent):
    start = clock()
    e,c,plan = _capture(seed, agent, 'DEVELOPMENT-ONLY-STAGE7-REUSE')
    snapshot,state,t_env,episode,_,batches,hashes,mh,oh,obs = c
    assert obs.attack_stats['traitor_ids'] == [agent] and obs.attack_stats['radius_multiplier']==1.5
    q = obs.submitted
    assert tuple(q.shape)==(2,200,8,6)
    d = e['original_hdbscan']
    batch = batches[0]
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
            raise ValueError(f'unavailable reference {seed}/{i}')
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
        assert stat['distance']==r['mean_q_vector_l2']
        times = dict(reference_s=ref_s,statistics_s=clock()-t)
        original = s5.update
        durations = []
        def timed(*args):
            sec = original(*args)
            durations.append(sec)
            return sec
        with patch.object(s5,'update',timed):
            ev,pair = s5.first_update(e,c,r)
        assert len(durations)==3 and all(ev['correctness'].values())
        assert ev['reference_q_hash']==r['reference_q']['sha256']
        assert s5.fingerprint(s5.snapshot_payload(snapshot,state,t_env,episode))==mh
        assert s5.fingerprint(snapshot.optimiser.state_dict())==oh
        assert s5.batch_hash(batch)==hashes[0]
        times.update(zip(['keep_s','replace_s','noop_s'],durations))
        times['tier1_s'] = ev['tier1_seconds_including_noop']
        rows.append(dict(agent=i, rejected=int(i in d['rejected']), stat=stat,
                         sensitivity=sensitivity[:,:,i].abs().mean().item(),
                         effects={k:ev['first_update'][k] for k in causal},
                         times=times,checks=ev['correctness'],ref=ev['reference_q_hash']))
    assert plan['plans']==build_plans(e)['plans']
    return dict(event=e,plans=plan['plans'],rows=rows,model=mh,optimizer=oh,replay=hashes[0],seconds=clock()-start)

def request_stop(*_):
    global stop
    stop=True

if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions')
    _stage7_expected_source_hashes()
    mapping=json.loads(proto.read_bytes())['seed_agent_mapping']
    assert len(mapping)==16
    out.mkdir(exist_ok=True)
    digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    signal.signal(signal.SIGINT,request_stop)
    signal.signal(signal.SIGTERM,request_stop)
    started=clock()
    done=0
    for key,agent in mapping.items():
        dest=out/f'{key}.json'
        if dest.exists():
            prev=json.loads(dest.read_bytes())
            assert prev['runner']==digest and str(prev['event']['seed'])==key
            continue
        if stop or clock()-started>3000: break
        try:
            result=capture(int(key),agent)
            atomic(dest,dict(result,runner=digest))
        except Exception:
            atomic(out/f'failed-{key}.json',dict(seed=key,error=traceback.format_exc()))
            raise
        done+=1
        eta=(clock()-started)/done*(16-len(list(out.glob('[0-9]*.json'))))
        print(f"Dev {key} {result['seconds']:.2f}s ETA {eta:.0f}s",flush=True)
