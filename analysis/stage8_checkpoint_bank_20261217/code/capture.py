"""Offline research bank. Only load trusted local outputs from train.py."""
from pathlib import Path
import json,sys,torch,time
from types import SimpleNamespace
from unittest.mock import patch
from collector import collect
import audit as a
import run_causal_probe as rp
from run_causal_stage6 import plan_event
from causal_stage8 import build_plans

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
budget={'audit_budget':dict(max_triggered_targets_per_seed=1,max_nontriggered_controls_per_seed=1)}
def extract(path,out,planner=None):
    s,n=map(int,path.stem.split('-'))
    m,setup,t,ep,rng=torch.load(path,map_location='cpu',weights_only=False)
    assert n<=t<n+200 and m.last_target_update_episode==ep//200*200
    agent=m.args.causal_probe_traitor_id
    rp.restore_rng(rng)
    def episodes(offset,number,eps):
        return collect(rp,m,setup,range(s+offset,s+offset+number),eps)
    pool=rp.ReplayBuffer(*setup[:2],2,201,preprocess=setup[2])
    probes=episodes(30000,2,1.)
    for b in probes:pool.insert_episode_batch(b)
    batch=pool[:2]
    length=8 if planner is None else 4
    val=[episodes(20000,length,eps) for eps in (1.,0.)]
    for b,d in zip(*val):assert torch.equal(b['state'][:,0],d['state'][:,0])
    assert not set(map(rp.batch_hash,probes)).intersection(rp.batch_hash(b) for group in val for b in group)
    data=[a.fixed(m,group) for group in val]
    hashes=[a.hashes(d) for d in data]
    # Vectorize evaluation across the same eight trajectories (shared 201-step padding).
    joint=[]
    for group,d in zip(val,data):
        buffer=rp.ReplayBuffer(*setup[:2],length,201,preprocess=setup[2])
        for b in group:buffer.insert_episode_batch(b)
        joint.append((buffer[:length],torch.cat([i[1] for i in d]),torch.cat([i[2] for i in d])))
    @torch.no_grad()
    def loss(model,triplet):
        b,y,mask=triplet
        mac=a.copy.copy(model.mac)
        mac.agent=a.copy.deepcopy(model.mac.agent)
        mac.agent.eval()
        mixer=a.copy.deepcopy(model.mixer).eval()
        q=a.mac_q(mac,b)[:,:-1].gather(3,b['actions'][:,:-1]).squeeze(3)
        z=mixer(q,b['state'][:,:-1])
        return [a.sums(u,v,w)[0]/a.sums(u,v,w)[1] for u,v,w in zip(z,y,mask)]
    for d,j in zip(data,joint):
        __import__("numpy").testing.assert_allclose(loss(m,j),a.score(m,d)[1],rtol=2e-5,atol=1e-6)
    events=[]
    for g in (0,1,3):
        rp.restore_rng(rng)
        with a.condition(g),patch.object(a.s5,'prepare',return_value=(m,[batch],t,setup)):
            e,c=a.s5.scan(SimpleNamespace(replay_episodes=ep,warmup=0),s,budget,'CHECKPOINT-PARTIAL')
            if g:assert c[-1].attack_stats['traitor_ids']==[agent] and c[-1].attack_stats['radius_multiplier']==a.RADIUS[g]
            else:assert not hasattr(c[-1],'attack_stats')
            e['audit_plan']=plan_event(e)
            ids=build_plans(e)['plans']['S1']['ranking']
            assert len(ids)==8
            q=c[-1].submitted
            with torch.no_grad():
                clean=a.mac_q(a.copy.deepcopy(m.mac),batch)[:,:-1]
            assert (q-clean).abs().amax((0,1,3)).nonzero().flatten().tolist()==([agent] if g else [])
            rows=[]
            selected=ids
            if planner is not None:
                observables=[]
                for i in ids:
                    r=next(r for r in e['agents'] if r['target_agent_id']==i)
                    observables.append(dict(rank=ids.index(i)+1,distance=r['mean_q_vector_l2'],
                        spread=q[:,:,i].std(-1).mean().item(),size=r['original_cluster_size'] or 0,rejected=int(i not in e['original_hdbscan']['accepted'])))
                selected=[ids[j] for j in planner(observables)]
                assert len(selected)==len(set(selected))==2
            for i in selected:
                r=next(r for r in e['agents'] if r['target_agent_id']==i)
                tic=time.perf_counter()
                ev,(k,_,b,_,_)=a.s5.first_update(e,c,r)
                assert all(ev['correctness'].values())
                times=[time.perf_counter()-tic]
                values=[]
                for j in joint:
                    tic=time.perf_counter()
                    values.append([loss(k,j),loss(b,j)])
                    times.append(time.perf_counter()-tic)
                rows.append(dict(agent=int(i),rank=ids.index(i)+1,distance=r['mean_q_vector_l2'],
                    spread=q[:,:,i].std(-1).mean().item(),size=r['original_cluster_size'] or 0,
                    rejected=int(i not in e['original_hdbscan']['accepted']),loss=values,seconds=times))
            assert hashes==[a.hashes(d) for d in data]
            events.append(dict(g=g,submission=e['submission_id'],rows=rows,stats=getattr(c[-1],'attack_stats',{})))
    a.write(out/path.with_suffix('.json').name,dict(seed=s,checkpoint=n,t_env=t,episodes=ep,agent=agent,
        target_episode=m.last_target_update_episode,model=c[7],optimizer=c[8],probe=rp.batch_hash(batch),hashes=hashes,events=events))
    print('PASS',s,n,flush=True)

if __name__=='__main__':
    inp,out=map(Path,sys.argv[1:3])
    for name in sys.argv[3:]:
        p=inp/(name+'.pt')
        assert p.exists() and not (out/(name+'.json')).exists()
        extract(p,out)
