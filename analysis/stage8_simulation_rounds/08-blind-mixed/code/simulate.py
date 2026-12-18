"""Offline research bank. Only load trusted local outputs from train.py."""
from pathlib import Path
import json,sys,torch,time
from types import SimpleNamespace
from unittest.mock import patch
from collector import collect
from trajectory import plan_bank
from evaluate import predict
import audit as a
import run_causal_probe as rp
from run_causal_stage6 import plan_event
from causal_stage8 import build_plans

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
budget={'audit_budget':dict(max_triggered_targets_per_seed=1,max_nontriggered_controls_per_seed=1)}
import hashlib,pandas as pd,numpy as np,os,random
IDS = {93401: 0, 93403: 1, 93407: 2, 93409: 3, 93411: 4, 93413: 5}
BANKS = (1410000, 1510000)
stage = Path(__file__).resolve().parents[1]
training = pd.read_csv(stage / 'reference/dev.csv').sort_values(['seed','step','g','rank'])

def extract(path, out):
    checkpoint_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert a.learner.POISON_RADIUS_C==1.5
    s,n=map(int,path.stem.split('-'))
    assert s in IDS and n == 50000
    m,setup,t,ep,rng=torch.load(path,map_location='cpu',weights_only=False)
    assert n<=t<n+200 and m.last_target_update_episode==ep//200*200
    agent=m.args.causal_probe_traitor_id
    assert agent == IDS[s]
    rp.restore_rng(rng)
    def episodes(offset,number,eps):
        return collect(rp,m,setup,range(s+offset,s+offset+number),eps)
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
    validation_sets = {}
    bank_plans = {}
    boundary=json.loads((stage/"reference/layout_lock.json").read_text())["boundary"]
    for validation_offset in BANKS:
        plan=plan_bank(rp,m,s*37+validation_offset,boundary)
        bank_plans[validation_offset]=plan
        executed={}
        for sampling in ("fixed",):
            entries = plan[sampling]
            assert len(entries) == 8
            missing = [entry for entry in entries if entry["seed"] not in executed]
            for entry, trajectory in zip(missing, collect(rp, m, setup, [x["seed"] for x in missing], 1.) if missing else []):
                initial = trajectory["state"][0, 0].cpu().contiguous().numpy().reshape(-1)
                assert hashlib.sha256(initial.tobytes()).hexdigest() == entry["initial_state"]
                executed[entry["seed"]] = trajectory
            val = [executed[entry["seed"]] for entry in entries]
            data = a.fixed(m, val)
            hashes = a.hashes(data)
            buffer = rp.ReplayBuffer(*setup[:2], 8, 201, preprocess=setup[2])
            for trajectory in val:
                buffer.insert_episode_batch(trajectory)
            joint = (buffer[:8], torch.cat([item[1] for item in data]), torch.cat([item[2] for item in data]))
            np.testing.assert_allclose(loss(m, joint), a.score(m, data)[1], rtol=2e-5, atol=1e-6)
            validation_sets[f"{validation_offset}:{sampling}"] = (val, data, hashes, joint)
        print("VALIDATION", s, validation_offset, "previews", len(plan["previews"]), flush=True)

    records=set()
    order=[0]*20+[1]*20+[3]*20
    random.Random(s+440000).shuffle(order)
    for event,g in enumerate(order,1):
        dest=out/f"{s}-{n}-{event:02d}.json"
        if dest.exists():continue
        offset=2000000+1000*s+event*2
        pool=rp.ReplayBuffer(*setup[:2],2,201,preprocess=setup[2])
        probes=episodes(offset,2,1.)
        for b in probes:pool.insert_episode_batch(b)
        batch=pool[:2]
        assert not set(map(rp.batch_hash,probes)).intersection(rp.batch_hash(b) for val, _, _, _ in validation_sets.values() for b in val)
        assert rp.batch_hash(batch) not in records
        records.add(rp.batch_hash(batch))
        events=[]
        for arm in (g,):
            assert arm == g
            rp.restore_rng(rng)
            with a.condition(g),patch.object(a.s5,'prepare',return_value=(m,[batch],t,setup)):
                e,c=a.s5.scan(SimpleNamespace(replay_episodes=ep,warmup=0),s,budget,'FIXED-CANDIDATE')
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
                for i in ids:
                    r=next(r for r in e['agents'] if r['target_agent_id']==i)
                    rows.append(dict(agent=int(i),rank=ids.index(i)+1,distance=r['mean_q_vector_l2'],
                        spread=q[:,:,i].std(-1).mean().item(),size=r['original_cluster_size'] or 0,
                        rejected=int(i not in e['original_hdbscan']['accepted'])))
                visible=pd.DataFrame(rows)[["rank","distance","spread","size","rejected"]]
                chosen={}
                for rule in ("distance","gain","anchor_gain"):
                    _,mask=predict(training,visible,"random",rule,plan_only=True)
                    chosen[rule]=np.flatnonzero(mask).tolist()
                    assert len(chosen[rule])==2
                for ix in sorted(set().union(*chosen.values())):
                    i=ids[ix]
                    r=next(r for r in e['agents'] if r['target_agent_id']==i)
                    tic=time.perf_counter()
                    ev,(k,_,b,_,_)=a.s5.first_update(e,c,r)
                    assert all(ev['correctness'].values())
                    times=[time.perf_counter()-tic]
                    values = {}
                    for val_id, (_, _, _, joint) in validation_sets.items():
                        tic = time.perf_counter()
                        values[val_id] = [loss(k, joint), loss(b, joint)]
                        times.append(time.perf_counter() - tic)
                    rows[ix].update(loss=values, seconds=times)
                for _, data, hashes, _ in validation_sets.values():
                    assert hashes == a.hashes(data)
                events.append(dict(g=g,submission=e['submission_id'],rows=rows,selected=chosen,stats=getattr(c[-1],'attack_stats',{})))
            assert a.learner.POISON_RADIUS_C==1.5
        a.write(dest,dict(seed=s,checkpoint=n,event=event,t_env=t,agent=agent,probe_seeds=[s+offset,s+offset+1],
            model=c[7],checkpoint_sha256=checkpoint_sha,optimizer=c[8],probe=rp.batch_hash(batch),hashes={val_id: data[2] for val_id, data in validation_sets.items()}, validation_plans=bank_plans, events=events))
        print("PASS",s,n,event,flush=True)

if __name__ == "__main__":
    stem = sys.argv[1]
    extract(stage/"snapshots"/(stem+".pt"), stage/"raw")
