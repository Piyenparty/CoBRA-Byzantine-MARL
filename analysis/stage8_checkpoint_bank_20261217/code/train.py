import torch,sys,time,json
from types import SimpleNamespace as NS
import run_causal_probe as rp
from pathlib import Path
s=int(sys.argv[1])
out=Path(sys.argv[2])
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
agent=json.load(open('pymarl2_BC/results/stage7/causal_stage7_protocol.json'))['seed_agent_mapping'][str(s)]
opts=NS(replay_episodes=2,eval_episodes=1,warmup=0,batch_size=2,k=[0],checkpoint=None,causal_probe_traitor_id=agent)
m,_,_,setup=rp.prepare(opts,s)
rp.seed_all(s)
r=rp.EpisodeRunner(m.args,rp.ProbeLogger())
r.setup(*setup,m.mac)
buf=rp.ReplayBuffer(*setup[:2],64,201,preprocess=setup[2])
start=time.time()
ep=0
def save(n):
    m.mac.hidden_states=m.target_mac.hidden_states=None
    path=out/f'{s}-{n}.pt'
    assert not path.exists()
    torch.save((m,setup,r.t_env,ep,rp.rng_state()),path.with_suffix('.tmp'))
    if n:
        torch.save(buf,out/f"{s}-{n}.buffer")
    path.with_suffix('.tmp').rename(path)
save(0)
for n in [50000,100000]:
    while r.t_env<n:
        with torch.no_grad(): b=r.run()
        ep+=1
        buf.insert_episode_batch(b)
        if buf.can_sample(2):
            batch=buf.sample(2)
            m.train(batch[:,:batch.max_t_filled()],r.t_env,ep)
        if ep%20==0:
            print(ep,r.t_env,round(time.time()-start,2),m.last_target_update_episode,m.mac.action_selector.epsilon,flush=True)
    save(n)
r.close_env()
