"""Rebuild compact, reusable event measurements from the private evidence archive."""
from pathlib import Path
import csv,json,sys,numpy as np
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def export(src,dest):
    rows=[]
    timings=[]
    seen={}
    for p in sorted(src.glob('*.json')):
        x=json.loads(p.read_text())
        s=x['seed']
        n=x['checkpoint']
        assert seen.setdefault(s,x['probe'])==x['probe']
        assert n<=x['t_env']<n+200
        assert x['target_episode']==200*(x['episodes']//200)
        assert [i['g'] for i in x['events']]==[0,1,3]
        weights=np.array([[h[-1] for h in group] for group in x['hashes']])
        assert weights.shape==(2,8) and np.all(weights>0)
        for case in x['events']:
            g=case['g']
            assert [r['rank'] for r in case['rows']]==list(range(1,9))
            assert sorted(r['agent'] for r in case['rows'])==list(range(8))
            for r in case['rows']:
                loss=np.array(r['loss'])
                assert loss.shape==(2,2,8) and np.isfinite(loss).all()
                diff=loss[:,0]-loss[:,1]
                def d(k,count):return np.average(diff[k,:count],weights=weights[k,:count])
                rows.append(dict(seed=s,step=n,g=g,agent=r['agent'],label=int(bool(g) and r['agent']==x['agent']),
                    rank=r['rank'],distance=r['distance'],spread=r['spread'],size=r['size'],rejected=r['rejected'],
                    random=d(0,8),greedy=d(1,8),mixed=(d(0,4)+d(1,4))/2))
                timings.append(dict(seed=s,step=n,g=g,agent=r['agent'],update_and_repeat=r['seconds'][0],
                       random8_s=r['seconds'][1],greedy8_s=r['seconds'][2],random_steps=weights[0].sum(),
                       greedy_steps=weights[1].sum(),mixed_steps=weights[:,:4].sum()))
    write(dest/'events.csv',rows)
    write(dest/'timing.csv',timings)
if __name__=='__main__': export(Path(sys.argv[1]),Path(sys.argv[2]))
