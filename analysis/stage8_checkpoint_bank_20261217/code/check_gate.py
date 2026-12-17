"""Verify actually rerun two-audit calls against the offline policy."""
from pathlib import Path
import pandas as pd,numpy as np,sys,json
root=Path(sys.argv[1])
df=pd.read_csv(root/'decisions.csv')
raw=pd.read_csv(root/'events.csv')
rows=[]
for f in sorted((root/'gated').glob('*.json')):
    gate=json.loads(f.read_text())
    full=json.loads((root/'events'/f.name).read_text())
    assert all(gate[k]==full[k] for k in ['seed','checkpoint','model','optimizer','probe'])
    assert all(a==b[:4] for a,b in zip(gate['hashes'],full['hashes']))
    s,n=gate['seed'],gate['checkpoint']
    for i,event in enumerate(gate['events']):
        g=event['g']
        assert event['submission']==full['events'][i]['submission']
        sel=df.query("rule=='gain' and method=='mixed' and step==@n and seed==@s and g==@g and audit==1")
        assert sorted(sel.agent)==sorted(r['agent'] for r in event['rows']) and len(sel)==2
        for r in event['rows']:
            agent=r['agent']
            w=np.array([[h[-1] for h in a] for a in gate['hashes']])
            d=np.array(r['loss'])
            delta=np.mean([np.average(k-b,weights=z) for (k,b),z in zip(d,w)])
            expected=raw.query('step==@n and seed==@s and g==@g and agent==@agent').mixed.item()
            assert abs(delta-expected)<1e-6,(delta,expected)
            rows.append(dict(seed=s,step=n,g=g,agent=agent,seconds=sum(r['seconds']),difference=abs(delta-expected)))
assert len(rows)==36
pd.DataFrame(rows).to_csv(root/'gate_check.csv',index=False)
print('PASS 18 events x 2 gated calls, max difference',max(i['difference'] for i in rows))
