"""Validate historical experiment files and render supported diagnostics."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(sys.argv[1])
read=lambda n:pd.read_csv(out/(n+'.csv'),float_precision='round_trip')
f=read('unlabeled')
assert hashlib.sha256((out/'unlabeled.csv').read_bytes()).hexdigest()==(out/'unlabeled.sha256').read_text().strip()
assert not {'label','changed','radius','attack','g'}.intersection(f)
assert np.allclose(f.keep-f['replace'],f.delta,rtol=0,atol=1e-15)
events=json.loads((out/'events.json').read_bytes())
assert len(events)==20
assert len({e['train'] for e in events[:4]})==len({str(e['hashes']) for e in events[:4]})==1
for e in events:
    assert len(e['hashes'])==4 and len(set(e['holdout']))==4
    assert e['train'] not in [h[0] for h in e['hashes']]
    assert len(e['changed'])==int(e['g']>0)
    assert all(h[-1]>0 for h in e['hashes'])
assert len({e['max_abs'][0] for e in events[:4]})==4
d=read('decisions')
for _,group in d.groupby(['model','policy','k']):
    assert len(group)==128 and group.label.sum()==16
    assert not group.duplicated(['seed','agent']).any()
    for col in ['B','C','D','B9']:
        assert (group.selected.astype(bool)|(group[col]==group.A)).all()
cal=read('calibration')
assert (cal.fp<=cal.n//20).all()
main=d.query("model=='LR' and policy=='S1' and k==2")
f=f.merge(main[['seed','agent','label']],validate='one_to_one')
if len(sys.argv)>2:
    old=pd.read_csv(sys.argv[2],float_precision='round_trip')
    common=old.columns.intersection(f.columns)
    pd.testing.assert_frame_equal(old[common],f[common],check_exact=True,check_dtype=False)
    print('Historical columns identical:',len(common))
print('PASS: alignment, exposure, masks, labels, calibration and fallback')
fig,axes=plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
a,b,c,h=axes.flat
colors=['#176080','#c14f24']
for i,title in enumerate(['Benign','Malicious']):
    t=f[f.label==i]
    a.scatter(t.distance,t.delta*1000,s=17,c=colors[i],alpha=.72,label=title)
    b.scatter(i+np.linspace(-.15,.15,len(t)),t.delta*1000,s=12,c=colors[i],alpha=.67)
a.legend(frameon=False)
a.set(xlabel='Mean Q distance',ylabel='Holdout loss difference (x 1000)')
b.set(xticks=[0,1],xticklabels=['Benign (112)','Malicious (16)'])
for ax in [a,b]:
    ax.axhline(0,color='#888888',ls='--',lw=.9)
r=read('candidates').query("k==2")
c.bar(r.policy,100*r.hit,color=colors[0])
c.set(ylabel='Malicious coverage (%)',ylim=(0,110))
m=read('metrics').query("policy=='S1' and k==2 and model=='LR' and method in ['A','B','C','D']")
for j,col in enumerate(['recall','fpr']):
    bars=h.bar(np.arange(4)+.36*j,m[col]*100,.35,label=col.upper(),color=colors[j])
    h.bar_label(bars,fmt='%.1f',fontsize=8)
h.set(xticks=np.arange(4)+.18,xticklabels=list(m.method),ylim=(0,132),ylabel='Rate (%)')
h.legend(ncols=2,frameon=False,fontsize=8,loc='upper center')
for ax,title in zip(axes.flat,['Distance and signed effect','Keep minus Replace','Top-2 selection','S1 Top-2 | logistic regression']):
    ax.set_title(title,loc='left',fontweight='bold',fontsize=11)
    ax.spines[['right','top']].set_visible(False)
fig.suptitle('Historical development only  |  16 training seeds, radius 1.5',fontsize=14)
fig.savefig(out/'diagnostics.png',dpi=125)
