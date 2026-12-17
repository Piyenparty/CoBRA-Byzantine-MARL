"""Exploratory only. Same historical folds, fallback uses locked A predictions."""
from pathlib import Path
import json, hashlib, sys, time
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

home = Path(__file__).resolve().parent
design = json.loads((home/'design.json').read_bytes())
stat = design['B2']
mag = ['gradient_l2_difference','parameter_l2_difference']
groups = dict(A=stat,B=stat+mag,C=stat+['delta'],D=stat+mag+['delta'],B9=stat+['sensitivity'])
policies = [(s,k) for s in ['S0','S1','S2_e1','S3'] for k in [1,2]]+[('S4',8)]

def cutoff(scores,budget):
    if budget<0 or not len(scores):
        raise ValueError('infeasible or empty')
    return -np.inf if budget>=len(scores) else np.sort(scores)[::-1][budget]

def classify(z,eligible,base,negative,budget):
    remaining=budget-int((base & negative & ~eligible).sum())
    cal=eligible & negative
    if not cal.any():
        return base.copy(),np.nan,remaining
    cut=cutoff(z[cal],remaining)
    return np.where(eligible,z>cut,base),cut,remaining

def pipeline(name):
    est=(LogisticRegression(class_weight='balanced',C=1,max_iter=2000,random_state=20261217)
         if name=='LR' else RandomForestClassifier(n_estimators=200,max_depth=5,
              min_samples_leaf=5,n_jobs=1,class_weight='balanced',random_state=20261217))
    return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),est)

def counts(y,p):
    tp,fp,tn,fn=[int(x.sum()) for x in (y&p,~y&p,~y&~p,y&~p)]
    div=lambda a,b:a/b if b else np.nan
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,recall=div(tp,tp+fn),fpr=div(fp,fp+tn),
                precision=div(tp,tp+fp),f1=div(2*tp,2*tp+fp+fn))

def analyze(src,out):
    out.mkdir(exist_ok=False,parents=True)
    def save(key,obj):
        pd.DataFrame(obj).to_csv(out/(key+'.csv'),index=False,float_format='%.17g')
    files=sorted(src.glob('[1-2]??-3.json'))
    assert len(files)==16
    feats,meta,costs,smoke=[],[],[],[]
    for f in sorted(src.glob('67-*.json'))+files:
        e=json.loads(f.read_bytes())
        assert e['version']==hashlib.sha256((home/'audit.py').read_bytes()).hexdigest()
        meta.append({k:v for k,v in e.items() if k not in ('rows','rank')})
        for row in e['rows']:
            i=row['agent']
            key=dict(seed=e['seed'],agent=i)
            if e['seed']==67:
                smoke.append(dict(**key,g=e['g'],q_abs=e['max_abs'][i],delta=row['delta'],
                                  rank=e['rank']['S1'].index(i)+1))
                continue
            rank={s:r.index(i)+1 if i in r else 99 for s,r in e['rank'].items()}
            feats.append(dict(**key,**row['stat'],**row['effects'],**rank,S4=1,
                sensitivity=row.get('sensitivity'),rejected=row.get('rejected'),
                delta=row.get('delta'),keep=row.get('keep',[None])[0],replace=row.get('replace',[None])[0],
                keep_episodes=row.get('keep',[None,None])[1],replace_episodes=row.get('replace',[None,None])[1]))
            costs.append(dict(**key,**row['times']))
    (out/'events.json').write_text(json.dumps(meta,indent=2))
    save('smoke',smoke)
    save('cost',costs)
    df=pd.DataFrame(feats)
    assert len(df)==128 and not df.duplicated(['seed','agent']).any()
    save('unlabeled',df)
    digest=hashlib.sha256((out/'unlabeled.csv').read_bytes()).hexdigest()
    (out/'unlabeled.sha256').write_text(digest+'\n')
    mapping=json.loads(Path('pymarl2_BC/results/stage7/causal_stage7_protocol.json').read_bytes())['seed_agent_mapping']
    y=(df.seed.astype(str).map(mapping)==df.agent).to_numpy()
    assert y.sum()==16
    good=df.delta.notna().to_numpy()
    scores,calibration,rows,curves,timing=[],[],[],[],[]
    for name in ('LR','RF'):
        for fold,split in enumerate(design['folds']):
            train,val,test=[df.seed.isin(split[s]).to_numpy() for s in ('train','validation','test')]
            assert ((train.astype(int)+val+test)==1).all()
            neg=val & ~y
            budget=int(neg.sum()*design['alpha'])
            z={}
            for m,cols in groups.items():
                fit=train if m in ('A','B9') else train&good
                model=pipeline(name).fit(df.loc[fit,cols],y[fit])
                t=time.perf_counter()
                z[m]=model.predict_proba(df[cols])[:,1]
                timing.append(dict(model=name,fold=fold,method=m,n=len(df),predict_s=time.perf_counter()-t))
            threshold=cutoff(z['A'][neg],budget)
            base=z['A']>threshold
            for j in np.flatnonzero(test):
                scores.append(dict(model=name,fold=fold,seed=df.seed[j],agent=df.agent[j],label=int(y[j]),
                    **{m:v[j] for m,v in z.items()}))
            for s,k in policies:
                mask=(df[s].to_numpy()<=k)&good
                pred=dict(A=base,B0=df.rejected.to_numpy()==1)
                for m in groups:
                    active=np.ones(len(df),bool) if m=='A' else mask
                    pred[m],cut,r=classify(z[m],active,base,neg,budget)
                    calibration.append(dict(model=name,fold=fold,policy=s,k=k,method=m,cut=cut,
                        remaining=r,n=int(neg.sum()),active=int((active&neg).sum()),fp=int((pred[m]&neg).sum())))
                    assert (pred[m]&neg).sum()<=budget
                for j in np.flatnonzero(test):
                    rows.append(dict(model=name,fold=fold,policy=s,k=k,seed=df.seed[j],agent=df.agent[j],
                        selected=int(mask[j]),label=int(y[j]),**{m:int(p[j]) for m,p in pred.items()}))
    save('timing',timing)
    save('scores',scores)
    save('decisions',rows)
    save('calibration',calibration)
    for model,g in pd.DataFrame(scores).groupby('model'):
        for m in groups:
            f,t,_=roc_curve(g.label,g[m])
            curves.append(dict(model=model,method=m,auc=roc_auc_score(g.label,g[m]),
                ap=average_precision_score(g.label,g[m]),fpr90=f[t>=.9].min(),recall05=t[f<=.05].max()))
    save('descriptive_roc',curves)
    metrics,paired=[],[]
    idx=np.random.default_rng(20261217).integers(16,size=(2000,16))
    for (model,s,k),g in pd.DataFrame(rows).groupby(['model','policy','k']):
        key=dict(model=model,policy=s,k=k)
        labels=g.label.to_numpy(bool)
        for m in ['B0',*groups]:
            metrics.append(dict(**key,method=m,**counts(labels,g[m].to_numpy(bool))))
        for x,b in [('D','A'),('D','B'),('C','A'),('B','A'),('D','C')]:
            for outcome,v in [('recall',1),('fpr',0)]:
                q=g[g.label==v]
                d=(q[x]-q[b]).groupby(q.seed).mean().to_numpy()
                assert len(d)==16
                lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
                paired.append(dict(**key,comparison=x+'-'+b,outcome=outcome,mean=d.mean(),lo=lo,hi=hi,
                    increased=int((q[x]>q[b]).sum()),decreased=int((q[x]<q[b]).sum())))
    save('metrics',metrics)
    save('paired',paired)
    audits=[]
    for s,k in policies:
        sel=df[s].to_numpy()<=k
        cost=pd.DataFrame(costs)
        audits.append(dict(policy=s,k=k,coverage=(df[s][y]<99).mean(),hit=sel[y].mean(),
            precision=y[sel].mean(),burden=sel[~y].mean(),n=sel.sum(),
            update_s=cost.loc[sel,['keep','replace']].sum().sum(),eval_s=cost.validation[sel].sum()))
    save('candidates',audits)

if __name__=='__main__':
    analyze(Path(sys.argv[1]),Path(sys.argv[2]))
