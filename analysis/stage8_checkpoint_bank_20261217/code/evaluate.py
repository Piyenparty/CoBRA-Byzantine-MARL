"""Three development seeds, three separate historical evaluation seeds. No test calibration."""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge

DEV=(127,131,137)
TEST=(139,149,151)
METHODS=['random','greedy','mixed']
RULES=['distance','uncertain','anchor_gain','gain']
def models(x,z,y):
    def fit(u):return make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000)).fit(u,y)
    return fit(x),fit(np.column_stack([x,z]))
def choose(x,p,benefit,rule):
    # Each block is one distance-ordered submission event. Ties favor smaller distance rank.
    assert len(x)%8==0
    selected=[]
    for lo in range(0,len(x),8):
        idx=np.arange(lo,lo+8)
        assert np.array_equal(x[idx,0],np.arange(1,9))
        if rule=='distance': pick=idx[:2]
        elif rule=='uncertain': pick=[lo,idx[1:][np.argmin(abs(p[idx[1:]]-.5))]]
        elif rule=='anchor_gain':pick=[lo,idx[1:][np.argmax(benefit[idx[1:]])]]
        elif rule=='gain':pick=idx[np.argsort(-benefit[idx],kind='stable')[:2]]
        else:raise ValueError(rule)
        selected.extend(pick)
    return np.array(selected,dtype=int)
def prob(m,x):return m.predict_proba(x)[:,1]
def predict(train,test,mode,rule,plan_only=False):
    # Never include seed, condition, agent, step, label, or intervention results in planning.
    def features(df):
        q=df.distance.to_numpy().reshape(-1,8)
        u=df.spread.to_numpy().reshape(-1,8)
        def normalize(v):return (v/(v.mean(1,keepdims=True)+1e-10)).ravel()
        return np.column_stack([df['rank'],normalize(q),normalize(u),df['size'],df.rejected])
    x=features(train)
    xt=features(test)
    y=train.label.to_numpy()
    z=np.arcsinh(train[mode].to_numpy()/0.001)
    a,b=models(x,z,y)
    p=prob(a,xt)
    if rule=='none':return p,np.zeros(len(p),int)
    loss_delta=np.zeros(len(y))
    for s in train.seed.unique():
        hold=train.seed.to_numpy()==s
        aa,bb=models(x[~hold],z[~hold],y[~hold])
        loss_delta[hold]=(prob(aa,x[hold])-y[hold])**2-(prob(bb,np.column_stack([x[hold],z[hold]]))-y[hold])**2
    gain=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(x,loss_delta).predict(xt)
    ids=choose(xt,p,gain,rule)
    mask=np.zeros(len(p),int)
    mask[ids]=1
    assert np.all(mask.reshape(-1,8).sum(1)==2)
    if plan_only:return p,mask
    # Reveal only these audit outcomes at inference.
    audited=np.arcsinh(test[mode].iloc[ids].to_numpy()/0.001)
    p[ids]=prob(b,np.column_stack([xt[ids],audited]))
    return p,mask
def threshold(scores):
    # Strict > rejects at most floor(5% * n) calibration negatives.
    return np.sort(scores)[-1-len(scores)//20]
def run(root):
    df=pd.read_csv(root/'events.csv').sort_values(['seed','step','g','rank']).reset_index(drop=True)
    dev=df[df.seed.isin(DEV)]
    test=df[df.seed.isin(TEST)].copy()
    assert len(dev)==144 and len(test)==144 and len(df)==288
    assert not df.duplicated(['seed','step','g','agent']).any()
    assert set(dev.step)=={100000,200000} and set(test.step)=={50000,100000}
    results=[]; evidence=[]
    for rule,method in [('none','random')]+[(r,m) for r in RULES for m in METHODS]:
        negatives=[]
        for s in DEV:
            fit=dev[dev.seed!=s]; hold=dev[dev.seed==s]
            score,_=predict(fit,hold,method,rule)
            negatives.extend(score[hold.label.to_numpy()==0])
        assert len(negatives)==132
        cut=threshold(negatives)
        assert sum(v>cut for v in negatives)<=6
        score,mask=predict(dev,test,method,rule)
        label='stats' if rule=='none' else method
        t=test.assign(rule=rule,method=label,score=score,audit=mask,alert=(score>cut).astype(int))
        evidence.append(t[['seed','step','g','agent','label','rule','method','score','audit','alert']])
        for n,a in t.groupby('step'):
            fp=a[(a.label==0)&(a.alert==1)]
            pos=a[a.label==1]
            low=pos[pos.g==1];high=pos[pos.g==3]
            assert len(low)==len(high)==3 and (a.label==0).sum()==66
            results.append(dict(rule=rule,method=label,step=n,threshold=cut,fp=len(fp),neg=66,
                fpr=len(fp)/66,clean_fp=(fp.g==0).sum(),weak_audited=low.audit.sum(),weak_tp=low.alert.sum(),
                strong_audited=high.audit.sum(),strong_tp=high.alert.sum(),recall=pos.alert.mean(),
                audits=a.audit.sum(),events=9))
    pd.DataFrame(results).to_csv(root/'metrics.csv',index=False)
    pd.concat(evidence).to_csv(root/'decisions.csv',index=False)
if __name__=='__main__':run(Path(sys.argv[1]))
