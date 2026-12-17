from pathlib import Path
import sys,pandas as pd,numpy as np
from evaluate import DEV,TEST,predict,RULES,METHODS
root=Path(sys.argv[1])
df=pd.read_csv(root/'events.csv').sort_values(['seed','step','g','rank'])
train=df[df.seed.isin(DEV)]
test=df[df.seed.isin(TEST)]
assert set(DEV).isdisjoint(TEST)
for r in RULES:
    for m in METHODS:
        p,mask=predict(train,test,m,r)
        poisoned=test.copy()
        poisoned.loc[mask==0,m]=np.nan
        poisoned['label']=1-poisoned.label
        poisoned['agent']=999
        poisoned['g']=999
        copy,sel=predict(train,poisoned,m,r)
        assert np.array_equal(sel,mask) and np.array_equal(copy,p)
        extra=test.copy()
        extra[m]=0
        assert np.array_equal(predict(train,extra,m,r)[1],mask)
        assert (mask.reshape(-1,8).sum(1)==2).all()
        print('PASS',r,m)
report=pd.read_csv(root/'metrics.csv')
assert len(report)==26 and report.neg.eq(66).all()
assert report.audits.eq(np.where(report.rule=='none',0,18)).all()
print('PASS budget, labels, hidden outcomes and denominators')
