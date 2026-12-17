import json,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).parent
def read(n):return pd.read_csv(root/(n+'.csv'))
u=read('features_unlabeled')
l=read('features_labeled')
assert l.drop(columns='label').equals(u)
assert hashlib.sha256((root/'features_unlabeled.csv').read_bytes()).hexdigest()==(root/'features_unlabeled.sha256').read_text().strip()
assert set(u.columns)-{'agent','seed','rejected'}==set(sum(json.loads((root/'feature_dictionary.json').read_text()).values(),[]))
assert l.groupby('seed').label.sum().eq(1).all()
a=read('classification_metrics')
assert (a.tp+a.fn==16).all() and (a.tn+a.fp==112).all()
t=read('threshold_calibration')
assert (t.validation_fp/t.negatives<=t.alpha).all()
m=read('end_to_end_detection')
assert (m.tp+m.fn==16).all() and (m.tn+m.fp==112).all()
assert m[m.policy=='D'].eval('tp+miss_selected==hit').all()
diff=[]
for (model,alpha),g in a.groupby(['model','alpha']):
    b,c=[g[g.group==k].iloc[0] for k in ['B2','B4']]
    diff.append(dict(model=model,alpha=alpha,delta_recall=c.recall-b.recall,delta_fpr=c.fpr-b.fpr,
                     delta_auprc=c.auprc-b.auprc,relative_fnr_reduction=1-c.fnr/b.fnr if b.fnr else np.nan))
pd.DataFrame(diff).to_csv(root/'increments.csv',index=False)
print('PASS: hashes, alignment, classifier inputs, grouped labels, calibration, confusion counts, selection accounting')
print(pd.DataFrame(diff))
