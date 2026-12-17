"""Hold each fitted route cutoff constant and remove the post-audit score change."""
import pandas as pd,sys
from pathlib import Path
d=Path(sys.argv[1])
x=pd.read_csv(d/'decisions.csv')
m=pd.read_csv(d/'metrics.csv')
a=x[x.rule=='none'][['seed','step','g','agent','score']].rename(columns={'score':'prior'})
b=x.merge(a,on=['seed','step','g','agent'],validate='many_to_one').merge(m[['rule','method','step','threshold']],on=['rule','method','step'],validate='many_to_one')
assert (b[b.audit==0].score==b[b.audit==0].prior).all()
b['pre']=b.prior>b.threshold
b['tp_before']=b.pre*b.label
b['tp_after']=b.alert*b.label
b['fp_before']=b.pre*(1-b.label)
b['fp_after']=b.alert*(1-b.label)
b.groupby(['rule','method','step'])[['tp_before','tp_after','fp_before','fp_after']].sum().to_csv(d/'ablation.csv')
