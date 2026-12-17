from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve
root=Path(__file__).resolve().parent
def read(n): return pd.read_csv(root/(n+'.csv'))
plt.rcParams.update({'figure.figsize':(6,3.5),'axes.spines.top':False,'axes.spines.right':False,
                     'axes.prop_cycle':plt.cycler(color=['#226785','#dc7638','#318875','#66478a','#666666'])})
def finish(n,title,y,x=''):
    ax=plt.gca()
    ax.set_title(title,loc='left',weight='bold',pad=12)
    ax.set_ylabel(y); ax.set_xlabel(x)
    ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
    if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8,frameon=False)
    plt.figtext(.02,.015,'DEVELOPMENT   /   16 reused training seeds   ·   QMIX   /   Stag Hunt',fontsize=8,color='#536575')
    plt.tight_layout(rect=(0,.06,1,1))
    plt.savefig(root/(n+'.png'),dpi=300)
    plt.close()
d=read('end_to_end_detection').query("model=='LR' and policy=='D'")
h=d[d.k==8]
for col,n,title in [('pool_coverage','01_candidate_coverage','Malicious submission in candidate pool'),
                    ('audits','03_candidate_pool_size','Average eligible pool size')]:
    plt.bar(h.strategy,h[col]/(16 if col=='audits' else 1))
    finish(n,title,'Agents' if col=='audits' else 'Fraction')
for col,n,title in [('hit','02_topk_hit_rate','Malicious submission selected'),('burden','04_benign_audit_burden','Benign submissions audited')]:
    for name,g in d.groupby('strategy'):
        plt.plot(g.k,g[col]/(16 if col=='hit' else 1),'o-',label=name,alpha=.8)
    plt.xticks([1,2,4,8]); finish(n,title,'Fraction','Audit budget')
m=read('classification_metrics')
for col,n,title in [('recall','05_statistical_vs_causal_recall','Held-out recall'),('fpr','06_actual_fpr_comparison','Observed false positive rate'),('recall','09_feature_ablation','Logistic regression ablation')]:
    q=m[m.alpha==.05]
    if n.startswith('09'):
        q=q[q.model=='LR']
        plt.bar(q.group,q[col])
    else:
        for j,(model,g) in enumerate(q[q.group.isin(['B2','B4'])].groupby('model')):
            plt.bar(np.arange(2)+j*.35,g[col],width=.35,label=model)
        plt.xticks([.175,1.175],['B2  Statistical','B4  Combined'])
    if col=='fpr': plt.axhline(.05,ls='--',color='gray',label='5% target')
    finish(n,title+'  |  5% validation target','Fraction')
p=read('heldout').query("model=='LR' and group in ['B1','B2','B4','B9']")
for n,func,x,y in [('07_roc_curve',roc_curve,'False positive rate','True positive rate'),('08_precision_recall_curve',precision_recall_curve,'Recall','Precision')]:
    for b,g in p.groupby('group'):
        a,c,_=func(g.label,g.score)
        if x=='Recall': a,c=c,a
        plt.step(a,c,where='post',label=b)
    finish(n,'Pooled out-of-fold scores  |  Logistic regression',y,x)
f=read('features_labeled')
cols=['distance','chosen','sensitivity','q_tot_difference','td_loss_difference','gradient_l2_difference','parameter_l2_difference']
labels=['Distance','Chosen Q','Sensitivity','Q total','Loss','Gradient','Parameter']
plt.figure(figsize=(6,5))
v=f[cols].corr(method='spearman').values
plt.imshow(v,cmap='RdBu_r',vmin=-1,vmax=1)
for (i,j),a in np.ndenumerate(v):
    plt.text(j,i,f'{a:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(a)>.65 else 'black')
plt.xticks(range(7),labels,rotation=35,ha='right');plt.yticks(range(7),labels)
finish('10_feature_correlation','Spearman correlation','')
for k,n in [('gradient','11_gradient_difference_distribution'),('parameter','12_parameter_difference_distribution')]:
    col=k+'_l2_difference'
    bins=np.linspace(f[col].min(),f[col].max(),15)
    for name,g in f.groupby('label'):
        plt.hist(g[col],bins=bins,alpha=.68,weights=np.ones(len(g))/len(g),label=['Benign','Malicious'][name])
    finish(n,k.capitalize()+' change by class','Within-class fraction','L2 difference')
for name,g in f.groupby('label'):
    plt.scatter(g.distance,g.gradient_l2_difference,s=20,alpha=.7,label=['Benign','Malicious'][name])
finish('13_distance_vs_causal_effect','Q distance and gradient change','Gradient L2 difference','Mean Q-vector L2 distance')
for col,n,label in [('k','14_audit_budget_vs_recall','Audit budget'),('estimated_audit_s','15_recall_vs_cost','Estimated audit seconds per event')]:
    for name,g in d.groupby('strategy'):
        plt.plot(g[col]/(16 if col!='k' else 1),g.recall,'o-',label=name,alpha=.8)
    finish(n,'Selected only  |  Logistic regression','Overall recall',label)
z=read('end_to_end_detection').query("model=='LR' and strategy=='S1' and k==1")
plt.bar(np.arange(5)-.18,z.recall,width=.36,label='Recall')
plt.bar(np.arange(5)+.18,z.fpr,width=.36,label='FPR')
plt.xticks(range(5),['A','B','C','D','E'])
finish('16_end_to_end_detection','Offline policies  |  S1 Top-1, logistic regression','Fraction')
