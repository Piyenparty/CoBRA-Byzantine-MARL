"""Four rotating held-out groups on the 16 historical Stage 7 seeds. Exploratory only."""
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from run_stage8c_dev import causal,proto,out

root=out.parent
rng=20261217
def save(name,rows):
    pd.DataFrame(rows).to_csv(root/(name+'.csv'),index=False,float_format='%.17g')
def dump(name,obj):
    (root/(name+'.json')).write_text(json.dumps(obj,indent=2))
def threshold(scores,alpha):
    # Strict > comparison excludes ties at the boundary.
    return np.sort(scores)[::-1][int(len(scores)*alpha)]
def metrics(y,p):
    tp,fp,tn,fn=[int(x.sum()) for x in (y&p,~y&p,~y&~p,y&~p)]
    div=lambda a,b:a/b if b else np.nan
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,recall=div(tp,tp+fn),fpr=div(fp,fp+tn),
                precision=div(tp,tp+fp),f1=div(2*tp,2*tp+fp+fn),fnr=div(fn,tp+fn),
                specificity=div(tn,tn+fp),benign_acceptance=div(tn,tn+fp))
def pipeline(model):
    est=(LogisticRegression(class_weight='balanced',C=1,max_iter=2000,random_state=rng)
         if model=='LR' else RandomForestClassifier(n_estimators=200,max_depth=5,
         min_samples_leaf=5,n_jobs=1,class_weight='balanced',random_state=rng))
    return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),est)
def paired(name,v):
    v=np.asarray(v,float)
    assert v.shape==(16,)
    bs=np.random.default_rng(rng).choice(v,(2000,16)).mean(1)
    lo,hi=np.quantile(bs,[.025,.975])
    return dict(comparison=name,n=len(v),mean=v.mean(),median=np.median(v),sd=v.std(ddof=1),
                pp=100*v.mean(),wins=sum(v>0),ties=sum(v==0),losses=sum(v<0),low=lo,high=hi)

def main():
    records=[]; costs=[]; evidence=[]; rank=[]; events=[]
    for f in sorted(out.glob('[0-9]*.json')):
        h=json.loads(f.read_bytes())
        e=h['event']; seed=e['seed']
        assert len(h['rows'])==8 and all(all(r['checks'].values()) for r in h['rows'])
        events.append(dict(seed=seed,submission=e['submission_id'],decision=e['original_decision_hash'],
                           accepted=e['original_hdbscan']['accepted'],model=h['model'],optimizer=h['optimizer'],
                           replay=h['replay'],seconds=h['seconds'],**e['timing']))
        for r in h['rows']:
            key=dict(seed=seed,agent=r['agent'])
            records.append(dict(**key,**r['stat'],**r['effects'],sensitivity=r['sensitivity'],rejected=r['rejected']))
            costs.append(dict(**key,**r['times']))
            evidence.append(dict(**key,ref=r['ref'],**r['checks']))
            rank.append(dict(**key,**{k:(p['ranking'].index(r['agent'])+1 if r['agent'] in p['ranking'] else 99)
                                      for k,p in h['plans'].items()},S4=1))
    df=pd.DataFrame(records)
    assert len(df)==128 and not df.duplicated(['seed','agent']).any()
    stat=list(r['stat'])
    groups={'B1':['distance'],'B2':stat,'B3':causal,'B4':stat+causal,'B5':stat+causal[:2],
            'B6':stat+causal[3:4],'B7':stat+causal[4:],'B8':stat+causal[2:3],'B9':stat+['sensitivity']}
    dump('feature_dictionary',groups)
    save('features_unlabeled',df)
    digest=hashlib.sha256((root/'features_unlabeled.csv').read_bytes()).hexdigest()
    (root/'features_unlabeled.sha256').write_text(digest+'\n')
    mapping=json.loads(proto.read_bytes())['seed_agent_mapping']
    dump('seed_mapping',mapping)
    y=(df.seed.astype(str).map(mapping)==df.agent).to_numpy()
    assert y.sum()==16
    save('features_labeled',df.assign(label=y.astype(int)))
    save('causal_evidence_summary',evidence); save('candidate_ranking',rank)
    dump('submission_events',events); save('audit_times',costs)
    times=pd.DataFrame(costs).iloc[:,2:]
    summary=[]
    for block in [times,pd.DataFrame(events).iloc[:,7:]]:
        for k,v in block.items():
            summary.append(dict(stage=k,n=len(v),mean=v.mean(),median=v.median(),sd=v.std(),p95=v.quantile(.95),total=v.sum()))
    save('cost_summary',summary)
    rank=pd.DataFrame(rank)
    cols=groups['B4']+['sensitivity']
    for method in ['spearman','pearson']:
        df[cols].corr(method=method).to_csv(root/f'{method}.csv')
    df.assign(label=y).groupby('label')[cols].agg(['mean','median','std']).to_csv(root/'distributions.csv')
    matches=[]
    for i in np.flatnonzero(y):
        options=df[(df.seed==df.seed[i])&~y]
        j=(options.distance-df.distance[i]).abs().idxmin()
        matches.append(dict(seed=df.seed[i],positive=df.agent[i],control=df.agent[j],
                            **{k:df[k][i]-df[k][j] for k in ['distance']+causal}))
    save('matched_differences',matches)
    splits=[]
    blocks=np.array_split(np.sort(df.seed.unique()),4)
    for i in range(4):
        splits.append(dict(test=blocks[i].tolist(),validation=blocks[(i+1)%4].tolist(),
                           train=np.concatenate([blocks[(i+2)%4],blocks[(i+3)%4]]).tolist()))
    dump('split_manifest',splits)
    results=[]; cal=[]; predictions=[]; comparisons=[]; systems=[]; hits={}
    for s in ['S0','S1','S2_e1','S2_e2','S3','S4']:
        for k in ([8] if s=='S4' else [1,2,4,8]):
            hits[s,k]=(rank[s].to_numpy()<=k)
    assert np.array_equal(hits['S1',1],hits['S2_e1',1])
    assert np.array_equal(hits['S1',2],hits['S2_e2',2])
    for k in [1,2,4,8]:
        for s in ['S0','S1']:
            comparisons.append(paired(f'S2_e1-{s} hit K{k}',hits['S2_e1',k][y]*1-hits[s,k][y]))
    for model in ['LR','RF']:
        scores={'B0':df.rejected.to_numpy()}
        decisions={}
        for b,features in groups.items():
            scores[b]=np.full(len(y),np.nan)
            for fold,split in enumerate(splits):
                tr,va,te=[df.seed.isin(split[k]).to_numpy() for k in ['train','validation','test']]
                assert np.all(tr*1+va+te==1)
                clf=pipeline(model).fit(df.loc[tr,features],y[tr])
                neg=clf.predict_proba(df.loc[va&~y,features])[:,1]
                t=time.perf_counter()
                scores[b][te]=clf.predict_proba(df.loc[te,features])[:,1]
                elapsed=time.perf_counter()-t
                for a in [.01,.05,.10]:
                    cut=threshold(neg,a)
                    assert (neg>cut).mean()<=a
                    cal.append(dict(model=model,group=b,fold=fold,alpha=a,threshold=cut,
                                    validation_fp=sum(neg>cut),negatives=len(neg),inference_s=elapsed))
                    decisions.setdefault((b,a),np.zeros(len(y),bool))[te]=scores[b][te]>cut
            assert np.isfinite(scores[b]).all()
        for b,z in scores.items():
            for a in ([.05] if b=='B0' else [.01,.05,.10]):
                p=z.astype(bool) if b=='B0' else decisions[b,a]
                results.append(dict(model=model,group=b,alpha=a,**metrics(y,p),
                                    auroc=roc_auc_score(y,z),auprc=average_precision_score(y,z)))
                if a==.05:
                    predictions.extend(dict(model=model,group=b,seed=u,agent=i,score=v,pred=int(w),label=int(l))
                                       for u,i,v,w,l in zip(df.seed,df.agent,z,p,y))
        for a in [.01,.05,.10]:
            diff=decisions['B4',a]*1-decisions['B2',a]
            comparisons.extend([paired(f'{model} B4-B2 recall {a}',diff[y]),
                                paired(f'{model} B4-B2 FPR {a}',diff[~y].reshape(16,7).mean(1))])
        b2,b4=decisions['B2',.05],decisions['B4',.05]
        for (s,k),sel in hits.items():
            cost=times.tier1_s[sel].sum()
            for policy in ['A','B','C','D','E']:
                mask=sel if policy in 'CD' else np.full(len(y),policy=='E')
                pred={'A':scores['B0'].astype(bool),'B':b2,'C':b2,'D':np.zeros_like(y),'E':np.zeros_like(y)}[policy].copy()
                pred[mask]=b4[mask]
                m=metrics(y,pred)
                hit=(mask&y).sum()
                seconds=times.tier1_s[mask].sum()
                systems.append(dict(model=model,policy=policy,strategy=s,k=k,**m,
                    pool_coverage=(rank[s].to_numpy()[y]<99).mean(),hit=hit,audits=sum(mask),
                    burden=mask[~y].mean(),conditional=pred[y&mask].mean() if hit else np.nan,
                    unselected_malicious=16-hit,miss_selected=sum(mask&y&~pred),
                    estimated_audit_s=seconds,seconds_per_hit=seconds/hit if hit else np.nan))
                if policy in 'CD' and k in [1,2]:
                    comparisons.append(paired(f'{model} full-{policy} {s} K{k}',b4[y]*1-pred[y]))
    save('classification_metrics',results); save('threshold_calibration',cal)
    save('heldout',predictions); save('paired_comparison',comparisons); save('end_to_end_detection',systems)
    print(pd.DataFrame(results).query('alpha==0.05').round(4).to_string(index=False))
if __name__=='__main__': main()
