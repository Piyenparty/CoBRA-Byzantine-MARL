import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from policy import relative_distance, strict_cut, reason

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    ref=args.stage/'reference'
    sys.path.insert(0,str(ref))
    from evaluate import predict
    dev_path=ref/'dev.csv'
    data=pd.read_csv(dev_path).sort_values(['seed','step','g','rank'])
    assert set(data.seed)=={127,131,137} and len(data)==144
    folds=[]
    for seed in sorted(set(data.seed)):
        hold=data[data.seed==seed].copy()
        score,candidates=predict(data[data.seed!=seed],hold,'random','anchor_gain')
        hold['selected']=candidates.astype(bool)
        hold['score']=score
        stat,_=predict(data[data.seed!=seed],hold,'random','none')
        hold['stat']=stat
        hold['relative']=relative_distance(hold.distance)
        folds.append(hold)
    negatives=pd.concat(folds).query('label == 0')
    original=negatives.rejected.astype(bool)
    budget=len(negatives)//20
    if original.sum()>budget:
        raise ValueError('original filter already exceeds calibration budget')
    available=budget-int(original.sum())
    distance_budget=2*available//3
    eligible=negatives[~original & negatives.selected]
    anchor=eligible[eligible['rank']==1]
    dcut=strict_cut(anchor.relative,distance_budget,8.)
    remaining=eligible[~((eligible['rank']==1)&(eligible.relative>dcut))]
    # Preallocated budgets; do not recycle unused distance votes into the second rule.
    rescue_budget=available-distance_budget
    fcut=strict_cut(remaining[remaining.random>0].score,rescue_budget,1.)
    scut=strict_cut(remaining.stat,rescue_budget,1.)
    config=dict(rule='distance-or-positive-counterfactual/v1',selector='anchor_gain',
                calibration='leave-one-training-seed-out',dev_seeds=[127,131,137],
                dev_sha256=hashlib.sha256(dev_path.read_bytes()).hexdigest(),
                evidence_bank=1410000,nominal_fpr=.05,negatives=len(negatives),
                fp_budget=budget,original_fp=int(original.sum()),distance_budget=distance_budget,
                rescue_budget=rescue_budget,distance_cut=dcut,fusion_cut=fcut,stats_control_cut=scut)
    flags=[reason(r['rank'],r.relative,r.score,r.random,config) for _,r in eligible.iterrows()]
    config['oof_distance_fp']=flags.count('distance')
    config['oof_rescue_fp']=flags.count('counterfactual')
    assert sum(x!='keep' for x in flags)+sum(original)<=budget
    with args.output.open('x') as f:
        json.dump(config,f,sort_keys=True,indent=2)
        f.write('\n')
if __name__=='__main__':
    main()
