"""Paired retrospective evaluation, including a statistics-only matched-budget control."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from policy import reason, relative_distance

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    root=args.stage
    cfg=json.loads(Path(__file__).with_name('RULE.json').read_text())
    lock=json.loads((root/'LOCK.json').read_text())
    assert hashlib.sha256((root/'reference/dev.csv').read_bytes()).hexdigest()==cfg['dev_sha256']
    sys.path.insert(0,str(root/'reference'))
    from evaluate import predict
    train=pd.read_csv(root/'reference/dev.csv').sort_values(['seed','step','g','rank'])
    records=[]
    for path in sorted((root/'raw').glob('*.json')):
        raw=json.loads(path.read_text())
        e,=raw['events']
        choices=set(e['selected']['anchor_gain'])
        weights=[h[-1] for h in raw['hashes']['1410000:fixed']]
        for i,row in enumerate(e['rows']):
            delta=np.nan
            if i in choices:
                keep,replace=row['loss']['1410000:fixed']
                delta=float(np.average(np.subtract(keep,replace),weights=weights))
            records.append(dict(seed=raw['seed'],event=raw['event'],g=e['g'],agent=row['agent'],
                                malicious=int(bool(e['g']) and row['agent']==raw['agent']),
                                rank=row['rank'],distance=row['distance'],spread=row['spread'],
                                size=row['size'],rejected=row['rejected'],random=delta,selected=i in choices))
    frame=pd.DataFrame(records)
    assert len(frame)==2880 and not frame.duplicated(['seed','event','agent']).any()
    features=frame[['rank','distance','spread','size','rejected','random']]
    scores,sel=predict(train,features,'random','anchor_gain')
    stats,_=predict(train,features,'random','none')
    assert np.array_equal(sel.astype(bool),frame.selected)
    frame['relative']=relative_distance(frame.distance)
    frame['fusion_score']=scores
    frame['stats_score']=stats
    frame['reason']=[reason(r['rank'],r.relative,r.fusion_score,r.random,cfg) if r.selected else 'unaudited'
                     for _,r in frame.iterrows()]
    orig=frame.rejected.astype(bool)
    anchor=frame.reason=='distance'
    frame['distance_guard']=orig | anchor
    frame['matched_stats']=orig | anchor | (frame.selected & (stats>cfg['stats_control_cut']))
    frame['v2']=orig | frame.reason.isin(['distance','counterfactual'])
    frame['relative_alarm']=frame.relative>lock['thresholds']['5.0']['relative_distance']
    archive=pd.read_csv(root/'decisions.csv')
    archive=archive[(archive.bank==1410000)&(archive.cap==5.0)]
    gain=archive[archive.method=='gain'][['seed','event','agent','alert','audited']].copy()
    frame=frame.merge(gain,on=['seed','event','agent'],validate='one_to_one')
    frame['v1']=frame.rejected.astype(bool) | (frame.alert & frame.audited.astype(bool))
    # Previous frozen anchor_gain uses the same two candidates and losses.
    cross=archive[archive.method=='anchor_gain'].set_index(['seed','event','agent'])
    idx=pd.MultiIndex.from_frame(frame[['seed','event','agent']])
    np.testing.assert_allclose(frame.fusion_score,cross.loc[idx,'score'],atol=1e-12,rtol=1e-10)
    frame.to_csv(args.output,index=False)

if __name__=='__main__':
    main()
