"""Compare both actual ledgers for the first seed after finality and restart."""
import argparse
import csv
import json
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('live','control','stage','reference','out'):
    p.add_argument('--'+name,type=Path,required=True)
args=p.parse_args()
def read(path):
    return json.loads(path.read_text())
a=args.live/'chain-0'
b=args.control/'chain-0'
assert read(b/'restart.json')['height']==3
policy={(int(r['event']),int(r['agent'])):r['alert']=='True'
        for r in csv.DictReader((args.stage/'decisions.csv').open())
        if r['seed']=='93401' and r['bank']=='1410000' and r['cap']=='5.0' and r['method']=='stats'}
pairs=[]
for it in range(3):
    x,y=[read(root/f'checked-{it}.json') for root in (a,b)]
    assert x['seed']==y['seed']==93401 and x['event']==y['event']
    assert x['signers']==y['signers']==list(range(8))
    ex,ey=x['evidence'],y['evidence']
    for k in ('checkpoint','validation','bank','submission','round','replay'):
        assert ex[k]==ey[k]
    assert ex['decision_version']!=ey['decision_version']
    assert ey['cutoff']==read(args.stage/'LOCK.json')['thresholds']['5.0']['stats']
    reference=read(args.reference/f"93401-{x['event']}.json")
    expected=dict(reference['baseline'])
    for ax,ay in zip(ex['audits'],ey['audits'],strict=True):
        for k in ('agent','delta_loss','keep_loss','replace_loss','reference'):
            assert ax[k]==ay[k]
        i=ay['agent']
        assert ay['alert']==policy[y['event'],i]
        if i in reference['originally_accepted'] and ay['alert']:
            expected[str(i)]=ay['reference']
    assert ey['dispositions']==expected
    changed=[int(i) for i in expected if expected[i]!=ex['dispositions'][i]]
    tensors=[]
    for root in (a,b):
        block=read(root/'state-0.json')['committed'][it]['proposal']['block']
        tensors.append(block['Stage8']['qtot'])
    assert len(tensors[0])==len(tensors[1])==400
    equal=sum(u==v for u,v in zip(*tensors))
    pairs.append(dict(seed=x['seed'],event=x['event'],g=reference['scenario'],height=it+1,
                      agents_changed=','.join(map(str,sorted(changed))),qtot_different=400-equal,
                      max_abs_qtot_difference=max(abs(u-v) for u,v in zip(*tensors)),
                      stage8_qtot=x['head']['qtot_f64le_sha256'],stats_qtot=y['head']['qtot_f64le_sha256'],
                      stage8_block=x['head']['block'],stats_block=y['head']['block'],
                      stats_bank=ey['bank'],signers_per_rule=8))
with args.out.open('x') as f:
    w=csv.DictWriter(f,fieldnames=pairs[0])
    w.writeheader()
    w.writerows(pairs)
