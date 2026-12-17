from pathlib import Path
import json,sys,numpy as np,zipfile
root=Path(sys.argv[1])
z=zipfile.ZipFile(sys.argv[2])
diff=[]
for p in sorted((root/'events').glob('*.json')):
    a=json.loads(p.read_text())
    if a['seed'] not in [127,131,137]:continue
    for e in a['events']:
        old=json.loads(z.read({0:'clean',1:'weak',3:'diagnostic'}[e['g']]+'/'+p.name))
        assert old['model']==a['model'] and old['probe']==a['probe']
        for r in e['rows']:
            for i in (0,1):
                x=next(v for v in old['rows'] if v['agent']==r['agent'] and v['epsilon']==1-i)
                w=np.array([y[-1] for y in a['hashes'][i][:4]])
                v=np.average(np.subtract(*r['loss'][i])[:4],weights=w)
                diff.append(abs(x['delta']-v))
assert len(diff)==288 and max(diff)<1e-6
print('PASS historical loss comparisons',len(diff),'max absolute error',max(diff))
