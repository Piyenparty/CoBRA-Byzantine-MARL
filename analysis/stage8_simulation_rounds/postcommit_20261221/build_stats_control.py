"""Materialize a matched statistics-only decision worker in a separate research directory."""
import argparse
import hashlib
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('source',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
data=args.source.read_bytes()
git_blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
assert git_blob=='f184d7667532d25b868165fbe00424063b9fb920'
code=data.decode()
def edit(old,new):
    global code
    assert code.count(old)==1
    code=code.replace(old,new)
edit('cutoff = lock["thresholds"]["5.0"]["gain"]','cutoff = lock["thresholds"]["5.0"]["stats"]')
edit('scores, repeated = predict(training, rows, "random", "gain")\n            assert np.array_equal(candidates, repeated)',
     'scores, stats_selected = predict(training, rows, "random", "none")\n            assert not stats_selected.any()')
edit('"decision_version": sha(lock_file)', '"decision_version": hashlib.sha256(("stats-only/same-top2/v1/"+sha(lock_file)).encode()).hexdigest()')
args.output.mkdir(mode=0o700)
(args.output/'replay_worker.py').write_text(code)
