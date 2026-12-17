"""Only the two agents chosen by expected benefit receive branch updates."""
from capture import extract
from evaluate import predict,DEV
from pathlib import Path
import sys,pandas as pd,numpy as np
base=Path(sys.argv[1])
train=pd.read_csv(base/'dev.csv').sort_values(['seed','step','g','rank'])
assert set(train.seed)==set(DEV) and len(train)==144
def plan(obs):
    _,mask=predict(train,pd.DataFrame(obs),'mixed','gain',plan_only=True)
    return np.flatnonzero(mask)
for stem in sys.argv[2:]:
    assert not (base/'gated'/(stem+'.json')).exists()
    extract(base/'private'/(stem+'.pt'),base/'gated',plan)
